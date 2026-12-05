"""Decoded NBM frames are kept in files that every worker memory-maps.

A decoded CONUS frame is 3.7M cells: 30 MB as float64, 3.2 GB for the 108 frames of one element, and the
wind layer reads four elements. Held in each worker's memory that killed the container; held in a shared
memory-mapped float32 file only the pages that are read (an area's few cells) are resident."""
import os

import numpy as np
import pytest

from weather_radar.lib import nbm
from test_cachewriter import writer   # noqa: F401  (a real writer process; used by TestWriterOwnsTheWrite)

N = 150_000                      # above the size below which a grid just stays in memory


@pytest.fixture
def nbm_dir(monkeypatch, tmp_path):
    d = tmp_path / "nbm"
    d.mkdir()
    monkeypatch.setattr(nbm, "NBM_DIR", str(d))
    return d


def _record(nbm_dir, fhour=6, cycle=("20261204", "18"), var="GUST"):
    p = nbm_dir / f"nbm.{cycle[0]}.{cycle[1]}.f{fhour:03d}.co.{var}.grib2"
    p.write_bytes(b"GRIB")
    return str(p)


def _values(seed=0):
    v = np.random.RandomState(seed).uniform(0, 30, N)
    v[10] = 9999.0                                         # the fill value
    v[11] = np.nan
    return v


@pytest.fixture
def no_writer(monkeypatch):
    """No cache writer to talk to (a script, a test): frames are written in-process."""
    from weather_radar.lib import cachewriter

    def unavailable(*a, **k):
        raise cachewriter.WriterUnavailable("none")
    monkeypatch.setattr(cachewriter, "write_decoded_grid", unavailable)


class TestStore:
    def test_a_frame_comes_back_as_a_float32_memmap_with_its_values_and_time(self, nbm_dir, no_writer):
        path, vals = _record(nbm_dir), _values()
        out = nbm._keep_decoded(path, 1_796_000_000, vals)
        assert isinstance(out, np.memmap) and out.dtype == np.float32 and out.shape == (N,)
        np.testing.assert_array_equal(out, vals.astype(np.float32))              # incl. the fill and the NaN
        assert out[10] == 9999.0                                                 # the fill value is exact
        epoch, again = nbm._open_decoded(path)
        assert epoch == 1_796_000_000 and np.array_equal(again, out, equal_nan=True)
        assert os.path.getsize(path + nbm.DECODED_SUFFIX) == 32 + 4 * N          # a header and the raw floats

    def test_the_stored_file_is_read_only_to_the_reader(self, nbm_dir, no_writer):
        out = nbm._keep_decoded(_record(nbm_dir), 5, _values())
        with pytest.raises((ValueError, TypeError)):
            out[0] = 1.0

    def test_small_grids_stay_untouched_in_memory(self, nbm_dir, no_writer):
        path, vals = _record(nbm_dir), np.array([1.5, 2.5, 3.5])
        assert nbm._keep_decoded(path, 5, vals) is vals
        assert not os.path.exists(path + nbm.DECODED_SUFFIX)

    def test_a_frame_that_cannot_be_stored_is_kept_as_float32_in_memory(self, nbm_dir, monkeypatch):
        from weather_radar.lib import cachewriter
        monkeypatch.setattr(cachewriter, "write_decoded_grid", lambda p, b: "error")
        out = nbm._keep_decoded(_record(nbm_dir), 5, _values())
        assert not isinstance(out, np.memmap) and out.dtype == np.float32 and out.shape == (N,)

    def test_the_store_can_be_switched_off_and_frames_stay_in_memory_as_float32(self, nbm_dir, no_writer, monkeypatch):
        from weather_radar.lib import decoded
        monkeypatch.setattr(decoded, "STORE", False)
        path = _record(nbm_dir)
        out = nbm._keep_decoded(path, 5, _values())
        assert not isinstance(out, np.memmap) and out.dtype == np.float32 and out.shape == (N,)
        assert not os.path.exists(path + nbm.DECODED_SUFFIX)

    def test_an_unwritable_directory_is_not_fatal(self, nbm_dir, monkeypatch):
        from weather_radar.lib import cachewriter

        def boom(p, b):
            raise OSError("read-only file system")
        monkeypatch.setattr(cachewriter, "write_decoded_grid", boom)
        out = nbm._keep_decoded(_record(nbm_dir), 5, _values())
        assert out.dtype == np.float32 and out.shape == (N,)


class TestValidity:
    def _stored(self, nbm_dir, no_writer):
        path = _record(nbm_dir)
        nbm._keep_decoded(path, 5, _values())
        return path, path + nbm.DECODED_SUFFIX

    def test_no_file_means_no_hit(self, nbm_dir):
        assert nbm._open_decoded(_record(nbm_dir)) is None

    def test_a_record_fetched_again_since_invalidates_the_decoded_file(self, nbm_dir, no_writer):
        path, dec = self._stored(nbm_dir, no_writer)
        assert nbm._open_decoded(path) is not None
        later = os.path.getmtime(dec) + 100
        os.utime(path, (later, later))
        assert nbm._open_decoded(path) is None

    @pytest.mark.parametrize("damage", ["truncate", "magic", "empty"])
    def test_a_damaged_file_is_not_used(self, nbm_dir, no_writer, damage):
        path, dec = self._stored(nbm_dir, no_writer)
        data = open(dec, "rb").read()
        if damage == "truncate":
            data = data[:-400]
        elif damage == "magic":
            data = b"XXXX" + data[4:]
        else:
            data = b""
        os.unlink(dec)                     # (the earlier map keeps its pages; write a fresh file)
        with open(dec, "wb") as f:
            f.write(data)
        assert nbm._open_decoded(path) is None


class TestOldCyclesAreDropped:
    def _put(self, nbm_dir, cycle, fhour=6, var="GUST"):
        path = _record(nbm_dir, fhour=fhour, cycle=cycle, var=var)
        nbm.save_decoded(path + nbm.DECODED_SUFFIX, b"x" * 40)
        return os.path.basename(path) + nbm.DECODED_SUFFIX

    def test_saving_a_newer_cycle_removes_the_same_records_older_decoded_files(self, nbm_dir):
        old = self._put(nbm_dir, ("20261204", "16"))
        older = self._put(nbm_dir, ("20261203", "23"))
        keep_hour = self._put(nbm_dir, ("20261204", "16"), fhour=9)            # another forecast hour
        keep_var = self._put(nbm_dir, ("20261204", "16"), var="WIND")          # another element
        new = self._put(nbm_dir, ("20261204", "18"))
        left = set(os.listdir(nbm_dir))
        assert new in left and keep_hour in left and keep_var in left
        assert old not in left and older not in left

    def test_saving_an_older_cycle_never_removes_a_newer_one(self, nbm_dir):
        new = self._put(nbm_dir, ("20261204", "18"))
        self._put(nbm_dir, ("20261204", "16"))
        assert new in os.listdir(nbm_dir)

    def test_no_temporary_files_are_left_behind(self, nbm_dir):
        self._put(nbm_dir, ("20261204", "18"))
        assert not [f for f in os.listdir(nbm_dir) if ".tmp" in f]


class TestWriterOwnsTheWrite:
    def test_the_writer_stores_a_decoded_frame_and_it_reads_back(self, nbm_dir, writer):
        cw, _ = writer
        path = _record(nbm_dir)
        vals = _values()
        out = nbm._keep_decoded(path, 77, vals)                              # through the real writer process
        assert isinstance(out, np.memmap)
        np.testing.assert_array_equal(out, vals.astype(np.float32))
        assert nbm._open_decoded(path)[0] == 77

    def test_the_writer_refuses_to_write_outside_the_nbm_directory(self, nbm_dir, writer, tmp_path):
        cw, _ = writer
        evil = str(tmp_path / "elsewhere" / ("x.grib2" + nbm.DECODED_SUFFIX))
        os.makedirs(os.path.dirname(evil))
        assert cw.write_decoded_grid(evil, b"x" * 40) == "error"
        assert not os.path.exists(evil)

    def test_the_writer_refuses_anything_that_is_not_a_decoded_frame(self, nbm_dir, writer):
        cw, _ = writer
        victim = str(nbm_dir / "nbm.20261204.18.f006.co.GUST.grib2")
        assert cw.write_decoded_grid(victim, b"x" * 40) == "error"
        assert not os.path.exists(victim)


class TestLoadGridUsesThem:
    """A second worker (an empty in-memory cache) must not decode the records again."""

    HOURS = [1, 2, 3, 4]

    def _setup(self, monkeypatch, nbm_dir, no_writer):
        files = {h: _record(nbm_dir, fhour=h) for h in self.HOURS}
        monkeypatch.setattr(nbm, "_GRID_CACHE", {})
        monkeypatch.setattr(nbm, "latest_cycle", lambda force=False: ("20261204", "18"))
        monkeypatch.setattr(nbm, "_published_hours", lambda day, cc: self.HOURS)
        monkeypatch.setattr(nbm, "_resolve_record_spec", lambda day, cc, fh, var, level, want=None: ("fresh", files[fh]))
        calls = []
        by_path = {p: h for h, p in files.items()}

        def parse(path, want_index=True):
            h = by_path[path]
            calls.append((h, want_index))
            return (object() if want_index else None, 1_796_000_000 + h * 3600, _values(h))
        monkeypatch.setattr(nbm, "_parse_record", parse)
        return calls

    def test_the_frames_are_memmaps_of_float32_values(self, monkeypatch, nbm_dir, no_writer):
        self._setup(monkeypatch, nbm_dir, no_writer)
        grid = nbm._load_grid("temperature")
        assert len(grid["frames"]) == 4
        for (epoch, vals), h in zip(grid["frames"], self.HOURS):
            assert isinstance(vals, np.memmap) and vals.dtype == np.float32
            np.testing.assert_array_equal(vals, _values(h).astype(np.float32))

    def test_another_worker_reads_the_decoded_files_and_decodes_only_the_index_record(self, monkeypatch, nbm_dir, no_writer):
        calls = self._setup(monkeypatch, nbm_dir, no_writer)
        first = nbm._load_grid("temperature")
        assert sorted(calls) == [(1, True), (2, False), (3, False), (4, False)]      # everything decoded once
        calls.clear()
        monkeypatch.setattr(nbm, "_GRID_CACHE", {})                                  # a different worker: nothing in memory
        second = nbm._load_grid("temperature")
        assert calls == [(1, True)]                                                  # only the first (for the index)
        assert [e for e, _ in second["frames"]] == [e for e, _ in first["frames"]]
        for (_, a), (_, b) in zip(first["frames"], second["frames"]):
            np.testing.assert_array_equal(a, b)

    def test_a_record_fetched_again_is_decoded_again(self, monkeypatch, nbm_dir, no_writer):
        calls = self._setup(monkeypatch, nbm_dir, no_writer)
        nbm._load_grid("temperature")
        calls.clear()
        monkeypatch.setattr(nbm, "_GRID_CACHE", {})
        p = str(nbm_dir / "nbm.20261204.18.f003.co.GUST.grib2")          # (these records are all named for GUST)
        later = os.path.getmtime(p + nbm.DECODED_SUFFIX) + 100
        os.utime(p, (later, later))
        nbm._load_grid("temperature")
        assert sorted(calls) == [(1, True), (3, False)]


class TestFitsAreUnchanged:
    """The area fit reads the same cells either way; float32 only rounds them beyond any display digit."""

    def test_a_fit_over_memmapped_frames_matches_one_over_float64_arrays(self, monkeypatch, nbm_dir, no_writer):
        hours = [1, 2, 3, 4, 5, 6]
        base = 1_796_000_000
        arrays = {h: _values(h) for h in hours}
        spec = nbm.ELEMENTS["temperature"]

        idx = np.array([100, 2_000, 40_000, 90_000, 149_000])

        def series(vals_by_hour):
            return np.vstack([nbm._cells(v, idx, spec) for _, v in vals_by_hour])

        in_memory = [(base + h * 3600, arrays[h]) for h in hours]
        stored = [(base + h * 3600, nbm._keep_decoded(_record(nbm_dir, fhour=h), base + h * 3600, arrays[h])) for h in hours]
        a, b = series(in_memory), series(stored)
        assert b.dtype == np.float32 and a.shape == b.shape
        np.testing.assert_allclose(b, a, rtol=1e-6, atol=1e-5, equal_nan=True)


class TestAFailureIsReportedOnceNotPerFrame:
    """Whatever stops frames being stored (a writer left running from older code, a read-only disk) stops every
    frame of a cycle: one report with its traceback, not hundreds."""

    @pytest.fixture(autouse=True)
    def _fresh(self, monkeypatch):
        from weather_radar.lib import decoded
        monkeypatch.setattr(decoded, "_warned_at", None)
        monkeypatch.setattr(decoded, "_skipped", 0)

    @pytest.fixture
    def broken(self, monkeypatch):
        from weather_radar.lib import cachewriter

        def outdated(*a, **k):
            raise cachewriter.WriterOutdated("the running cache writer is older than this server")

        def boom(*a, **k):
            raise RuntimeError("disk is read-only")
        monkeypatch.setattr(cachewriter, "write_decoded_grid", outdated)
        monkeypatch.setattr(cachewriter, "store_decoded", boom)

    def _store(self, nbm_dir, n):
        return [nbm._keep_decoded(_record(nbm_dir, fhour=h), 1000 + h, _values(h)) for h in range(1, n + 1)]

    def test_one_traceback_for_a_whole_cycle_of_failures(self, nbm_dir, broken, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            frames = self._store(nbm_dir, 40)
        assert all(f.dtype == np.float32 and f.shape == (N,) for f in frames)            # every frame still came back, in memory
        reports = [r for r in caplog.records if "not being stored" in r.getMessage()]
        assert len(reports) == 1 and reports[0].exc_info                                  # one report, with its traceback

    def test_it_reports_again_after_a_minute_and_says_how_many_it_skipped(self, nbm_dir, broken, caplog, monkeypatch):
        import logging
        from weather_radar.lib import decoded
        clock = [1000.0]
        monkeypatch.setattr(decoded.time, "monotonic", lambda: clock[0])
        with caplog.at_level(logging.WARNING):
            self._store(nbm_dir, 10)
            clock[0] += decoded._WARN_EVERY + 1
            self._store(nbm_dir, 3)
        reports = [r.getMessage() for r in caplog.records if "not being stored" in r.getMessage()]
        assert len(reports) == 2 and "9 more frames" in reports[1]

    def test_a_healthy_store_says_nothing(self, nbm_dir, no_writer, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            self._store(nbm_dir, 5)
        assert not [r for r in caplog.records if "not being stored" in r.getMessage()]
