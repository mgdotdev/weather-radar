"""NAQFC frames are kept decoded in files that every worker memory-maps (lib/decoded.py).

A NAQFC frame is ~1.5M cells (12 MB as float64), a cycle has 72, and NowCast reads the cycle before too: gigabytes
per pollutant per worker when held in memory. The files make that a few pages per frame, shared between workers."""
import os

import numpy as np
import pytest

from weather_radar.lib import aqi, decoded

try:
    import eccodes
except ImportError:                                  # (only the tests that parse a real GRIB need it; they are skipped)
    eccodes = None
from test_cachewriter import writer   # noqa: F401  (a real writer process; used by TestWriterOwnsTheWrite)

N = 150_000                      # above the size below which a grid just stays in memory
CYCLE = ("20261204", "12")


@pytest.fixture
def naqfc_dir(monkeypatch, tmp_path):
    d = tmp_path / "naqfc"
    d.mkdir()
    monkeypatch.setattr(aqi, "NAQFC_DIR", str(d))
    return d


@pytest.fixture
def no_writer(monkeypatch):
    """No cache writer to talk to (a script, a test): frames are written in-process."""
    from weather_radar.lib import cachewriter

    def unavailable(*a, **k):
        raise cachewriter.WriterUnavailable("none")
    monkeypatch.setattr(cachewriter, "write_decoded_grid", unavailable)


def _grib(naqfc_dir, cycle=CYCLE, pollutant="pm25", archive=False, content=b"GRIB" * 50):
    mid = f"{pollutant}.archive" if archive else pollutant
    p = naqfc_dir / f"aqm.{cycle[0]}.t{cycle[1]}z.{mid}.227.grib2"
    p.write_bytes(content)
    return str(p)


def _values(seed=0):
    v = np.random.RandomState(seed).uniform(0, 80, N)
    v[10] = np.nan
    return v


class TestFilePerHour:
    def test_a_frame_is_kept_as_a_float32_memmap_for_this_gribs_size_and_hour(self, naqfc_dir, no_writer):
        path, vals = _grib(naqfc_dir), _values()
        size = os.path.getsize(path)
        out = decoded.keep(aqi._decoded_path(path, 5), 1_796_000_000, vals, source_size=size)
        assert isinstance(out, np.memmap) and out.dtype == np.float32
        np.testing.assert_array_equal(out, vals.astype(np.float32))
        assert os.path.exists(path + ".005.f32")                                     # the hour's place in the GRIB
        assert decoded.open_frame(aqi._decoded_path(path, 5), source_size=size, epoch=1_796_000_000) is not None

    def test_it_is_not_used_for_a_grib_of_another_size(self, naqfc_dir, no_writer):
        path = _grib(naqfc_dir)
        size = os.path.getsize(path)
        decoded.keep(aqi._decoded_path(path, 0), 7, _values(), source_size=size)
        assert decoded.open_frame(aqi._decoded_path(path, 0), source_size=size + 1, epoch=7) is None
        assert decoded.open_frame(aqi._decoded_path(path, 0), source_size=size, epoch=7) is not None

    def test_it_is_not_used_for_another_valid_hour(self, naqfc_dir, no_writer):
        path = _grib(naqfc_dir)
        size = os.path.getsize(path)
        decoded.keep(aqi._decoded_path(path, 0), 7, _values(), source_size=size)
        assert decoded.open_frame(aqi._decoded_path(path, 0), source_size=size, epoch=8) is None

    def test_touching_the_grib_does_not_invalidate_it(self, naqfc_dir, no_writer):
        """ensure_grid bumps the file's mtime forward to extend its freshness without changing a byte."""
        path = _grib(naqfc_dir)
        size = os.path.getsize(path)
        dec = aqi._decoded_path(path, 3)
        decoded.keep(dec, 7, _values(), source_size=size)
        later = os.path.getmtime(dec) + 3600
        os.utime(path, (later, later))
        assert decoded.open_frame(dec, source_size=size, epoch=7) is not None

    def test_the_hours_have_separate_files(self, naqfc_dir, no_writer):
        path = _grib(naqfc_dir)
        for i in range(3):
            decoded.keep(aqi._decoded_path(path, i), 1000 + i, _values(i), source_size=os.path.getsize(path))
        assert sorted(f for f in os.listdir(naqfc_dir) if f.endswith(".f32")) == [f"{os.path.basename(path)}.00{i}.f32" for i in range(3)]


class TestOldCyclesAreDropped:
    def _put(self, naqfc_dir, cycle, pollutant="pm25", archive=False, index=3):
        path = _grib(naqfc_dir, cycle, pollutant, archive)
        aqi.save_decoded(aqi._decoded_path(path, index), b"x" * 40)
        return os.path.basename(path) + f".{index:03d}.f32"

    def test_a_newer_cycles_hour_replaces_the_older_ones_of_the_same_kind(self, naqfc_dir):
        old = self._put(naqfc_dir, ("20261204", "06"))
        older = self._put(naqfc_dir, ("20261203", "12"))
        new = self._put(naqfc_dir, ("20261204", "12"))
        left = set(os.listdir(naqfc_dir))
        assert new in left and old not in left and older not in left

    def test_the_prior_cycle_from_the_archive_is_kept_beside_the_current_one(self, naqfc_dir):
        """NowCast reads both at once: the current cycle's GRIB and the previous cycle's, from the archive."""
        prior = self._put(naqfc_dir, ("20261204", "06"), archive=True)
        current = self._put(naqfc_dir, ("20261204", "12"))
        assert {prior, current} <= set(os.listdir(naqfc_dir))
        newer_prior = self._put(naqfc_dir, ("20261204", "12"), archive=True)        # a cycle later: the older archive goes
        assert prior not in set(os.listdir(naqfc_dir)) and newer_prior in os.listdir(naqfc_dir) and current in os.listdir(naqfc_dir)

    def test_other_hours_and_other_pollutants_are_left_alone(self, naqfc_dir):
        other_hour = self._put(naqfc_dir, ("20261204", "06"), index=4)
        other_pollutant = self._put(naqfc_dir, ("20261204", "06"), pollutant="ozone")
        self._put(naqfc_dir, ("20261204", "12"))
        assert {other_hour, other_pollutant} <= set(os.listdir(naqfc_dir))

    def test_an_older_cycle_never_removes_a_newer_one(self, naqfc_dir):
        new = self._put(naqfc_dir, ("20261204", "12"))
        self._put(naqfc_dir, ("20261204", "06"))
        assert new in os.listdir(naqfc_dir)

    def test_no_temporary_files_are_left_behind(self, naqfc_dir):
        self._put(naqfc_dir, ("20261204", "12"))
        assert not [f for f in os.listdir(naqfc_dir) if ".tmp" in f]


class TestWhoMayWriteWhere:
    def test_the_store_accepts_nbm_and_naqfc_decoded_files_only(self, naqfc_dir, tmp_path, monkeypatch):
        from weather_radar.lib import cachewriter, nbm
        nbm_dir = tmp_path / "nbm"
        nbm_dir.mkdir()
        monkeypatch.setattr(nbm, "NBM_DIR", str(nbm_dir))
        ok_aq = str(naqfc_dir / "aqm.20261204.t12z.pm25.227.grib2.000.f32")
        ok_nbm = str(nbm_dir / "nbm.20261204.18.f006.co.GUST.grib2.f32")
        assert cachewriter.store_decoded(ok_aq, b"x" * 40) == "ok" and os.path.exists(ok_aq)
        assert cachewriter.store_decoded(ok_nbm, b"x" * 40) == "ok" and os.path.exists(ok_nbm)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        assert cachewriter.store_decoded(str(elsewhere / "x.f32"), b"x") == "error"
        assert cachewriter.store_decoded(str(naqfc_dir / "aqm.20261204.t12z.pm25.227.grib2"), b"x") == "error"   # not a decoded file
        assert cachewriter.store_decoded(str(nbm_dir / "nbm.20261204.18.f006.co.GUST.grib2"), b"x") == "error"
        assert not os.path.exists(elsewhere / "x.f32")

    def test_the_real_writer_stores_a_naqfc_frame(self, naqfc_dir, writer):                 # noqa: F811
        path, vals = _grib(naqfc_dir), _values()
        dec = aqi._decoded_path(path, 2)
        out = decoded.keep(dec, 123, vals, source_size=os.path.getsize(path))               # through the real writer process
        assert isinstance(out, np.memmap)
        np.testing.assert_array_equal(out, vals.astype(np.float32))

    def test_the_real_writer_refuses_outside_both_directories(self, naqfc_dir, writer, tmp_path):   # noqa: F811
        cw, _ = writer
        evil = tmp_path / "elsewhere" / "x.grib2.000.f32"
        evil.parent.mkdir()
        assert cw.write_decoded_grid(str(evil), b"x" * 40) == "error" and not evil.exists()


class TestLoadingARealGrib:
    """_load_grid over a real multi-message GRIB: a second worker (an empty parse cache) decodes nothing."""

    pytestmark = pytest.mark.skipif(eccodes is None, reason="eccodes is not installed")

    HOURS = 4

    def _write_grib(self, path, hours=HOURS, base=0.0):
        with open(path, "wb") as out:
            for h in range(hours):
                gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
                eccodes.codes_set(gid, "Ni", 40)
                eccodes.codes_set(gid, "Nj", 30)
                eccodes.codes_set(gid, "dataDate", 20261204)
                eccodes.codes_set(gid, "dataTime", 1200)
                eccodes.codes_set(gid, "forecastTime", h)
                eccodes.codes_set_values(gid, np.arange(40 * 30, dtype=float) + 100 * h + base)
                eccodes.codes_write(gid, out)
                eccodes.codes_release(gid)

    @pytest.fixture
    def grib(self, naqfc_dir, no_writer, monkeypatch):
        monkeypatch.setattr(decoded, "MIN_CELLS", 1000)                    # (a small grid here, to keep the file small)
        monkeypatch.setattr(aqi, "_GRID_CACHE", {})
        path = str(naqfc_dir / "aqm.20261204.t12z.pm25.227.grib2")
        self._write_grib(path)
        return path

    @pytest.fixture
    def decodes(self, monkeypatch):
        """How many frames get their values decoded from the GRIB."""
        calls = []
        real = eccodes.codes_get_values
        monkeypatch.setattr(eccodes, "codes_get_values", lambda gid: calls.append(1) or real(gid))
        return calls

    def test_the_frames_come_back_as_memmaps_with_the_right_values_and_hours(self, grib, decodes):
        g = aqi._load_grid(grib, "pm25")
        from datetime import datetime, timezone
        start = int(datetime(2026, 12, 4, 12, tzinfo=timezone.utc).timestamp())      # the GRIB's cycle, 12z
        assert [e for e, _ in g["frames"]] == [start + h * 3600 for h in range(self.HOURS)]
        for h, (_, vals) in enumerate(g["frames"]):
            assert isinstance(vals, np.memmap) and vals.dtype == np.float32
            np.testing.assert_array_equal(vals, (np.arange(1200) + 100 * h).astype(np.float32))
        assert len(decodes) == self.HOURS and g["tree"] is not None

    def test_another_worker_decodes_nothing(self, grib, decodes, monkeypatch):
        first = aqi._load_grid(grib, "pm25")
        decodes.clear()
        monkeypatch.setattr(aqi, "_GRID_CACHE", {})                         # a different worker: nothing parsed yet
        second = aqi._load_grid(grib, "pm25")
        assert decodes == []                                               # every hour read from its file
        assert [e for e, _ in second["frames"]] == [e for e, _ in first["frames"]]
        for (_, a), (_, b) in zip(first["frames"], second["frames"]):
            np.testing.assert_array_equal(a, b)
        assert second["tree"].query([[0.0, 0.0]])[1][0] == first["tree"].query([[0.0, 0.0]])[1][0]   # (the grid itself is rebuilt)

    def test_the_gribs_mtime_being_extended_does_not_make_it_decode_again(self, grib, decodes, monkeypatch):
        aqi._load_grid(grib, "pm25")
        decodes.clear()
        later = os.path.getmtime(grib) + 7200
        os.utime(grib, (later, later))                                     # (what ensure_grid does to extend freshness)
        monkeypatch.setattr(aqi, "_GRID_CACHE", {})
        aqi._load_grid(grib, "pm25")
        assert decodes == []

    def test_a_grib_of_another_size_at_the_same_path_is_decoded_again(self, grib, decodes, monkeypatch):
        aqi._load_grid(grib, "pm25")
        decodes.clear()
        self._write_grib(grib, hours=self.HOURS + 1, base=0.5)             # a different file (more hours) under the same name
        monkeypatch.setattr(aqi, "_GRID_CACHE", {})
        g = aqi._load_grid(grib, "pm25")
        assert len(g["frames"]) == self.HOURS + 1 and len(decodes) == self.HOURS + 1
        np.testing.assert_array_equal(g["frames"][0][1], (np.arange(1200) + 0.5).astype(np.float32))

    def test_with_the_store_off_the_frames_stay_in_memory_as_float32(self, grib, decodes, monkeypatch):
        monkeypatch.setattr(decoded, "STORE", False)
        g = aqi._load_grid(grib, "pm25")
        assert all(not isinstance(v, np.memmap) and v.dtype == np.float32 for _, v in g["frames"])
        assert not [f for f in os.listdir(os.path.dirname(grib)) if f.endswith(".f32")]

    def test_the_combined_series_reads_the_cells_it_needs_from_the_mapped_frames(self, grib, monkeypatch):
        """What an area fit does with them: gather a few cells per frame."""
        g = aqi._load_grid(grib, "pm25")
        monkeypatch.setattr(aqi, "ensure_grid", lambda pollutant="pm25": g)
        monkeypatch.setattr(aqi, "_prior_frames", lambda pollutant: None)

        class Area:
            from weather_radar.lib.area import MapCoordinate
            map_coordinates = [MapCoordinate(0.0, 0.0), MapCoordinate(10.0, 20.0)]
        epochs, series, points, idx, _grid = aqi._combined_series(Area(), "pm25")
        assert series.shape == (self.HOURS, 2) and series.dtype == np.float32
        for h in range(self.HOURS):
            np.testing.assert_array_equal(series[h], g["frames"][h][1][idx])      # the same cells, hour by hour
            assert series[h, 0] == np.float32(100 * h + idx[0])                    # (the file's values were arange + 100 h)
