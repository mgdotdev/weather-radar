"""NBM's hourly runs (lib/nbm.py): every hour's run is used once its upload is done, each judged complete against
the same hour's run a day earlier (runs of one hour share a schedule); the forecast is the newest run for as far as
each element goes, carried on by the newest older run that reaches further; and the files of runs no longer read
are removed. No network: the bucket is simulated, as in test_nbm_cycle_switch."""
import os

import numpy as np
import pytest

from weather_radar.lib import nbm

FULL = list(nbm._DEFAULT_HOURS)                                   # 108 hours, f001..f264 (a 00/06/12/18 run)
HOURLY_05 = [h for h in FULL if h <= 259]                         # (stand-in for a 05Z run: 107 hours, to f259)
HOURLY_05[-1] = 259
X1 = list(range(1, 265))                                          # an x1Z run: hourly to f264


class Bucket:
    def __init__(self, monkeypatch, now="2026-12-18T06:30"):
        from datetime import datetime, timezone
        self.cycles = {}
        fixed = datetime.fromisoformat(now).replace(tzinfo=timezone.utc)

        class _DT(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed
        monkeypatch.setattr(nbm, "datetime", _DT)
        monkeypatch.setattr(nbm, "_cycle_available", lambda day, cc: (day, cc) in self.cycles)
        monkeypatch.setattr(nbm, "_list_published_hours", lambda day, cc: sorted(self.cycles.get((day, cc)) or []) or None)
        monkeypatch.setattr(nbm, "_CYCLE_CACHE", {"resolved": None, "at": 0.0, "ttl": None})
        monkeypatch.setattr(nbm, "_HOURS_CACHE", {})
        monkeypatch.setattr(nbm, "_HOURS_FAILED", {})
        monkeypatch.setattr(nbm, "_PENDING_SINCE", {})
        monkeypatch.setattr(nbm, "_SAME_HOUR", {})
        monkeypatch.setattr(nbm, "_EXTENSION", {})


@pytest.fixture
def bucket(monkeypatch):
    return Bucket(monkeypatch)


D, Y = "20261218", "20261217"


class TestEveryHoursRunIsUsed:
    def test_the_cycles_are_every_hour(self):
        assert len(nbm.CYCLES) == 24 and nbm.CYCLES[0] == "23" and nbm.CYCLES[-1] == "00"

    def test_a_shorter_hourly_run_is_complete_like_the_same_hour_yesterday(self, bucket):
        bucket.cycles[(D, "00")] = FULL
        bucket.cycles[(Y, "05")] = HOURLY_05                       # (yesterday's 05Z: what a 05Z run looks like)
        bucket.cycles[(D, "05")] = HOURLY_05
        assert nbm.latest_cycle(force=True) == (D, "05")

    def test_one_still_uploading_is_passed_over(self, bucket):
        bucket.cycles[(D, "00")] = FULL
        bucket.cycles[(Y, "05")] = HOURLY_05
        bucket.cycles[(D, "05")] = HOURLY_05[:40]
        assert nbm.latest_cycle(force=True) == (D, "00")
        bucket.cycles[(D, "05")] = [h for h in HOURLY_05 if not 100 <= h <= 150]   # (the last is there, not all)
        assert nbm.latest_cycle(force=True) == (D, "00")

    def test_an_x1z_run_after_one_is_judged_by_its_own_schedule(self, bucket):
        bucket.cycles[(D, "00")] = FULL
        bucket.cycles[(Y, "01")] = X1
        bucket.cycles[(D, "01")] = X1
        assert nbm.latest_cycle(force=True) == (D, "01")
        bucket.cycles[(Y, "02")] = FULL[:-1] + [262]
        bucket.cycles[(D, "02")] = FULL[:-1] + [262]                # 108 hours to f262: fewer than 01Z's 264
        assert nbm.latest_cycle(force=True) == (D, "02")

    def test_without_yesterdays_run_a_complete_hourly_run_is_still_taken(self, bucket):
        bucket.cycles[(D, "00")] = FULL
        bucket.cycles[(D, "05")] = HOURLY_05                       # (no 05Z of yesterday to compare with)
        assert nbm.latest_cycle(force=True) == (D, "05")


class TestStitching:
    def test_the_extension_is_the_newest_older_run_that_reaches_further(self, bucket):
        bucket.cycles[(D, "00")] = FULL                            # ends Dec 29 00Z
        bucket.cycles[(D, "01")] = X1                              # ends Dec 29 01Z
        bucket.cycles[(Y, "02")] = FULL[:-1] + [262]
        bucket.cycles[(D, "02")] = FULL[:-1] + [262]               # ends Dec 29 00Z: shorter than 01Z
        plan = nbm.forecast_plan()
        assert plan == {"primary": (D, "02"), "extension": (D, "01")}

    def test_no_extension_when_nothing_older_reaches_further(self, bucket):
        bucket.cycles[(D, "00")] = FULL
        bucket.cycles[(Y, "06")] = FULL
        bucket.cycles[(D, "06")] = FULL
        assert nbm.forecast_plan() == {"primary": (D, "06"), "extension": None}

    def test_the_extensions_instant_records_are_those_after_the_seam(self, bucket):
        bucket.cycles[(D, "01")] = X1
        seam = nbm._init_epoch(D, "02") + 262 * 3600
        plan = nbm._extension_plan((D, "02"), (D, "01"), False, seam)
        assert [fh for fh, _ in plan] == [264]                     # (01Z f264 = 02Z f263)

    def test_an_accumulation_chain_starts_exactly_at_the_seam(self, bucket):
        bucket.cycles[(D, "00")] = FULL
        i00 = nbm._init_epoch(D, "00")
        chain = nbm._extension_plan((D, "06"), (D, "00"), True, i00 + 252 * 3600)
        assert chain == [(258, 6), (264, 6)]                       # 252-258, 258-264: no gap, no overlap
        assert nbm._extension_plan((D, "06"), (D, "00"), True, i00 + 253 * 3600) == []   # (no block starts there)

    def _grids(self, monkeypatch, primary, ext, records, accum):
        """_load_grid with _read_records answering from `records`: {(cycle, fhour): value}."""
        from scipy.spatial import cKDTree
        tree = cKDTree(np.array([[47.0, -116.0], [47.1, -116.0]]))
        monkeypatch.setattr(nbm, "forecast_plan", lambda: {"primary": primary, "extension": ext})
        monkeypatch.setattr(nbm, "_GRID_CACHE", {})

        def read(day, cc, var, level, plan, tree_in=None):
            init = nbm._init_epoch(day, cc)
            frames = [(init + fh * 3600, np.full(2, records[((day, cc), fh)])) for fh, _ in plan
                      if ((day, cc), fh) in records]
            return tree, frames, 0
        monkeypatch.setattr(nbm, "_read_records", read)
        return nbm._load_grid("snowfall-amount" if accum else "temperature")

    def test_a_stitched_instant_element(self, bucket, monkeypatch):
        bucket.cycles[(D, "01")] = X1
        bucket.cycles[(D, "02")] = FULL[:-1] + [262]
        recs = {((D, "02"), fh): 280.0 for fh in FULL[:-1] + [262]}
        recs.update({((D, "01"), fh): 290.0 for fh in X1})
        g = self._grids(monkeypatch, (D, "02"), (D, "01"), recs, accum=False)
        last = [e for e, _ in g["frames"]][-2:]
        assert last == [nbm._init_epoch(D, "02") + 262 * 3600, nbm._init_epoch(D, "01") + 264 * 3600]
        assert float(g["frames"][-1][1][0]) == 290.0 and g["init"] == nbm._init_epoch(D, "02")

    def test_a_stitched_accumulation_stops_at_a_hole_in_the_chain(self, bucket, monkeypatch):
        older = FULL + [270, 276]                                  # (a run reaching further than the primary)
        bucket.cycles[(D, "00")] = older
        bucket.cycles[(D, "06")] = [h for h in FULL if h <= 258]
        recs = {((D, "06"), fh): 1.0 for fh in FULL if fh <= 258}
        recs.update({((D, "00"), fh): 2.0 for fh in older if fh != 276})       # (f276's block wasn't read)
        g = self._grids(monkeypatch, (D, "06"), (D, "00"), recs, accum=True)
        i00 = nbm._init_epoch(D, "00")
        tail = [e for e, _ in g["frames"] if e > nbm._init_epoch(D, "06") + 258 * 3600]
        assert tail == [i00 + 270 * 3600]                           # (264-270 read; 270-276 missing: stop there)

    def test_the_token_changes_with_the_extension(self, bucket, monkeypatch):
        bucket.cycles[(D, "01")] = X1
        bucket.cycles[(D, "02")] = FULL[:-1] + [262]
        monkeypatch.setattr(nbm, "forecast_plan", lambda: {"primary": (D, "02"), "extension": None})
        alone = nbm.cycle_token("temperature")
        monkeypatch.setattr(nbm, "forecast_plan", lambda: {"primary": (D, "02"), "extension": (D, "01")})
        assert nbm.cycle_token("temperature") != alone and int(nbm.cycle_token("temperature")) == int(alone)


class TestPrune:
    def test_old_runs_files_are_removed_kept_ones_stay(self, tmp_path):
        names = ["nbm.20261218.06.f001.co.TMP.grib2", "nbm.20261218.06.f001.co.TMP.grib2.f32",   # primary
                 "nbm.20261218.01.f264.co.APCP.grib2",                                           # extension
                 "nbm.20261218.05.f010.co.TMP.grib2.f32",                                        # within the grace
                 "nbm.20261218.02.f010.co.TMP.grib2", "nbm.20261218.02.f010.co.TMP.grib2.f32",   # old: removed
                 "nbm.20261217.23.f100.co.WIND.grib2.tmp", "unrelated.json"]
        for n in names:
            (tmp_path / n).write_bytes(b"x")
        cutoff = nbm._init_epoch("20261218", "06") - 3 * 3600
        removed = nbm.prune([("20261218", "06"), ("20261218", "01")], cutoff, root=str(tmp_path))
        assert removed == 3
        assert sorted(os.listdir(tmp_path)) == sorted(names[:4] + ["unrelated.json"])

    def test_through_the_writer(self, monkeypatch, tmp_path):
        import multiprocessing
        from weather_radar.lib import cachewriter as cw
        from test_cachewriter import _free_port
        monkeypatch.setattr(cw, "CACHE_WRITER_PORT", _free_port())
        monkeypatch.setattr(cw, "_client", None)
        monkeypatch.setattr(cw, "_client_failed", False)
        monkeypatch.setattr(nbm, "NBM_DIR", str(tmp_path))
        (tmp_path / "nbm.20261210.00.f001.co.TMP.grib2").write_bytes(b"x")
        ready = multiprocessing.Event()
        proc = multiprocessing.Process(target=cw.run_writer, args=(ready,), daemon=True)
        proc.start()
        assert ready.wait(timeout=10)
        try:
            assert cw.prune_nbm([("20261218", "06")], nbm._init_epoch("20261218", "03")) == 1
            assert os.listdir(tmp_path) == []
        finally:
            proc.terminate()
            proc.join(timeout=5)


class TestAccumulationTiling:
    """The blocks each run really publishes (seen in the bucket, Dec 18), tiled from f000 without gaps."""

    def _hourly(self, upto):
        return {(h - 1, h) for h in range(1, upto + 1)}

    def test_a_00_06_12_18_run(self):
        blocks = self._hourly(48) | {(42, 48)} | {(b - 6, b) for b in range(54, 265, 6)}
        plan = nbm._tile(blocks)
        assert plan[:48] == [(h, 1) for h in range(1, 49)] and plan[48] == (54, 6) and plan[-1] == (264, 6)

    def test_a_run_whose_6_hour_blocks_are_offset(self):
        """20Z: hourly blocks to f48, but the 6-hour chain runs 46-52, 52-58 ...: the hourly part stops at f46."""
        blocks = self._hourly(48) | {(34, 40), (40, 46)} | {(b - 6, b) for b in range(52, 263, 6)}
        plan = nbm._tile(blocks)
        assert plan[45] == (46, 1) and plan[46] == (52, 6) and plan[-1] == (262, 6)
        assert sum(n for _f, n in plan) == 262                                  # (no gap, no overlap)

    def test_a_run_with_hourly_snow_only_to_f47(self):
        """19Z: every hour is published, but snow comes in 6-hour blocks after f47 (47-53, 53-59 ...)."""
        blocks = self._hourly(48) | {(35, 41), (17, 41)} | {(b - 6, b) for b in range(53, 264, 6)}
        plan = nbm._tile(blocks)
        assert plan[46] == (47, 1) and plan[47] == (53, 6) and sum(n for _f, n in plan) == plan[-1][0]

    def test_the_plan_comes_from_the_indexes_and_falls_back_without_them(self, monkeypatch):
        lines = {f: [f"1:0:d=2026121820:ASNOW:surface:{f-1}-{f} hour acc fcst:"] for f in range(1, 49)}
        for b in range(52, 263, 6):
            lines[b] = [f"1:0:d=2026121820:ASNOW:surface:{b-6}-{b} hour acc fcst:"]
        lines[46].append("2:9:d=2026121820:ASNOW:surface:40-46 hour acc fcst:")
        monkeypatch.setattr(nbm, "_ACCUM_PLANS", {})
        monkeypatch.setattr(nbm, "_fetch_idx_lines", lambda day, cc, fh: lines.get(fh))
        plan = nbm._accum_plan("20261218", "20", "ASNOW", "surface", sorted(lines))
        assert plan[46] == (52, 6) and plan[-1] == (262, 6)
        monkeypatch.setattr(nbm, "_ACCUM_PLANS", {})
        monkeypatch.setattr(nbm, "_fetch_idx_lines", lambda day, cc, fh: nbm._TRANSIENT)
        assert nbm._accum_plan("20261218", "20", "ASNOW", "surface", sorted(lines)) is None
