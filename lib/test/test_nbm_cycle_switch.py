"""A new NBM cycle is not switched to while NOAA is still uploading it.

Its first forecast hour appears minutes before its last, and the app used to switch at the first one: the
forecast window then covered a day or two instead of eleven until the hour list was re-read 15 minutes later
(and a bundle built meanwhile kept the short window for up to two hours more). Also: frames from a grid that is
missing hours for a passing reason are not stored as current."""
import time

import numpy as np
import pytest

from weather_radar.lib import nbm

FULL = list(nbm._DEFAULT_HOURS)                   # 108 hours, f001..f264


class Bucket:
    """A simulated NOAA bucket: which cycles have f001, and which hours each has published."""

    def __init__(self, monkeypatch, now="2026-12-05T13:00"):
        from datetime import datetime, timezone
        self.cycles = {}                          # (day, cc) -> published hours (None: the listing fails)
        self.listings = 0
        self.clock = [time.time()]
        fixed = datetime.fromisoformat(now).replace(tzinfo=timezone.utc)

        class _DT(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed
        monkeypatch.setattr(nbm, "datetime", _DT)
        monkeypatch.setattr(nbm.time, "time", lambda: self.clock[0])
        monkeypatch.setattr(nbm, "_cycle_available", lambda day, cc: (day, cc) in self.cycles)
        monkeypatch.setattr(nbm, "_list_published_hours", self._list)
        monkeypatch.setattr(nbm, "_CYCLE_CACHE", {"resolved": None, "at": 0.0, "ttl": None})
        monkeypatch.setattr(nbm, "_HOURS_CACHE", {})
        monkeypatch.setattr(nbm, "_PENDING_SINCE", {})

    def _list(self, day, cc):
        self.listings += 1
        hours = self.cycles.get((day, cc))
        return None if hours is None else sorted(hours) or None

    def wait(self, seconds):
        self.clock[0] += seconds


@pytest.fixture
def bucket(monkeypatch):
    return Bucket(monkeypatch)


OLD, NEW = ("20261205", "06"), ("20261205", "12")


class TestAPartlyUploadedCycleIsPassedOver:
    def test_the_previous_complete_cycle_is_used_while_the_new_one_uploads(self, bucket):
        bucket.cycles[OLD] = FULL
        bucket.cycles[NEW] = FULL[:20]                                        # f001..f020 so far
        assert nbm.latest_cycle() == OLD
        assert len(nbm._published_hours(*nbm.latest_cycle())) == 108         # the window is the whole forecast

    def test_once_its_upload_is_finished_it_is_switched_to_within_a_minute_or_two(self, bucket):
        bucket.cycles[OLD] = FULL
        bucket.cycles[NEW] = FULL[:20]
        assert nbm.latest_cycle() == OLD
        bucket.cycles[NEW] = FULL                                             # NOAA finishes the upload
        bucket.wait(nbm._CYCLE_PENDING_RECHECK_SECONDS + 1)
        assert nbm.latest_cycle() == NEW
        assert nbm._published_hours(*NEW) == FULL

    def test_while_one_is_uploading_the_answer_is_only_kept_briefly(self, bucket):
        bucket.cycles[OLD] = FULL
        bucket.cycles[NEW] = FULL[:20]
        nbm.latest_cycle()
        bucket.cycles[NEW] = FULL
        bucket.wait(nbm._CYCLE_PENDING_RECHECK_SECONDS - 5)
        assert nbm.latest_cycle() == OLD                                      # (not re-read on every call ...)
        bucket.wait(10)
        assert nbm.latest_cycle() == NEW                                      # (... but soon)

    def test_with_nothing_pending_the_usual_recheck_interval_applies(self, bucket):
        bucket.cycles[OLD] = FULL
        nbm.latest_cycle()
        n = bucket.listings
        bucket.wait(nbm._CYCLE_PENDING_RECHECK_SECONDS + 5)
        nbm.latest_cycle()
        assert bucket.listings == n                                           # nothing re-listed every minute

    def test_a_cycle_missing_only_middle_hours_is_still_incomplete(self, bucket):
        bucket.cycles[OLD] = FULL
        bucket.cycles[NEW] = [h for h in FULL if not 100 <= h <= 150]         # the last hour is there, some aren't yet
        assert nbm.latest_cycle() == OLD

    def test_a_cycle_that_never_completes_is_used_after_a_while_anyway(self, bucket):
        """(NOAA publishing fewer hours than before must not leave the app on an old cycle for good)"""
        bucket.cycles[OLD] = FULL
        bucket.cycles[NEW] = FULL[:-3]
        assert nbm.latest_cycle() == OLD
        bucket.wait(nbm._CYCLE_SETTLE_SECONDS + 1)
        assert nbm.latest_cycle() == NEW

    def test_with_no_older_cycle_the_newest_is_used_as_before(self, bucket):
        bucket.cycles[NEW] = FULL[:20]                                        # (a fresh start just after midnight, say)
        assert nbm.latest_cycle() == NEW

    def test_if_the_hours_cannot_be_listed_the_first_hour_decides_as_before(self, bucket):
        bucket.cycles[OLD] = FULL
        bucket.cycles[NEW] = None                                             # f001 exists, the listing fails
        assert nbm.latest_cycle() == NEW

    def test_a_complete_cycle_is_compared_with_the_one_in_use(self, bucket):
        """If NOAA's schedule is shorter than the built-in one, a new cycle like the current one is complete."""
        short = FULL[:-12]
        bucket.cycles[OLD] = short
        bucket.wait(nbm._CYCLE_SETTLE_SECONDS + 1)
        nbm.latest_cycle()                                                    # (what is in use: OLD, with fewer hours)
        assert nbm.latest_cycle() == OLD
        bucket.cycles[NEW] = short
        bucket.wait(nbm._CYCLE_RECHECK_SECONDS + 1)
        assert nbm.latest_cycle() == NEW                                      # not waiting half an hour for hours that never come

    @pytest.mark.parametrize("published", [1, 5, 20, 40, 80, 100, 107])
    def test_wherever_the_check_lands_in_an_upload_the_window_is_the_full_one(self, bucket, published):
        """The app looks for a new cycle every 15 minutes (as before); that look can land anywhere in an upload."""
        bucket.cycles[OLD] = FULL
        nbm.latest_cycle()
        bucket.cycles[NEW] = FULL[:published]
        bucket.wait(nbm._CYCLE_RECHECK_SECONDS + 1)                             # the next look, mid-upload
        cyc = nbm.latest_cycle()
        assert cyc == OLD and max(nbm._published_hours(*cyc)) == 264 and len(nbm._published_hours(*cyc)) == 108
        bucket.cycles[NEW] = FULL                                               # the upload finishes
        for _ in range(3):                                                      # and within a few minutes ...
            bucket.wait(nbm._CYCLE_PENDING_RECHECK_SECONDS + 1)
            cyc = nbm.latest_cycle()
            assert len(nbm._published_hours(*cyc)) == 108                       # (never short on the way)
        assert cyc == NEW                                                       # ... the new cycle is in use

    def test_a_check_after_the_upload_switches_at_once(self, bucket):
        bucket.cycles[OLD] = FULL
        nbm.latest_cycle()
        bucket.cycles[NEW] = FULL
        bucket.wait(nbm._CYCLE_RECHECK_SECONDS + 1)
        assert nbm.latest_cycle() == NEW


class TestFramesFromAGridMissingHoursAreNotStored:
    def _cache(self, monkeypatch, **retry):
        grids = {}
        for name in ("temperature", "wind-speed", "wind-direction", "wind-gust", "wind-gust-spread"):
            grids[name] = {"key": name, "frames": [], "retry_at": retry.get(name.replace("-", "_"))}
        monkeypatch.setattr(nbm, "_GRID_CACHE", grids)

    def test_a_complete_grid_is_complete(self, monkeypatch):
        self._cache(monkeypatch)
        assert not nbm.incomplete("temperature") and not nbm.incomplete("wind")

    def test_a_grid_waiting_to_retry_hours_is_incomplete(self, monkeypatch):
        self._cache(monkeypatch, temperature=time.time() + 60)
        assert nbm.incomplete("temperature") and not nbm.incomplete("wind")

    @pytest.mark.parametrize("element", ["wind_speed", "wind_direction", "wind_gust", "wind_gust_spread"])
    def test_the_wind_layer_is_incomplete_if_any_of_its_four_grids_is(self, monkeypatch, element):
        self._cache(monkeypatch, **{element: time.time() + 60})
        assert nbm.incomplete("wind")
        # one component (east, say) is made from the speed and direction alone
        assert nbm.incomplete("wind-u") is (element in ("wind_speed", "wind_direction"))

    def test_it_never_loads_anything(self, monkeypatch):
        monkeypatch.setattr(nbm, "_GRID_CACHE", {})
        monkeypatch.setattr(nbm, "_load_grid", lambda a: (_ for _ in ()).throw(AssertionError("loaded")))
        assert not nbm.incomplete("wind")


class TestTheBundleSideRefusesThem:
    @pytest.fixture
    def bundle(self):
        pytest.importorskip("fastapi")
        pytest.importorskip("jinja2")
        import weather_radar.server.bundle as b
        return b

    def test_a_request_layer_from_an_incomplete_grid_is_not_saved(self, bundle, monkeypatch):
        from weather_radar.lib import bundlestore
        stored = []
        monkeypatch.setattr(bundle, "_store_layer", lambda *a: stored.append(a) or "ok")
        monkeypatch.setattr(nbm, "incomplete", lambda attribute: True)
        items = [(1000 + i * 3600, b"x") for i in range(bundlestore.MIN_LAYER_FRAMES + 2)]
        assert bundle.save_request_layer("temperature", 48.0, -116.0, 10, 10, "observation", "degF",
                                         [[0, 0]], items, 1.0) is False
        assert stored == []

    def test_an_aqi_layer_is_not_affected(self, bundle, monkeypatch):
        monkeypatch.setattr(nbm, "incomplete", lambda attribute: True)
        assert bundle._missing_hours("pm25", "aqi") is False

    def test_the_builder_does_not_store_a_bundle_from_an_incomplete_grid(self, bundle, monkeypatch, tmp_path):
        """A real build over a synthetic grid: with hours missing nothing is written, once they're back it is."""
        from scipy.spatial import cKDTree
        from weather_radar.lib import bundlestore
        monkeypatch.setattr(bundle, "BUNDLE_DIR", str(tmp_path / "b"))
        monkeypatch.setattr(bundlestore, "BUNDLE_ROOT", str(tmp_path / "b"))
        monkeypatch.setattr(nbm, "latest_cycle", lambda force=False: ("20261111", "12"))
        monkeypatch.setattr(nbm, "_published_hours", lambda d, c, fresh=False: list(range(1, 49)))
        monkeypatch.setattr(nbm, "grid_mtime", lambda a: 1.0)
        t0 = int(time.time()) // 3600 * 3600
        cells = [(47.9 + i * 0.1, -116.5 + j * 0.1) for i in range(3) for j in range(3)]
        grid = {"key": "k", "tree": cKDTree(np.array(cells)), "init": t0 - 3600, "retry_at": time.time() + 60,
                "frames": [(t0 + h * 3600, np.full(9, 280.0 + h)) for h in range(6)]}
        monkeypatch.setattr(nbm, "_load_grid", lambda a: grid if a == "temperature" else None)
        monkeypatch.setattr(nbm, "_GRID_CACHE", {"temperature": grid})
        assert bundle.build_bundle("temperature", 48.0, -116.4, 20, 20, "observation", 3600) is None
        assert not (tmp_path / "b").exists() or not any((tmp_path / "b").iterdir())
        grid["retry_at"] = None                                               # the hours are back
        assert bundle.build_bundle("temperature", 48.0, -116.4, 20, 20, "observation", 3600) is not None
