"""NBM's no-data value is 9999, but visibility is in meters and a clear sky reads up to ~16,000 m.

Treating everything from 9998 up as no data dropped nearly every clear hour (89.5% of CONUS cells in a real record,
NBM 2026-12-08 14z f006): an all-clear cell got no fit at all, and a cell with a few foggy hours got a spline
through those alone, swinging to nonsense (and, clamped at 0, "dense fog") across the clear ones."""
import numpy as np
import pytest

from weather_radar.lib import interp, nbm, seriescache

HOURS = np.arange(24) * 3600.0
CLEAR = 16256.0                                        # NBM's top visibility value, in meters


def _fit(raw):
    return interp.fit_column(np.asarray(raw, dtype=float), HOURS, 0, nbm._M_TO_MI, False, fill=nbm._FILL)


def test_a_clear_hour_is_data_and_a_clear_day_is_fit():
    sp = _fit(np.full(24, CLEAR))
    assert sp is not None
    assert all(float(sp(h * 3600)) == pytest.approx(CLEAR / 1609.344) for h in range(24))


def test_fog_between_clear_hours_stays_where_it_is():
    raw = np.full(24, CLEAR)
    raw[4:8] = [3200, 800, 400, 1600]
    sp = _fit(raw)
    for h in range(24):
        assert float(sp(h * 3600)) == pytest.approx(raw[h] / 1609.344, abs=1e-9)
    assert min(float(sp(t)) for t in np.arange(9, 24, 0.25) * 3600) > 9.0      # (clear, not swinging to "fog")


def test_the_fill_itself_and_nan_are_still_no_data():
    raw = np.full(24, CLEAR)
    raw[3], raw[9] = nbm._FILL, np.nan
    assert list(interp.usable(raw, nbm._FILL)) == [h not in (3, 9) for h in range(24)]
    assert _fit(np.full(24, nbm._FILL)) is None


def test_an_accumulation_still_counts_a_fill_hour_as_nothing_fallen():
    raw = np.array([1.0, nbm._FILL, 2.0])
    sp = interp.fit_column(raw, np.array([3600.0, 7200, 10800]), 0, None, True, fill=nbm._FILL)
    assert float(sp(10800)) == pytest.approx(3.0)


def test_air_quality_series_rounded_differently_are_not_served(monkeypatch):
    from weather_radar.lib import aqi
    two = seriescache.path_for("aqi", "pm25", 45.0, -117.0, 900)
    tmp = seriescache.path_for("observation", "temperature", 45.0, -117.0, 900)
    monkeypatch.setattr(aqi, "SERIES_DECIMALS", 1)
    assert seriescache.path_for("aqi", "pm25", 45.0, -117.0, 900) != two
    assert seriescache.path_for("observation", "temperature", 45.0, -117.0, 900) == tmp


def test_old_visibility_series_and_bundles_are_not_served_but_the_rest_keep_their_keys(monkeypatch):
    from weather_radar.server import bundle
    a = seriescache.path_for("observation", "visibility", 45.0, -117.0, 3600)
    t = seriescache.path_for("observation", "temperature", 45.0, -117.0, 3600)
    monkeypatch.setattr(nbm, "CONTENT_VERSIONS", {})
    assert seriescache.path_for("observation", "visibility", 45.0, -117.0, 3600) != a
    assert seriescache.path_for("observation", "temperature", 45.0, -117.0, 3600) == t
    old_key = bundle._bundle_key("visibility", 45.0, -117.0, 450, 400, "observation")
    old_tmp = bundle._bundle_key("temperature", 45.0, -117.0, 450, 400, "observation")
    monkeypatch.setattr(nbm, "CONTENT_VERSIONS", {"visibility": 2})
    assert bundle._bundle_key("visibility", 45.0, -117.0, 450, 400, "observation") != old_key
    assert bundle._bundle_key("temperature", 45.0, -117.0, 450, 400, "observation") == old_tmp
