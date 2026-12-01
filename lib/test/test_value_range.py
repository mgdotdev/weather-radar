"""value_range evaluates every point at once; it must give EXACTLY what the per-point loop gave."""
import time

import numpy as np
import pytest
from scipy.interpolate import CubicSpline, PchipInterpolator

from weather_radar.lib.area import MapCoordinate
from weather_radar.lib.models.nbm_model import NBMPointModel, NBMObservationEnsemble

T0 = 1_800_000_000.0
KNOTS = T0 + np.concatenate([np.arange(0, 48), np.arange(48, 120, 3)]) * 3600.0


def _ensemble(n, attr="temperature", nonneg=False, spline="cubic", none_every=0, seed=3):
    rng = np.random.default_rng(seed)
    e = NBMObservationEnsemble.__new__(NBMObservationEnsemble)
    e.attribute = attr
    e._fit_done = True
    e._fit = {"units": "degF", "start": KNOTS[0], "end": KNOTS[-1]}
    e._models = {}
    for i in range(n):
        y = np.cumsum(rng.normal(0, 4, len(KNOTS))) - 10
        if spline == "pchip":
            sp = PchipInterpolator(KNOTS, np.maximum.accumulate(y))
        else:
            sp = CubicSpline(KNOTS, y)
        if none_every and i % none_every == 0:
            sp = None
        c = MapCoordinate(46 + (i // 50) * 0.02, -118 + (i % 50) * 0.02)
        e._models[(round(c.lat, 6), round(c.lon, 6))] = NBMPointModel(c, sp, KNOTS[0], KNOTS[-1], "degF", nonneg, attr, 1.0)
    return e


def reference(e, samples=24):
    """The previous implementation: a closure call per point per sample."""
    from datetime import datetime, timezone
    start = datetime.fromtimestamp(e._fit["start"], tz=timezone.utc)
    end = datetime.fromtimestamp(e._fit["end"], tz=timezone.utc)
    total = (end - start).total_seconds()
    vmin = vmax = None
    for m in e._models.values():
        _s, _e, _c, f, _u, _x = m.model
        for i in range(samples + 1):
            y = f(total * i / samples).item()
            vmin = y if vmin is None or y < vmin else vmin
            vmax = y if vmax is None or y > vmax else vmax
    return vmin, vmax


@pytest.mark.parametrize("kwargs", [
    {}, {"nonneg": True, "attr": "snowfall-amount"}, {"spline": "pchip", "nonneg": True, "attr": "quantitative-precipitation"},
])
@pytest.mark.parametrize("samples", [24, 7, 1])
def test_identical_to_the_per_point_loop(kwargs, samples):
    e = _ensemble(300, **kwargs)
    want_min, want_max = reference(e, samples)
    got = e.value_range(samples)
    assert (got["min"], got["max"]) == (want_min, want_max)          # exact equality, not approx


def test_the_window_and_units_are_reported_as_before():
    got = _ensemble(20).value_range()
    assert got["uom"] == "degF" and got["start"].endswith("+00:00") and got["end"].endswith("+00:00")
    assert got["start"] < got["end"]


def test_a_point_with_no_spline_is_skipped_instead_of_failing_the_whole_range():
    e = _ensemble(200, none_every=7)
    live = _ensemble(200, none_every=7)
    live._models = {k: m for k, m in live._models.items() if m._spline is not None}
    assert e.value_range() == live.value_range()


def test_an_empty_or_unfit_ensemble_has_no_range():
    e = _ensemble(5)
    e._models = {}
    assert e.value_range() is None
    e2 = _ensemble(5); e2._fit = None
    assert e2.value_range() is None


def test_it_is_fast_on_a_large_area():
    e = _ensemble(20_000, seed=9)
    t0 = time.perf_counter()
    e.value_range()
    assert time.perf_counter() - t0 < 2.0       # the per-point loop took ~4 s for this size
