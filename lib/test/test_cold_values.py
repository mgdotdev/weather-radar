"""Regression: the graph and the point summary used to clamp EVERY blended value at 0, so a real
cold snap (-15 .. -2 degF) was served as a flat 0. Only attributes that are physically
non-negative may be clamped; temperature has to be able to go below zero."""
from datetime import datetime

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

pytest.importorskip("fastapi")

from weather_radar.lib import nbm                                    # noqa: E402
from weather_radar.lib.area import MapCoordinate                     # noqa: E402
from weather_radar.lib.models.nbm_model import NBMPointModel, NBMObservationEnsemble   # noqa: E402
import weather_radar.server.api.models as api                         # noqa: E402

T0 = 1_800_000_000.0
KNOTS = T0 + np.arange(0, 49) * 3600.0
COLD = np.linspace(-15.0, -2.0, 49)
DIPPY = np.concatenate([[3.0, -2.0], np.full(47, 1.0)])


def _ensemble(attr, values):
    spec = nbm.ELEMENTS[attr]
    e = NBMObservationEnsemble.__new__(NBMObservationEnsemble)
    e.attribute = attr
    e._fit_done = True
    e._fit = {"units": spec["units"], "start": KNOTS[0], "end": KNOTS[-1]}
    e._models = {}
    for i in range(20):
        c = MapCoordinate(47.0 + i * 0.02, -116.0)
        e._models[(c.lat, c.lon)] = NBMPointModel(c, CubicSpline(KNOTS, values), KNOTS[0], KNOTS[-1],
                                                  spec["units"], spec["nonneg"], attr, 1.0)
    return e


def _series(e, attr):
    fc = api._blended_point_series(e, MapCoordinate(47.1, -116.0), attr, 3600)
    return [f["properties"][attr] for f in fc["features"]]


@pytest.mark.parametrize("attr", ["temperature", "dewpoint", "apparent-temperature"])
def test_the_graph_keeps_below_zero_temperatures(attr):
    vals = _series(_ensemble(attr, COLD), attr)
    assert len(vals) == 49
    assert min(vals) == pytest.approx(-15.0, abs=0.01) and max(vals) == pytest.approx(-2.0, abs=0.01)


@pytest.mark.parametrize("attr", ["snowfall-amount", "wind-speed", "relative-humidity"])
def test_the_graph_still_never_shows_a_negative_amount(attr):
    vals = _series(_ensemble(attr, DIPPY), attr)
    assert vals and min(vals) >= 0.0
    assert min(vals) == 0.0                              # the dip really was clamped (not just absent)


def _sampler(monkeypatch, attr, values):
    ens = _ensemble(attr, values)
    monkeypatch.setattr(api, "ENSEMBLE_KINDS", lambda: {"observation": lambda area, a, source=None: ens, "accumulation": lambda area, a, source=None: ens})
    return api._point_sampler("observation", attr, MapCoordinate(47.1, -116.0))


def test_the_point_summary_keeps_below_zero_temperatures(monkeypatch):
    sample, uom, start, end = _sampler(monkeypatch, "temperature", COLD)
    got = sample(datetime.fromtimestamp(T0 + 5 * 3600).astimezone())
    assert got == pytest.approx(-15.0 + 13.0 * 5 / 48, abs=1e-6)      # the true value at +5h of the -15 -> -2 ramp


def test_the_point_summary_still_clamps_non_negative_attributes(monkeypatch):
    sample, *_ = _sampler(monkeypatch, "snowfall-amount", DIPPY)
    got = [sample(datetime.fromtimestamp(T0 + h * 3600 + 1800).astimezone()) for h in range(0, 6)]
    assert all(v is not None and v >= 0.0 for v in got)
