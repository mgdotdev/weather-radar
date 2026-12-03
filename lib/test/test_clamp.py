"""Non-negative clamping of physically non-negative model outputs.

A CubicSpline fit through snow/precip values can dip below zero between knots
(Runge-type oscillation), producing spurious negatives (e.g. "negative snowfall").
There is ONE table that says which attributes are non-negative — `nbm.ELEMENTS[...]["nonneg"]` —
and the point model applies it. Attributes that legitimately go below zero (temperature)
must pass through untouched.
"""
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from weather_radar.lib import nbm
from weather_radar.lib.area import MapCoordinate
from weather_radar.lib.models.nbm_model import NBMPointModel, frame_evaluator

T0 = 1_800_000_000.0
KNOTS = T0 + np.arange(0, 25) * 3600.0
SWING = np.concatenate([[2.0, -1.5], np.full(23, 1.0)])      # dips below zero right after the start


def _point(attr, values=SWING):
    spec = nbm.ELEMENTS[attr]
    return NBMPointModel(MapCoordinate(47.0, -116.0), CubicSpline(KNOTS, values), KNOTS[0], KNOTS[-1],
                         spec["units"], spec["nonneg"], attr, 1.0)


NONNEG = sorted(a for a, s in nbm.ELEMENTS.items() if s["nonneg"])
SIGNED = sorted(a for a, s in nbm.ELEMENTS.items() if not s["nonneg"])


def test_the_table_says_what_it_should():
    assert {"snowfall-amount", "quantitative-precipitation", "wind-speed", "wind-gust", "relative-humidity",
            "sky-cover", "visibility"} <= set(NONNEG)
    # (the wind's east and north components are signed too: an easterly is below zero)
    assert {"temperature", "dewpoint", "apparent-temperature", "wind-u", "wind-v"} == set(SIGNED)


@pytest.mark.parametrize("attr", NONNEG)
def test_non_negative_attributes_never_go_below_zero_on_any_path(attr):
    m = _point(attr)
    epoch = float(KNOTS[0] + 1.4 * 3600)                      # between the knots, where the spline dips
    assert CubicSpline(KNOTS, SWING)(epoch) < 0                # (the raw spline really is negative here)
    assert m.predict_epoch(epoch) == 0.0                       # per-point scalar path
    assert m.model[3](epoch - KNOTS[0]).item() == 0.0          # the closure the graph/point endpoints use
    assert frame_evaluator([m])(epoch)[0] == 0.0               # the vectorized frame path


@pytest.mark.parametrize("attr", SIGNED)
def test_signed_attributes_keep_their_negative_values_on_every_path(attr):
    m = _point(attr)
    epoch = float(KNOTS[0] + 1.4 * 3600)
    raw = float(CubicSpline(KNOTS, SWING)(epoch))
    assert raw < 0
    assert m.predict_epoch(epoch) == raw
    assert m.model[3](epoch - KNOTS[0]).item() == raw
    assert frame_evaluator([m])(epoch)[0] == raw


def test_the_old_second_table_is_gone():
    from weather_radar.lib.models import utils
    assert not hasattr(utils, "NON_NEGATIVE_ATTRIBUTES") and not hasattr(utils, "clamp_value")
