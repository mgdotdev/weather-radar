"""The location page's "now" (/api/models/now), from as little forecast data as gives the same answer.

The full outlook (/api/models/outlook) reads each attribute's WHOLE series at the point: every forecast hour of
the cycle, which on a cold point means fitting every record (~108 per NBM element, 72 per NAQFC pollutant, plus
the previous NAQFC cycle). "Now" only reads the two hours around the present (and the current hour's rain and
snow), so this asks for just those few hourly samples (outlook.now_hours), each the SAME value the outlook's
series has there, and builds "now" from them with the outlook's own rules (outlook.build_now).

Where each attribute's samples come from, cheapest first:
  1. the point-series cache, when it holds the series for the current data: the very numbers the outlook uses
     (a file read, no forecast data at all);
  2. else a fit of only the records around now (nbm.fit_area / aqi.fit_area_window with a window), blended
     across the nearest points exactly as the graph endpoint blends the whole series.

How few records is "enough" depends on the fit:
  * accumulations (rain, snow) use a monotone PCHIP, which is LOCAL: an hour's value depends only on the two
    records on each side, and its running total only shifts by a constant when it starts at the window instead
    of the cycle's start. The amounts are exact with NOW_ACCUM_MARGIN records past each side.
  * everything else uses a cubic spline, which is GLOBAL: in exact arithmetic every record moves every value, so
    the only exactly equal answer reads them all. But a record's pull dies off ~3.7x per record away (the spline's
    2 - sqrt(3) decay), so NOW_SPLINE_MARGIN records past each side put the value within ~1e-8 of the whole-cycle
    fit even on very rough data (measured), far under the 0.1 the page shows. When the whole grid is already
    loaded in this worker, it is used as is (exact, and no extra work).
A spatial upsample (WR_NBM_UPSAMPLE / WR_AQI_UPSAMPLE > 1) re-fits densified points, which the windowed fit
doesn't do; with one set, that source falls back to the whole series.
"""

import logging
import math

logger = logging.getLogger(__name__)

NOW_SPLINE_MARGIN = 16      # records past each side of the hours read, for a cubic spline (see above)
NOW_ACCUM_MARGIN = 2        # for an accumulation's monotone fit (local: 2 records per side decide an interval)
NOW_WORKERS = 4


def _hours(lo, hi, start, end):
    """The sample hours in [lo, hi] that the whole series also has: it steps hourly from `start` (on the hour)
    to `end`."""
    return [t for t in range(int(lo), int(hi) + 1, 3600) if start <= t <= end]


def _blend_nbm(fit, lat, lon, times):
    """[(t, value)] at `times`, blended across the fit's nearest points EXACTLY as the graph endpoint's
    _blended_point_series blends the whole series (same points, order, weights, clamp and arithmetic)."""
    from weather_radar.server.api.models import _IDW_K, _IDW_EPS
    models = {}                                  # as the ensemble keys them (a repeated cell: last spline, first place)
    for c, sp in zip(fit["points"], fit["splines"]):
        models[(round(c.lat, 6), round(c.lon, 6))] = (c, sp)
    scored = sorted(((((c.lat - lat) ** 2 + (c.lon - lon) ** 2), c, sp) for c, sp in models.values()),
                    key=lambda t: t[0])[:_IDW_K]
    out = []
    for t in times:
        num = den = 0.0
        for d2, _c, sp in scored:
            try:
                y = float(sp(float(t)))
            except Exception:
                continue
            if fit["nonneg"] and y < 0:
                y = 0.0
            w = 1.0 / (d2 + _IDW_EPS)
            num += w * y
            den += w
        if den > 0:
            out.append((float(t), num / den))
    return out


def _blend_aqi(fit, lat, lon, times):
    """[(t, AQI)] at `times`, blended exactly as _aqi_point_series blends the whole series (clamped >= 0 per
    point, aqi.SERIES_DECIMALS decimals)."""
    from weather_radar.lib import aqi
    from weather_radar.server.api.models import _IDW_K, _IDW_EPS
    near = sorted(((((p[1] - lat) ** 2 + (p[0] - lon) ** 2), sp)
                   for p, sp in zip(fit["points"], fit["splines"]) if sp is not None), key=lambda t: t[0])[:_IDW_K]
    if not near:
        return []
    weights = [1.0 / (d2 + _IDW_EPS) for d2, _ in near]
    wsum = sum(weights)
    out = []
    for t in times:
        num = 0.0
        for w, (_d2, sp) in zip(weights, near):
            y = float(sp(t))
            num += w * (y if y > 0 else 0.0)
        out.append((float(t), round(num / wsum, aqi.SERIES_DECIMALS)))
    return out


def _range_of(fit):
    """(first, last) time the WHOLE series has: the fit's own ends where it reaches the forecast's, else open."""
    first_edge, last_edge = fit.get("edges", (True, True))
    return (fit["start"] if first_edge else -math.inf), (fit["end"] if last_edge else math.inf)


def _windowed(kind, attribute, lat, lon, lo, hi, source=None):
    """(samples, has data, how) from a fit of only the records around [lo, hi]; None when that can't stand in for
    the whole series here (an upsample is set, or the source can't be read that way), so the caller uses it."""
    from weather_radar.lib import interp
    from weather_radar.lib.area import MapCoordinate, CoordinateArea
    area = CoordinateArea(MapCoordinate(lat, lon), 1, 1)
    if kind == "aqi":
        from weather_radar.lib import aqi
        if interp.upsample_env(aqi.WR_AQI_UPSAMPLE) > 1:
            return None
        fit = aqi.fit_area_window(area, attribute, lo, hi, NOW_SPLINE_MARGIN)
        if fit is None:
            return None
        start, end = _range_of(fit)
        samples = _blend_aqi(fit, lat, lon, _hours(lo, hi, start, end))
        has = any(sp is not None for sp in fit["splines"])
    else:
        from weather_radar.lib import source as forecast_sources
        src = forecast_sources.get(source)
        if not src.supports(attribute):
            return [], False, {"from": "unsupported"}        # (the source has no such attribute: nothing to read)
        if src.upsample() > 1:
            return None
        accumulate = kind == "accumulation"
        margin = NOW_ACCUM_MARGIN if accumulate else NOW_SPLINE_MARGIN
        fit = src.fit_area(area, attribute, accumulate=accumulate, window=(lo, hi, margin))
        if fit is None:
            return None
        start, end = _range_of(fit)
        samples = _blend_nbm(fit, lat, lon, _hours(lo, hi, start, end))
        has = bool(fit["splines"])
    records = fit.get("records")
    return samples, has, ({"from": "grid"} if records is None else {"from": "records", "records": records})


def _one(kind, attribute, lat, lon, lo, hi, current_only=False, source=None):
    """(samples in [lo, hi], has data at all, how they were got) for one attribute. `current_only`: take a
    cached series only if it is of the CURRENT data (not the previous cycle's, which the cache keeps serving for
    a while after a new one lands), so "now" moves to new data as soon as it exists."""
    from weather_radar.lib import seriescache
    from weather_radar.server import pointseries
    token = pointseries._token(kind, attribute, source)
    if token is not None:
        path = seriescache.path_for(kind, attribute, lat, lon, pointseries.OUTLOOK_STEP, source=source)
        hit = None if current_only and not seriescache.is_fresh(path, token) else seriescache.get(path, token)
        if hit is not None:
            pts = pointseries._points(hit, attribute)
            return [(t, v) for t, v in pts if lo <= t <= hi], bool(pts), {"from": "series-cache"}
    got = _windowed(kind, attribute, lat, lon, lo, hi, source)
    if got is not None:
        return got
    pts = pointseries._points(pointseries.point_series(kind, attribute, lat, lon, pointseries.OUTLOOK_STEP, source),
                              attribute)
    return [(t, v) for t, v in pts if lo <= t <= hi], bool(pts), {"from": "whole-series"}


def now_samples(lat, lon, now, fetch=None, hours=None, current_only=False, source=None):
    """({attribute: [(t, value)]} over outlook.now_hours(now) (or `hours` = (lo, hi)), {attributes with any
    data}, {attribute: how}) for every attribute the outlook reads. One failing is logged and left out (as
    outlook_series does). `current_only`: see _one."""
    from concurrent.futures import ThreadPoolExecutor
    from weather_radar.lib import outlook
    from weather_radar.server.pointseries import OUTLOOK_SOURCES
    lo, hi = hours or outlook.now_hours(now)
    fetch = fetch or (lambda *a: _one(*a, current_only=current_only, source=source))

    def run(item):
        name, (kind, attribute) = item
        try:
            return name, fetch(kind, attribute, lat, lon, lo, hi)
        except Exception:
            logger.warning("now: %s unavailable at %s,%s", name, lat, lon, exc_info=True)
            return name, ([], False, {"from": "error"})

    series, present, how = {}, set(), {}
    with ThreadPoolExecutor(max_workers=NOW_WORKERS) as pool:
        for name, (samples, has, src) in pool.map(run, OUTLOOK_SOURCES.items()):
            if samples:
                series[name] = samples
            if has:
                present.add(name)
            how[name] = src
    return series, present, how


def now_view(lat, lon, now, tz=None, source=None):
    """The /api/models/now answer: outlook.build_now from the samples, plus meta.sources (where each came from)."""
    from weather_radar.lib import outlook
    series, present, how = now_samples(lat, lon, now, source=source)
    out = outlook.build_now(series, lat, lon, now, tz, present=present)
    out["meta"]["sources"] = how
    return out
