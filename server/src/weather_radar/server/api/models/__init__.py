from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
import json
import logging
import os
import time
import zlib

from weather_radar.lib import source as forecast_sources
from weather_radar.lib.models import ensemble_kinds
from weather_radar.lib.area import MapCoordinate, CoordinateArea
from weather_radar.lib.models.utils import BoundsError
from weather_radar.lib import framing
from weather_radar.server.scope import cache_only as _cache_only, not_computed as _not_computed


def _gzip_stream(chunk_iter):
    """Wrap a byte-chunk generator in a streaming gzip compressor.

    Yields gzip-compressed bytes incrementally: each source chunk is compressed
    with Z_SYNC_FLUSH so the client receives (and can decode) data as it
    arrives — preserving the per-frame streaming / first-frame latency the
    animation pipeline depends on.

    `chunk_iter` yields `bytes` (the binary-sidecar length-prefixed records; see
    weather_radar.lib.framing). The browser's fetch() transparently inflates
    `Content-Encoding: gzip`, so the client only has to de-frame the records."""
    # wbits=31 -> gzip wrapper (not raw deflate / zlib).
    compressor = zlib.compressobj(6, zlib.DEFLATED, 31)
    for chunk in chunk_iter:
        if not chunk:
            continue
        out = compressor.compress(chunk)
        out += compressor.flush(zlib.Z_SYNC_FLUSH)
        if out:
            yield out
    tail = compressor.flush(zlib.Z_FINISH)
    if tail:
        yield tail


# Standard headers for a gzipped binary frame stream (binary sidecar framing).
_GZIP_STREAM_HEADERS = {"Content-Encoding": "gzip"}
_STREAM_MEDIA_TYPE = "application/octet-stream"


logger = logging.getLogger(__name__)

# When set (any truthy value), emit a per-request timing summary for the
# series-stream sweep at WARNING — useful for diagnosing first-frame latency
# (spline fit vs. evaluation). Off by default to avoid per-request
# log noise in normal operation.
_TIMING = bool(os.environ.get("WR_STREAM_TIMING"))

router = APIRouter(prefix="/models")

# Maps the public `kind` query value to the ensemble implementation. The
# attribute each ensemble predicts is supplied separately (the `{model}` path
# segment), so e.g. kind="observation" + model="temperature" produces a
# temperature heatmap, while kind="accumulation" + model="quantitative-precipitation"
# produces a precipitation heatmap. ENSEMBLE_KINDS is a function (not a static
# dict) so tests can substitute it.
def ENSEMBLE_KINDS():
    return ensemble_kinds()


def _active_source():
    """The forecast source this request uses: the app's active one (the admin setting, see lib/source.py), read once
    per request so everything it computes comes from the same source."""
    return forecast_sources.active_name()


def ensemble_class_for(kind):
    """The ensemble class for a public `kind`; an unknown kind means accumulation."""
    kinds = ENSEMBLE_KINDS()
    cls = kinds.get(kind)
    return cls if cls is not None else kinds["accumulation"]


@router.get("/{model}/params/{param}", response_class=JSONResponse)
def models(model: str, param: str, lat: float, lon: float, dt: int = 0, request: Request = None):
    """Single-point time series for the forecast graph. `model` here is the
    KIND ("observation"/"accumulation"/"aqi"); `param` is the attribute. Returns a
    GeoJSON FeatureCollection so the graph can plot value vs. time.

    The point is sampled the SAME way the map does: an inverse-distance-weighted
    blend of the area's lattice points (mirroring the client's buildField IDW),
    NOT just the single nearest lattice point — the nearest cell may be a no-data
    (fill) cell that the map's IDW skips. The whole forecast window is graphed.
    Answered from the point-series cache when it holds this data (a file read — no
    grid parse), else computed and cached for the next request."""
    from weather_radar.server.pointseries import point_series, cached_series
    source = _active_source()
    if _cache_only(request):                     # (a pinned token: only what's computed; see server/scope.py)
        hit = cached_series(model, param, lat, lon, dt, source)
        return hit if hit is not None else _not_computed()
    return point_series(model, param, lat, lon, dt, source)


@router.get("/{model}/params/{param}/minutes", response_class=JSONResponse)
def minutes(model: str, param: str, lat: float, lon: float, request: Request = None):
    """The graph page's series: `param` at the point for EVERY MINUTE of the forecast window, as
    {"uom", "start" (epoch s), "step": 60, "values": [value|null, ...]}, each to 0.01. The same spline and the
    same blend of the nearest points as /{model}/params/{param} (see _minute_series), compact because a minute
    series is ~16,000 values. Cached and pre-warmed like it."""
    from weather_radar.server.pointseries import minute_series, cached_minute_series
    source = _active_source()
    if _cache_only(request):
        hit = cached_minute_series(model, param, lat, lon, source)
        return hit if hit is not None else _not_computed()
    return minute_series(model, param, lat, lon, source)


MINUTE_STEP = 60
MINUTE_DECIMALS = 2


def _minute_series(kind, param, lat, lon, source=None):
    """The minute series (see `minutes`): the point's blend of the nearest fitted points, evaluated at every minute
    in ONE vectorized pass per point (a Python loop over 16,000 minutes x 12 points would take seconds). The blend
    is _blended_point_series's (NBM) or _aqi_point_series's (air quality): same points, weights and clamps."""
    import numpy as np
    empty = {"uom": "", "start": None, "step": MINUTE_STEP, "values": []}
    area = CoordinateArea(MapCoordinate(lat, lon), 1, 1)
    if kind == "aqi":
        from weather_radar.lib import aqi
        fit = aqi.fit_area_dense(area, param)
        if not fit:
            return empty
        near = sorted(((((p[1] - lat) ** 2 + (p[0] - lon) ** 2), sp)
                       for p, sp in zip(fit["points"], fit["splines"]) if sp is not None), key=lambda t: t[0])[:_IDW_K]
        if not near:
            return empty
        start, end, uom = int(fit["start"]), int(fit["end"]), "AQI"
        ts = np.arange(start, end + 1, MINUTE_STEP, dtype=float)
        num = np.zeros_like(ts)
        wsum = 0.0
        for d2, sp in near:
            w = 1.0 / (d2 + _IDW_EPS)
            num += w * np.clip(np.asarray(sp(ts), dtype=float), 0.0, None)
            wsum += w
        val = num / wsum
    else:
        ensemble = ensemble_class_for(kind)(area, param, forecast_sources.get(source))
        try:
            models = list(ensemble.iter_points())
        except Exception:
            models = []
        models = [m for m in models if getattr(m, "_spline", None) is not None]
        if not models:
            return empty
        scored = sorted(((((m.model[2].lat - lat) ** 2 + (m.model[2].lon - lon) ** 2), m) for m in models),
                        key=lambda t: t[0])[:_IDW_K]
        start = int(min(m._start_epoch for _d, m in scored))
        end = int(max(m._end_epoch for _d, m in scored))
        uom = scored[0][1].model[4]
        ts = np.arange(start, end + 1, MINUTE_STEP, dtype=float)
        num, den = np.zeros_like(ts), np.zeros_like(ts)
        for d2, m in scored:
            y = np.asarray(m._spline(ts), dtype=float)
            if m._nonneg:
                y = np.where(y < 0, 0.0, y)
            inside = (ts >= m._start_epoch) & (ts <= m._end_epoch) & np.isfinite(y)
            w = 1.0 / (d2 + _IDW_EPS)
            num += np.where(inside, w * y, 0.0)
            den += np.where(inside, w, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            val = np.where(den > 0, num / den, np.nan)
    values = [None if not np.isfinite(v) else round(float(v), MINUTE_DECIMALS) for v in val]
    return {"uom": uom, "start": start, "step": MINUTE_STEP, "values": values}


# IDW params mirrored from the client raster (map.html buildField), so the
# graph's blended point value matches what the heatmap paints there.
_IDW_K = 12
_IDW_EPS = 0.015 * 0.015


def _point_series(kind, param, lat, lon, dt, source=None):
    """Compute the graph series for one point from whichever gridded source
    backs `kind`: the NAQFC air-quality grid for "aqi", else the NBM GRIB."""
    if kind == "aqi":
        return _aqi_point_series(param, lat, lon, dt)
    return _nbm_point_series(kind, param, lat, lon, dt, source)


def _aqi_point_series(pollutant, lat, lon, dt):
    """A graph FeatureCollection for one point from the NAQFC air-quality grid:
    the whole forecast window, `dt` apart, each value an inverse-distance blend
    of the nearest lattice points (the SAME blend the map's raster paints, so
    graph and heatmap agree at the pin), clamped >= 0. Values keep
    aqi.SERIES_DECIMALS decimals: rounding to whole AQI turned the smooth spline
    into a staircase (a 72 h series had 43 distinct values in 569 samples). Empty
    features when the grid or pollutant is unavailable."""
    from weather_radar.lib import aqi
    empty = {"type": "FeatureCollection", "features": []}
    fit = aqi.fit_area_dense(CoordinateArea(MapCoordinate(lat, lon), 1, 1), pollutant)
    if not fit:
        return empty
    near = sorted(
        ((((p[1] - lat) ** 2 + (p[0] - lon) ** 2), sp)
         for p, sp in zip(fit["points"], fit["splines"]) if sp is not None),
        key=lambda t: t[0])[:_IDW_K]
    if not near:
        return empty
    weights = [1.0 / (d2 + _IDW_EPS) for d2, _ in near]
    wsum = sum(weights)
    step = int(dt) if dt and int(dt) > 0 else 3600
    features = []
    t = int(fit["start"])
    while t <= int(fit["end"]):
        num = 0.0
        for w, (_d2, sp) in zip(weights, near):
            y = float(sp(t))
            num += w * (y if y > 0 else 0.0)
        features.append({
            "type": "Feature",
            "properties": {pollutant: round(num / wsum, aqi.SERIES_DECIMALS),
                           "time": t * 1000, "uom": "AQI"},
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
        })
        t += step
    return {"type": "FeatureCollection", "features": features}


def _nbm_point_series(kind, param, lat, lon, dt, source=None):
    """Compute the graph series for one point from a forecast source's GRIB (the NBM unless `source` names
    another): the single-point FeatureCollection the graph and forecast pages plot."""
    coord = MapCoordinate(lat, lon)
    ensemble_class = ensemble_class_for(kind)
    area = CoordinateArea(coord, 1, 1)
    ensemble = ensemble_class(area, param, forecast_sources.get(source))
    return _blended_point_series(ensemble, coord, param, dt)


def _blended_point_series(ensemble, coord, param, dt):
    """A verbose FeatureCollection time series at `coord`, IDW-blended from the
    ensemble's lattice points over the forecast window (stepped by dt,
    fallback 1h). Matches the map's interpolation so the graph agrees with the
    heatmap at the pinned point."""
    from datetime import datetime, timedelta

    pts = []  # [(center, f, start_dt, end_dt, units)]
    units = ""
    start_dt = end_dt = None
    try:
        models = list(ensemble.iter_points())
    except Exception:
        models = []
    for m in models:
        try:
            st, et, center, f, uom, _x = m.model
        except Exception:
            continue
        pts.append((center, f, st, et))
        units = units or uom
        # The lattice shares one window; take the widest seen.
        if start_dt is None or st < start_dt:
            start_dt = st
        if end_dt is None or et > end_dt:
            end_dt = et
    if not pts or start_dt is None:
        return {"type": "FeatureCollection", "features": []}

    # Nearest-K points to the pin by squared degree distance (lon/lat), with
    # their normalized inverse-distance (power 2) weights — constant across the
    # whole window (positions don't move), so compute once.
    scored = sorted(
        ((((c.lat - coord.lat) ** 2 + (c.lon - coord.lon) ** 2), c, f, st, et)
         for (c, f, st, et) in pts),
        key=lambda t: t[0],
    )[:_IDW_K]

    step = int(dt) if dt and int(dt) > 0 else 3600
    features = []
    t = start_dt
    guard = 0
    while t <= end_dt and guard < 100000:
        num = 0.0
        den = 0.0
        for d2, c, f, st, et in scored:
            if t < st or t > et:
                continue  # this point out of its window at t
            secs = (t - st).total_seconds()
            try:
                y = f(secs).item()
            except Exception:
                continue
            w = 1.0 / (d2 + _IDW_EPS)
            num += w * y
            den += w
        if den > 0:
            val = num / den
            # Emit the timestamp as UTC (epoch ms) so the client renders it in
            # the USER'S browser-local zone. `t` is a server-local aware
            # datetime; .timestamp() gives the absolute instant regardless of
            # the server's zone, and *1000 -> ms for a JS Date.
            t_ms = int(t.timestamp() * 1000)
            features.append({
                "type": "Feature",
                "properties": {param: val, "time": t_ms, "uom": units},
                "geometry": {"type": "Point",
                             "coordinates": [coord.lon, coord.lat]},
            })
        t = t + timedelta(seconds=step)
        guard += 1
    return {"type": "FeatureCollection", "features": features}


@router.get("/outlook", response_class=JSONResponse)
def outlook(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180), tz: str = "",
            request: Request = None):
    """Everything about one place, pulled together: conditions now, the hours ahead, each day, the air, and
    the weather worth knowing about (see weather_radar.lib.outlook for the rules). `tz` is the IANA zone the
    days are cut in (the viewer's; the data has no per-location zone). Built from the same cached point series
    the graph and forecast pages read, so the first look at a new point computes them and later ones are
    quick. Attributes the sources have nothing for are listed in meta.missing."""
    from weather_radar.lib import outlook as _outlook
    from weather_radar.server.pointseries import outlook_series
    source = _active_source()
    if _cache_only(request):
        # A pinned token: the hot point's cached page's outlook, "now" from its now cache; never a build, and
        # never a new zone noted (that would queue one).
        from weather_radar.server import locationcache
        out = locationcache.cached_outlook(lat, lon, tz, source=source)
        return out if out is not None else _not_computed()
    if tz:
        try:                                     # (a hot point's page is kept for each zone its viewers use)
            from weather_radar.server import locationcache
            locationcache.note_zone(lat, lon, tz, source)
        except Exception:
            logger.warning("could not note the zone of an outlook request", exc_info=True)
    return _outlook.build(outlook_series(lat, lon, source=source), lat, lon, time.time(), tz)


@router.get("/now", response_class=JSONResponse)
def now(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180), tz: str = "",
        request: Request = None):
    """Just the "now" of /outlook: {available, meta, now, air, today: {date, sunrise, sunset}}, the same values
    the outlook gives, read from only the few forecast records around the present (see
    weather_radar.server.pointnow, which also says how close "the same" is). meta.sources says where each
    attribute came from: the point-series cache, the grid already in memory, or how many records were read."""
    from weather_radar.server.pointnow import now_view
    source = _active_source()
    if _cache_only(request):
        from weather_radar.server import locationcache
        out = locationcache.cached_now(lat, lon, tz, source=source)
        return out if out is not None else _not_computed()
    return now_view(lat, lon, time.time(), tz, source)


# --- Point summary (/api/models/point) --------------------------------------
# A compact "what's the weather at this lat/lon" endpoint,
# meant for machine consumers (Home Assistant REST sensors, scripts) rather
# than the browser map. Unlike /{model}/params/{param} (one attribute, verbose
# GeoJSON FeatureCollection), this returns ALL the common attributes in one
# call as a flat JSON object of {key: {value, uom}}, with an optional `hourly`
# array. It samples the same way the graph does.

# Public key -> (kind, kebab-case attribute). The key is the stable name a
# consumer templates against; the attribute is the internal model param. Keys
# are grouped by the ensemble kind that predicts them (observation = snapshot
# values; accumulation = per-interval totals).
_POINT_ATTRIBUTES = {
    "temperature":               ("observation", "temperature"),
    "dewpoint":                  ("observation", "dewpoint"),
    "relative_humidity":         ("observation", "relative-humidity"),
    "sky_cover":                 ("observation", "sky-cover"),
    "wind_speed":                ("observation", "wind-speed"),
    "wind_gust":                 ("observation", "wind-gust"),
    "quantitative_precipitation": ("accumulation", "quantitative-precipitation"),
    "snowfall_amount":           ("accumulation", "snowfall-amount"),
}


def _point_sampler(kind, param, coord, source=None):
    """Return (sample_fn, uom, start_dt, end_dt) for one (kind, param) at
    `coord`, or None if there is no data for it.

    `sample_fn(when: datetime) -> float|None` evaluates the attribute at a time as
    the IDW blend of the area's lattice points (matching the map / graph). Clamps
    to the attribute's physical range and returns None when `when` is outside the
    forecast window or the point can't be sampled.
    """
    ensemble_class = ensemble_class_for(kind)
    area = CoordinateArea(coord, 1, 1)
    ensemble = ensemble_class(area, param, forecast_sources.get(source))
    try:
        models = list(ensemble.iter_points())
    except Exception:
        return None
    pts = []  # (d2, f, start_dt, end_dt)
    uom = ""
    start_dt = end_dt = None
    for m in models:
        try:
            st, et, center, f, u, _x = m.model
        except Exception:
            continue
        d2 = (center.lat - coord.lat) ** 2 + (center.lon - coord.lon) ** 2
        pts.append((d2, f, st, et))
        uom = uom or u
        if start_dt is None or st < start_dt:
            start_dt = st
        if end_dt is None or et > end_dt:
            end_dt = et
    if not pts or start_dt is None:
        return None
    scored = sorted(pts, key=lambda t: t[0])[:_IDW_K]

    def sample(when):
        if when < start_dt or when > end_dt:
            return None
        num = den = 0.0
        for d2, f, st, et in scored:
            if when < st or when > et:
                continue
            try:
                y = f((when - st).total_seconds()).item()
            except Exception:
                continue
            w = 1.0 / (d2 + _IDW_EPS)
            num += w * y
            den += w
        if den <= 0:
            return None
        return num / den

    return sample, uom, start_dt, end_dt


@router.get("/point", response_class=JSONResponse)
def point(lat: float, lon: float, hours: int = 0, step: int = 3600,
          attrs: str = ""):
    """Compact current-conditions (and optional hourly) summary at a point.

    Query params:
      lat, lon  : required coordinate.
      hours     : if >0, also include an `hourly` array covering the next
                  `hours` hours (capped at 168 / 7 days).
      step      : hourly sampling step in seconds (default 3600; min 600).
      attrs     : optional comma-separated subset of attribute keys (e.g.
                  "temperature,wind_speed"); default is all.

    Returns:
      {
        "meta": {"lat","lon","source","generated","window":{"start","end"}},
        "current": {"temperature": {"value": 54.2, "uom": "degF"}, ...},
        "hourly":  [ {"time": "...", "values": {"temperature": {...}, ...}}, ... ]
      }
    Attributes the source can't provide are present with a null value
    (graceful no-op), so the response shape is stable. Values are numbers in
    the unit given as `uom` (temperature is degF, precipitation inches, wind mph).
    A point outside coverage yields all-null values with a 200 (not a 404) so a
    consumer can distinguish "no coverage" from an error.
    """
    from datetime import datetime, timedelta

    source = _active_source()
    coord = MapCoordinate(lat, lon)
    # Timezone-AWARE: the samplers' forecast bounds are aware (see NBMPointModel.model), and comparing them with a
    # naive time raises, which made every value null.
    now = datetime.now().astimezone()

    # Resolve the requested attribute subset (default: all), preserving a
    # stable key order. Unknown keys are ignored.
    if attrs.strip():
        requested = [k.strip() for k in attrs.split(",") if k.strip()]
        keys = [k for k in _POINT_ATTRIBUTES if k in requested]
    else:
        keys = list(_POINT_ATTRIBUTES)

    step = max(int(step or 3600), 600)
    hours = max(0, min(int(hours or 0), 168))

    # Build each attribute's sampler once, then evaluate at the needed times.
    samplers = {}           # key -> (sample_fn, uom)
    win_start = win_end = None
    for key in keys:
        kind, param = _POINT_ATTRIBUTES[key]
        got = _point_sampler(kind, param, coord, source)
        if got is None:
            samplers[key] = None
            continue
        sample_fn, uom, s_dt, e_dt = got
        samplers[key] = (sample_fn, uom)
        # Track the intersection-ish overall window for meta (widest union).
        if win_start is None or s_dt < win_start:
            win_start = s_dt
        if win_end is None or e_dt > win_end:
            win_end = e_dt

    def _eval_at(when):
        out = {}
        for key in keys:
            s = samplers.get(key)
            if s is None:
                out[key] = {"value": None, "uom": None}
                continue
            sample_fn, uom = s
            try:
                val = sample_fn(when)
            except Exception:
                val = None
            out[key] = {"value": val, "uom": uom or None}
        return out

    current = _eval_at(now)

    hourly = []
    if hours:
        t = now
        end = now + timedelta(hours=hours)
        guard = 0
        while t <= end and guard < 10000:
            hourly.append({"time": t.astimezone().isoformat(),
                           "values": _eval_at(t)})
            t = t + timedelta(seconds=step)
            guard += 1

    return {
        "meta": {
            "lat": lat,
            "lon": lon,
            "source": source,
            "generated": now.astimezone().isoformat(),
            "window": {
                "start": win_start.astimezone().isoformat() if win_start else None,
                "end": win_end.astimezone().isoformat() if win_end else None,
            },
        },
        "current": current,
        "hourly": hourly,
    }


@router.get("/prefetch/stream")
def prefetch_stream(lat: float, lon: float, width: float=1, height: float=1,
                    model: str=None, dt: int=0, kind: str="accumulation",
                    request: Request = None):
    """Stream prefetch progress as NDJSON (one JSON object per line) while the
    layer's forecast grid is loaded. Each line is
    {"phase": "data", "done": N, "total": M} so the client can show progress.

    BUNDLE SHORT-CIRCUIT: if a precomputed bundle exists for (model, area,
    kind) — a WATCHED url — nothing needs loading at all (every frame is already
    computed in the bundle). In that case we emit a single
    {"phase":"bundle","range":{...}} line carrying the bundle's color range +
    forecast window and return immediately — the client then skips /type/range
    and streams the precomputed frames. This is what makes a watched url jump
    straight to animation (no fetch, no range round-trip)."""

    source = _active_source()
    if _cache_only(request):
        # A pinned token: the bundle's range, or nothing (no grid is loaded for it).
        try:
            from weather_radar.server.bundle import read_bundle_range
            rng = read_bundle_range(model, lat, lon, width, height, kind, source) if model is not None else None
        except Exception:
            rng = None
        if rng is None:
            return _not_computed()
        line = json.dumps({"phase": "bundle", "range": rng}) + "\n"
        return StreamingResponse(iter([line]), media_type="application/x-ndjson")

    def generate():
        if model is None:
            return
        # Watched-url fast path: a matching bundle means nothing to load.
        try:
            from weather_radar.server.bundle import read_bundle_range
            rng = read_bundle_range(model, lat, lon, width, height, kind, source)
            if rng is not None:
                yield json.dumps({"phase": "bundle", "range": rng}) + "\n"
                return
        except Exception:
            pass  # fall through to the normal load

        # The national element grid is downloaded (writer-owned), parsed and
        # cached here, so the subsequent /type/range + series stream are fast.
        # Reported as one phase so the client's progress label still advances.
        try:
            forecast_sources.get(source).prefetch(model)       # download (writer) + parse + cache
        except Exception:
            pass
        yield json.dumps({"phase": "data", "done": 1, "total": 1}) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


# --- Air Quality (NAQFC) ----------------------------------------------------
# AQI is a separate data path from the NBM weather layers: a gridded, hourly
# NAQFC forecast sampled directly. It still emits the SAME wire shapes the client consumes — a range
# payload and slim {time,uom,coords,vals} frame lines — so it reuses the
# client's range/fill/scrubber machinery unchanged.

# Fixed AQI scale: the EPA index is 0..500 with standard category thresholds,
# so (unlike temperature) the color range is constant, not auto-scaled.
AQI_MIN, AQI_MAX = 0, 300  # cap the displayed scale at 300 (Very Unhealthy);
                           # values above still compute, color clamps at top.


@router.get("/aqi/range", response_class=JSONResponse)
def aqi_range(lat: float, lon: float, width: float = 1, height: float = 1,
              pollutant: str = "pm25", request: Request = None):
    """Fixed color range + forecast window for the AQI (NAQFC) layer. The AQI
    scale is constant (0..300 displayed), so min/max are fixed; start/end are
    the first/last forecast-hour epochs of the NAQFC series.

    Prefers a precomputed bundle's stored range header (cheap, no fit) when one
    exists for these params; else fits the area to derive the window."""
    from datetime import datetime
    from weather_radar.lib.aqi import fit_area
    # Bundle header first (watched url) — the stored range incl. start/end.
    try:
        from weather_radar.server.bundle import read_bundle_range
        rng = read_bundle_range(pollutant, lat, lon, width, height, "aqi")
        if rng:
            return rng
    except Exception:
        pass
    if _cache_only(request):
        return _not_computed()
    coord = MapCoordinate(lat, lon)
    area = CoordinateArea(coord, width, height)
    fit = fit_area(area, pollutant)
    if fit is None:
        return JSONResponse({"min": AQI_MIN, "max": AQI_MAX, "uom": "AQI",
                             "start": None, "end": None})
    start = datetime.fromtimestamp(fit["start"]).isoformat()
    end = datetime.fromtimestamp(fit["end"]).isoformat()
    return {"min": AQI_MIN, "max": AQI_MAX, "uom": "AQI",
            "start": start, "end": end}


@router.get("/aqi/stream")
def aqi_stream(lat: float, lon: float, width: float = 1, height: float = 1,
               pollutant: str = "pm25", start: float = None, end: float = None,
               dt: int = 0, times: str = None, request: Request = None):
    """Stream the AQI forecast as binary frame records (a grid header, then one
    record per requested epoch), byte-compatible with the weather series stream
    so the client's fill reader consumes it unchanged.

    The area's hourly NAQFC series is fit to a per-point CubicSpline ONCE
    (fit_area), then evaluated at the requested epochs — so, like the NBM
    layers, ANY `dt` scrubs smoothly (sub-hourly values are spline-interpolated
    between the hourly NAQFC steps). Epochs come from start/end/dt (sequence)
    and/or an explicit `times` batch, exactly like the weather series.

    BUNDLE FAST PATH: if a precomputed AQI bundle exists for these params (a
    watched url, built in the background), its frames are served straight from
    disk — zero spline fit/eval — and only epochs the bundle lacks fall through
    to the live spline path. Same mechanism as /series/stream."""
    from weather_radar.lib.aqi import fit_area_dense, predict_area, grid_points
    epochs = _frame_times(start, end, dt, times)
    if _cache_only(request):
        return _bundle_only_stream(pollutant, lat, lon, width, height, "aqi", epochs)
    coord = MapCoordinate(lat, lon)
    area = CoordinateArea(coord, width, height)

    def generate():
        if not epochs:
            return
        # Bundle first (keyed by kind="aqi", model=pollutant). Its layers say
        # which requested epochs are stored; those are sent first, in time order
        # (plain disk reads, instant, before the slow cold fit), then the rest
        # are computed in the order the client asked for (nearest the playhead
        # first). The bundle supplies the (binary) header when it holds
        # anything; otherwise the live path emits one.
        remaining = list(epochs)
        header_sent = False
        feed = None
        try:
            from weather_radar.server.bundle import open_bundle_feed
            feed = open_bundle_feed(pollutant, lat, lon, width, height, "aqi", epochs)
        except Exception:
            feed = None
        if feed is not None:
            header_sent = True
            yield feed.header_record()
            yield from feed.upto(None)
            remaining = [e for e in epochs if e not in feed.held]
            if not remaining:
                return  # entire request served from the bundle

        # Live spline path for whatever the bundle didn't hold.
        fit = fit_area_dense(area, pollutant)
        if fit is None:
            return
        # BINARY SIDECAR: header (coords + enc/scale) once, then binary frames.
        # AQI is an integer index; scale=10/offset=0 (from choose_scale("AQI"))
        # is lossless for whole-number AQI and matches the bundle's encoding.
        scale, offset = framing.choose_scale("AQI")
        if not header_sent:
            yield framing.record(
                framing.encode_header("AQI", grid_points(fit), scale, offset))
        # Keep the exact bytes streamed so they can be saved as a bundle layer
        # (read next time instead of re-fit). Token = the NAQFC cycle the fit
        # just loaded.
        new_items = []
        for fr in predict_area(fit, remaining, fixed_grid=True):
            payload = framing.encode_frame(fr["epoch"], fr["vals"], scale, offset)
            new_items.append((int(fr["epoch"]), payload))
            yield framing.record(payload)
        try:
            from datetime import datetime as _dt
            from weather_radar.server.bundle import (
                save_request_layer, _aqi_token_in_use)
            save_request_layer(
                pollutant, lat, lon, width, height, "aqi", "AQI",
                grid_points(fit), new_items, _aqi_token_in_use(pollutant),
                rng={"min": AQI_MIN, "max": AQI_MAX, "uom": "AQI",
                     "start": _dt.fromtimestamp(fit["start"]).isoformat(),
                     "end": _dt.fromtimestamp(fit["end"]).isoformat()})
        except Exception:
            logger.warning("AQI bundle layer save skipped", exc_info=True)

    return StreamingResponse(_gzip_stream(generate()),
                             media_type=_STREAM_MEDIA_TYPE,
                             headers=_GZIP_STREAM_HEADERS)



@router.get("/{model}/type/range", response_class=JSONResponse)
def ensemble_range(
    model: str,
    lat: float,
    lon: float,
    width: float=1,
    height: float=1,
    kind: str="accumulation",
    request: Request = None,
):
    """Global min/max of the predicted value over the whole forecast
    lifecycle for the area, plus the forecast time window (start/end), so the
    client can fix its color scale and loop the animation over the valid
    range. Fast once the area is cached (call /prefetch first)."""
    source = _active_source()
    if _cache_only(request):
        # A pinned token: the bundle's stored range (with its extent), never a fit.
        try:
            from weather_radar.server.bundle import read_bundle_range
            rng = read_bundle_range(model, lat, lon, width, height, kind, source)
        except Exception:
            rng = None
        return rng if rng is not None else _not_computed()
    coord = MapCoordinate(lat, lon)
    area = CoordinateArea(coord, width, height)
    ensemble_class = ensemble_class_for(kind)
    ensemble = ensemble_class(area, model, forecast_sources.get(source))
    result = ensemble.value_range() or {
        "min": None, "max": None, "uom": None, "start": None, "end": None
    }
    # Painted-field extent: the bounding box of the sampled lattice points plus
    # the SAME 5% pad the client's IDW raster applies (see buildField). The
    # client uses this to size the area-outline box correctly from the FIRST
    # render, instead of first drawing the nominal width×height rectangle and
    # then snapping to the data extent when the first frame paints (a visible
    # resize when the animation starts). Cheap: the points are already resolved
    # by value_range() above.
    try:
        result["extent"] = _field_extent(ensemble, area)
    except Exception:
        result["extent"] = None
    return result


def _field_extent(ensemble, area):
    """Bounding box (w/e/s/n lon/lat) of the area's field, padded 5% per side to
    MATCH the client IDW raster's padding (buildField). Returns None if no
    points resolve.

    CLAMPED TO THE REQUESTED LATTICE RECTANGLE (area.bounds) so the extent
    matches the drawn shape. The points ARE the lattice, so this is normally a
    no-op; only the painted extent is clamped, never the point data."""
    lons = []
    lats = []
    for m in ensemble.iter_points():
        try:
            _st, _et, center, _f, _u, _x = m.model
        except Exception:
            continue
        lons.append(center.lon)
        lats.append(center.lat)
    if not lons:
        return None
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    # Clamp the point-cloud bbox to the requested rectangle. Intersect (don't
    # expand): if the resolved cloud is smaller than the request (sparse
    # coverage) keep the cloud.
    try:
        rb = area.bounds
        min_lon = max(min_lon, rb["w"]); max_lon = min(max_lon, rb["e"])
        min_lat = max(min_lat, rb["s"]); max_lat = min(max_lat, rb["n"])
    except Exception:
        pass
    if max_lon <= min_lon or max_lat <= min_lat:
        return None
    # Mirror buildField: pad 5% of span per side, with a small floor when the
    # span is ~0 (single point / degenerate).
    pad_lon = (max_lon - min_lon) * 0.05 or 0.01
    pad_lat = (max_lat - min_lat) * 0.05 or 0.01
    return {
        "w": min_lon - pad_lon, "e": max_lon + pad_lon,
        "s": min_lat - pad_lat, "n": max_lat + pad_lat,
    }


def _bundle_only_stream(model, lat, lon, width, height, kind, epochs, source=None):
    """A series/AQI stream served from the bundle ONLY (a pinned token's request; see server/scope.py): the
    requested frames the bundle holds, and none of the rest (the client marks those empty). 503 when it holds
    none of them, so nothing is ever fitted or computed for the request."""
    try:
        from weather_radar.server.bundle import open_bundle_feed
        feed = open_bundle_feed(model, lat, lon, width, height, kind, epochs, source) if epochs else None
    except Exception:
        logger.warning("bundle read failed for a cache-only stream", exc_info=True)
        feed = None
    if feed is None:
        return _not_computed()

    def generate():
        yield feed.header_record()
        yield from feed.upto(None)

    return StreamingResponse(_gzip_stream(generate()), media_type=_STREAM_MEDIA_TYPE,
                             headers=_GZIP_STREAM_HEADERS)


def _frame_times(start, end, dt, times):
    """Resolve the list of frame epochs to stream, in the order to emit them.

    `times` is a comma-separated batch of epochs and/or `from:to:step` runs
    (emitted first, in the order given); `start`/`end`/`dt` add a contiguous
    sequence after it. See weather_radar.lib.frametimes."""
    from weather_radar.lib.frametimes import frame_times
    return frame_times(start, end, dt, times)


@router.get("/{model}/type/series/stream")
def ensemble_series_stream(
    model: str,
    lat: float,
    lon: float,
    start: float = None,
    end: float = None,
    dt: int = 0,
    times: str = None,
    width: float = 1,
    height: float = 1,
    kind: str = "accumulation",
    request: Request = None,
):
    """Stream many frames as binary records: a grid header (the lattice
    coordinates and units, sent once), then one frame record per epoch
    ([epoch][N x int16], see weather_radar.lib.framing).

    Two modes, combinable in a single request (see _frame_times):
      * BATCH    : `times=5,15,25,...` — an explicit set of epochs, streamed
                   first. Lets the client fill arbitrary gaps it's missing.
      * SEQUENCE : `start`, `end`, `dt` — a contiguous series, streamed after
                   the batch. Lets the client stream the continuous tail.

    Example (client has 0,10,20,30,40,50 cached; now stepping dt=5m): request
    `times=5,15,25,35,45&start=55&end=<window end>&dt=300` — the gap frames
    arrive as a batch, then 55,60,65,... stream in sequence.

    BUNDLE FAST PATH: a WATCHED url may have a precomputed bundle (the whole
    window at its dt, built in the background), keyed by these exact request
    params. On a pure SEQUENCE request we serve that bundle's frame lines
    straight from disk — zero fit / per-frame compute —
    then stop. A MISS (no matching bundle / batch request) falls through to
    live compute. (The range/window for a bundled url is delivered by the
    prefetch endpoint, which also matches the bundle, so no header is needed
    here — the frame lines are identical to the live-computed ones.)

    Frames computed live are saved as a new bundle layer afterwards (see
    bundle.save_request_layer) and cached by the browser."""
    from datetime import datetime

    source = _active_source()
    epochs = _frame_times(start, end, dt, times)
    if _cache_only(request):
        return _bundle_only_stream(model, lat, lon, width, height, kind, epochs, source)
    coord = MapCoordinate(lat, lon)
    area = CoordinateArea(coord, width, height)
    ensemble_class = ensemble_class_for(kind)
    ensemble = ensemble_class(area, model, forecast_sources.get(source))

    def generate():
        if not epochs:
            return

        # Bundle fast path: serve whatever requested epochs the precomputed
        # bundle contains (both the sequence AND any `times` batch), straight
        # from disk with zero compute. For a watched url the bundle holds the
        # whole window, so this typically satisfies the ENTIRE request; only
        # epochs the bundle lacks fall through to live compute below. (A
        # previous version only short-circuited pure-sequence requests, so the
        # common case — a fill with a gap `times` batch — bypassed the bundle
        # and recomputed everything live. Serving by epoch fixes that.)
        #
        # GRID FORMAT: the stream emits exactly ONE grid header (coords sent
        # once). When the bundle supplies anything it sends the header first;
        # otherwise the live path emits its own. `header_sent` tracks this so
        # coords aren't double-sent — and the FE keys all subsequent values-only
        # frames to that single header.
        #
        # The bundle's layers say (from their headers alone) which requested
        # epochs they hold. Those are sent FIRST, in time order — they're plain
        # disk reads, so they arrive instantly, before the slow cold fit. The
        # rest are then computed live in the ORDER THE CLIENT ASKED FOR (nearest
        # the playhead first), so the frame being looked at is never queued
        # behind far-away ones.
        remaining = list(epochs)
        header_sent = False
        feed = None
        try:
            from weather_radar.server.bundle import open_bundle_feed
            feed = open_bundle_feed(model, lat, lon, width, height, kind, epochs, source)
        except Exception:
            feed = None   # bundle error: compute the full request live
        if feed is not None:
            header_sent = True
            yield feed.header_record()
            yield from feed.upto(None)
            remaining = [e for e in epochs if e not in feed.held]
            if not remaining:
                return  # entire request served from the bundle

        # --- Phase timing (to locate first-frame latency: spline fit vs
        # evaluation). Logged once per request at WARNING when WR_STREAM_TIMING is
        # set. Monotonic clock; negligible overhead. ---
        t_start = time.perf_counter()

        # The ensemble fits the whole area's lattice points from the GRIB grid
        # once (lazily on first access); iterate its wrapped points. The GRIB
        # download itself is writer-owned inside nbm.fit_area.
        try:
            models = list(ensemble.iter_points())
        except Exception:
            logger.warning("NBM fit failed", exc_info=True)
            return
        t_fit = time.perf_counter()
        if not models:
            return

        # Precompute each model's coordinate + units ONCE (identical across all
        # frames). Wire coords are [lon, lat] (the client's normalizeFrame reads
        # coords[0]=lon, coords[1]=lat; MapLibre's image-source corners need a
        # valid latitude). `center` is an honest MapCoordinate (.lat = true
        # latitude), so [center.lon, center.lat] is correct.
        coords = []   # [[lon, lat], ...] parallel to `models` (the FIXED grid)
        uom = ""
        kept = []
        for m in models:
            try:
                _st, _et, center, _f, units, _exp = m.model
            except Exception:
                continue
            coords.append([center.lon, center.lat])
            uom = uom or units
            kept.append(m)
        models = kept
        if not models:
            return

        # BINARY SIDECAR WIRE FORMAT (see weather_radar.lib.framing). The
        # coordinate lattice is FIXED for an area, so it is sent ONCE in a JSON
        # header record; every frame is a compact binary record
        # [epoch][N × int16] (values scaled by the header's scale/offset, a
        # sentinel for missing points). This replaces ~3-5 ASCII bytes/value +
        # a per-frame JSON.parse with 2 bytes/value + a typed-array view.
        #
        # Skip the header here if the bundle path already sent one (single
        # header per stream). Live coords == bundle coords (same ensemble point
        # order for the area), so the one header covers both. scale/offset are
        # derived from the uom and MUST match what the bundle used (choose_scale
        # is a pure function of uom, so they agree).
        scale, offset = framing.choose_scale(uom)
        if not header_sent:
            yield framing.record(framing.encode_header(uom, coords, scale, offset))

        t_eval_start = time.perf_counter()
        t_first_frame = None
        frames_emitted = 0
        # ALL points of a frame in one numpy pass (None when the models can't be
        # evaluated that way — they then use the per-point loop below).
        import numpy as np
        from weather_radar.lib.models.nbm_model import frame_evaluator
        evaluate = frame_evaluator(models)
        # The exact bytes streamed are kept so they can be saved as a bundle
        # layer afterwards. The version token describes the data the models were
        # just fit from.
        new_items = []
        try:
            from weather_radar.server.bundle import _source_token
            layer_token = _source_token(model, kind, source)
        except Exception:
            layer_token = None
        for epoch in remaining:
            if evaluate is not None:
                vals = evaluate(epoch)
                any_val = not bool(np.isnan(vals).all())
            else:
                vals = []
                any_val = False
                for m in models:
                    try:
                        y = m.predict_epoch(epoch)
                    except BoundsError:
                        vals.append(None)   # out of horizon this frame -> sentinel
                        continue
                    except Exception:
                        vals.append(None)
                        continue
                    vals.append(y)
                    any_val = True
            if any_val:
                if t_first_frame is None:
                    t_first_frame = time.perf_counter()
                frames_emitted += 1
                payload = framing.encode_frame(epoch, vals, scale, offset)
                new_items.append((int(epoch), payload))
                yield framing.record(payload)

        if new_items and layer_token is not None:
            try:
                from weather_radar.server.bundle import save_request_layer
                save_request_layer(model, lat, lon, width, height, kind,
                                   uom, coords, new_items, layer_token, source=source)
            except Exception:
                logger.warning("bundle layer save skipped", exc_info=True)

        # --- One structured timing line per request. Durations in ms. ---
        #   fit      : build/fit the per-point splines (cold) or reuse them (hot)
        #   to_first : fit end -> first frame emitted
        #   total    : whole generate() span
        t_end = time.perf_counter()
        if _TIMING:
            ms = lambda a, b: round((b - a) * 1000, 1)
            logger.warning(
                "series_stream timing model=%s kind=%s points=%d frames=%d "
                "fit=%sms to_first=%sms total=%sms",
                model, kind, len(models), frames_emitted,
                ms(t_start, t_fit),
                ms(t_fit, t_first_frame) if t_first_frame else None,
                ms(t_start, t_end),
            )

    return StreamingResponse(_gzip_stream(generate()),
                             media_type=_STREAM_MEDIA_TYPE,
                             headers=_GZIP_STREAM_HEADERS)
