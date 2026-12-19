"""Cached single-point forecast series (graph / forecast pages) and the
background PRE-WARM of the ones a watched URL implies.

The graph endpoint (/api/models/{kind}/params/{attribute}) answers from a disk
cache (weather_radar.lib.seriescache) when it can, so a request costs a file
read instead of re-parsing ~100 full-grid frames in a fresh worker. A miss
computes the series as before and saves it for the next request (any worker).

PRE-WARM — the bundle builder calls warm_url() for every watched URL, which
keeps these series ready for exactly:
  * a watched MAP url:  the points on its map (its ``pins``), for the map's
    current layer only — the minute series a pin's graph button opens and the
    hourly one; and each pin's whole location page (OUTLOOK_SOURCES);
  * a watched GRAPH url: the minute series of the (models, lat, lon) it names;
  * a watched LOCATION url (/location/?lat=&lon=): every series its page reads.
Nothing else is warmed; any other point/attribute is computed on first request
and cached from then on.
"""

import json
import logging
import threading
from urllib.parse import urlparse, parse_qs

from weather_radar.lib import seriescache

logger = logging.getLogger(__name__)

# What a pin's buttons read: its graph's minute series (see minute_series) and the hourly series (the step the
# daily forecast cards, linked from the location page, read).
PIN_HOURLY = 3600


MINUTES = ":minutes"          # a kind with this suffix is the graph's minute series (api.models._minute_series)
MINUTE_STEP = 60


def _base_kind(kind):
    return str(kind)[:-len(MINUTES)] if str(kind).endswith(MINUTES) else kind


def _token(kind, param, source=None):
    """Current data-version token for this attribute (None if unknown) in `source` (None: the default one)."""
    try:
        from weather_radar.server.bundle import _source_token
        return _source_token(param, _base_kind(kind), source)
    except Exception:
        return None


def _compute(kind, param, lat, lon, dt, source=None):
    from weather_radar.server.api import models as api
    if str(kind).endswith(MINUTES):
        return api._minute_series(_base_kind(kind), param, lat, lon, source)
    return api._point_series(kind, param, lat, lon, dt, source)


def _has_data(result):
    return bool(result and (result.get("features") or result.get("values")))


def _store(path, data, token, managed):
    """Save through the cache-writer; write inline only if it's unreachable."""
    blob = seriescache.pack(data, token, managed)
    try:
        from weather_radar.lib import cachewriter
        return cachewriter.write_series_cache(path, blob, token, managed)
    except Exception:
        return seriescache.save(path, blob, token, managed)


def _store_in_background(path, data, token, managed=False):
    def go():
        try:
            _store(path, data, token, managed)
        except Exception:
            logger.warning("series cache save failed", exc_info=True)
    threading.Thread(target=go, name="series-cache-save", daemon=True).start()


def unsupported(kind, param, source=None):
    """True if forecast source `source` (None: the active one) has no `param` at all (the IFS has no visibility,
    say): its series is empty, and nothing is fitted or cached for it. Air quality is its own data path."""
    if _base_kind(kind) == "aqi":
        return False
    try:
        from weather_radar.lib import source as forecast_sources
        return not forecast_sources.get(source).supports(param)
    except Exception:
        return False


def _empty(kind):
    if str(kind).endswith(MINUTES):
        return {"uom": "", "start": None, "step": MINUTE_STEP, "values": []}
    return {"type": "FeatureCollection", "features": []}


def point_series(kind, param, lat, lon, dt, source=None):
    """The series for the graph endpoint: from the cache when current, else
    computed (and cached for next time). Gridded sources only (NBM and the AQI
    grid), each of which has a cheap data-version check. `source` is the forecast source (None: the default). An
    attribute the source doesn't have is an empty series, at once."""
    if unsupported(kind, param, source):
        return _empty(kind)
    token = _token(kind, param, source)
    path = seriescache.path_for(kind, param, lat, lon, dt, source=source)
    if token is not None:
        hit = seriescache.get(path, token)
        if hit is not None:
            return hit
    result = _compute(kind, param, lat, lon, dt, source)
    if _has_data(result):
        # Read the token AFTER computing: it labels the data actually used (and
        # exists even on the first request, before the source was on disk).
        tok = _token(kind, param, source)
        if tok is not None:
            _store_in_background(path, result, tok)
    return result


def cached_series(kind, param, lat, lon, dt, source=None):
    """The series ONLY if the cache already holds it (current, or the previous cycle's while a managed entry is
    being rebuilt), else None. Never computes: what a pinned token's request reads (see scope.py)."""
    token = _token(kind, param, source)
    if token is None:
        return None
    return seriescache.get(seriescache.path_for(kind, param, lat, lon, dt, source=source), token)


def cached_minute_series(kind, param, lat, lon, source=None):
    """minute_series, from the cache only (None when it doesn't hold it)."""
    return cached_series(str(kind) + MINUTES, param, lat, lon, MINUTE_STEP, source)


def minute_series(kind, param, lat, lon, source=None):
    """The graph page's minute series (see api.models.minutes), from the cache when current, else computed (and
    cached): point_series under the kind `<kind>:minutes`, so it is never mistaken for a 60 s point series."""
    return point_series(str(kind) + MINUTES, param, lat, lon, MINUTE_STEP, source)


# --- The location outlook ---------------------------------------------------

# What the location page draws on: outlook attribute -> (kind, series attribute). The wind direction comes
# from its east and north components (a direction is an angle and can't be blended); precipitation and snow
# are the cumulative totals, from which the page takes the hours' and days' amounts.
OUTLOOK_SOURCES = {
    "temperature": ("observation", "temperature"),
    "dewpoint": ("observation", "dewpoint"),
    "apparent-temperature": ("observation", "apparent-temperature"),
    "relative-humidity": ("observation", "relative-humidity"),
    "sky-cover": ("observation", "sky-cover"),
    "wind-speed": ("observation", "wind-speed"),
    "wind-gust": ("observation", "wind-gust"),
    "wind-u": ("observation", "wind-u"),
    "wind-v": ("observation", "wind-v"),
    "visibility": ("observation", "visibility"),
    "quantitative-precipitation": ("accumulation", "quantitative-precipitation"),
    "snowfall-amount": ("accumulation", "snowfall-amount"),
    "pm25": ("aqi", "pm25"),
    "ozone": ("aqi", "ozone"),
}
OUTLOOK_STEP = 3600
# The charts DRAW these splines at this finer step (the page still reads values at the hour): name ->
# (kind, series attribute). The hourly series above stay the source of the readouts, badges and notes.
OUTLOOK_CURVES = {
    "temperature-curve": ("observation", "temperature"),
    "apparent-temperature-curve": ("observation", "apparent-temperature"),
    "wind-speed-curve": ("observation", "wind-speed"),
    "wind-gust-curve": ("observation", "wind-gust"),
    "pm25-curve": ("aqi", "pm25"),
    "ozone-curve": ("aqi", "ozone"),
}
OUTLOOK_CURVE_STEP = 900      # 15 min: about a pixel apart on a wide chart of the whole forecast (5 min was 3x the data)
OUTLOOK_WORKERS = 4


def _points(result, attribute):
    """[(unix_seconds, value)] from a series FeatureCollection (times in epoch milliseconds)."""
    out = []
    for f in (result or {}).get("features") or ():
        p = f.get("properties") or {}
        if p.get(attribute) is not None and p.get("time") is not None:
            out.append((p["time"] / 1000.0, p[attribute]))
    return out


def outlook_series(lat, lon, fetch=None, source=None):
    """{attribute: [(unix_seconds, value)]} for every attribute the location page uses, at one point, each
    from the same cached series the graph and forecast pages read (a file read once it's been computed). An
    attribute with no data here (the air-quality grid covers less than the weather grid) or that fails is
    left out, and the outlook says it is missing; one failing never takes the rest down."""
    from concurrent.futures import ThreadPoolExecutor
    fetch = fetch or (lambda kind, attribute, la, lo, step: point_series(kind, attribute, la, lo, step, source))

    def one(item):
        name, (kind, attribute, step) = item
        try:
            return name, _points(fetch(kind, attribute, lat, lon, step), attribute)
        except Exception:
            logger.warning("outlook: %s unavailable at %s,%s", name, lat, lon, exc_info=True)
            return name, []

    jobs = [(n, (k, a, OUTLOOK_STEP)) for n, (k, a) in OUTLOOK_SOURCES.items()]
    jobs += [(n, (k, a, OUTLOOK_CURVE_STEP)) for n, (k, a) in OUTLOOK_CURVES.items()]
    with ThreadPoolExecutor(max_workers=OUTLOOK_WORKERS) as pool:
        return {name: pts for name, pts in pool.map(one, jobs) if pts}


# --- Pre-warm ---------------------------------------------------------------

def location_targets(lat, lon):
    """[(kind, attribute, lat, lon, dt)]: every series the location page at a point reads."""
    return ([(kind, attr, lat, lon, OUTLOOK_STEP) for kind, attr in OUTLOOK_SOURCES.values()]
            + [(kind, attr, lat, lon, OUTLOOK_CURVE_STEP) for kind, attr in OUTLOOK_CURVES.values()])


def targets_for_url(url, all_models=False):
    """[(kind, attribute, lat, lon, dt)] a watched URL asks to keep warm. `all_models` (the URL is kept hot for
    every model) adds, for a map, the location page of each of its pins: those read every model anyway, and the
    builder has just loaded them all for the map's other layers, so warming them adds no grid parse."""
    out = []
    try:
        parsed = urlparse(url)
        parts = [p for p in parsed.path.split("/") if p]
        q = parse_qs(parsed.query)
    except Exception:
        return out

    def num(name):
        try:
            return float(q[name][0])
        except (KeyError, IndexError, ValueError):
            return None

    if len(parts) >= 3 and parts[0] == "map" and parts[1] == "models":
        from weather_radar.server.app import _profile
        profile = _profile(parts[2])
        if profile is None:
            return out
        kind, attr = profile["kind"], profile["attribute"]
        attrs = [attr]
        if kind == "vector":
            # the pin's graph of a wind layer plots the speed, and the gusts while they're shown on the map
            kind, attrs = "observation", ["wind-speed"] + (["wind-gust"] if q.get("windGusts", [""])[0] == "1" else [])
        for item in (q.get("pins", [""])[0]).split(";"):
            f = item.split(",")
            try:
                lat, lon = float(f[0]), float(f[1])
            except (ValueError, IndexError):
                continue
            # The pin's graph button opens a graph of the minute series; the forecast cards read hourly.
            for attr in attrs:
                out.append((kind + MINUTES, attr, lat, lon, MINUTE_STEP))
                out.append((kind, attr, lat, lon, PIN_HOURLY))
            if all_models:
                out.extend(location_targets(lat, lon))            # the pin's location button
    elif parts == ["location"]:
        lat, lon = num("lat"), num("lon")
        if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
            out.extend(location_targets(lat, lon))
    elif parts == ["graph"]:
        lat, lon = num("lat"), num("lon")
        try:
            models = json.loads(q.get("models", ["{}"])[0])
        except ValueError:
            models = {}
        if lat is not None and lon is not None and isinstance(models, dict):     # (a graph reads minute series)
            for kind, attrs in models.items():
                for attr in (attrs if isinstance(attrs, list) else []):
                    out.append((str(kind) + MINUTES, str(attr), lat, lon, MINUTE_STEP))

    seen, uniq = set(), []
    for t in out:
        key = (t[0], t[1], round(t[2], 6), round(t[3], 6), seriescache.normalize_step(t[4]))
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    return uniq


def warm(kind, param, lat, lon, dt, source=None):
    """Make sure one series is cached for the current data, marked as managed
    (so it keeps being served while the next cycle's is built). Returns one of
    "fresh", "marked", "built", "skipped", "empty"."""
    token = _token(kind, param, source)
    if token is None:
        return "skipped"
    path = seriescache.path_for(kind, param, lat, lon, dt, source=source)
    if seriescache.is_fresh(path, token):
        entry = seriescache.read(path)
        if entry.get("managed"):
            return "fresh"
        # A request cached it first: same data, just promote it to managed.
        _store(path, entry["data"], entry["token"], True)
        return "marked"
    result = _compute(kind, param, lat, lon, dt, source)
    if not _has_data(result):
        return "empty"
    _store(path, result, _token(kind, param, source) or token, True)
    return "built"


def warm_url(url, all_models=False, sources=None):
    """Pre-warm everything a watched URL implies (see targets_for_url), for each forecast source named in `sources`
    (None: every source the hot cache keeps, see source.hot_names). Air-quality series are the same in every
    source, so they are warmed once.
    Returns {status: count}."""
    from weather_radar.lib import source as forecast_sources
    names = list(sources) if sources is not None else forecast_sources.hot_names()
    counts = {}
    for kind, attr, lat, lon, dt in targets_for_url(url, all_models):
        for i, name in enumerate(names):
            if kind == "aqi" and i:
                continue
            try:
                status = warm(kind, attr, lat, lon, dt, name)
            except Exception:
                logger.warning("series pre-warm failed: %s %s %.4f,%.4f dt=%s source=%s",
                               kind, attr, lat, lon, dt, name, exc_info=True)
                status = "error"
            counts[status] = counts.get(status, 0) + 1
    if counts.get("built"):
        logger.warning("series pre-warm %s: %s", url.split("?")[0], counts)
    return counts
