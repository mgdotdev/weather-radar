"""What a token PINNED to a hot-cache URL may reach.

A pinned token (lib/auth.generate_token(hotcache_url=...)) is for one watched URL: opening that URL (a map,
a location or a graph) with `&token=...` works, and so does everything the page then asks for, because the
hot cache has all of it ready. Nothing else does: no other area, no other point, no search, no generic
point summary, no adding to the hot cache. The access-control middleware (__main__) asks `check`.

What the watched URL covers:
  * a MAP: its page and /map/models/{m}/config for its model (every model of the legend's dropdown when the
    URL is kept hot for every model), and the data endpoints (prefetch, range, series stream, aqi range and
    stream) for exactly its AREA (lat, lon, width, height) and those models. The map is LOCKED to that area:
    "Center map here", "Capture area" and "Draw observed area" ask for another area, so their data requests
    are refused (panning and zooming alone ask for nothing: the area's field is already in the page).
  * each POINT the URL makes hot (a location URL's point, every pin of a map; see locationcache.hot_points):
    the location page, the forecast page, the graph page, and the point's outlook, now and series.
  * a GRAPH URL's point: the graph page, and the point's series.

Only GET and HEAD. A pinned token also stops working the moment its URL leaves the watch list.

CACHE ONLY: a pinned token never makes the server compute anything. The middleware marks its requests
(`mark_cache_only`), and every endpoint it can reach then answers only from what the hot cache has already
built (the map's bundle, the point-series cache, the location pages and their "now" cache), or with a 503
`not_computed` (`not_computed()`). Nothing it asks for is fitted, parsed, downloaded or queued for building.

Standard library plus the app's own catalog/watch list (imported when used).
"""

import logging
import math
import threading
import time
from urllib.parse import urlsplit, parse_qs

logger = logging.getLogger(__name__)

# Tolerance when comparing the coordinates a page asks for with the watched URL's: the app writes them with
# toFixed(6) / toFixed(2), so a value that went through the page's URL and back can differ in the last digit.
POINT_TOL = 1.5e-6
AREA_TOL = {"lat": 1.5e-6, "lon": 1.5e-6, "width": 0.011, "height": 0.011}

# The watch list is read from the cache-writer process; the many requests of one page view share one read.
WATCH_TTL_SEC = 5.0
WATCH_STALE_SEC = 60.0          # while the writer can't be reached, the last read is trusted this long

_watch_lock = threading.Lock()
_watch = {"at": 0.0, "urls": None, "every": frozenset()}


# --- Cache-only requests -----------------------------------------------------------------------------------

CACHE_ONLY_KEY = "wr_cache_only"      # set in the ASGI scope of a pinned token's request


def mark_cache_only(request):
    request.scope[CACHE_ONLY_KEY] = True


def cache_only(request):
    """True for a request that must be answered from what is already computed (a pinned token's)."""
    try:
        return bool(request is not None and request.scope.get(CACHE_ONLY_KEY))
    except Exception:
        return False


NOT_COMPUTED_DETAIL = "not computed yet: this link only shows what the hot cache has already built"


def not_computed():
    """The answer to a cache-only request for something the hot cache doesn't hold."""
    from fastapi.responses import JSONResponse
    return JSONResponse({"error": "not_computed", "detail": NOT_COMPUTED_DETAIL}, status_code=503,
                        headers={"Retry-After": "60"})


# --- The watch list, briefly cached -------------------------------------------------------------------------

def watch_state(now=None):
    """(urls, every): the watched URLs, and those kept hot for every model. None when it can't be known (the
    writer is unreachable and there is no recent read), which callers treat as "nothing is watched"."""
    now = time.time() if now is None else now
    with _watch_lock:
        if _watch["urls"] is not None and now - _watch["at"] < WATCH_TTL_SEC:
            return _watch["urls"], _watch["every"]
    try:
        from weather_radar.lib import hotcache
        watched = hotcache.list_watched()
        if not isinstance(watched, dict):
            raise ValueError("unexpected watch list")
        urls = frozenset(watched.get("urls") or ())
        every = frozenset(watched.get("all_models") or ())
    except Exception:
        with _watch_lock:
            if _watch["urls"] is not None and now - _watch["at"] < WATCH_STALE_SEC:
                return _watch["urls"], _watch["every"]
        logger.warning("scope: the watch list is unavailable; pinned tokens are refused", exc_info=True)
        return None
    with _watch_lock:
        _watch.update(at=now, urls=urls, every=every)
    return urls, every


def forget_watch_state():
    """Drop the cached watch list (the next check reads it again)."""
    with _watch_lock:
        _watch.update(at=0.0, urls=None, every=frozenset())


# --- Reading a watched URL ----------------------------------------------------------------------------------

def _num(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _first(q, name):
    """One query value from a dict of lists (parse_qs) or any mapping with .get of a plain value."""
    v = q.get(name)
    if isinstance(v, (list, tuple)):
        return v[0] if v else None
    return v


def describe(url):
    """What kind of URL a watched one is: {"type": "map"|"location"|"graph", ...}, or None when a token can't
    be pinned to it. A map has "model" (the dropdown key) and "area" (lat, lon, width, height, the page's
    defaults filled in) and "pins"; a location has "point"; a graph has "point"."""
    from weather_radar.server import app
    try:
        parsed = urlsplit(url)
        parts = [p for p in parsed.path.split("/") if p]
        q = parse_qs(parsed.query)
    except Exception:
        return None
    lat, lon = _num(_first(q, "lat")), _num(_first(q, "lon"))
    if lat is None or lon is None:
        return None
    if len(parts) == 3 and parts[:2] == ["map", "models"]:
        width = _num(_first(q, "width"))
        height = _num(_first(q, "height"))
        return {"type": "map", "model": parts[2],
                "area": {"lat": lat, "lon": lon,
                         "width": app._DEFAULT_WIDTH if width is None else width,
                         "height": app._DEFAULT_HEIGHT if height is None else height}}
    if parts == ["location"]:
        return {"type": "location", "point": (lat, lon)}
    if parts == ["graph"]:
        return {"type": "graph", "point": (lat, lon)}
    return None


def supported(url):
    """True if a token can be pinned to this watched URL."""
    return describe(url) is not None


def _model_pairs(desc, every):
    """({dropdown keys the map may show}, {(attribute, kind)} the data endpoints may be asked for)."""
    from weather_radar.server import app
    keys, pairs = {desc["model"]}, set()
    own = app._profile(desc["model"])
    if own is not None:
        pairs.add((own["attribute"], own["kind"]))
    if every:
        for key, (kind, _label, attribute) in app.MODEL_CATALOG.items():
            keys.add(key)
            pairs.add((attribute, kind))
    return keys, pairs


def _points(url, desc):
    """(hot, graph): the points whose location/forecast pages and outlook are hot, and those whose graph page
    and series are (the hot ones, and a graph URL's own)."""
    from weather_radar.server import locationcache
    hot = list(locationcache.hot_points([url]))
    graph = list(hot)
    if desc["type"] == "graph":
        graph.append(desc["point"])
    return hot, graph


def _at(q, points):
    lat, lon = _num(_first(q, "lat")), _num(_first(q, "lon"))
    if lat is None or lon is None:
        return False
    return any(abs(lat - a) <= POINT_TOL and abs(lon - b) <= POINT_TOL for a, b in points)


def _in_area(q, area, defaults=False):
    """True if the request's lat, lon, width and height are the watched map's. `defaults`: a missing width or
    height is the page's own default (the map page); otherwise all four must be given (the data endpoints)."""
    from weather_radar.server import app
    got = {"lat": _num(_first(q, "lat")), "lon": _num(_first(q, "lon")),
           "width": _num(_first(q, "width")), "height": _num(_first(q, "height"))}
    if defaults:
        if got["width"] is None:
            got["width"] = app._DEFAULT_WIDTH
        if got["height"] is None:
            got["height"] = app._DEFAULT_HEIGHT
    return all(got[k] is not None and abs(got[k] - area[k]) <= AREA_TOL[k] for k in AREA_TOL)


# --- The decision ------------------------------------------------------------------------------------------

def allows(url, every, method, path, query):
    """May a token pinned to watched `url` (kept hot for every model if `every`) make this request?
    `query` is a mapping of the request's query parameters (name -> value, or name -> [values])."""
    if method not in ("GET", "HEAD"):
        return False
    desc = describe(url)
    if desc is None:
        return False
    parts = [p for p in path.split("/") if p]
    if not parts:
        return False
    hot, graph = _points(url, desc)

    # Pages and data of a point.
    if parts in (["location"], ["forecast"]):
        return _at(query, hot)
    if parts == ["graph"]:
        return _at(query, graph)
    if parts[:2] == ["api", "models"]:
        rest = parts[2:]
        if rest in (["outlook"], ["now"]):
            return _at(query, hot)
        if len(rest) == 3 and rest[1] == "params":                       # /{kind}/params/{param}
            return _at(query, graph)
        if len(rest) == 4 and rest[1] == "params" and rest[3] == "minutes":
            return _at(query, graph)

    # A map's own page and data.
    if desc["type"] != "map":
        return False
    keys, pairs = _model_pairs(desc, every)
    area = desc["area"]
    if parts[:2] == ["map", "models"]:
        if len(parts) == 3:
            return parts[2] in keys and _in_area(query, area, defaults=True)
        if len(parts) == 4 and parts[3] == "config":
            return parts[2] in keys
        return False
    if parts[:2] == ["api", "models"]:
        rest = parts[2:]
        if rest == ["prefetch", "stream"]:
            model = _first(query, "model")
            kind = _first(query, "kind") or "accumulation"
            return model is not None and (model, kind) in pairs and _in_area(query, area)
        if len(rest) == 2 and rest[0] == "aqi" and rest[1] in ("range", "stream"):
            return (_first(query, "pollutant") or "pm25", "aqi") in pairs and _in_area(query, area)
        if len(rest) >= 3 and rest[1] == "type" and rest[2:] in (["range"], ["series", "stream"]):
            kind = _first(query, "kind") or "accumulation"
            return (rest[0], kind) in pairs and _in_area(query, area)
    return False


def request_is_pinned(request):
    """True if the request carries an access token pinned to a hot-cache URL as ?token= (the only way the
    middleware accepts one). The map page uses it to lock itself (no panning, zooming or area/pin edits):
    everything that would need is refused by `allows` anyway."""
    from weather_radar.lib import auth
    try:
        supplied = request.query_params.get("token")
        entry = auth.lookup_access_token(supplied)
        return entry is not None and auth.token_scope(entry) is not None
    except Exception:
        return False


def check(scope_url, method, path, query):
    """The middleware's question for a pinned token: is its URL still watched, and does it cover this request?"""
    state = watch_state()
    if state is None:
        return False
    urls, every = state
    if scope_url not in urls:
        return False
    try:
        return allows(scope_url, scope_url in every, method, path, query)
    except Exception:
        logger.warning("scope: could not decide %s for %s", path, scope_url, exc_info=True)
        return False
