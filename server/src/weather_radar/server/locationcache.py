"""Hot location pages: the forecast cached as a finished page, "now" filled in at request time.

A location page splits into two kinds of forecast:
  * FUTURE: the hours, the days, the notable weather, the charts. It changes when new data lands (and the days
    when the viewer's date does), so the builder makes it ahead of time: the page's HTML with that forecast
    embedded, one file per viewer time zone (the days are cut in the viewer's zone), plus the hourly series it
    was built from.
  * NOW: the conditions at this moment. It moves continuously, so it is read when the page is served, from the
    few hourly samples it needs (outlook.now_hours). Those are refreshed AHEAD of time by their own loop (cheap,
    a handful of records per element; see pointnow), which runs independently of the long future builds so a
    new hour or a new cycle is never stuck behind one.

Which points: every watched /location/ URL and every pin of every watched map (the pin's location button opens
exactly that page). A point's zones: its URL's tz= if any, WR_LOCATION_DEFAULT_TZ if set, and each zone a viewer
actually asks for (the page remembers the browser's zone in a cookie; see note_zone), up to a bound; and always
the server's own zone (server_zone), so a page is ready before the first viewer comes.

Serving (serve): read the zone's future file; take "now" from the now cache when it covers this moment, else
interpolate it from the future file's own hourly series (what "now" was built from before; it is never
computed while a request waits); fill it, the place name and the theme into the page. A file being rebuilt is
replaced atomically, so a request meanwhile gets the old one. With no file for the zone, the route serves the
page as before (it fetches its forecast) and notes the zone so the next visit is cached.

Staleness between builds: the page drops past hours, days and notable items when it draws; the builder rebuilds
a zone's file when its date rolls over at local midnight, and when any source has new data.
"""

import json
import logging
import math
import os
import threading
import time
from datetime import datetime
from urllib.parse import urlparse, parse_qs

from weather_radar.lib import locationstore

logger = logging.getLogger(__name__)

FUTURE_FORMAT = 2                     # bump when a future file's content changes for reasons other than data
                                      # (2: the page's top is rendered per request: the file keeps the outlook)
SLOT_NOW = "/*WR_SLOT_NOW*/null"      # (in the cached HTML: filled per request)
SLOT_NAME = "/*WR_SLOT_NAME*/null"
SLOT_TZ = "/*WR_SLOT_TZ*/null"
SLOT_THEME = "/*WR_SLOT_THEME*/null"
SLOTS_SSR = {"hero": "<!--WR_SLOT_HERO-->", "notable": "<!--WR_SLOT_NOTABLE-->", "daily": "<!--WR_SLOT_DAILY-->",
             "air_hidden": "<!--WR_SLOT_AIR_HIDDEN-->", "title_text": "<!--WR_SLOT_TITLE-->",
             "head_title": "<!--WR_SLOT_HEAD_TITLE-->"}
NOW_INTERVAL_SEC = float(os.environ.get("WR_LOCATION_NOW_INTERVAL_SEC", "30"))
KEEP_PAST_SEC = 2 * 3600              # hourly series kept in a future file from this long before it was built


def valid_zone(zone):
    """True for an IANA zone name this server knows (a cookie or URL could hold anything)."""
    if not zone or not isinstance(zone, str) or len(zone) > 64:
        return False
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo(zone)
        return True
    except Exception:
        return False


def server_zone():
    """The zone every hot point's page is made for before any viewer asks: WR_LOCATION_DEFAULT_TZ if set, else
    the server's own zone, as an IANA name: $TZ, else what /etc/localtime links to, else /etc/timezone, else UTC
    (a container with none of these runs in UTC)."""
    for zone in (os.environ.get("WR_LOCATION_DEFAULT_TZ", "").strip(), os.environ.get("TZ", "").strip().lstrip(":")):
        if valid_zone(zone):
            return zone
    try:
        target = os.path.realpath("/etc/localtime")
        if "zoneinfo" + os.sep in target:
            zone = target.split("zoneinfo" + os.sep, 1)[1]
            if valid_zone(zone):
                return zone
    except OSError:
        pass
    try:
        with open("/etc/timezone") as f:
            zone = f.read().strip()
        if valid_zone(zone):
            return zone
    except OSError:
        pass
    return "UTC"


# --- Which points are hot ------------------------------------------------------------------------------------

def hot_points(urls):
    """{(lat, lon): {zones its URL names}} for the watched URLs: each /location/ URL, each pin of each map."""
    out = {}

    def add(lat, lon, zone=None):
        if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
            return
        key = (round(lat, 6), round(lon, 6))
        zs = out.setdefault(key, set())
        if valid_zone(zone):
            zs.add(zone)

    for url in urls or ():
        try:
            parsed = urlparse(url)
            parts = [p for p in parsed.path.split("/") if p]
            q = parse_qs(parsed.query)
        except Exception:
            continue
        if parts == ["location"]:
            try:
                add(float(q["lat"][0]), float(q["lon"][0]), (q.get("tz") or [None])[0])
            except (KeyError, IndexError, ValueError):
                pass
        elif len(parts) >= 3 and parts[0] == "map" and parts[1] == "models":
            for item in (q.get("pins", [""])[0]).split(";"):
                f = item.split(",")
                try:
                    add(float(f[0]), float(f[1]))
                except (ValueError, IndexError):
                    continue
    return out


def _watched_urls():
    from weather_radar.lib import hotcache
    watched = hotcache.list_watched()
    return watched.get("urls", []) if isinstance(watched, dict) else []


# --- Signatures: when to rebuild -----------------------------------------------------------------------------

def _data_sig(source=None):
    """The data versions of every source the page reads (a new cycle anywhere changes it), in forecast source
    `source` (None: the default one)."""
    from weather_radar.server import pointseries
    return [pointseries._token(kind, attr, source) for kind, attr in pointseries.OUTLOOK_SOURCES.values()]


def _template_mtime():
    from weather_radar.server import app
    try:
        return max(os.path.getmtime(app.LOCATION_HTML), os.path.getmtime(app.CHART_JS))
    except OSError:
        return 0.0


def _future_sig(zone, now, data_sig):
    from weather_radar.lib import outlook
    tzinfo, _name = outlook.resolve_zone(zone)
    return json.dumps([FUTURE_FORMAT, data_sig, datetime.fromtimestamp(now, tzinfo).date().isoformat(),
                       _template_mtime()])


# --- The future files ----------------------------------------------------------------------------------------

def build_future(lat, lon, zone, series, now, sig, source=None):
    """One zone's future file (as a dict): the page with the forecast embedded and slots for what each request
    fills in, and the hourly series "now" falls back to."""
    from weather_radar.lib import outlook
    from weather_radar.server import app, pointseries
    out = outlook.build(series, lat, lon, now, zone)
    embedded = '{"outlook":%s,"now":%s}' % (app.script_json(out), SLOT_NOW)
    html = app.location_page(lat, lon, SLOT_NAME, SLOT_TZ, SLOT_THEME, embedded, ssr=SLOTS_SSR, source=source)
    keep = now - KEEP_PAST_SEC
    hourly = {k: [[t, v] for t, v in pts if t >= keep] for k, pts in series.items() if k in pointseries.OUTLOOK_SOURCES}
    return {"sig": sig, "built": int(now), "zone": zone, "html": html, "series": hourly, "outlook": out,
            "present": sorted(k for k, pts in series.items() if pts and k in pointseries.OUTLOOK_SOURCES)}


def _source_names(sources=None):
    """The forecast sources a hot point is kept for (None: every one the hot cache keeps: the active one, and with
    the admin's "keep all sources hot" every other)."""
    from weather_radar.lib import source as forecast_sources
    return list(sources) if sources is not None else forecast_sources.hot_names()


def refresh_future(points, now=None, series_for=None, sources=None, keep=None):
    """Make sure every hot point's future files are current (see the module docstring), in each forecast source of
    `sources`, and stop keeping points that are no longer hot. A point's files in a source of `keep` (default:
    `sources`) are kept even when this call doesn't build that source. Returns {"built": n, "fresh": n,
    "dropped": n}."""
    from weather_radar.server import pointseries
    now = time.time() if now is None else now
    counts = {"built": 0, "fresh": 0, "dropped": 0}
    built = _source_names(sources)
    wanted = {os.path.realpath(locationstore.dir_for(lat, lon, source=name))
              for name in (list(keep) if keep is not None else built) for (lat, lon) in points}
    for name in built:
        fetch = series_for or (lambda la, lo, name=name: pointseries.outlook_series(la, lo, source=name))
        data_sig = _data_sig(name)
        for (lat, lon), url_zones in points.items():
            d = locationstore.dir_for(lat, lon, source=name)
            wanted.add(os.path.realpath(d))
            locationstore.keep_zone(d, None, create=True)
            for z in sorted(url_zones | {server_zone()}):
                locationstore.keep_zone(d, z, create=True)
            series = None
            for zone in locationstore.zones(d):
                path = locationstore.future_path(d, zone)
                sig = _future_sig(zone, now, data_sig)
                cur = locationstore.read_json(path)
                if cur is not None and cur.get("sig") == sig:
                    counts["fresh"] += 1
                    continue
                try:
                    if series is None:
                        series = fetch(lat, lon)
                    locationstore.write(path, json.dumps(build_future(lat, lon, zone, series, now, sig, name)))
                    counts["built"] += 1
                except Exception:
                    logger.warning("location page build failed for %s,%s (%s, %s)", lat, lon, zone, name,
                                   exc_info=True)
    for d in locationstore.hot_dirs():
        if os.path.realpath(d) not in wanted:
            locationstore.forget(d)
            counts["dropped"] += 1
    if counts["built"] or counts["dropped"]:
        logger.warning("location pages: %s", counts)
    return counts


# --- The now cache -------------------------------------------------------------------------------------------

def now_cover(now):
    """(lo, hi): the hours a now cache holds, enough for this hour AND the next (so it is ready before it's due)."""
    h = int(now // 3600) * 3600
    return h - 3600, h + 3 * 3600


def _covers(entry, now):
    from weather_radar.lib import outlook
    lo, hi = outlook.now_hours(now)
    return isinstance(entry, dict) and entry.get("lo", math.inf) <= lo and entry.get("hi", -math.inf) >= hi


def refresh_now(points, now=None, samples_for=None, sources=None):
    """Refresh each hot point's now cache (in each forecast source) when it won't cover the NEXT hour, or a data
    source has new data. Returns the number refreshed."""
    from weather_radar.server import pointnow
    now = time.time() if now is None else now
    done = 0
    for name in _source_names(sources):
        samples = samples_for or (lambda lat, lon, when, hours, name=name:
                                  pointnow.now_samples(lat, lon, when, hours=hours, current_only=True, source=name))
        data_sig = _data_sig(name)
        for lat, lon in points:
            d = locationstore.dir_for(lat, lon, source=name)
            cur = locationstore.read_json(locationstore.now_path(d))
            if cur is not None and cur.get("sig") == data_sig and _covers(cur, now) and _covers(cur, now + 3600):
                continue
            try:
                locationstore.keep_zone(d, None, create=True)
                lo, hi = now_cover(now)
                series, present, how = samples(lat, lon, now, (lo, hi))
                locationstore.write(locationstore.now_path(d), json.dumps(
                    {"lo": lo, "hi": hi, "sig": data_sig, "built": int(now), "series": series,
                     "present": sorted(present), "sources": how}))
                done += 1
            except Exception:
                logger.warning("location now refresh failed for %s,%s (%s)", lat, lon, name, exc_info=True)
    return done


_now_thread = None
_now_lock = threading.Lock()


def _now_loop():
    while True:
        try:
            refresh_now(list(hot_points(_watched_urls())))
        except Exception:
            logger.warning("location now loop: pass failed; continuing", exc_info=True)
        time.sleep(max(1.0, NOW_INTERVAL_SEC))


def start_now_loop():
    """Start the loop that keeps hot points' "now" ahead of the clock (idempotent; the builder's process)."""
    global _now_thread
    with _now_lock:
        if _now_thread is not None and _now_thread.is_alive():
            return
        _now_thread = threading.Thread(target=_now_loop, name="location-now", daemon=True)
        _now_thread.start()


# --- Serving ----------------------------------------------------------------------------------------------

def now_for(lat, lon, zone, now, future=None, source=None):
    """The "now" view (outlook.build_now's) for a hot point: from the now cache when it covers this moment, else
    interpolated from the future file's hourly series. None when the point has neither."""
    from weather_radar.lib import outlook
    d = locationstore.dir_for(lat, lon, source=source)
    src, origin = locationstore.read_json(locationstore.now_path(d)), "now-cache"
    if not _covers(src, now):
        src = future if future is not None else locationstore.read_json(locationstore.future_path(d, zone))
        origin = "future-cache"
    if not isinstance(src, dict) or "series" not in src:
        return None
    lo, hi = outlook.now_hours(now)
    samples = {k: [(t, v) for t, v in pts if lo <= t <= hi] for k, pts in src["series"].items()}
    out = outlook.build_now(samples, lat, lon, now, zone, set(src.get("present", ())))
    out["meta"]["from"] = origin
    return out


def serve(lat, lon, zone, name=None, tz_param=None, theme="auto", now=None, source=None):
    """The cached page for a hot point in `zone`, "now" and the request's own bits filled in; None when there
    isn't one (the caller serves the uncached page)."""
    from weather_radar.server import app
    if not valid_zone(zone):
        return None
    d = locationstore.dir_for(lat, lon, source=source)
    future = locationstore.read_json(locationstore.future_path(d, zone))
    if not isinstance(future, dict) or not isinstance(future.get("html"), str):
        return None
    now = time.time() if now is None else now
    view = now_for(lat, lon, zone, now, future, source)
    html_out = future["html"]
    if isinstance(future.get("outlook"), dict):
        # The page's top, rendered as the page would draw it now (see locationssr), so it's in the first paint.
        from html import escape
        from weather_radar.server import locationssr
        data = dict(future["outlook"])
        if view is not None:
            data["now"], data["air"] = view["now"], view["air"]
        parts = locationssr.render(data, zone, now)
        titled = name or ""
        fills = {"hero": parts["hero"], "notable": parts["notable"], "daily": parts["daily"],
                 "air_hidden": " hidden" if parts["air_hidden"] else "",
                 "title_text": escape(titled or "Location overview"),
                 "head_title": escape((titled + " — " if titled else "") + "Location overview")}
        for key, slot in SLOTS_SSR.items():
            html_out = html_out.replace(slot, fills[key])
    return (html_out.replace(SLOT_NOW, app.script_json(view))
            .replace(SLOT_NAME, app.script_json(name or ""))
            .replace(SLOT_TZ, app.script_json(tz_param or ""))
            .replace(SLOT_THEME, app.script_json(theme if theme in ("light", "dark") else "auto")))


def _cached_future(lat, lon, zone, source=None):
    """(zone, future file) of a hot point's cached page: in `zone` if one is kept for it, else in the server's
    zone (always built for a hot point). (None, None) when there is neither."""
    d = locationstore.dir_for(lat, lon, source=source)
    for z in (zone, server_zone()):
        if not valid_zone(z):
            continue
        future = locationstore.read_json(locationstore.future_path(d, z))
        if isinstance(future, dict) and isinstance(future.get("html"), str):
            return z, future
    return None, None


def serve_cached_only(lat, lon, zone, name=None, tz_param=None, theme="auto", now=None, source=None):
    """serve() for a request that may not cause any building (a pinned token's): the page in `zone` if it is
    cached, else in the server's zone. Never notes a new zone. None when the point has no cached page."""
    z, _future = _cached_future(lat, lon, zone, source)
    return None if z is None else serve(lat, lon, z, name, tz_param, theme, now, source)


def cached_outlook(lat, lon, zone, now=None, source=None):
    """/api/models/outlook from a hot point's cached page (never computed): its future file's outlook, in `zone`
    if kept else the server's zone, with "now" from the now cache (see now_for). None when there's no page."""
    z, future = _cached_future(lat, lon, zone, source)
    if z is None or not isinstance(future.get("outlook"), dict):
        return None
    now = time.time() if now is None else now
    out = dict(future["outlook"])
    view = now_for(lat, lon, z, now, future, source)
    if view is not None:
        out["now"], out["air"] = view["now"], view["air"]
    return out


def cached_now(lat, lon, zone, now=None, source=None):
    """/api/models/now for a hot point from its caches only (see now_for). None when it has none."""
    z, future = _cached_future(lat, lon, zone, source)
    if z is None:
        return None
    return now_for(lat, lon, z, time.time() if now is None else now, future, source)


def note_zone(lat, lon, zone, source=None):
    """A viewer at a hot point uses `zone`: keep its page for that zone from now on. Does nothing for a point
    that isn't hot, a zone already kept or not a real one."""
    if not valid_zone(zone):
        return
    d = locationstore.dir_for(lat, lon, source=source)
    if locationstore.is_hot(d) and zone not in locationstore.zones(d):
        try:
            locationstore.keep_zone(d, zone)
        except Exception:
            logger.warning("could not note zone %s for %s,%s", zone, lat, lon, exc_info=True)
