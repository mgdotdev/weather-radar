"""On-disk store for the hot location pages (see server/locationcache.py for what goes in them and when).

One directory per hot point, under LOCATION_ROOT::

    <root>/<point key>/zones.json            the viewer time zones a page is kept for (["America/Boise", ...])
    <root>/<point key>/future-<zone key>.json one per zone: the page's HTML with the forecast embedded, and the
                                              hourly series it was built from (for "now" when now.json can't say)
    <root>/<point key>/now.json               the few hourly samples "now" is read from, refreshed ahead of time

The directory existing is what makes a point "hot": the builder creates it (and removes it when the point stops
being watched); a request only ever ADDS a zone to an existing one, so nobody can make the server cache pages
for arbitrary places by asking for them.

Every write is atomic (a temp file renamed over the old one), so a reader always gets a whole file: the old one
until the new one is complete. Like every other cache file, writes are made by the cache-writer process
(cachewriter.write_location_file and friends); a caller only writes inline when the writer can't be reached.

Standard library only.
"""

import hashlib
import json
import logging
import os
import shutil
import threading

logger = logging.getLogger(__name__)

CACHE_ROOT = os.environ.get("CACHE_DIR", "/tmp")
LOCATION_ROOT = os.path.join(CACHE_ROOT, "weather-radar-location")
ZONES = "zones.json"
NOW = "now.json"
MAX_ZONES = int(os.environ.get("WR_LOCATION_MAX_ZONES", "8"))     # (zones are added by requests: bound them)

_ZONES_LOCK = threading.Lock()


def point_key(lat, lon, tag=""):
    """The directory name for a point: its coordinates to 6 decimals (as the map's location links write them), and
    for a forecast source other than the NBM that source's cache tag (each source has its own page for a point)."""
    sig = "%.6f,%.6f" % (round(float(lat), 6), round(float(lon), 6))
    if tag:
        sig += "|s:" + tag
    return hashlib.sha256(sig.encode()).hexdigest()[:20]


def dir_for(lat, lon, root=None, source=None):
    """The directory of a hot point's files in forecast source `source` (None: the default source)."""
    from . import source as forecast_sources
    return os.path.join(root or LOCATION_ROOT, point_key(lat, lon, forecast_sources.tag_for(source)))


def future_path(dirpath, zone):
    return os.path.join(dirpath, "future-%s.json" % hashlib.sha256(str(zone).encode()).hexdigest()[:16])


def now_path(dirpath):
    return os.path.join(dirpath, NOW)


def read_json(path):
    """The parsed file, or None if it is missing or unreadable."""
    try:
        with open(path, "rb") as f:
            return json.loads(f.read().decode("utf-8"))
    except (OSError, ValueError):
        return None


def zones(dirpath):
    """The zones kept for a hot point ([] if none, or not hot)."""
    z = read_json(os.path.join(dirpath, ZONES))
    return [x for x in z if isinstance(x, str)] if isinstance(z, list) else []


def is_hot(dirpath):
    return os.path.isdir(dirpath)


def _inside(path, root=None):
    root = os.path.realpath(root or LOCATION_ROOT)
    return os.path.realpath(path).startswith(root + os.sep)


def _atomic(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.%d.%d.tmp" % (path, os.getpid(), threading.get_ident())
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


# --- The writes (what the cache-writer process runs) ---------------------------------------------------------

def save(path, data):
    """Write one file of a hot point atomically. Refuses a path outside the root, and a point that isn't hot
    (its directory was removed: the point stopped being watched while this was being built). Returns "ok",
    "not-hot" or "error"."""
    if not _inside(path):
        return "error"
    if not is_hot(os.path.dirname(path)):
        return "not-hot"
    try:
        _atomic(path, data if isinstance(data, bytes) else data.encode("utf-8"))
        return "ok"
    except OSError:
        logger.warning("location store: could not write %s", path, exc_info=True)
        return "error"


def add_zone(dirpath, zone, create=False):
    """Keep pages for `zone` at this point. `create` (the builder only) makes the point hot first. Returns
    "ok" (added), "dup" (already there), "full" (MAX_ZONES reached), "not-hot" or "error"."""
    if not _inside(os.path.join(dirpath, ZONES)):
        return "error"
    with _ZONES_LOCK:
        if not is_hot(dirpath):
            if not create:
                return "not-hot"
            os.makedirs(dirpath, exist_ok=True)
        have = zones(dirpath)
        if zone is None:
            if not os.path.exists(os.path.join(dirpath, ZONES)):
                _atomic(os.path.join(dirpath, ZONES), b"[]")
            return "ok"
        if zone in have:
            return "dup"
        if len(have) >= MAX_ZONES:
            return "full"
        try:
            _atomic(os.path.join(dirpath, ZONES), json.dumps(have + [zone]).encode("utf-8"))
            return "ok"
        except OSError:
            return "error"


def drop(dirpath):
    """Stop keeping a point hot: remove its directory. Returns "ok" or "error"."""
    if not _inside(os.path.join(dirpath, ZONES)):
        return "error"
    with _ZONES_LOCK:
        shutil.rmtree(dirpath, ignore_errors=True)
    return "ok"


def hot_dirs(root=None):
    """Every hot point's directory."""
    root = root or LOCATION_ROOT
    try:
        return [os.path.join(root, n) for n in os.listdir(root) if os.path.isdir(os.path.join(root, n))]
    except OSError:
        return []


# --- Client side: through the writer, inline when it can't be reached ---------------------------------------

def _through_writer(name, inline, *args):
    try:
        from . import cachewriter
        return getattr(cachewriter, name)(*args)
    except Exception as e:                       # (WriterUnavailable, or a writer from before these existed)
        from . import cachewriter
        if not isinstance(e, cachewriter.WriterUnavailable):
            logger.warning("location store: writer call %s failed; writing inline", name, exc_info=True)
        return inline(*args)


def write(path, data):
    return _through_writer("write_location_file", save, path, data)


def keep_zone(dirpath, zone, create=False):
    return _through_writer("add_location_zone", add_zone, dirpath, zone, create)


def forget(dirpath):
    return _through_writer("drop_location", drop, dirpath)
