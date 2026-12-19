"""NBM (National Blend of Models) GRIB2 weather source — the app's weather data.

For an area it produces fitted artifacts: a per-lattice-point CubicSpline over
time plus the (start,end,center,f,units,expiry) tuple, so the endpoints, bundle
builder, and client consume it through one small contract (see models.nbm_model).

WHY NBM:
  * NBM is NOAA's operational statistical blend (~30 models) on a national
    ~2.5km CONUS grid — the authoritative gridded forecast.
  * It carries snowfall/precipitation (ASNOW/APCP) out to ~f264 (11 days).

DISTRIBUTION:
  * NBM publishes one file PER FORECAST HOUR holding ALL elements. So "one
    element across time" means touching MANY hourly files. We avoid downloading
    the ~100MB master per hour by using the published `.idx` sidecar + an HTTP
    Range request to pull ONLY the one element's GRIB record (~0.5MB). Fetched
    once nationally and cached/shared across all areas/clients, like the NAQFC
    cache.

PIPELINE:
  1. Resolve the latest available cycle (12/06/00/18 UTC) on the AWS public
     bucket. For each forecast hour in FORECAST_HOURS, fetch that hour's `.idx`,
     locate the DETERMINISTIC record for the element (empty trailing field — no
     `prob`/`% level`), and HTTP-Range fetch just that record to disk.
  2. Parse each single-message record with eccodes; build a grid index ONCE
     (constant across hours) for bulk nearest sampling. The index projects
     lat/lon with pyproj and computes the cell by arithmetic (O(1), no per-cell
     arrays; see lib.gridindex), falling back to a cKDTree over the grid's
     lat/lon only if the projection can't be validated.
  3. For an area, nearest-sample every lattice point across all fetched hours,
     fit a per-point CubicSpline over (epoch -> value), convert native GRIB
     units to display units. Accumulation elements (ASNOW/APCP) are per-interval
     amounts -> the accumulate=True path integrates a cumulative monotone total.

FRESHNESS: NBM runs hourly; AWS objects carry no usable Expires for our stat
check, so we use a TTL from file mtime.
"""

import os
import re
import time
import logging
import threading
from datetime import datetime, timezone, timedelta

from . import decoded

logger = logging.getLogger(__name__)

# Public, keyless NBM GRIB2 on AWS Open Data. {day}=YYYYMMDD, {cc}=cycle.
NBM_BASE = os.environ.get(
    "NBM_BASE_URL",
    "https://noaa-nbm-grib2-pds.s3.amazonaws.com",
)
NBM_REGION = os.environ.get("NBM_REGION", "co")   # co=CONUS, ak, hi, pr, gu, oc
CACHE_ROOT = os.environ.get("CACHE_DIR", "/tmp")
NBM_DIR = os.path.join(CACHE_ROOT, "weather-radar-nbm")


def _nbm_user_agent():
    """UA for NBM fetches (AWS NOMADS). AWS doesn't require one, but we keep
    parity with the NWS fetches and let NBM_USER_AGENT override; otherwise fall
    back to the shared NOAA UA (WR_CONTACT_EMAIL etc.), so one contact config
    covers every upstream."""
    override = os.environ.get("NBM_USER_AGENT")
    if override and override.strip():
        return override.strip()
    from .connection import noaa_user_agent
    return noaa_user_agent(warn=False)

# NBM runs every hour; each reaches about as far as the 00/06/12/18 UTC run before it (05Z stops at f259, i.e. 00Z +
# 264 h). Try newest first, fall back. A newer, shorter run is carried on by an older one that reaches further (see
# forecast_plan), so every forecast hour comes from the latest data there is for it.
CYCLES = tuple("%02d" % h for h in range(23, -1, -1))

# TTL freshness (seconds): a record file younger than this is fresh.
NBM_TTL_SECONDS = int(os.environ.get("NBM_TTL_SECONDS", "3600"))
# Negative-cache window for a (cycle, hour, element) that 404s / has no record.
NBM_MISS_TTL_SECONDS = int(os.environ.get("NBM_MISS_TTL_SECONDS", "3600"))

# Forecast hours to sample. We take EVERY forecast hour NBM publishes for the
# cycle (discovered from the bucket listing; see _published_hours), so each
# point's temporal spline gets as many knots as the product offers:
#  * instantaneous (TMP, WIND, ...): every published hour. For NBM v5 CONUS
#    that's hourly f1..f48, 3-hourly to f192, 6-hourly to f264 (108 hours).
#  * accumulation (ASNOW, APCP): the finest gap-free tiling of the published
#    blocks — 1-HOUR blocks through the leading hourly run (f1..f48), then
#    6-HOUR blocks (48-54, 54-60, ...) out to the last hour. Only 6-hour blocks
#    tile past f48 (the 3-hourly files carry either no block or an isolated
#    1-hour one that can't be summed), so this is the most knots a correct
#    cumulative total can have (verified against the .idx).
# Elements published at fewer hours (e.g. VIS stops at f78) simply miss the
# rest; a per-hour miss is negative-cached and skipped.

# Fallback schedule (verified NBM v5 CONUS) for when the listing is
# unavailable: hourly to f48, 3-hourly to f192, 6-hourly to f264.
_DEFAULT_HOURS = (list(range(1, 49)) + list(range(51, 193, 3))
                  + list(range(198, 265, 6)))

# Default accumulation tiling boundary (end of the hourly run) and the block
# length used past it. The live boundary is derived from the published hours.
ACCUM_HOURLY_MAX = 48
ACCUM_CADENCE = 6                            # hours per block past the hourly run


def _instant_hours(hours=None):
    """Instantaneous schedule: every published forecast hour."""
    return sorted(set(_DEFAULT_HOURS if hours is None else hours))


def _accum_schedule(hours=None):
    """[(fhour, block_hours)] tiling [0, H] contiguously with the finest
    accumulation blocks available: 1-hour blocks while the published hours run
    hourly from f1, then ACCUM_CADENCE-hour blocks while those end on a
    published hour. Stops at the first gap so blocks never overlap or skip."""
    hset = set(_DEFAULT_HOURS if hours is None else hours)
    out = []
    t = 0
    while (t + 1) in hset:
        out.append((t + 1, 1))
        t += 1
    while (t + ACCUM_CADENCE) in hset:
        out.append((t + ACCUM_CADENCE, ACCUM_CADENCE))
        t += ACCUM_CADENCE
    return out


def _accum_hours(hours=None):
    return [fh for fh, _ in _accum_schedule(hours)]


def _accum_interval_for(fhour, hours=None):
    """The accumulation block LENGTH (hours) to request for an accum fhour in
    the schedule derived from `hours` (default: the fallback schedule)."""
    for fh, length in _accum_schedule(hours):
        if fh == fhour:
            return length
    return ACCUM_CADENCE


def _forecast_hours(accumulate, hours=None):
    return _accum_hours(hours) if accumulate else _instant_hours(hours)


# Back-compat: default (instantaneous) schedule. Tests may override.
FORECAST_HOURS = _instant_hours()

# GRIB fill / no-data sentinel handling: NBM uses a bitmap; eccodes returns the
# GRIB missingValue (9999) for masked cells: exactly that value is "no data"
# (see interp.usable; real values can be larger: visibility runs to ~16,000 m).
_FILL = 9999.0


# What an element's series and bundles hold changed for reasons other than new data: older cache entries are
# keyed differently so they are never served (seriescache.path_for, the bundle key). Only listed elements move.
#   visibility 2: values above 9999 m are data, not fill (before, nearly every clear hour was dropped)
CONTENT_VERSIONS = {"visibility": 2}


def content_version(attribute):
    """The CONTENT_VERSIONS entry for `attribute` (1 when unlisted)."""
    return CONTENT_VERSIONS.get(attribute, 1)


# --- Element mapping --------------------------------------------------------
# Maps the app's kebab-case attribute -> how to find/read it from NBM:
#   var    : GRIB shortName token in the .idx 4th field (e.g. "TMP").
#   level  : the .idx 5th field (level/layer) to disambiguate (e.g. TMP exists
#            at both "surface" and "2 m above ground").
#   units  : app DISPLAY unit string (what the legend shows), AFTER convert().
#   convert: native-GRIB-value -> display-value (identity if None).
#   nonneg : clamp predictions to >= 0.
#   accum  : True for per-interval accumulation elements (ASNOW/APCP), matched
#            by "acc fcst" records; the ensemble integrates a cumulative total.
# Native units VERIFIED/assumed from NBM GRIB docs: TMP/DPT/APTMP=K, RH/TCDC=%,
# WIND/GUST=m/s, WDIR=deg, VIS=m, APCP=kg/m^2(==mm), ASNOW=m.
_K_TO_F = lambda k: (float(k) - 273.15) * 9.0 / 5.0 + 32.0
_MS_TO_MPH = lambda v: float(v) * 2.2369362920544
_MM_TO_IN = lambda v: float(v) / 25.4
_M_TO_IN = lambda v: float(v) * 39.3700787
_M_TO_MI = lambda v: float(v) / 1609.344

ELEMENTS = {
    "temperature":                  {"var": "TMP",   "level": "2 m above ground", "units": "degF",    "convert": _K_TO_F,    "nonneg": False, "accum": False},
    "dewpoint":                     {"var": "DPT",   "level": "2 m above ground", "units": "degF",    "convert": _K_TO_F,    "nonneg": False, "accum": False},
    "apparent-temperature":         {"var": "APTMP", "level": "2 m above ground", "units": "degF",    "convert": _K_TO_F,    "nonneg": False, "accum": False},
    "relative-humidity":            {"var": "RH",    "level": "2 m above ground", "units": "percent", "convert": None,       "nonneg": True,  "accum": False},
    "sky-cover":                    {"var": "TCDC",  "level": "surface",          "units": "percent", "convert": None,       "nonneg": True,  "accum": False},
    "wind-speed":                   {"var": "WIND",  "level": "10 m above ground","units": "mph",     "convert": _MS_TO_MPH, "nonneg": True,  "accum": False},
    "wind-gust":                    {"var": "GUST",  "level": "10 m above ground","units": "mph",     "convert": _MS_TO_MPH, "nonneg": True,  "accum": False},
    "wind-direction":               {"var": "WDIR",  "level": "10 m above ground","units": "degrees", "convert": None,       "nonneg": True,  "accum": False},
    "visibility":                   {"var": "VIS",   "level": "surface",          "units": "mi",      "convert": _M_TO_MI,   "nonneg": True,  "accum": False},
    "quantitative-precipitation":   {"var": "APCP",  "level": "surface",          "units": "in",      "convert": _MM_TO_IN,  "nonneg": True,  "accum": True},
    "snowfall-amount":              {"var": "ASNOW", "level": "surface",          "units": "in",      "convert": _M_TO_IN,   "nonneg": True,  "accum": True},
    # The wind as EAST and NORTH components, derived per cell from the published speed and
    # direction (see wind_components). A direction is an angle, which wraps (350 -> 10 degrees is
    # a 20 degree change, not a 340 degree one) and so can't be interpolated in time or space; the
    # components can, like any other scalar. `vector` = (speed element, direction element, which
    # component). `var`/`level` name the speed record (what the freshness checks look at).
    "wind-u":                       {"var": "WIND",  "level": "10 m above ground","units": "mph",     "convert": _MS_TO_MPH, "nonneg": False, "accum": False, "vector": ("wind-speed", "wind-direction", "u")},
    "wind-v":                       {"var": "WIND",  "level": "10 m above ground","units": "mph",     "convert": _MS_TO_MPH, "nonneg": False, "accum": False, "vector": ("wind-speed", "wind-direction", "v")},
    # The gust's ensemble standard deviation: how far the members spread around the gust forecast.
    # The map uses it to say how likely a real gust (10 kt over the sustained wind) is at each point.
    "wind-gust-spread":             {"var": "GUSTSD","level": "10 m above ground","units": "mph",     "convert": _MS_TO_MPH, "nonneg": True,  "accum": False},
}

# A VECTOR layer is served as the component elements that make it up. The layer's own name (the
# catalog attribute) is the key; it has no element of its own. The first two are the vector's east and
# north parts; any after them are extra values carried with it at each point — for the wind, the GUST
# speed and its ensemble spread (NBM has no gust direction: a gust is taken to blow the way the wind does).
VECTORS = {"wind": ("wind-u", "wind-v", "wind-gust", "wind-gust-spread")}
VECTOR_REQUIRED = 2              # (the east and north parts; the extras come all together or not at all)


def supports(attribute):
    """True if `attribute` (kebab-case) has an NBM element mapping (a vector layer counts when
    its components do)."""
    if attribute in VECTORS:
        return all(c in ELEMENTS for c in VECTORS[attribute])
    return attribute in ELEMENTS


def wind_components(speed, direction):
    """(u, v): the eastward and northward parts of a wind, from its speed and the direction it
    blows FROM (meteorological degrees, clockwise from north). A wind from the north (0) blows
    toward the south, so v = -speed; from the east (90) it blows west, so u = -speed.

    Arrays (or scalars). Where either input is missing — NaN or the GRIB fill value — both
    components are the fill value, so the fit masks that cell like any other missing one."""
    import numpy as np
    s = np.asarray(speed, dtype=float)
    d = np.asarray(direction, dtype=float)
    bad = ~np.isfinite(s) | ~np.isfinite(d) | (np.abs(s) >= _FILL) | (np.abs(d) >= _FILL)
    s0 = np.where(bad, 0.0, s)
    rad = np.radians(np.where(bad, 0.0, d))
    u = np.where(bad, _FILL, -s0 * np.sin(rad))
    v = np.where(bad, _FILL, -s0 * np.cos(rad))
    return u, v


def _primary(attribute):
    """The element whose records stand for `attribute` in the freshness checks: a vector layer's
    first component (both are built from the same cycle's wind records)."""
    return VECTORS[attribute][0] if attribute in VECTORS else attribute


# --- Cycle resolution -------------------------------------------------------

_CYCLE_CACHE = {"resolved": None, "at": 0.0, "ttl": None, "failed_at": None}
_CYCLE_LOCK = threading.Lock()
# One lookup at a time: callers that find it due while another is running keep the cycle in use.
_CYCLE_PROBE_LOCK = threading.Lock()
# After a lookup (or a bucket listing) that reached nothing (the network or the bucket is down), don't try again
# for this long: every caller asking meanwhile would otherwise start its own round of probes, each retried.
_FAIL_RECHECK_SECONDS = int(os.environ.get("NBM_FAIL_RECHECK_SECONDS", "60"))
# Re-resolve the latest cycle at most this often (NBM publishes a run every hour, ~45 min after its time; probing
# every request is wasteful, and a check is cheap: a missing .idx for the next run, and cached listings).
_CYCLE_RECHECK_SECONDS = int(os.environ.get("NBM_CYCLE_RECHECK_SECONDS", "300"))
# A new cycle is not switched to while NOAA is still uploading it (its first hour appears minutes before its last;
# switching at the first one gave a forecast window of a day or two instead of eleven). Until it is complete the
# previous cycle stays in use, and the new one is looked at again this often, so the switch follows within a minute
# or two of the upload finishing ...
_CYCLE_PENDING_RECHECK_SECONDS = int(os.environ.get("NBM_CYCLE_PENDING_RECHECK_SECONDS", "60"))
# ... or, if it never looks complete (NOAA publishing fewer hours than before, say), after this long anyway.
_CYCLE_SETTLE_SECONDS = int(os.environ.get("NBM_CYCLE_SETTLE_SECONDS", "1800"))
_PENDING_SINCE = {}          # (day, cc) -> when it was first seen still uploading


def _cycle_dir_url(day, cc):
    return f"{NBM_BASE}/blend.{day}/{cc}/core"


def _file_url(day, cc, fhour):
    return f"{_cycle_dir_url(day, cc)}/blend.t{cc}z.core.f{fhour:03d}.{NBM_REGION}.grib2"


def _idx_url(day, cc, fhour):
    return _file_url(day, cc, fhour) + ".idx"


_HTTP_SESSION = None
_HTTP_SESSION_LOCK = threading.Lock()
_HTTP_ATTEMPTS = 3


def _session():
    """One shared keep-alive HTTP session for NBM .idx / record GETs.

    Reusing pooled connections means a load of ~100 small .idx files opens a
    handful of connections (and does a handful of DNS lookups) instead of one
    per file — a burst of fresh lookups is what trips a single home-LAN
    resolver ("Temporary failure in name resolution")."""
    global _HTTP_SESSION
    with _HTTP_SESSION_LOCK:
        if _HTTP_SESSION is None:
            import requests
            from requests.adapters import HTTPAdapter
            s = requests.Session()
            n = max(_IDX_CONCURRENCY, 4) + 2
            adapter = HTTPAdapter(pool_connections=n, pool_maxsize=n,
                                  max_retries=0)
            s.mount("https://", adapter)
            s.mount("http://", adapter)
            _HTTP_SESSION = s
        return _HTTP_SESSION


def _http_fetch(url, rng=None, timeout=60):
    """GET `url` (optionally a byte range) with retries for TRANSIENT failures.

    Returns (status, content):
      ("ok", bytes)       200 / 206
      ("missing", None)   403 / 404 / 410 — the object really isn't there
      ("error", None)     network/DNS error, timeout, 429/5xx, or any other
                          unexpected status, after retrying
    Callers negative-cache only "missing"; an "error" is retried next load."""
    headers = {"User-Agent": _nbm_user_agent()}
    if rng is not None:
        headers["Range"] = f"bytes={rng}"
    last = None
    for attempt in range(_HTTP_ATTEMPTS):
        try:
            r = _session().get(url, headers=headers, timeout=timeout)
        except Exception as e:
            last = type(e).__name__
        else:
            if r.status_code in (200, 206):
                return "ok", r.content
            if r.status_code in (403, 404, 410):
                return "missing", None
            last = f"HTTP {r.status_code}"
            if r.status_code < 500 and r.status_code != 429:
                break                         # other 4xx: retrying won't help
        if attempt < _HTTP_ATTEMPTS - 1:
            time.sleep(0.5 * (attempt + 1))
    logger.warning("NBM GET failed %s (%s)", url, last)
    return "error", None


def _http_get(url, rng=None, timeout=60):
    """GET `url` (optionally a byte range), returning raw bytes or None."""
    status, content = _http_fetch(url, rng=rng, timeout=timeout)
    return content if status == "ok" else None


def _cycle_available(day, cc):
    """True if this cycle's core dir has at least the f001 CONUS idx, False if it hasn't, None if the bucket can't
    be reached right now (the probe then stops: every other run would fail the same way, each after its retries)."""
    status, _content = _http_fetch(_idx_url(day, cc, 1))
    if status == "ok":
        return True
    return None if status == "error" else False


def _complete(hours, reference):
    """Whether a cycle's published `hours` are the whole forecast: as many hours, reaching as far, as `reference`
    (see _reference_hours)."""
    return len(hours) >= len(reference) and max(hours) >= max(reference)


_SAME_HOUR = {}           # (day, cc) -> (when looked up, the hours of the same hour's run a day earlier, or None)
_SAME_HOUR_RETRY_SECONDS = 3600


def _same_hour_yesterday(day, cc):
    """The published hours of the run at the same hour a day before (day, cc), or None. Runs of the same hour share a
    schedule (05Z: 107 hours to f259; 06Z: 108 to f264; 07Z: 264 to f264 ...), so this is what this run looks like
    complete. A finished run never changes: looked up once (a failed lookup again after an hour)."""
    key = (day, cc)
    now = time.time()
    with _HOURS_LOCK:
        hit = _SAME_HOUR.get(key)
    if hit is not None and (hit[1] is not None or now - hit[0] < _SAME_HOUR_RETRY_SECONDS):
        return hit[1]
    prev = (datetime.strptime(day + cc, "%Y%m%d%H") - timedelta(days=1))
    hours = _list_published_hours(prev.strftime("%Y%m%d"), prev.strftime("%H"))
    with _HOURS_LOCK:
        _SAME_HOUR[key] = (now, hours or None)
        for k in [k for k in _SAME_HOUR if k < key and k != key][:-48]:      # (keep about two days of answers)
            _SAME_HOUR.pop(k, None)
    return hours or None


def _reference_hours(day, cc, previous, default):
    """What (day, cc) looks like complete: the same hour's run a day earlier (same schedule); else, for a 00/06/12/18
    run, `default` (the cycle in use, or the usual schedule); else the usual schedule cut where this hour's runs
    stop (they reach as far as the 00/06/12/18 run before them: 05Z to f259, i.e. 00Z + 264 h)."""
    same = _same_hour_yesterday(day, cc)
    if same:
        return same
    if int(cc) % 6 == 0:
        return default
    return [h for h in _DEFAULT_HOURS if h <= 264 - int(cc) % 6] or default


def latest_cycle(force=False):
    """Resolve (day, cc) of the newest COMPLETE NBM cycle, cached briefly.
    Probes the current and prior day across CYCLES newest-first. A cycle whose upload has begun but not finished is
    passed over for the one before it (see _CYCLE_PENDING_RECHECK_SECONDS), unless it has been uploading for longer
    than _CYCLE_SETTLE_SECONDS, or nothing older is available, or its hours can't be listed (the old rule then: its
    first hour is there)."""
    def cached():
        """(answer, True) when the cache answers without a lookup."""
        now = time.time()
        with _CYCLE_LOCK:
            ttl = _CYCLE_CACHE.get("ttl") or _CYCLE_RECHECK_SECONDS
            if not force and _CYCLE_CACHE["resolved"] is not None and now - _CYCLE_CACHE["at"] < ttl:
                return _CYCLE_CACHE["resolved"], True
            failed = _CYCLE_CACHE.get("failed_at")
            if not force and failed is not None and now - failed < _FAIL_RECHECK_SECONDS:
                return _CYCLE_CACHE["resolved"], True              # (the last lookup reached nothing: wait)
            return _CYCLE_CACHE["resolved"], False

    answer, done = cached()
    if done:
        return answer
    # Single flight: with a cycle in use, a caller that finds a lookup already running keeps using it; with none
    # yet, it waits for that lookup's answer.
    if not _CYCLE_PROBE_LOCK.acquire(blocking=answer is None):
        return answer
    try:
        answer, done = cached()                    # (the lookup it waited for may have just answered)
        if done:
            return answer
        return _probe_latest_cycle(answer)
    finally:
        _CYCLE_PROBE_LOCK.release()


def _probe_latest_cycle(previous):
    """The lookup itself (see latest_cycle). `previous`: the cycle in use, kept when nothing can be reached."""
    now = time.time()

    # What a complete cycle looks like: the one in use now, or the usual schedule.
    reference = list(_DEFAULT_HOURS)
    if previous is not None:
        with _HOURS_LOCK:
            hit = _HOURS_CACHE.get(previous)
        if hit is not None and hit[1]:
            reference = hit[1]

    today = datetime.now(timezone.utc)
    resolved, pending, fallback = None, None, None
    unreachable = False
    for ago in (0, 1):
        day = (today - timedelta(days=ago)).strftime("%Y%m%d")
        for cc in CYCLES:
            # Don't consider a future cycle on today's date.
            if ago == 0 and int(cc) > today.hour:
                continue
            available = _cycle_available(day, cc)
            if available is None:
                unreachable = True
                break
            if not available:
                continue
            key = (day, cc)
            fallback = fallback or key
            hours = _published_hours(day, cc, fresh=(key != previous))
            with _HOURS_LOCK:
                listed = key in _HOURS_CACHE              # (a real listing, not the default schedule standing in for one)
            if not listed or _complete(hours, _reference_hours(day, cc, previous, reference)):
                resolved = key
            else:
                since = _PENDING_SINCE.setdefault(key, now)
                if now - since >= _CYCLE_SETTLE_SECONDS:
                    logger.warning("NBM cycle blend.%s/%s still has %d of %d hours after %d min; using it anyway",
                                   day, cc, len(hours), len(reference), int((now - since) // 60))
                    resolved = key
                else:
                    pending = pending or (key, len(hours))
                    continue
            break
        if resolved or unreachable:
            break
    # Nothing complete at all: the newest there is, as before; unless the bucket went unreachable on the way (then
    # keep the cycle in use rather than take a newer one that may still be uploading).
    resolved = resolved or (None if unreachable else fallback)
    if resolved is None:
        # Nothing could be reached: keep the cycle in use (its files are on disk), and don't look again for a while.
        with _CYCLE_LOCK:
            first = _CYCLE_CACHE.get("failed_at") is None
            _CYCLE_CACHE["failed_at"] = time.time()
        if first:
            logger.warning("NBM: no cycle could be reached; %s; looking again every %ds until one can",
                           "staying on blend.%s/%s" % previous if previous else "no forecast until then",
                           _FAIL_RECHECK_SECONDS)
        return previous
    with _CYCLE_LOCK:
        _CYCLE_CACHE["failed_at"] = None
        _CYCLE_CACHE["resolved"] = resolved
        _CYCLE_CACHE["at"] = now
        # a newer cycle is on its way: look again soon, so the switch follows the upload closely
        _CYCLE_CACHE["ttl"] = _CYCLE_PENDING_RECHECK_SECONDS if pending else None
    for key in [k for k in _PENDING_SINCE if k == resolved or k < resolved]:
        _PENDING_SINCE.pop(key, None)
    if pending:
        (pday, pcc), n = pending
        logger.warning("NBM cycle blend.%s/%s is still uploading (%d of %d hours); staying on blend.%s/%s",
                       pday, pcc, n, len(reference), *resolved)
    if resolved != previous:
        logger.warning("NBM latest cycle: blend.%s/%s", *resolved)
    return resolved


# --- Published forecast hours (bucket listing) ------------------------------

_HOURS_CACHE = {}        # (day, cc) -> (fetched_at, [fhours])
_HOURS_FAILED = {}       # (day, cc) -> when its listing last reached nothing
_HOURS_LOCK = threading.Lock()


def _list_published_hours(day, cc):
    """Forecast hours with a published .idx for this cycle + region, from the
    S3 bucket listing (ListObjectsV2, paginated). None if the listing isn't
    available (e.g. a mirror without S3 listing) or is empty."""
    import html
    import requests
    prefix = f"blend.{day}/{cc}/core/blend.t{cc}z.core.f"
    pat = re.compile(rf"\.f(\d{{3}})\.{re.escape(NBM_REGION)}\.grib2\.idx$")
    hours = set()
    token = None
    try:
        for _ in range(50):                       # page cap (~1000 keys/page)
            params = {"list-type": "2", "prefix": prefix}
            if token:
                params["continuation-token"] = token
            r = requests.get(NBM_BASE + "/", params=params, timeout=30,
                             headers={"User-Agent": _nbm_user_agent()})
            if not r.ok:
                return None
            for key in re.findall(r"<Key>([^<]+)</Key>", r.text):
                m = pat.search(key)
                if m:
                    hours.add(int(m.group(1)))
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>",
                          r.text)
            if not m:
                break
            token = html.unescape(m.group(1))
    except Exception as e:
        logger.warning("NBM bucket listing failed for %s/%s (%s)", day, cc,
                       type(e).__name__)
        return None
    return sorted(hours) or None


def _published_hours(day, cc, fresh=False):
    """Every forecast hour NBM has published for (day, cc), refreshed at most
    every NBM_CYCLE_RECHECK_SECONDS (a fresh cycle is still uploading its later
    hours, so the list grows for a while), or now with `fresh`. Falls back to the
    verified default schedule when the listing is unavailable."""
    key = (day, cc)
    now = time.time()
    with _HOURS_LOCK:
        hit = _HOURS_CACHE.get(key)
        failed = _HOURS_FAILED.get(key)
    if not fresh and hit is not None and now - hit[0] < _CYCLE_RECHECK_SECONDS:
        return hit[1]
    if failed is not None and now - failed < _FAIL_RECHECK_SECONDS:
        hours = None                              # (the last listing reached nothing: don't ask again yet)
    else:
        hours = _list_published_hours(day, cc)
        with _HOURS_LOCK:
            if hours:
                _HOURS_FAILED.pop(key, None)
            else:
                _HOURS_FAILED[key] = now
    if not hours:
        if hit is not None:
            return hit[1]                         # keep the last good listing
        return list(_DEFAULT_HOURS)
    with _HOURS_LOCK:
        _HOURS_CACHE[key] = (now, hours)
    return hours


# --- The forecast plan: the newest run, carried on by an older one that reaches further ----------------------------

_EXTENSION = {}                 # primary (day, cc) -> (when looked up, extension (day, cc) or None)
_EXTENSION_LOOKBACK = 12        # runs before the primary looked at
_EXTENSION_RETRY_SECONDS = 600  # an answer of "none" is looked at again after this long (an older run may finish)


def _init_epoch(day, cc):
    return int(datetime.strptime(day + cc, "%Y%m%d%H").replace(tzinfo=timezone.utc).timestamp())


def _last_valid(day, cc, hours=None):
    hours = _published_hours(day, cc) if hours is None else hours
    return _init_epoch(day, cc) + max(hours) * 3600 if hours else None


def extension_cycle(primary):
    """The newest run older than `primary` (within _EXTENSION_LOOKBACK hours) whose forecast reaches later, or None.
    Its listing must be a real one (not the default schedule standing in for an unreachable one)."""
    if primary is None:
        return None
    now = time.time()
    with _CYCLE_LOCK:
        hit = _EXTENSION.get(primary)
    if hit is not None and (hit[1] is not None or now - hit[0] < _EXTENSION_RETRY_SECONDS):
        return hit[1]
    reach = _last_valid(*primary)
    found = None
    t = datetime.strptime(primary[0] + primary[1], "%Y%m%d%H")
    for i in range(1, _EXTENSION_LOOKBACK + 1):
        u = t - timedelta(hours=i)
        key = (u.strftime("%Y%m%d"), u.strftime("%H"))
        hours = _published_hours(*key)
        with _HOURS_LOCK:
            listed = key in _HOURS_CACHE
        if listed and hours and reach is not None and _last_valid(*key, hours=hours) > reach:
            found = key
            break
    with _CYCLE_LOCK:
        _EXTENSION[primary] = (now, found)
        for k in [k for k in _EXTENSION if k < primary]:
            _EXTENSION.pop(k, None)
    return found


def forecast_plan():
    """{"primary": (day, cc), "extension": (day, cc) | None} of the forecast now, or None when no run can be reached.
    Every element is read from the primary for as far as it goes, then from the extension (see _load_grid)."""
    primary = latest_cycle()
    if primary is None:
        return None
    return {"primary": primary, "extension": extension_cycle(primary)}


def _plan_for(day, cc, accum, spec=None):
    """The records to read for an element of run (day, cc): [(fhour, None)] for an instantaneous one; for an
    accumulation [(fhour, block_hours)], a gap-free tiling from f000 (see _accum_plan)."""
    published = _published_hours(day, cc)
    if not accum:
        return [(fh, None) for fh in _instant_hours(published)]
    if spec is not None:
        plan = _accum_plan(day, cc, spec["var"], spec["level"], published)
        if plan is not None:
            return plan
    return _accum_schedule(published)


_ACCUM_PLANS = {}         # (day, cc, var, level, hours published) -> the tiling (a finished run's never changes)
_ACCUM_FAILED = {}        # same key -> when its indexes last couldn't be read (not tried again for a minute)


def _accum_plan(day, cc, var, level, published):
    """The finest gap-free chain of an accumulation's blocks from f000 that reaches as far as any can, from the
    blocks the run really publishes for it (its .idx files): runs lay them out differently (18Z: hourly to f48, then
    48-54, 54-60 ...; 20Z: hourly to f48 but 46-52, 52-58 ...; 19Z: hourly snow only to f47, then 47-53 ...), so a
    fixed schedule misses most of some runs' blocks. None when an index can't be read now (the caller then uses
    the usual schedule)."""
    import concurrent.futures
    key = (day, cc, var, level, len(published), max(published) if published else None)
    with _HOURS_LOCK:
        hit = _ACCUM_PLANS.get(key)
        failed = _ACCUM_FAILED.get(key)
    if hit is not None:
        return hit
    if failed is not None and time.time() - failed < _FAIL_RECHECK_SECONDS:
        return None
    idx_var, want_extra = _VARIANTS.get(var, (var, ""))
    if not published or _fetch_idx_lines(day, cc, published[0]) is _TRANSIENT:
        with _HOURS_LOCK:                   # (the bucket can't be read now: don't try every hour's index, nor
            _ACCUM_FAILED[key] = time.time()   # again for a minute)
        return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=_IDX_CONCURRENCY) as ex:
        listed = list(ex.map(lambda fh: (fh, _fetch_idx_lines(day, cc, fh)), published))
    blocks = set()
    for fh, lines in listed:
        if lines is _TRANSIENT:
            with _HOURS_LOCK:
                _ACCUM_FAILED[key] = time.time()
            return None
        for ln in lines or ():
            p = ln.split(":")
            if len(p) < 6 or p[3] != idx_var or p[4] != level:
                continue
            if (p[6] if len(p) > 6 else "") != want_extra:
                continue
            m = re.match(r"(\d+)-(\d+) hour acc", p[5])
            if m and int(m.group(2)) == fh and int(m.group(1)) < fh:
                blocks.add((int(m.group(1)), fh))
    plan = _tile(blocks)
    with _HOURS_LOCK:
        _ACCUM_PLANS[key] = plan
        if len(_ACCUM_PLANS) > 512:
            for k in list(_ACCUM_PLANS)[:256]:
                _ACCUM_PLANS.pop(k, None)
    return plan


def _tile(blocks):
    """[(end, length)] tiling [0, R] with `blocks` ((start, end) hours), R as far as any chain from 0 reaches, using
    the shortest block at each step that still lets the chain reach R (the finest detail without losing reach)."""
    by_start = {}
    for a, b in blocks:
        by_start.setdefault(a, []).append(b)
    reach = {}

    def far(t):                         # (the furthest end a chain from t reaches)
        if t in reach:
            return reach[t]
        reach[t] = t                    # (guards a cycle, which blocks with start < end can't make)
        best = t
        for b in by_start.get(t, ()):
            best = max(best, far(b))
        reach[t] = best
        return best

    goal = far(0)                       # (a chain is at most a few hundred blocks: well within recursion limits)
    out, t = [], 0
    while t < goal:
        nxt = min(b for b in by_start[t] if far(b) == goal)
        out.append((nxt, nxt - t))
        t = nxt
    return out


def _extension_plan(primary, ext, accum, last_epoch, spec=None):
    """The extension run's records that carry an element on after the primary's last one (valid at `last_epoch`):
    for an instantaneous element every record valid later; for an accumulation the contiguous chain of blocks
    STARTING at last_epoch (so no amount is counted twice or skipped), or none if no block starts there."""
    if ext is None or last_epoch is None:
        return []
    init = _init_epoch(*ext)
    plan = _plan_for(*ext, accum, spec)
    if not accum:
        return [(fh, b) for fh, b in plan if init + fh * 3600 > last_epoch]
    chain, at = [], last_epoch
    for fh, block in plan:
        start = init + (fh - block) * 3600
        if start == at:
            chain.append((fh, block))
            at = init + fh * 3600
        elif start > at:
            break
    return chain


# --- Negative cache for missing (cycle, hour, element) records --------------

_MISSING = {}
_MISSING_LOCK = threading.Lock()


def _miss_key(day, cc, fhour, var):
    return (day, cc, fhour, var)


def _missing_recent(key):
    with _MISSING_LOCK:
        retry_at = _MISSING.get(key)
    return retry_at is not None and time.time() < retry_at


def _mark_missing(key):
    with _MISSING_LOCK:
        _MISSING[key] = time.time() + NBM_MISS_TTL_SECONDS


# --- Index parsing + record fetch -------------------------------------------

# A wgrib2-style .idx line:
#   num:startbyte:d=YYYYMMDDHH:VAR:LEVEL:DESC:EXTRA
_IDX_CACHE = {}           # idx_url -> (mtime_fetched, [lines])
_IDX_LOCK = threading.Lock()

# Returned by _fetch_idx_lines when the .idx couldn't be fetched because of a
# transient problem (network/DNS/5xx), as opposed to None = it doesn't exist.
_TRANSIENT = object()


def _fetch_idx_lines(day, cc, fhour):
    """Return the .idx lines for one hour (cached in-process briefly), None if
    the .idx doesn't exist, or _TRANSIENT if it couldn't be fetched right now."""
    url = _idx_url(day, cc, fhour)
    with _IDX_LOCK:
        hit = _IDX_CACHE.get(url)
    if hit is not None and time.time() - hit[0] < NBM_TTL_SECONDS:
        return hit[1]
    status, data = _http_fetch(url)
    if status == "missing":
        return None
    if status != "ok" or data is None:
        return _TRANSIENT
    lines = data.decode("utf-8", "replace").splitlines()
    with _IDX_LOCK:
        _IDX_CACHE[url] = (time.time(), lines)
    return lines


# Elements read from a record that is not the deterministic one: their own `var` (so their cache files
# and misses are their own) -> (the .idx variable, the record's trailing tag).
_VARIANTS = {"GUSTSD": ("GUST", "ens std dev")}       # the gust's ensemble standard deviation


def _find_record_range(lines, var, level, want_interval=None, fhour=None):
    """Locate the DETERMINISTIC record (var, level) in idx `lines` and return
    (start_byte, end_byte_or_None). Deterministic = empty trailing field (no
    `prob`/`% level`/`ens std dev`). A `var` listed in _VARIANTS selects that
    tagged record instead (e.g. GUSTSD: the GUST record tagged `ens std dev`).

    Selection:
      * Instantaneous (want_interval None): the single '... N hour fcst' record.
      * Accumulation (want_interval = C, fhour given): the CONTIGUOUS block
        '(fhour-C)-fhour hour acc', so consecutive fetched hours tile the window
        with no overlap/gap. If that exact block is absent, fall back to the
        LONGEST available acc interval ending at fhour (best contiguous cover),
        else the longest acc interval overall."""
    exact = None               # exact (fh-C)-fh block
    end_at_fh = None           # (ilen, start, end) longest ending at fhour
    longest = None             # (ilen, start, end) longest overall
    inst = None                # instantaneous record
    idx_var, want_extra = _VARIANTS.get(var, (var, ""))
    for i, ln in enumerate(lines):
        p = ln.split(":")
        if len(p) < 6:
            continue
        if p[3] != idx_var or p[4] != level:
            continue
        extra = p[6] if len(p) > 6 else ""
        if extra != want_extra:  # (by default: skip prob / percentile / std-dev records)
            continue
        desc = p[5]
        start = int(p[1])
        nxt = lines[i + 1].split(":")[1] if i + 1 < len(lines) else None
        end = (int(nxt) - 1) if nxt else None
        m = re.match(r"(\d+)-(\d+) hour acc", desc)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            ilen = b - a
            if want_interval is not None and fhour is not None:
                if b == fhour and (fhour - a) == want_interval:
                    exact = (start, end)
                if b == fhour and (end_at_fh is None or ilen > end_at_fh[0]):
                    end_at_fh = (ilen, start, end)
            if longest is None or ilen > longest[0]:
                longest = (ilen, start, end)
        else:
            inst = (start, end)

    if want_interval is None:
        return inst if inst else None
    if exact is not None:
        return exact
    if end_at_fh is not None:
        return end_at_fh[1], end_at_fh[2]
    if longest is not None:
        return longest[1], longest[2]
    return None


def _record_path(day, cc, fhour, var):
    return os.path.join(
        NBM_DIR, f"nbm.{day}.{cc}.f{fhour:03d}.{NBM_REGION}.{var}.grib2")


def _is_fresh(path):
    try:
        return (time.time() - os.path.getmtime(path)) < NBM_TTL_SECONDS
    except OSError:
        return False


def _resolve_record_spec(day, cc, fhour, var, level, want_interval=None):
    """Resolve one (hour, element) record to a fetch spec WITHOUT downloading
    the body. Returns one of:
      ("fresh", path)              already on disk & fresh — no fetch needed
      ("miss",  path_or_None)      negative-cached / idx missing — skip
      ("retry", path_or_None)      idx unreachable right now (transient) —
                                   skip this pass, NOT negative-cached
      ("fetch", {url,path,rng})    needs fetching (the byte range to GET)
    Used by the batched loader so all record bodies can be fetched
    concurrently in the writer; the per-record idx read still happens here."""
    path = _record_path(day, cc, fhour, var)
    if _is_fresh(path):
        return ("fresh", path)
    key = _miss_key(day, cc, fhour, var)
    if _missing_recent(key):
        return ("miss", path if os.path.exists(path) else None)
    lines = _fetch_idx_lines(day, cc, fhour)
    if lines is _TRANSIENT:
        return ("retry", path if os.path.exists(path) else None)
    if lines is None:
        _mark_missing(key)
        return ("miss", path if os.path.exists(path) else None)
    rng = _find_record_range(lines, var, level, want_interval, fhour)
    if rng is None:
        _mark_missing(key)
        return ("miss", path if os.path.exists(path) else None)
    start, end = rng
    range_header = f"{start}-{end}" if end is not None else f"{start}-"
    return ("fetch", {"url": _file_url(day, cc, fhour), "path": path,
                      "rng": range_header, "key": key})


def _validate_grib(path, key):
    """Post-fetch: confirm `path` holds a GRIB record; if not, drop it and
    negative-cache `key`. Returns the path on success, else None."""
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
    except OSError:
        magic = b""
    if magic == b"GRIB":
        return path
    try:
        os.unlink(path)
    except OSError:
        pass
    _mark_missing(key)
    return None


def _ensure_record(day, cc, fhour, var, level, want_interval=None):
    """Ensure one (hour, element) GRIB record is on disk; return its path or
    None. Uses the .idx + HTTP Range to fetch ONLY that record. For
    accumulation elements pass want_interval (the block length ending at fhour)
    so a contiguous tiling is selected."""
    path = _record_path(day, cc, fhour, var)
    if _is_fresh(path):
        return path
    key = _miss_key(day, cc, fhour, var)
    if _missing_recent(key):
        return path if os.path.exists(path) else None

    lines = _fetch_idx_lines(day, cc, fhour)
    if lines is _TRANSIENT:
        return path if os.path.exists(path) else None   # retry next load
    if lines is None:
        _mark_missing(key)
        return path if os.path.exists(path) else None
    rng = _find_record_range(lines, var, level, want_interval, fhour)
    if rng is None:
        _mark_missing(key)
        return path if os.path.exists(path) else None
    start, end = rng
    range_header = f"{start}-{end}" if end is not None else f"{start}-"
    url = _file_url(day, cc, fhour)

    # Preferred: the single cache-writer process owns the write (atomic, no
    # cross-worker races), consistent with the AQI path. NBM
    # uses age-based TTL freshness (S3 Expires isn't used), so stamp_expires=
    # False keeps mtime at write time; force=True because our _is_fresh above
    # already gated the refetch. The record is fetched via the HTTP byte range.
    try:
        from . import cachewriter
        ua = _nbm_user_agent()
        ok = cachewriter.ensure_binary(
            url, path, force=True, rng=range_header,
            headers={"User-Agent": ua}, stamp_expires=False)
        if ok and os.path.exists(path):
            # Validate it's a GRIB record (a bad range could yield non-GRIB).
            try:
                with open(path, "rb") as f:
                    magic = f.read(4)
            except OSError:
                magic = b""
            if magic == b"GRIB":
                return path
            # Non-GRIB payload: drop it and negative-cache.
            try:
                os.unlink(path)
            except OSError:
                pass
            _mark_missing(key)
            return None
        # Writer reachable but produced no file -> treat as a miss.
        if not os.path.exists(path):
            _mark_missing(key)
            return None
        return path
    except Exception:
        pass  # writer unavailable -> inline fallback below

    status, data = _http_fetch(url, rng=range_header)
    if status == "error":
        return path if os.path.exists(path) else None   # transient: retry later
    if status != "ok" or not data or data[:4] != b"GRIB":
        _mark_missing(key)
        return path if os.path.exists(path) else None

    os.makedirs(NBM_DIR, exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except OSError:
        logger.warning("NBM record write failed %s", path, exc_info=True)
        return None
    return path


# --- Parsed-grid cache (per worker) -----------------------------------------

_GRID_CACHE = {}          # attribute -> {"key", "tree", "frames":[(epoch,vals)]}
_GRID_CACHE_LOCK = threading.Lock()


def _parse_record(path, want_index=True):
    """Parse one single-message NBM GRIB2 record into (index_or_None, epoch,
    values). The grid index (lat/lon -> flat cell index; see lib.gridindex) is
    only built when `want_index` — the grid is identical for every record, so
    callers need it from just the FIRST parsed record and pass False after
    that (building it per record was pure waste)."""
    import numpy as np
    import eccodes as ec
    from .gridindex import index_from_message, uniform_scan_values

    with open(path, "rb") as f:
        gid = ec.codes_grib_new_from_file(f)
        if gid is None:
            return None, None, None
        try:
            index = index_from_message(gid) if want_index else None
            # NBM uses alternating-row scanning: put the values into the
            # uniform layout the grid index expects (see uniform_scan_values).
            vals = uniform_scan_values(
                np.asarray(ec.codes_get_values(gid), dtype=float),
                lambda k: ec.codes_get(gid, k))
            vd = ec.codes_get(gid, "validityDate")
            vt = ec.codes_get(gid, "validityTime")
            dt = datetime(vd // 10000, (vd // 100) % 100, vd % 100,
                          vt // 100, vt % 100, tzinfo=timezone.utc)
            return index, int(dt.timestamp()), vals
        finally:
            ec.codes_release(gid)


# --- Old runs' files ----------------------------------------------------------------------------------------------
#
# With a run every hour, the records of runs no longer used would pile up (about 2 GB of GRIB and decoded frames per
# run read): the decoded file of a record is replaced when a newer run writes the SAME name (save_decoded), but the
# hourly runs' 3-hourly steps fall on different hours (f258, f259, f260 ...), so most names never come again.

_RECORD_NAME = re.compile(r"^nbm\.(\d{8})\.(\d{2})\.f\d{3}\.")
PRUNE_GRACE_SECONDS = int(os.environ.get("NBM_PRUNE_GRACE_SECONDS", "3600"))    # (the run before the newest)


def prune(keep, cutoff, root=None):
    """Delete every NBM record file (GRIB, decoded, leftover temporaries) of a run that is not in `keep` ((day, cc)
    pairs) and started before `cutoff` (epoch). Returns how many files were removed. A worker still reading a removed
    decoded file keeps its mapping; one that needs a removed GRIB fetches it again."""
    root = root or NBM_DIR
    keep = {tuple(k) for k in keep}
    removed = 0
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    for name in names:
        m = _RECORD_NAME.match(name)
        if not m or (m.group(1), m.group(2)) in keep:
            continue
        try:
            if _init_epoch(m.group(1), m.group(2)) >= cutoff:
                continue
            os.unlink(os.path.join(root, name))
            removed += 1
        except (OSError, ValueError):
            continue
    if removed:
        logger.warning("NBM: removed %d files of runs no longer used", removed)
    return removed


def prune_old_runs():
    """Remove the files of runs the forecast no longer reads: all but the newest run, the one carrying it on, and
    those started within PRUNE_GRACE_SECONDS before the newest (a worker may still be on one of those for a few
    minutes). Through the cache writer, which owns the files. Returns the number removed (0 if nothing is known)."""
    fplan = forecast_plan()
    if fplan is None:
        return 0
    keep = [k for k in (fplan["primary"], fplan["extension"]) if k is not None]
    cutoff = _init_epoch(*fplan["primary"]) - PRUNE_GRACE_SECONDS
    try:
        from . import cachewriter
        return cachewriter.prune_nbm(keep, cutoff)
    except Exception:
        return 0


# --- Decoded frames: one decode per record, shared by every worker ---------------
#
# Each record is decoded once and its values kept as float32 in a file beside the GRIB, which every worker
# memory-maps (lib/decoded.py says why). A file is good while it is newer than the record, which is fetched
# again hourly.
DECODED_SUFFIX = decoded.SUFFIX
_DECODED_NAME = re.compile(r"^nbm\.(\d{8})\.(\d{2})\.(f\d{3}\.[^.]+\.[^.]+\.grib2)" + re.escape(DECODED_SUFFIX) + "$")


def _open_decoded(path):
    """(epoch, read-only float32 memmap) from the decoded file beside GRIB record `path`, or None if
    there isn't a usable one: missing, truncated, or older than the record (which was fetched again)."""
    return decoded.open_frame(path + DECODED_SUFFIX, newer_than=path)


def _keep_decoded(path, epoch, vals):
    """The record's values as a memory-mapped float32 array backed by a file the writer makes; the plain
    float32 array if that can't be done. Small grids are returned untouched."""
    return decoded.keep(path + DECODED_SUFFIX, epoch, vals, newer_than=path)


def save_decoded(path, blob):
    """Write one decoded file (what the writer process does for write_decoded_grid): atomically, and
    drop the same record's decoded files from older cycles, so only the latest cycle's are kept.
    Returns "ok"."""
    decoded.save(path, blob)
    m = _DECODED_NAME.match(os.path.basename(path))
    if m:
        here = (m.group(1), m.group(2))
        for name in os.listdir(os.path.dirname(path)):
            o = _DECODED_NAME.match(name)
            if o and o.group(3) == m.group(3) and (o.group(1), o.group(2)) < here:
                try:
                    os.unlink(os.path.join(os.path.dirname(path), name))
                except OSError:
                    pass
    return "ok"


def _read_records(day, cc, var, level, plan, tree=None):
    """Fetch what isn't on disk yet and parse every record of `plan` ([(fhour, block_hours|None)]) of one
    element: (grid index, [(epoch, values)] sorted and de-duplicated, hours skipped for a passing reason).
    Without a `tree` the index is built from the first record parsed. Shared by _load_grid (every hour of the
    cycle) and _load_window (just the hours around a moment)."""
    import concurrent.futures

    frames = []

    # Resolve each record to a fetch spec (idx read only; no body download),
    # several hours at a time — a cold load reads ~100 small .idx files.
    # Records already fresh on disk need no fetch; the rest are fetched
    # CONCURRENTLY in the single writer process via one ensure_binary_many RPC
    # instead of one blocking RPC per record.
    with concurrent.futures.ThreadPoolExecutor(max_workers=_IDX_CONCURRENCY) as ex:
        resolved = list(ex.map(
            lambda p: _resolve_record_spec(day, cc, p[0], var, level, p[1]), plan))
    ready_paths = []     # fresh-on-disk records to parse
    fetch_specs = []     # {url,path,rng,key} needing a body fetch
    n_skipped = 0        # hours skipped for a TRANSIENT reason (retry soon)
    for kind, payload in resolved:
        if kind == "fresh":
            ready_paths.append(payload)
        elif kind == "fetch":
            fetch_specs.append(payload)
        elif kind == "retry":
            n_skipped += 1
            if payload:                 # an older copy on disk beats a gap
                ready_paths.append(payload)
        # "miss" -> skip (negative-cached / absent)

    if fetch_specs:
        ua = _nbm_user_agent()
        did_batch = False
        try:
            from . import cachewriter
            # NBM: age-TTL freshness (stamp_expires=False), force=True since
            # _resolve_record_spec already gated on _is_fresh.
            batch = [{"url": s["url"], "path": s["path"], "force": True,
                      "rng": s["rng"], "headers": {"User-Agent": ua},
                      "stamp_expires": False} for s in fetch_specs]
            oks = cachewriter.ensure_binary_many(batch)
            did_batch = True
            for s, ok in zip(fetch_specs, oks):
                p = s["path"]
                if ok and os.path.exists(p) and _validate_grib(p, s["key"]):
                    ready_paths.append(p)
                elif not ok:
                    n_skipped += 1
                # NOTE: do NOT _mark_missing on a failed fetch here. A failure
                # at this stage is almost always TRANSIENT (network/DNS/timeout
                # on a burst of concurrent range GETs), not a genuine "record
                # doesn't exist" (that's caught earlier in _resolve_record_spec
                # via the idx). Negative-caching a transient failure would leave
                # a hole in the forecast for NBM_MISS_TTL_SECONDS; instead we
                # just skip it this pass so the next load retries it.
        except cachewriter.WriterUnavailable:
            did_batch = False
        except Exception:
            logger.warning("NBM batched fetch failed; falling back to serial",
                           exc_info=True)
            did_batch = False
        if not did_batch:
            # Writer unavailable: fall back to the per-record path (which has
            # its own inline-download fallback).
            for fhour, want in plan:
                p = _ensure_record(day, cc, fhour, var, level, want_interval=want)
                if p and os.path.exists(p):
                    ready_paths.append(p)

    # Parse every ready record into a frame (dedup paths first).
    for path in dict.fromkeys(ready_paths):
        if not path or not os.path.exists(path):
            continue
        try:
            # The grid index is identical for every record: build it from the
            # first one that parses, skip it for the rest. A record some worker already decoded (and has
            # not been fetched again since) is read from its decoded file, not decoded again.
            hit = None if tree is None else _open_decoded(path)
            if hit is not None:
                t, (epoch, vals) = None, hit
            else:
                t, epoch, vals = _parse_record(path, want_index=(tree is None))
                if epoch is not None:
                    vals = _keep_decoded(path, epoch, vals)
        except Exception:
            logger.warning("NBM parse failed for %s", path, exc_info=True)
            continue
        if epoch is None:
            continue
        if tree is None:
            tree = t
        frames.append((epoch, vals))
    if tree is None or not frames:
        return tree, [], n_skipped

    seen = set()
    deduped = []
    for epoch, vals in sorted(frames, key=lambda x: x[0]):
        if epoch in seen:
            continue
        seen.add(epoch)
        deduped.append((epoch, vals))
    return tree, deduped, n_skipped


def _load_grid(attribute):
    """Fetch (idx+range) and parse every published forecast-hour record for
    `attribute` from the latest cycle; build the grid index once and the
    (epoch, values) frame list. Memoized per attribute, keyed on the cycle AND
    the fetch plan (so a cycle first loaded mid-upload is rebuilt once more of
    its hours are published). Returns the dict or None."""
    spec = ELEMENTS.get(attribute)
    if spec is None:
        return None
    fplan = forecast_plan()
    if fplan is None:
        return None
    day, cc = fplan["primary"]
    ext = fplan["extension"]
    var, level = spec["var"], spec["level"]
    accum = spec.get("accum", False)
    plan = _plan_for(day, cc, accum, spec)           # [(fhour, block_hours|None)]
    if not plan:
        return None

    cache_key = (day, cc, attribute, len(plan), plan[-1][0], ext)
    with _GRID_CACHE_LOCK:
        cached = _GRID_CACHE.get(attribute)
        if (cached is not None and cached["key"] == cache_key
                and (cached.get("retry_at") is None
                     or time.time() < cached["retry_at"])):
            return cached

    tree, deduped, n_skipped = _read_records(day, cc, var, level, plan)
    if tree is None or not deduped:
        return None
    _remember_index(tree)
    carried = 0
    if ext is not None:
        # After the newest run's last record of THIS element (an element can stop sooner than the run: VIS at f078),
        # the older run that reaches further carries it on.
        eplan = _extension_plan((day, cc), ext, accum, deduped[-1][0], spec)
        if eplan:
            _t, eframes, e_skipped = _read_records(ext[0], ext[1], var, level, eplan, tree)
            tail = [(e, v) for e, v in eframes if e > deduped[-1][0]]
            if accum:
                tail = _contiguous(eplan, ext, tail)  # (past a hole in the chain every later total would be off)
            deduped = deduped + tail
            carried = len(tail)
            n_skipped += e_skipped

    # Cycle init (f000) epoch: the cumulative-total anchor for accumulation.
    init = int(datetime.strptime(day, "%Y%m%d")
               .replace(hour=int(cc), tzinfo=timezone.utc).timestamp())
    result = {"key": cache_key, "tree": tree, "frames": deduped, "init": init,
              # A grid with hours skipped for transient reasons is only kept
              # briefly, so those hours are retried instead of staying missing
              # for the rest of the cycle.
              "retry_at": (time.time() + _INCOMPLETE_RETRY_SECONDS
                           if n_skipped else None)}
    with _GRID_CACHE_LOCK:
        _GRID_CACHE[attribute] = result
    more = ("; %d more from %s/%s" % ((carried,) + tuple(ext))) if carried else ""
    if n_skipped:
        logger.warning("NBM parsed %s: %d frames (cycle %s/%s%s), %d hour(s) "
                       "unavailable right now; retrying in %ds", attribute,
                       len(deduped), day, cc, more, n_skipped, _INCOMPLETE_RETRY_SECONDS)
    else:
        logger.warning("NBM parsed %s: %d frames (cycle %s/%s%s)",
                       attribute, len(deduped), day, cc, more)
    return result


def _contiguous(eplan, ext, frames):
    """The frames of an accumulation's extension chain up to its first block that wasn't read."""
    init = _init_epoch(*ext)
    by = dict(frames)
    out = []
    for fh, _block in eplan:
        e = init + fh * 3600
        if e not in by:
            break
        out.append((e, by[e]))
    return out


# The grid index (lat/lon -> cell) is the same for every record of the region, so once any load has built it, a
# window load reuses it instead of decoding a whole record just for that.
_INDEX_CACHE = {}


def _remember_index(tree):
    if tree is not None:
        _INDEX_CACHE[NBM_REGION] = tree


def _window_plan(plan, init, lo, hi, margin):
    """The part of `plan` ([(fhour, block|None)], valid at init + fhour) needed to evaluate the fit between epochs
    `lo` and `hi`: the records valid in [lo, hi], `margin` more on each side, and the one record before (an
    accumulation's running total starts there). Returns (sub-plan, first index, last index)."""
    epochs = [init + fh * 3600 for fh, _ in plan]
    first = next((i for i, e in enumerate(epochs) if e >= lo), len(epochs))
    last = max((i for i, e in enumerate(epochs) if e <= hi), default=-1)
    a = max(0, min(first - 1, last) - margin)
    b = min(len(plan) - 1, max(last + 1, first) + margin)
    return plan[a:b + 1], a, b


def _load_window(attribute, window):
    """Like _load_grid, but only the records needed around a moment: `window` = (lo, hi, margin) epochs and
    records (see _window_plan). Everything else about them (where they come from, the decoded files every worker
    shares) is as _load_grid. When this process already holds the whole grid it is returned instead: it costs
    nothing more and is the exact series. Not memoized (it is small, and the moment moves).

    The result is shaped like _load_grid's, plus:
      "anchor"   the epoch an accumulation's running total starts from: the record before the first one read (or
                 the cycle init when the window reaches the start), so the totals differ from the whole-cycle ones
                 by a constant only, and every amount (a difference of two totals) is the same;
      "edges"    (reaches the first record of the cycle, reaches the last one): where it doesn't, the cycle goes on
                 past what was read, so the window's own first/last time is not the forecast's."""
    spec = ELEMENTS.get(attribute)
    if spec is None:
        return None
    fplan = forecast_plan()
    if fplan is None:
        return None
    day, cc = fplan["primary"]
    accum = spec.get("accum", False)
    plan = _plan_for(day, cc, accum, spec)
    if not plan:
        return None
    init = _init_epoch(day, cc)
    with _GRID_CACHE_LOCK:
        cached = _GRID_CACHE.get(attribute)
    if cached is not None and cached["key"] == (day, cc, attribute, len(plan), plan[-1][0], fplan["extension"]) \
            and cached.get("retry_at") is None:
        return {**cached, "anchor": cached["init"], "edges": (True, True), "whole": True}
    lo, hi, margin = window
    sub, a, b = _window_plan(plan, init, lo, hi, margin)
    if not sub:
        return None
    tree, frames, n_skipped = _read_records(day, cc, spec["var"], spec["level"], sub, _INDEX_CACHE.get(NBM_REGION))
    if tree is None or not frames:
        return None
    _remember_index(tree)
    anchor = init if a == 0 else init + plan[a][0] * 3600
    # (an accumulation's first record read is only the anchor: its own amount fell before it)
    if accum and a > 0:
        frames = [(e, v) for e, v in frames if e > anchor]
    return {"key": ("window", day, cc, attribute, a, b), "tree": tree, "frames": frames, "init": anchor,
            "anchor": anchor, "edges": (a == 0, b == len(plan) - 1),
            "retry_at": (time.time() + _INCOMPLETE_RETRY_SECONDS) if n_skipped else None}


def _vector_grid(attribute, window=None):
    """The grid of a derived wind component: the speed grid and the direction grid, paired by
    forecast time. Each frame holds the (speed, direction) arrays; the component is worked out
    from the cells an area actually uses (see _cells), so nothing is copied or held twice."""
    speed_attr, dir_attr, _which = ELEMENTS[attribute]["vector"]
    if window is None:
        speed, direction = _load_grid(speed_attr), _load_grid(dir_attr)
    else:
        speed, direction = _load_window(speed_attr, window), _load_window(dir_attr, window)
    if speed is None or direction is None:
        return None
    by_epoch = {epoch: vals for epoch, vals in direction["frames"]}
    frames = [(epoch, (vals, by_epoch[epoch])) for epoch, vals in speed["frames"] if epoch in by_epoch]
    if not frames:
        return None
    retry = [r for r in (speed.get("retry_at"), direction.get("retry_at")) if r is not None]
    out = {**speed, "key": (speed["key"], direction["key"], attribute), "frames": frames,
           "retry_at": min(retry) if retry else None}
    if window is not None:
        out["edges"] = tuple(x and y for x, y in zip(speed["edges"], direction["edges"]))
        out["whole"] = bool(speed.get("whole") and direction.get("whole"))
    return out


def incomplete(attribute):
    """True if a grid behind `attribute` (for the wind: speed, direction, gust and its spread) is loaded in this
    process with forecast hours missing for a passing reason (see "retry_at" in _load_grid). Frames made from it
    are short of the full forecast window, so they must not be kept as if they were current: the data-version token
    counts the hours PUBLISHED, not the ones loaded, and would call them up to date. Looks only at what is loaded
    (never loads anything)."""
    names = set()
    for a in VECTORS.get(attribute, (attribute,)):
        vector = (ELEMENTS.get(a) or {}).get("vector")
        names.update(vector[:2] if vector else (a,))
    with _GRID_CACHE_LOCK:
        return any((_GRID_CACHE.get(n) or {}).get("retry_at") is not None for n in names)


def _grid_for(attribute, window=None):
    """The parsed grid behind `attribute`: its own records, or for a derived wind component the
    paired speed and direction records. With a `window` (see _load_window), only the records around it."""
    spec = ELEMENTS.get(attribute)
    if spec is not None and spec.get("vector"):
        return _vector_grid(attribute, window) if window is not None else _vector_grid(attribute)
    return _load_window(attribute, window) if window is not None else _load_grid(attribute)


def _cells(vals, idx, spec):
    """The values of the selected cells `idx` from one frame of a grid: the frame's array, or for
    a derived wind component the component worked out from that frame's speed and direction."""
    vector = spec.get("vector")
    if vector is None:
        return vals[idx]
    speed, direction = vals
    u, v = wind_components(speed[idx], direction[idx])
    return u if vector[2] == "u" else v


_IDX_CONCURRENCY = int(os.environ.get("NBM_IDX_CONCURRENCY", "8"))
_INCOMPLETE_RETRY_SECONDS = int(os.environ.get("NBM_INCOMPLETE_RETRY_SECONDS", "60"))


def cycle_token(attribute):
    """Monotonic DATA-VERSION for NBM bundles: the newest cycle's init epoch
    plus 0.01 per published forecast hour, or 0.0 if unknown. It increases when
    a newer cycle appears or when more hours of the current cycle land (so a
    bundle built mid-upload is superseded), and — unlike a file mtime — does NOT
    change when the same data is merely re-fetched or re-stamped. An older run
    carrying the forecast on past the newest one's end (see forecast_plan) adds a
    small amount that depends on which run it is, so finding or changing it is a
    new version too."""
    attribute = _primary(attribute)
    spec = ELEMENTS.get(attribute)
    if spec is None:
        return 0.0
    fplan = forecast_plan()
    if fplan is None:
        return 0.0
    day, cc = fplan["primary"]
    try:
        init = _init_epoch(day, cc)
    except ValueError:
        return 0.0
    n = len(_forecast_hours(spec.get("accum", False), _published_hours(day, cc)))
    token = init + 0.01 * n
    if fplan["extension"] is not None:
        token += 1e-4 * ((init - _init_epoch(*fplan["extension"])) / 3600.0)
    return token


def grid_mtime(attribute):
    """Newest on-disk mtime of the records backing `attribute`, or 0.0 — the
    freshness signal for NBM bundles."""
    attribute = _primary(attribute)
    spec = ELEMENTS.get(attribute)
    if spec is None:
        return 0.0
    fplan = forecast_plan()
    if fplan is None:
        return 0.0
    var = spec["var"]
    newest = 0.0
    for cyc in (fplan["primary"], fplan["extension"]):
        if cyc is None:
            continue
        for fhour in _forecast_hours(spec.get("accum", False), _published_hours(*cyc)):
            try:
                newest = max(newest, os.path.getmtime(_record_path(cyc[0], cyc[1], fhour, var)))
            except OSError:
                continue
    return newest


# --- Area fitting (stage 1 time; stage 2 space via fit_area_dense) ----------

def _fit_column(raw, epochs, start_epoch, convert, accumulate):
    """Per-point temporal fit — delegates to the SHARED interp.fit_column so
    NBM/AQI fitting semantics stay identical (see lib.interp)."""
    from . import interp
    return interp.fit_column(raw, epochs, start_epoch, convert, accumulate,
                             fill=_FILL)


def _area_block(index, area):
    """The block of native grid cells covering the area's box, using the grid
    index's box query. Returns:
      a GridBlock          -> use exactly these cells
      _NO_OVERLAP          -> the box is outside the grid (no data there)
      None                 -> box query unavailable (KD-tree index, or an area
                              without bounds); caller falls back to the
                              nearest-cell lattice."""
    box_cells = getattr(index, "box_cells", None)
    if box_cells is None:
        return None
    try:
        b = area.requested_bounds
    except AttributeError:
        return None
    try:
        block = box_cells(b["s"], b["n"], b["w"], b["e"])
    except Exception:
        logger.warning("NBM box query failed; falling back to the lattice",
                       exc_info=True)
        return None
    return _NO_OVERLAP if block is None else block


_NO_OVERLAP = object()


def fit_area(area, attribute, accumulate=False, window=None):
    """Resolve an area's NBM field into per-cell splines over the forecast
    series (epoch -> display value). Returns:
    {start, end, points:[MapCoordinate], splines:[...], units, nonneg} or None.
    Points with < 2 valid samples are dropped.

    With the pyproj grid index, the points are the ACTUAL NBM grid cells in the
    block covering the area's box (no nearest-neighbor resampling, so no
    duplicated cells), and the fit also carries a "block" entry so
    fit_area_dense can densify in grid space. With the KD-tree fallback, the
    points are the area's lat/lon lattice snapped to the nearest cell (the
    previous behavior).

    With a `window` = (lo, hi, margin), only the records around [lo, hi] are read (see _load_window) and the fit
    covers just them: for the times in [lo, hi] it is the whole-cycle fit's value to within what `margin` allows
    (a cubic spline is global, but a record's pull on it shrinks about 3.7x per record away), and an
    accumulation's AMOUNTS are exact (its monotone fit is local and its running total starts at the window).
    The fit then also says "edges": whether it reaches the forecast's first and last record."""
    import numpy as np
    from .area import MapCoordinate

    spec = ELEMENTS.get(attribute)
    if spec is None:
        return None
    grid = _grid_for(attribute, window) if window is not None else _grid_for(attribute)
    if grid is None or grid["tree"] is None or not grid["frames"]:
        return None

    block = _area_block(grid["tree"], area)
    if block is _NO_OVERLAP:
        return None
    if block is not None:
        idx = block.flat
        pt_lats, pt_lons = block.lats, block.lons
    else:
        coords = list(area.map_coordinates)
        if not coords:
            return None
        pts = np.array([[c.lat, c.lon] for c in coords])
        _, idx = grid["tree"].query(pts, k=1)
        pt_lats, pt_lons = pts[:, 0], pts[:, 1]

    epochs = np.array([e for e, _ in grid["frames"]], dtype=float)
    # Gather only the selected cells from each frame. (Stacking whole frames
    # first would copy every ~3.7M-cell grid for every fit.)
    series = np.vstack([_cells(v, idx, spec) for _, v in grid["frames"]])
    if window is not None and _window_too_thin(series, epochs, window, accumulate, grid.get("edges", (True, True))):
        lo, hi, margin = window                    # some cell has too few usable records read: read more
        return fit_area(area, attribute, accumulate, window=(lo, hi, 2 * margin + 1))

    convert = spec["convert"]
    # For ACCUMULATION, anchor the cumulative zero at the cycle init (f000) —
    # the start of the first block — not at the first SAMPLED epoch (the first
    # block's end), so the series begins at init and the first block ramps
    # from 0. The grid records the init epoch; a grid without it (tests) falls
    # back to "first epoch minus the first block's length". For OBSERVATION,
    # the first epoch is the value's own time, so start stays at epochs[0].
    if accumulate:
        init = grid.get("init")
        if init is not None and init < epochs[0]:
            start_epoch = int(init)
        else:
            first_block_h = _accum_interval_for(_accum_hours()[0])
            start_epoch = int(epochs[0]) - first_block_h * 3600
    else:
        start_epoch = int(epochs[0])
    out_points = []
    out_splines = []
    kept = []          # block position (row-major) of each kept point
    for col in range(series.shape[1]):
        sp = _fit_column(series[:, col], epochs, start_epoch, convert, accumulate)
        if sp is None:
            continue
        out_points.append(MapCoordinate(lat=float(pt_lats[col]),
                                        lon=float(pt_lons[col])))
        out_splines.append(sp)
        kept.append(col)

    if not out_splines:
        return None
    fit = {
        "start": start_epoch,
        "end": int(epochs[-1]),
        "points": out_points,
        "splines": out_splines,
        "units": spec["units"],
        "nonneg": spec["nonneg"],
        # The times the data actually exists at (plus the zero anchor for an
        # accumulation), so a re-fit can use exactly these as knots.
        "knots": (np.concatenate(([float(start_epoch)], epochs))
                  if accumulate and start_epoch < epochs[0] else epochs),
    }
    if block is not None:
        fit["block"] = {"block": block, "positions": np.asarray(kept)}
    if window is not None:
        fit["edges"] = grid.get("edges", (True, True))
        fit["records"] = None if grid.get("whole") else len(grid["frames"])     # (None: the whole grid, in memory)
    return fit


def _window_too_thin(series, epochs, window, accumulate, edges):
    """True if a windowed fit's records don't stand in for the whole cycle at some cell. Missing values (the
    fill) are left out of a fit, so what counts is the USABLE records: a cell's spline needs `margin` of them on
    each side of [lo, hi] (unless the window already reaches that end of the forecast), and an accumulation's
    cell is only kept with one at all (with none read, the rest of the cycle may still have one)."""
    from . import interp
    if edges[0] and edges[1]:
        return False                               # (the whole cycle was read)
    lo, hi, margin = window
    valid = interp.usable(series, _FILL)           # (the same test the fit uses)
    if accumulate:
        return not bool(valid.any(axis=0).all())
    before = valid[epochs < lo].sum(axis=0)
    after = valid[epochs > hi].sum(axis=0)
    ok = ((before >= margin) | edges[0]) & ((after >= margin) | edges[1])
    return not bool(ok.all())


WR_NBM_UPSAMPLE = "WR_NBM_UPSAMPLE"
_DENSE_KNOT_CAP = 200


def fit_area_dense(area, attribute, accumulate=False, upsample=None):
    """Spatially densified fit (shared lib.interp two-stage), identical in
    spirit to the NAQFC dense fit. Pass-through to fit_area at upsample<=1."""
    import numpy as np
    from scipy.interpolate import CubicSpline, PchipInterpolator
    from .area import MapCoordinate
    from . import interp

    k = interp.upsample_env(WR_NBM_UPSAMPLE) if upsample is None else max(int(upsample), 1)
    fit = fit_area(area, attribute, accumulate=accumulate)
    if k <= 1 or fit is None:
        return fit

    pts = fit["points"]
    if not pts:
        return fit
    # Re-fit at the ACTUAL forecast times (every published hour) rather than an
    # evenly spaced grid: exact at every data point, and no cap that would thin
    # out the hourly opening days over the full ~11-day horizon.
    knots = fit.get("knots")
    if knots is not None and np.asarray(knots).size >= 2:
        epochs = np.unique(np.asarray(knots, dtype=float))
    else:
        span = max(1, int(fit["end"]) - int(fit["start"]))
        n_knots = min(_DENSE_KNOT_CAP, max(2, span // 3600 + 1))
        epochs = np.linspace(fit["start"], fit["end"], num=n_knots, dtype=float)

    def _refit(values, ep):
        v = np.asarray(values, dtype=float)
        good = np.isfinite(v)
        if good.sum() < 2:
            return None
        try:
            return PchipInterpolator(ep[good], v[good]) if accumulate \
                else CubicSpline(ep[good], v[good])
        except Exception:
            return None

    blk = fit.get("block")
    if blk is not None:
        # Native NBM cells: densify in grid (row, col) space, where the block
        # is a regular grid.
        block = blk["block"]
        dense = interp.densify_block(block.shape, blk["positions"], epochs,
                                     fit["splines"], _refit, k, block.latlon)
    else:
        lats = np.array([p.lat for p in pts], dtype=float)
        lons = np.array([p.lon for p in pts], dtype=float)
        dense = interp.densify_fit(lats, lons, epochs, fit["splines"], _refit, k)
    if dense is None:
        return fit
    d_lats, d_lons, d_splines = dense
    out_points, out_splines = [], []
    for la, lo, sp in zip(d_lats, d_lons, d_splines):
        if sp is None:
            continue
        out_points.append(MapCoordinate(lat=float(la), lon=float(lo)))
        out_splines.append(sp)
    if not out_splines:
        return fit
    return {
        "start": fit["start"], "end": fit["end"],
        "points": out_points, "splines": out_splines,
        "units": fit["units"], "nonneg": fit["nonneg"],
    }
