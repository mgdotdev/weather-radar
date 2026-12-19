"""ECMWF IFS (the "European model") open data as a forecast source (see lib/source.py).

ECMWF publishes its deterministic IFS forecast free under CC-BY-4.0 at https://data.ecmwf.int/forecasts as GRIB2:
a global 0.25 degree regular lat/lon grid, four cycles a day (00, 06, 12, 18 UTC), hourly-aligned steps every 3
hours to +144 h, and for 00 and 12 UTC every 6 hours on to +360 h. One file per step; an .index beside it lists
each record's byte range, so a record is fetched alone, as the NBM's are (lib/nbm.py).

What this source serves, and from which records (the IFS publishes no visibility, apparent temperature or gust
that is one thing at every step, so those layers are not offered under it; see ForecastSource.attributes):

    temperature 2t, dewpoint 2d, relative-humidity (from 2t and 2d), wind-speed (from 10u, 10v), wind-u / wind-v,
    the wind vector layer, sky-cover tcc, quantitative-precipitation tp and snowfall-amount sf.

`tp` and `sf` are running totals from the start of the forecast; the fit takes each interval's amount (the
difference of neighbouring steps) like the NBM's per-interval blocks. `sf` is snowfall as WATER equivalent:
depth is that times WR_IFS_SNOW_RATIO (default 10, i.e. 10 inches of snow to 1 of water), because the model
publishes no depth. The ratio really varies from about 6 (wet snow near freezing) to 20 and more (cold powder).

STITCHED FORECASTS. The 06 and 18 UTC cycles stop at +144 h, the 00 and 12 UTC ones run to +360 h, so the newest
cycle is often the shorter. The forecast is then the newest cycle for as far as it goes, carried on by the newest
older cycle that goes further (see forecast_plan): every hour comes from the latest data there is for it. Running
totals (precipitation, snow) are kept continuous across the seam: the older cycle's amounts start from its own
total AT the seam, so no interval is counted twice or lost.

Structure mirrors lib/nbm.py (cycle resolution, record fetch through the cache writer, decoded frames every
worker memory-maps, a parsed grid per attribute) and the fit itself is shared (lib/areafit.py).
"""

import logging
import math
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone

from . import decoded

logger = logging.getLogger(__name__)

IFS_BASE = os.environ.get("IFS_BASE_URL", "https://data.ecmwf.int/forecasts").rstrip("/")
CACHE_ROOT = os.environ.get("CACHE_DIR", "/tmp")
IFS_DIR = os.path.join(CACHE_ROOT, "weather-radar-ifs")

CYCLES = ("18", "12", "06", "00")
WR_IFS_UPSAMPLE = "WR_IFS_UPSAMPLE"
WR_IFS_SNOW_RATIO = "WR_IFS_SNOW_RATIO"
DEFAULT_UPSAMPLE = 4            # 0.25 degrees is ~28 km: densify so the map is not blocky
DEFAULT_SNOW_RATIO = 10.0

_CYCLE_RECHECK_SECONDS = int(os.environ.get("IFS_CYCLE_RECHECK_SECONDS", "900"))
_CYCLE_PENDING_RECHECK_SECONDS = int(os.environ.get("IFS_CYCLE_PENDING_RECHECK_SECONDS", "60"))
_CYCLE_SETTLE_SECONDS = int(os.environ.get("IFS_CYCLE_SETTLE_SECONDS", "10800"))
_FAIL_RECHECK_SECONDS = int(os.environ.get("IFS_FAIL_RECHECK_SECONDS", "60"))
_INCOMPLETE_RETRY_SECONDS = int(os.environ.get("IFS_INCOMPLETE_RETRY_SECONDS", "60"))
_IDX_CONCURRENCY = int(os.environ.get("IFS_IDX_CONCURRENCY", "8"))


def snow_ratio():
    """Inches of snow per inch of water for the snowfall layer (WR_IFS_SNOW_RATIO; bad values mean the default)."""
    try:
        r = float(os.environ.get(WR_IFS_SNOW_RATIO, DEFAULT_SNOW_RATIO))
    except (TypeError, ValueError):
        return DEFAULT_SNOW_RATIO
    return r if math.isfinite(r) and r > 0 else DEFAULT_SNOW_RATIO


def steps_for(cc):
    """The forecast steps (hours) ECMWF publishes for cycle `cc`: 3-hourly to 144, and 6-hourly to 360 at 00/12."""
    steps = list(range(0, 145, 3))
    if cc in ("00", "12"):
        steps += list(range(150, 361, 6))
    return steps


# --- Elements ------------------------------------------------------------------------------------------------

_K_TO_F = lambda k: (float(k) - 273.15) * 9.0 / 5.0 + 32.0
_MS_TO_MPH = lambda v: float(v) * 2.2369362920544
_M_TO_IN = lambda v: float(v) * 39.3700787


def _snow_depth_in(m_water):
    return float(m_water) * snow_ratio() * 39.3700787


def _relative_humidity(t_k, d_k):
    """Percent, from the 2 m temperature and dewpoint (Magnus formula, over water)."""
    import numpy as np
    t = np.asarray(t_k, dtype=float) - 273.15
    d = np.asarray(d_k, dtype=float) - 273.15
    a, b = 17.625, 243.04
    return np.clip(100.0 * np.exp(a * d / (b + d)) / np.exp(a * t / (b + t)), 0.0, 100.0)


def _speed(u, v):
    import numpy as np
    return np.hypot(np.asarray(u, dtype=float), np.asarray(v, dtype=float))


# attribute -> {"inputs": the records read (ECMWF short names), "fn": how they combine (None: the one input),
#               "convert": native value -> display value, "units", "nonneg", "accum": the inputs are running totals}
ELEMENTS = {
    "temperature": {"inputs": ("2t",), "fn": None, "convert": _K_TO_F, "units": "degF", "nonneg": False, "accum": False},
    "dewpoint": {"inputs": ("2d",), "fn": None, "convert": _K_TO_F, "units": "degF", "nonneg": False, "accum": False},
    "relative-humidity": {"inputs": ("2t", "2d"), "fn": _relative_humidity, "convert": None,
                          "units": "percent", "nonneg": True, "accum": False},
    "wind-speed": {"inputs": ("10u", "10v"), "fn": _speed, "convert": _MS_TO_MPH, "units": "mph",
                   "nonneg": True, "accum": False},
    "wind-u": {"inputs": ("10u",), "fn": None, "convert": _MS_TO_MPH, "units": "mph", "nonneg": False, "accum": False},
    "wind-v": {"inputs": ("10v",), "fn": None, "convert": _MS_TO_MPH, "units": "mph", "nonneg": False, "accum": False},
    "sky-cover": {"inputs": ("tcc",), "fn": None, "convert": lambda f: float(f) * 100.0, "units": "percent",
                  "nonneg": True, "accum": False},
    "quantitative-precipitation": {"inputs": ("tp",), "fn": None, "convert": _M_TO_IN, "units": "in",
                                   "nonneg": True, "accum": True},
    "snowfall-amount": {"inputs": ("sf",), "fn": None, "convert": _snow_depth_in, "units": "in",
                        "nonneg": True, "accum": True},
}
# The wind layer: east and north parts only (the IFS has no gust spread, and no single gust record across steps).
VECTORS = {"wind": ("wind-u", "wind-v")}
VECTOR_REQUIRED = 2


def supports(attribute):
    return attribute in ELEMENTS or attribute in VECTORS


def _primary(attribute):
    return VECTORS[attribute][0] if attribute in VECTORS else attribute


# --- HTTP + cycle resolution -------------------------------------------------------------------------------------

def _http_fetch(url, rng=None, timeout=60):
    """(status, bytes): see nbm._http_fetch (the same session, retries and User-Agent)."""
    from . import nbm
    return nbm._http_fetch(url, rng=rng, timeout=timeout)


def _step_base(day, cc, step):
    return f"{IFS_BASE}/{day}/{cc}z/ifs/0p25/oper/{day}{cc}0000-{step}h-oper-fc"


def _file_url(day, cc, step):
    return _step_base(day, cc, step) + ".grib2"


def _index_url(day, cc, step):
    return _step_base(day, cc, step) + ".index"


_TRANSIENT = object()           # an index that couldn't be fetched right now (as opposed to None: not there)
_INDEX_CACHE = {}               # index url -> {param: (offset, length)}; a published step never changes
_INDEX_LOCK = threading.Lock()


def _parse_index(text):
    import json
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if rec.get("levtype") == "sfc" or rec.get("levtype") is None:
                out.setdefault(rec["param"], (int(rec["_offset"]), int(rec["_length"])))
        except (ValueError, KeyError, TypeError):
            continue
    return out


def _fetch_index(day, cc, step):
    """{param: (offset, length)} for one step's file, None if it isn't published, _TRANSIENT if unreachable now."""
    url = _index_url(day, cc, step)
    with _INDEX_LOCK:
        hit = _INDEX_CACHE.get(url)
    if hit is not None:
        return hit
    status, data = _http_fetch(url)
    if status == "missing":
        return None
    if status != "ok" or data is None:
        return _TRANSIENT
    parsed = _parse_index(data.decode("utf-8", "replace"))
    if not parsed:
        return None
    with _INDEX_LOCK:
        _INDEX_CACHE[url] = parsed
    return parsed


_CYCLE_CACHE = {"resolved": None, "at": 0.0, "ttl": None, "failed_at": None}
_CYCLE_LOCK = threading.Lock()
_CYCLE_PROBE_LOCK = threading.Lock()
_PENDING_SINCE = {}


def cycle_init_epoch(day, cc):
    return int(datetime.strptime(day + cc, "%Y%m%d%H").replace(tzinfo=timezone.utc).timestamp())


def latest_cycle(force=False):
    """(day, cc) of the newest cycle whose LAST step is published (ECMWF uploads a cycle's steps over an hour or
    two, shortest first, and a cycle used half-published would show a forecast a few days long), cached for a
    while. A newer cycle still uploading is looked at again every minute; one that stays partial for more than
    IFS_CYCLE_SETTLE_SECONDS is used once its +144 h step is there. None when nothing can be reached."""
    def cached():
        now = time.time()
        with _CYCLE_LOCK:
            ttl = _CYCLE_CACHE.get("ttl") or _CYCLE_RECHECK_SECONDS
            if not force and _CYCLE_CACHE["resolved"] is not None and now - _CYCLE_CACHE["at"] < ttl:
                return _CYCLE_CACHE["resolved"], True
            failed = _CYCLE_CACHE.get("failed_at")
            if not force and failed is not None and now - failed < _FAIL_RECHECK_SECONDS:
                return _CYCLE_CACHE["resolved"], True
            return _CYCLE_CACHE["resolved"], False

    answer, done = cached()
    if done:
        return answer
    if not _CYCLE_PROBE_LOCK.acquire(blocking=answer is None):
        return answer
    try:
        answer, done = cached()
        if done:
            return answer
        return _probe_latest_cycle(answer)
    finally:
        _CYCLE_PROBE_LOCK.release()


def _probe_latest_cycle(previous):
    now = time.time()
    today = datetime.now(timezone.utc)
    resolved, pending, reached = None, False, False
    for ago in (0, 1):
        day = (today - timedelta(days=ago)).strftime("%Y%m%d")
        for cc in CYCLES:
            if ago == 0 and int(cc) > today.hour:
                continue
            steps = steps_for(cc)
            last = _fetch_index(day, cc, steps[-1])
            if last is _TRANSIENT:
                continue
            reached = True
            key = (day, cc)
            if last is not None:
                resolved = key
                break
            first = _fetch_index(day, cc, steps[1])          # (started, not finished?)
            if first is None or first is _TRANSIENT:
                continue
            since = _PENDING_SINCE.setdefault(key, now)
            if now - since >= _CYCLE_SETTLE_SECONDS and _fetch_index(day, cc, 144) not in (None, _TRANSIENT):
                logger.warning("IFS cycle %s/%s is still missing steps after %d min; using it anyway", day, cc,
                               int((now - since) // 60))
                resolved = key
                break
            pending = True
        if resolved:
            break
    if resolved is None:
        with _CYCLE_LOCK:
            first_failure = _CYCLE_CACHE.get("failed_at") is None
            _CYCLE_CACHE["failed_at"] = time.time()
        if first_failure and not reached:
            logger.warning("IFS: no cycle could be reached; %s", "staying on the one in use" if previous else
                           "no forecast until then")
        return previous
    with _CYCLE_LOCK:
        _CYCLE_CACHE.update(resolved=resolved, at=now, failed_at=None,
                            ttl=_CYCLE_PENDING_RECHECK_SECONDS if pending else None)
    for key in [k for k in _PENDING_SINCE if k <= resolved]:
        _PENDING_SINCE.pop(key, None)
    if resolved != previous:
        logger.warning("IFS latest cycle: %s/%sz", *resolved)
        keep = [resolved] + [k for k in (_EXTENSION.get(resolved),) if k]
        keep += [c for c in _earlier_cycles(*resolved, _EXTENSION_LOOKBACK)]     # (the extension is one of these)
        _drop_old_indexes(keep)
    return resolved


def _drop_old_indexes(keep):
    """Forget the cached indexes of every cycle but those in `keep` ((day, cc) pairs)."""
    marks = [f"/{day}/{cc}z/" for day, cc in keep]
    with _INDEX_LOCK:
        for url in [u for u in _INDEX_CACHE if not any(m in u for m in marks)]:
            del _INDEX_CACHE[url]


# --- The forecast plan: the newest cycle, carried on by an older one that goes further ---------------------------------

_EXTENSION = {}                 # primary (day, cc) -> extension (day, cc) or None, once found
_EXTENSION_LOOKBACK = 8         # cycles before the primary looked at (two days)


def _last_valid(day, cc):
    return cycle_init_epoch(day, cc) + steps_for(cc)[-1] * 3600


def _earlier_cycles(day, cc, n):
    t = datetime.strptime(day + cc, "%Y%m%d%H").replace(tzinfo=timezone.utc)
    for i in range(1, n + 1):
        u = t - timedelta(hours=6 * i)
        yield u.strftime("%Y%m%d"), u.strftime("%H")


def extension_cycle(primary):
    """The newest cycle older than `primary` whose whole forecast is published and reaches further, or None (the
    primary is already the longest: a 00/12 UTC cycle). Looked up once per primary; an unreachable index only
    postpones the answer."""
    if primary is None:
        return None
    with _CYCLE_LOCK:
        if primary in _EXTENSION:
            return _EXTENSION[primary]
    reach = _last_valid(*primary)
    found, unsure = None, False
    for day, cc in _earlier_cycles(*primary, _EXTENSION_LOOKBACK):
        if _last_valid(day, cc) <= reach:
            continue
        index = _fetch_index(day, cc, steps_for(cc)[-1])
        if index is _TRANSIENT:
            unsure = True
            continue
        if index is not None:
            found = (day, cc)
            break
    if found is not None or not unsure:
        with _CYCLE_LOCK:
            _EXTENSION[primary] = found
            for k in [k for k in _EXTENSION if k < primary]:
                del _EXTENSION[k]
    if found is not None:
        logger.warning("IFS forecast: %s/%sz carried on past +%dh by %s/%sz", *primary, steps_for(primary[1])[-1], *found)
    return found


def forecast_plan():
    """What the forecast is read from, or None when no cycle can be reached:
        {"primary": (day, cc), "steps": [...],               every step of the newest complete cycle,
         "extension": (day, cc) | None, "ext_steps": [...],   the older cycle's steps valid after the primary's last,
         "base": step | None,                                 its step valid AT that seam (a running total's start),
         "seam": epoch,                                        when the primary's forecast ends,
         "init": epoch}                                        the primary's start (a running total's zero)."""
    primary = latest_cycle()
    if primary is None:
        return None
    day, cc = primary
    steps = steps_for(cc)
    seam = cycle_init_epoch(day, cc) + steps[-1] * 3600
    plan = {"primary": primary, "steps": steps, "extension": None, "ext_steps": [], "base": None,
            "seam": seam, "init": cycle_init_epoch(day, cc)}
    ext = extension_cycle(primary)
    if ext is not None:
        e_init = cycle_init_epoch(*ext)
        e_steps = steps_for(ext[1])
        plan["extension"] = ext
        plan["ext_steps"] = [st for st in e_steps if e_init + st * 3600 > seam]
        at_seam = [st for st in e_steps if e_init + st * 3600 <= seam]
        plan["base"] = at_seam[-1] if at_seam else None
    return plan


# --- Records -------------------------------------------------------------------------------------------------------

def _record_path(day, cc, step, param):
    return os.path.join(IFS_DIR, f"ifs.{day}.{cc}.s{step:03d}.{param}.grib2")


def _valid_grib(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GRIB"
    except OSError:
        return False


def _parse_record(path, want_index=True):
    """(grid index or None, valid-time epoch, float values) of one single-message GRIB2 record."""
    import numpy as np
    import eccodes as ec
    from .gridindex import index_from_message, uniform_scan_values

    with open(path, "rb") as f:
        gid = ec.codes_grib_new_from_file(f)
        if gid is None:
            return None, None, None
        try:
            index = index_from_message(gid) if want_index else None
            vals = uniform_scan_values(np.asarray(ec.codes_get_values(gid), dtype=float),
                                       lambda k: ec.codes_get(gid, k))
            vd, vt = ec.codes_get(gid, "validityDate"), ec.codes_get(gid, "validityTime")
            when = datetime(vd // 10000, (vd // 100) % 100, vd % 100, vt // 100, vt % 100, tzinfo=timezone.utc)
            return index, int(when.timestamp()), vals
        finally:
            ec.codes_release(gid)


_DECODED_NAME = re.compile(r"^ifs\.(\d{8})\.(\d{2})\.(s\d{3}\.[^.]+\.grib2)" + re.escape(decoded.SUFFIX) + "$")


def save_decoded(path, blob):
    """Write one decoded file (what the writer does for write_decoded_grid), and drop the same record of older
    cycles (its decoded file and its GRIB), so only the latest cycle's are kept. Returns "ok"."""
    decoded.save(path, blob)
    m = _DECODED_NAME.match(os.path.basename(path))
    if m:
        here = (m.group(1), m.group(2))
        folder = os.path.dirname(path)
        for name in os.listdir(folder):
            o = re.match(r"^ifs\.(\d{8})\.(\d{2})\.(s\d{3}\.[^.]+\.grib2)(" + re.escape(decoded.SUFFIX) + ")?$", name)
            if o and o.group(3) == m.group(3) and (o.group(1), o.group(2)) < here:
                try:
                    os.unlink(os.path.join(folder, name))
                except OSError:
                    pass
    return "ok"


def _resolve(day, cc, step, param):
    """("fresh", path) | ("fetch", spec) | ("miss", None) | ("retry", None) for one (step, record). A published
    record never changes, so one on disk is current."""
    path = _record_path(day, cc, step, param)
    if os.path.exists(path) and _valid_grib(path):
        return "fresh", path
    index = _fetch_index(day, cc, step)
    if index is _TRANSIENT:
        return "retry", None
    if index is None or param not in index:
        return "miss", None
    off, length = index[param]
    return "fetch", {"url": _file_url(day, cc, step), "path": path, "rng": f"{off}-{off + length - 1}"}


def _fetch_inline(spec):
    status, data = _http_fetch(spec["url"], rng=spec["rng"])
    if status != "ok" or not data or data[:4] != b"GRIB":
        return False
    os.makedirs(IFS_DIR, exist_ok=True)
    tmp = spec["path"] + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, spec["path"])
    except OSError:
        logger.warning("IFS record write failed %s", spec["path"], exc_info=True)
        return False
    return True


def _read_param(day, cc, param, steps, tree=None):
    """Fetch what isn't on disk and parse every record of `param` for `steps`: (grid index, {step: (epoch, values)},
    number of steps skipped for a passing reason)."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=_IDX_CONCURRENCY) as ex:
        resolved = list(ex.map(lambda s: (s, _resolve(day, cc, s, param)), steps))
    ready, fetch, skipped = {}, [], 0
    for step, (kind, payload) in resolved:
        if kind == "fresh":
            ready[step] = payload
        elif kind == "fetch":
            fetch.append((step, payload))
        elif kind == "retry":
            skipped += 1
    if fetch:
        done = False
        try:
            from . import cachewriter
            from . import nbm
            ua = nbm._nbm_user_agent()
            batch = [{"url": s["url"], "path": s["path"], "force": True, "rng": s["rng"],
                      "headers": {"User-Agent": ua}, "stamp_expires": False} for _, s in fetch]
            oks = cachewriter.ensure_binary_many(batch)
            done = True
            for (step, s), ok in zip(fetch, oks):
                if ok and os.path.exists(s["path"]) and _valid_grib(s["path"]):
                    ready[step] = s["path"]
                else:
                    skipped += 1
        except Exception:
            done = False
        if not done:                                   # no writer to talk to (a script, a test): fetch here
            for step, s in fetch:
                if _fetch_inline(s):
                    ready[step] = s["path"]
                else:
                    skipped += 1

    frames = {}
    for step in sorted(ready):
        path = ready[step]
        try:
            hit = None if tree is None else decoded.open_frame(path + decoded.SUFFIX, newer_than=path)
            if hit is not None:
                t, (epoch, vals) = None, hit
            else:
                t, epoch, vals = _parse_record(path, want_index=(tree is None))
                if epoch is not None:
                    vals = decoded.keep(path + decoded.SUFFIX, epoch, vals, newer_than=path)
        except Exception:
            logger.warning("IFS parse failed for %s", path, exc_info=True)
            continue
        if epoch is None:
            continue
        if tree is None:
            tree = t
        frames[step] = (epoch, vals)
    return tree, frames, skipped


# --- Parsed grids ------------------------------------------------------------------------------------------------------

_GRID_CACHE = {}
_GRID_CACHE_LOCK = threading.Lock()
# One record's frames, shared by every element made from it (2t: temperature and humidity; 10u: the wind's speed
# and east part), so each is fetched, decoded and mapped once per cycle. A read with records missing for a passing
# reason is kept only until the retry.
_PARAM_CACHE = {}               # (day, cc, param) -> its frames; only the current plan's cycles are kept


def _param_frames(day, cc, param, steps, tree=None):
    key = (day, cc, param)
    want = tuple(steps)
    with _GRID_CACHE_LOCK:
        hit = _PARAM_CACHE.get(key)
    if hit is not None and hit["steps"] == want and (hit["retry_at"] is None or time.time() < hit["retry_at"]):
        return (tree if tree is not None else hit["tree"]), hit["frames"], hit["skipped"]
    got_tree, frames, skipped = _read_param(day, cc, param, steps, tree)
    with _GRID_CACHE_LOCK:
        _PARAM_CACHE[key] = {"steps": want, "tree": got_tree, "frames": frames, "skipped": skipped,
                             "retry_at": (time.time() + _INCOMPLETE_RETRY_SECONDS) if skipped else None}
    return got_tree, frames, skipped


def _forget_other_cycles(plan):
    keep = {plan["primary"], plan["extension"]}
    with _GRID_CACHE_LOCK:
        for k in [k for k in _PARAM_CACHE if (k[0], k[1]) not in keep]:
            del _PARAM_CACHE[k]


def _combine(spec, per_param, steps, prev=None):
    """The element's frames from one cycle's records: [(epoch, vals)] over the steps every input has. For a running
    total each frame is (this step's total, the previous step's), and `prev` = (epoch, total) is where the chain
    starts (the seam's record, for an extension); without it the first step only starts the chain."""
    common = [st for st in steps if all(st in per_param[p] for p in spec["inputs"])]
    if spec["accum"]:
        total = per_param[spec["inputs"][0]]
        out = []
        for st in common:
            epoch, vals = total[st]
            if prev is not None and epoch > prev[0]:
                out.append((epoch, (vals, prev[1])))
            prev = (epoch, vals)
        return out
    return [(per_param[spec["inputs"][0]][st][0], tuple(per_param[p][st][1] for p in spec["inputs"]))
            for st in common]


def _load_grid(attribute):
    """The parsed grid behind `attribute`: {"key", "tree", "frames": [(epoch, vals)], "init", "retry_at", "cycles"}
    where each frame's `vals` is the tuple of arrays the element is made from (for a running total, this step's
    total and the previous one's), or None. The frames are the newest cycle's, then (see forecast_plan) the older
    cycle's beyond it. Memoized per attribute and plan."""
    spec = ELEMENTS.get(attribute)
    if spec is None:
        return None
    plan = forecast_plan()
    if plan is None:
        return None
    day, cc = plan["primary"]
    key = (plan["primary"], plan["extension"], attribute, len(plan["steps"]), len(plan["ext_steps"]))
    with _GRID_CACHE_LOCK:
        cached = _GRID_CACHE.get(attribute)
        if cached is not None and cached["key"] == key and (cached.get("retry_at") is None
                                                            or time.time() < cached["retry_at"]):
            return cached
    _forget_other_cycles(plan)

    tree, per_param, skipped = None, {}, 0
    for param in spec["inputs"]:
        tree, frames, n = _param_frames(day, cc, param, plan["steps"], tree)
        per_param[param] = frames
        skipped += n
    if tree is None:
        return None
    frames = _combine(spec, per_param, plan["steps"])

    carried = 0
    if plan["extension"] is not None and plan["ext_steps"]:
        eday, ecc = plan["extension"]
        e_steps = ([plan["base"]] if spec["accum"] and plan["base"] is not None else []) + plan["ext_steps"]
        e_param, e_skipped = {}, 0
        for param in spec["inputs"]:
            _t, f, n = _param_frames(eday, ecc, param, e_steps, tree)
            e_param[param] = f
            e_skipped += n
        skipped += e_skipped
        if spec["accum"]:
            base = e_param[spec["inputs"][0]].get(plan["base"]) if plan["base"] is not None else None
            # (without the seam's total the older cycle's amounts can't be told apart from what the primary has
            # already counted: leave it out rather than count it twice)
            tail = _combine(spec, e_param, plan["ext_steps"], prev=base) if base is not None else []
        else:
            tail = _combine(spec, e_param, plan["ext_steps"])
        last = frames[-1][0] if frames else -math.inf
        tail = [fr for fr in tail if fr[0] > max(last, plan["seam"] - 1)]
        frames = frames + tail
        carried = len(tail)
    if not frames:
        return None
    result = {"key": key, "tree": tree, "frames": frames, "init": plan["init"], "cycles": key[:2],
              "retry_at": (time.time() + _INCOMPLETE_RETRY_SECONDS) if skipped else None}
    with _GRID_CACHE_LOCK:
        _GRID_CACHE[attribute] = result
    ext = ("; %d more from %s/%sz" % ((carried,) + plan["extension"])) if plan["extension"] else ""
    if skipped:
        logger.warning("IFS parsed %s: %d frames (cycle %s/%s%s), %d record(s) unavailable right now; retrying in %ds",
                       attribute, len(frames), day, cc, ext, skipped, _INCOMPLETE_RETRY_SECONDS)
    else:
        logger.warning("IFS parsed %s: %d frames (cycle %s/%s%s)", attribute, len(frames), day, cc, ext)
    return result


def _cells_for(spec):
    """A function reading the element's values at cells `idx` from one frame of its grid."""
    fn = spec["fn"]
    if spec["accum"]:
        return lambda vals, idx: (vals[0][idx].astype("float64") - vals[1][idx].astype("float64"))
    if fn is None:
        return lambda vals, idx: vals[0][idx]
    return lambda vals, idx: fn(*[v[idx] for v in vals])


# --- Fitting -------------------------------------------------------------------------------------------------------------

def fit_area(area, attribute, accumulate=False, window=None):
    """An area's field as per-cell splines (see lib/areafit.fit_from_grid), or None. `window` is accepted for the
    NBM's sake and ignored: the whole grid is read (its frames are memory-mapped, so that is cheap) and the fit
    says it reached both ends."""
    from . import areafit
    spec = ELEMENTS.get(attribute)
    if spec is None:
        return None
    grid = _load_grid(attribute)
    return areafit.fit_from_grid(grid, area, spec["accum"], _cells_for(spec), spec["convert"], spec["units"],
                                 spec["nonneg"], edges=(True, True) if window is not None else None)


def fit_area_dense(area, attribute, accumulate=False, upsample=None):
    from . import areafit, interp
    k = interp.upsample_env(WR_IFS_UPSAMPLE, DEFAULT_UPSAMPLE) if upsample is None else max(int(upsample), 1)
    fit = fit_area(area, attribute)
    return areafit.densify(fit, bool(ELEMENTS[attribute]["accum"]), k) if fit is not None else None


def cycle_token(attribute):
    """Data version: the newest cycle's init epoch plus 0.01 per step of the forecast (its own and those carried on
    from an older cycle), 0.0 if unknown. Changes when a new cycle is taken up, or when the older cycle carrying the
    forecast on is found or changes."""
    if _primary(attribute) not in ELEMENTS:
        return 0.0
    plan = forecast_plan()
    if plan is None:
        return 0.0
    token = plan["init"] + 0.01 * (len(plan["steps"]) + len(plan["ext_steps"]))
    if plan["extension"] is not None:
        token += 1e-4 * ((plan["init"] - cycle_init_epoch(*plan["extension"])) / 3600.0)
    return token


def grid_mtime(attribute):
    """Newest mtime of the records on disk behind `attribute` (both cycles of the plan), or 0.0."""
    names = VECTORS.get(attribute, (attribute,))
    plan = forecast_plan()
    if plan is None:
        return 0.0
    records = [(plan["primary"], st) for st in plan["steps"]]
    if plan["extension"] is not None:
        records += [(plan["extension"], st) for st in ([plan["base"]] if plan["base"] is not None else [])
                    + plan["ext_steps"]]
    newest = 0.0
    for name in names:
        for param in (ELEMENTS.get(name) or {}).get("inputs", ()):
            for (day, cc), step in records:
                try:
                    newest = max(newest, os.path.getmtime(_record_path(day, cc, step, param)))
                except OSError:
                    continue
    return newest


def incomplete(attribute):
    """True if a grid behind `attribute` is loaded here with records missing for a passing reason."""
    with _GRID_CACHE_LOCK:
        return any((_GRID_CACHE.get(n) or {}).get("retry_at") is not None for n in VECTORS.get(attribute, (attribute,)))


def prefetch(attribute):
    for name in VECTORS.get(attribute, (attribute,)):
        _load_grid(name)
