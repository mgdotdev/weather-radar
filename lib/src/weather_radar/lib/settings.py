"""App settings an admin changes at /admin/settings (as opposed to environment variables, fixed at start).

One small JSON file beside the token store (WR_AUTH_DIR, else CACHE_DIR, else /tmp: the persistent volume),
written atomically and re-read whenever its mtime changes, so every worker sees a change on its next request
without any shared state. A setting that was never saved has no entry; its default is the caller's business
(e.g. lib/source.py falls back to WR_FORECAST_SOURCE).

Settings:
    forecast_source        the forecast source (weather model) every page and API request uses: "nbm" or "ifs".
    keep_all_sources_hot   true: the hot cache also keeps every OTHER enabled source built, so switching is cheap.
"""

import json
import logging
import os
import threading

logger = logging.getLogger(__name__)

_DIR = os.environ.get("WR_AUTH_DIR") or os.environ.get("CACHE_DIR") or "/tmp"
PATH = os.path.join(_DIR, "weather-radar-settings.json")

KNOWN = ("forecast_source", "keep_all_sources_hot")

_lock = threading.Lock()
_cache = {"key": None, "values": {}}


def _stat_key(path):
    try:
        st = os.stat(path)
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def load(path=None):
    """Every saved setting, as {name: value} ({} when none is saved or the file can't be read)."""
    path = path or PATH
    key = _stat_key(path)
    with _lock:
        if key is not None and _cache["key"] == (path, key):
            return dict(_cache["values"])
    values = {}
    if key is not None:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                values = {k: v for k, v in data.items() if k in KNOWN}
        except Exception:
            logger.warning("could not read the settings file %s; using the defaults", path, exc_info=True)
    with _lock:
        _cache.update(key=(path, key), values=values)
    return dict(values)


def get(name, default=None, path=None):
    return load(path).get(name, default)


def update(changes, path=None):
    """Save `changes` ({name: value}; None removes a setting, so its default applies again) over what is saved.
    Returns every saved setting. Raises ValueError for an unknown name."""
    path = path or PATH
    unknown = [k for k in changes if k not in KNOWN]
    if unknown:
        raise ValueError("unknown setting(s): %s" % ", ".join(sorted(unknown)))
    with _lock:
        values = {}
        if _stat_key(path) is not None:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    values = {k: v for k, v in data.items() if k in KNOWN}
            except Exception:
                logger.warning("the settings file %s was unreadable; it is rewritten", path, exc_info=True)
        for k, v in changes.items():
            if v is None:
                values.pop(k, None)
            else:
                values[k] = v
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = "%s.tmp%d" % (path, os.getpid())
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(values, f, indent=2, sort_keys=True)
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, path)
        _cache.update(key=None, values={})        # (a same-tick rewrite could keep the mtime: read it again)
    return load(path)
