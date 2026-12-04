"""Hot-cache watch list.

The set of "watched" app URLs (maps and graphs) that should always open instantly.
The background builder (server/bundle.py) reads this list and keeps each watched
map's bundle and each watched graph's point series built and current, so
navigating to a watched URL finds everything already computed.

The list itself is held by the cache-writer process (lib/cachewriter.py), which
owns every cache file, including the JSON file the list is persisted to
(`WATCHLIST_PATH`, under CACHE_DIR, so it survives restarts). This module is the
list's logic (`WatchList`) plus the client functions the web workers call; those
go through the writer and raise `HotCacheUnavailable` when it can't be reached.

Standard library only.
"""

import os
import json
import logging
import threading

logger = logging.getLogger(__name__)

CACHE_ROOT = os.environ.get("CACHE_DIR", "/tmp")
WATCHLIST_PATH = os.path.join(CACHE_ROOT, "weather-radar-hotcache-urls.json")


class HotCacheUnavailable(Exception):
    """The cache-writer process (which holds the watch list) can't be reached."""


def normalize_watch_url(url):
    """Strip auth/credential params (currently `token`) from a watched URL so
    the persisted watch-list never stores a secret, and so two requests that
    differ ONLY by their token resolve to the SAME watched url (a token param
    must not fragment the cache/bundle keying). Other params are preserved and
    their order kept stable."""
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
    parts = urlsplit(url)
    kept = [(k, v) for (k, v) in parse_qsl(parts.query, keep_blank_values=True)
            if k != "token"]
    return urlunsplit((parts.scheme, parts.netloc, parts.path,
                       urlencode(kept), parts.fragment))


def _check_url(url):
    """A watched URL must say WHERE: it needs numeric lat and lon."""
    from urllib.parse import urlparse, parse_qs
    q = parse_qs(urlparse(url).query)
    for name in ("lat", "lon"):
        try:
            float(q[name][0])
        except (KeyError, IndexError, TypeError, ValueError):
            raise ValueError(f"URL missing lat/lon: {url}")


# --- Watch list --------------------------------------------------------------

class WatchList:
    def __init__(self):
        self._lock = threading.Lock()
        self._urls = {}                 # watched url -> also keep EVERY model of the legend's dropdown hot for its area?

    # ---- public (manager) API ----
    def watch(self, url, all_models=None):
        """Start keeping `url` hot. The url is normalized (token stripped) so the
        persisted list never holds a secret and two requests differing only by
        their token are the SAME watched url. `all_models` says whether to also build every other
        model of the legend's dropdown for its area (so switching models is instant); None leaves
        that as it was (off for a new url), so watching a url again doesn't switch it off."""
        url = normalize_watch_url(url)
        try:
            _check_url(url)
        except ValueError as e:
            logger.warning("hotcache: cannot watch %s: %s", url, e)
            return json.dumps({"ok": False, "error": str(e)})
        with self._lock:
            if all_models is None:
                all_models = self._urls.get(url, False)
            self._urls[url] = bool(all_models)
            self._persist_locked()
        logger.warning("hotcache: watching %s%s", url, " (every model)" if all_models else "")
        return json.dumps({"ok": True})

    def unwatch(self, url):
        url = normalize_watch_url(url)
        with self._lock:
            existed = url in self._urls
            self._urls.pop(url, None)
            self._persist_locked()
        return json.dumps({"ok": existed})

    def list_watched(self):
        """{"urls": every watched url, "all_models": those among them kept hot for every model}."""
        with self._lock:
            return json.dumps({"urls": sorted(self._urls),
                               "all_models": sorted(u for u, every in self._urls.items() if every)})

    # ---- internals ----
    def _persist_locked(self):
        try:
            tmp = WATCHLIST_PATH + ".tmp"
            with open(tmp, "w") as f:
                # A plain url, or {"url", "all_models": true} for one kept hot for every model.
                json.dump([{"url": u, "all_models": True} if every else u
                           for u, every in sorted(self._urls.items())], f)
            os.replace(tmp, WATCHLIST_PATH)
        except Exception:
            logger.warning("hotcache: failed to persist watch-list", exc_info=True)

    def load_persisted(self):
        try:
            with open(WATCHLIST_PATH, "r") as f:
                urls = json.load(f)
        except Exception:
            return
        if not isinstance(urls, list):
            return                      # valid JSON, but not a list of urls: ignore it
        for entry in urls:
            if isinstance(entry, str):
                self.watch(entry)
            elif isinstance(entry, dict) and isinstance(entry.get("url"), str):
                self.watch(entry["url"], bool(entry.get("all_models")))


# --- Client side (used by the admin API, the builder and the web workers) ------

def _call(name, *args):
    from . import cachewriter
    try:
        return getattr(cachewriter, name)(*args)
    except cachewriter.WriterUnavailable as e:
        raise HotCacheUnavailable() from e


def watch(url, all_models=None):
    return _call("watch", url, all_models)


def unwatch(url):
    return _call("unwatch", url)


def list_watched():
    return _call("list_watched")
