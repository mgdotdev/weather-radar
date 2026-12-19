"""Single-writer cache process.

All writes to the on-disk caches go through ONE background process. Web workers
are readers only: on a cache miss they ask this process to download or store the
data and wait for it to land atomically, so two workers never race on a file.

Design
------
* The writer process hosts a ``multiprocessing.managers.BaseManager`` server
  listening on a local socket. Web workers (separate uvicorn worker processes)
  connect to it as clients using a shared address + authkey, so the queue is
  shared regardless of how the workers were started (fork or spawn).
* Operations it performs for clients:
    - ``ensure_binary`` / ``ensure_binary_many``: download GRIB data (NBM
      per-record byte ranges, NAQFC files) to a path, atomically, de-duplicated
      per URL(+range) and fanned out over a bounded thread pool.
    - ``write_bundle_layer``: append a layer to a bundle (lib/bundlestore.py).
    - ``write_series_cache``: store a point-series cache file (lib/seriescache.py).
    - ``watch`` / ``unwatch`` / ``list_watched``: the hot-cache watch list (the app
      URLs the bundle builder keeps built; see lib/hotcache.py). It lives here so
      its JSON file has the same single writer as every other cache file.
* Every file is written to a temp file and then ``os.replace``'d into place, so
  readers never observe a partial file.

Only the Python standard library is used (plus ``requests`` for HTTP).
"""

import os
import json
import hashlib
import logging
import threading
import tempfile
import time
import concurrent.futures
from datetime import datetime, timezone
from multiprocessing.managers import BaseManager

import requests


logger = logging.getLogger(__name__)

# Max simultaneous BINARY (GRIB range) fetches in ensure_binary_many. Kept modest
# by default: a burst of dozens of parallel TLS handshakes + DNS lookups to the
# same host (NBM/NAQFC on S3) can overwhelm a constrained container's resolver
# (sporadic getaddrinfo failures) and gains little over a modest pool for ~0.5 MB
# records. Tunable via env.
BINARY_CONCURRENCY = int(os.environ.get("WR_BINARY_CONCURRENCY", "8"))

# Address + auth for the manager socket. A TCP loopback address keeps this
# working across fork/spawn and is trivial to connect to from worker procs.
CACHE_WRITER_HOST = os.environ.get("CACHE_WRITER_HOST", "127.0.0.1")
CACHE_WRITER_PORT = int(os.environ.get("CACHE_WRITER_PORT", "8137"))
CACHE_WRITER_AUTHKEY = os.environ.get("CACHE_WRITER_AUTHKEY", "weather-radar-cache").encode()


# The files whose code runs INSIDE the writer process. Their combined hash identifies
# the code a writer is running, so a newer server can tell that a lingering writer
# from an older deploy/reload is out of date (and replace it rather than reuse it).
_FINGERPRINT_FILES = ("cachewriter.py", "hotcache.py", "bundlestore.py", "seriescache.py", "connection.py")


def source_fingerprint():
    """A short hash of the writer's source files as they are on disk now."""
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for name in _FINGERPRINT_FILES:
        h.update(name.encode())
        try:
            with open(os.path.join(here, name), "rb") as f:
                h.update(f.read())
        except OSError:
            h.update(b"?")
    return h.hexdigest()[:16]


def _noaa_user_agent(warn=False):
    """User-Agent for the writer's session. Delegates to
    connection.noaa_user_agent when importable as a package submodule; when this
    file is loaded standalone it applies the same env rules inline."""
    try:
        from .connection import noaa_user_agent
        return noaa_user_agent(warn=warn)
    except Exception:
        override = os.environ.get("NOAA_USER_AGENT")
        if override and override.strip():
            return override.strip()
        app = (os.environ.get("WR_APP_NAME") or "weather-radar").strip()
        email = (os.environ.get("WR_CONTACT_EMAIL") or "").strip()
        return f"{app} ({email})" if email else app


class _Writer:
    """Owns the session + thread pool and performs the actual fetch/write."""

    def __init__(self):
        self._session = requests.session()
        # Resolve the UA here (not at import) so env configured before the writer
        # PROCESS starts is honored.
        self._session.headers["User-Agent"] = _noaa_user_agent()
        # Size the connection pool so concurrent fetches REUSE connections
        # instead of thrashing (the default urllib3 pool is ~10).
        try:
            from requests.adapters import HTTPAdapter
            pool_n = BINARY_CONCURRENCY + 4
            adapter = HTTPAdapter(pool_connections=pool_n, pool_maxsize=pool_n,
                                  max_retries=0)
            self._session.mount("https://", adapter)
            self._session.mount("http://", adapter)
        except Exception:
            pass  # best-effort; default pool still works
        # A SMALL pool for binary (GRIB range) fan-out so a cold NBM fit doesn't
        # open dozens of simultaneous TLS/DNS connections to one host (which can
        # trip a constrained container's resolver).
        self._bin_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=BINARY_CONCURRENCY)
        # Per-URL locks so two overlapping requests don't fetch the same URL twice.
        self._path_locks = {}
        self._registry_lock = threading.Lock()
        # What code THIS process loaded (clients compare it with their own; see above).
        self._fingerprint = source_fingerprint()
        # The hot-cache watch list (restored from its JSON file). Imported lazily so
        # this module still loads on its own, without the package around it.
        try:
            from . import hotcache
            self._watchlist = hotcache.WatchList()
            self._watchlist.load_persisted()
        except ImportError:
            self._watchlist = None

    def _lock_for(self, url):
        with self._registry_lock:
            lk = self._path_locks.get(url)
            if lk is None:
                lk = threading.Lock()
                self._path_locks[url] = lk
            return lk

    def ensure_binary(self, url, path, force=False, rng=None, headers=None,
                      stamp_expires=True):
        """Download an arbitrary BINARY resource (e.g. a NAQFC GRIB2 from
        NOMADS, or an NBM record via an HTTP byte range) to `path`, atomically,
        so ALL disk writes stay inside the single writer process (no
        cross-worker download races).

        Freshness: by default the file's mtime is stamped to the HTTP `Expires`
        header (cheap stat-based freshness). For
        sources that send no usable Expires and instead use an age-based TTL
        (NBM), pass `stamp_expires=False` so the mtime stays at write time
        (== now) and the caller's `age < TTL` check reads a just-written file as
        fresh.

        `rng` (e.g. "123-456") issues an HTTP Range request (accepting 206) so
        only that byte range is fetched — used for NBM's per-record reads.
        `headers` supplies extra request headers (e.g. a source User-Agent).

        De-duped via the per-URL(+range) lock: concurrent callers for the same
        resource collapse to one download. Returns a JSON string {"ok": bool,
        "path": path}. Skips the download when `path` is already fresh unless
        `force`.
        """
        return json.dumps(self._ensure_binary_one(
            url, path, force, rng, headers, stamp_expires))

    def ensure_binary_many(self, specs):
        """Download MANY binary resources CONCURRENTLY in this one writer
        process, fanning out over the binary thread pool (BINARY_CONCURRENCY).
        Used by the NBM fit to fetch all of a cycle's per-record byte ranges in
        parallel instead of one blocking RPC per record.

        `specs` is a list of dicts, each:
          {url, path, force?, rng?, headers?, stamp_expires?}
        Returns a JSON string: a list of {ok, path} in the SAME ORDER as
        `specs`. Per-resource de-dup still applies via the per-URL(+range) lock,
        so overlapping specs for the same range collapse to one fetch.
        """
        results = [None] * len(specs)
        futs = {}
        for i, s in enumerate(specs):
            futs[self._bin_pool.submit(
                self._ensure_binary_one,
                s.get("url"), s.get("path"), s.get("force", False),
                s.get("rng"), s.get("headers"), s.get("stamp_expires", True),
            )] = i
        for fut in concurrent.futures.as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception:
                p = specs[i].get("path")
                results[i] = {"ok": bool(p and os.path.exists(p)), "path": p}
        return json.dumps(results)

    def _ensure_binary_one(self, url, path, force=False, rng=None, headers=None,
                           stamp_expires=True):
        """Core single-resource binary fetch+write. Returns a dict
        {"ok": bool, "path": path}. Shared by ensure_binary (one) and
        ensure_binary_many (fanned out over the pool). Safe to call
        concurrently for distinct url+range pairs."""
        def _fresh(p):
            try:
                return os.path.getmtime(p) >= time.time()
            except OSError:
                return False

        # Expires-based freshness only applies when we stamp Expires. TTL-based
        # callers always pass force=True (their own _is_fresh gates the call),
        # so this fast-path mainly helps the AQI (Expires) path.
        if not force and stamp_expires and _fresh(path):
            return {"ok": True, "path": path}

        lk = self._lock_for(url if rng is None else f"{url}#{rng}")
        with lk:
            if not force and stamp_expires and _fresh(path):   # re-check in lock
                return {"ok": True, "path": path}
            d = os.path.dirname(path)
            req_headers = dict(headers) if headers else {}
            if rng is not None:
                req_headers["Range"] = f"bytes={rng}"
            try:
                os.makedirs(d, exist_ok=True)
            except OSError:
                pass
            # Retry transient connection/DNS/timeout failures a few times with
            # backoff before giving up — a burst of concurrent fetches can
            # momentarily trip name resolution on a constrained host. A genuine
            # bad response (non-2xx/206) is NOT retried.
            attempts = 3
            last_exc = None
            for attempt in range(attempts):
                tmp = None
                try:
                    with self._session.get(url, timeout=180, stream=True,
                                           headers=req_headers or None) as r:
                        if not (r.ok or r.status_code == 206):
                            logger.warning("cachewriter binary %s -> HTTP %s",
                                           url, r.status_code)
                            return {"ok": os.path.exists(path), "path": path}
                        expires = r.headers.get("Expires")
                        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
                        with os.fdopen(fd, "wb") as f:
                            for chunk in r.iter_content(chunk_size=1 << 20):
                                f.write(chunk)
                        os.replace(tmp, path)
                        tmp = None
                    # mtime = Expires -> cheap freshness. Skipped for TTL
                    # sources (stamp_expires=False) so mtime stays at write time.
                    if stamp_expires and expires:
                        try:
                            exp = datetime.strptime(expires, "%a, %d %b %Y %H:%M:%S %Z")
                            ts = exp.replace(tzinfo=timezone.utc).timestamp()
                            os.utime(path, (ts, ts))
                        except Exception:
                            pass
                    logger.warning("cachewriter binary wrote %s (%d bytes, expires %s)",
                                   os.path.basename(path),
                                   os.path.getsize(path), expires)
                    return {"ok": True, "path": path}
                except Exception as e:
                    last_exc = e
                    if tmp and os.path.exists(tmp):
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass
                    if attempt < attempts - 1:
                        time.sleep(0.5 * (attempt + 1))   # 0.5s, 1.0s backoff
                        continue
            # All attempts failed — transient-looking; log without a traceback
            # spam and report not-ok so the caller can retry on the NEXT load
            # (NBM does NOT negative-cache a failed binary fetch).
            logger.warning("cachewriter binary failed for %s (%s)", url, last_exc)
            return {"ok": os.path.exists(path), "path": path}


    def write_bundle_layer(self, dirpath, data, token, epochs):
        """Append one layer to a bundle directory (see lib/bundlestore.py).
        The writer owns the write so bundles obey the same single-writer rule
        as every other cache file; slot allocation, de-duplication, the layer
        cap and generation replacement are all decided here. The directory must
        lie under the bundle root. Returns JSON {"status": ...}."""
        from . import bundlestore
        root = os.path.realpath(bundlestore.BUNDLE_ROOT)
        real = os.path.realpath(dirpath)
        if not real.startswith(root + os.sep):
            return json.dumps({"status": "error", "reason": "outside bundle root"})
        try:
            status = bundlestore.save_layer(real, data, token, epochs)
        except Exception:
            logger.warning("write_bundle_layer failed for %s", dirpath, exc_info=True)
            status = "error"
        return json.dumps({"status": status})

    def fingerprint(self):
        """The hash of the source this writer process was started from (JSON string)."""
        return json.dumps(self._fingerprint)

    def watch(self, url, all_models=None):
        """Add `url` to the hot-cache watch list (`all_models`: also keep every model hot for its area).
        Returns JSON {"ok": bool, ...}."""
        if self._watchlist is None:
            return json.dumps({"ok": False, "error": "watch list unavailable"})
        return self._watchlist.watch(url, all_models)

    def unwatch(self, url):
        if self._watchlist is None:
            return json.dumps({"ok": False})
        return self._watchlist.unwatch(url)

    def list_watched(self):
        if self._watchlist is None:
            return json.dumps({"urls": []})
        return self._watchlist.list_watched()

    def write_decoded_grid(self, path, blob):
        """Store one decoded forecast frame (see lib/decoded.py). Writer-owned like every other cache file;
        refuses anything but a decoded frame inside the NBM or NAQFC directory. Returns JSON {"status": ...}."""
        return json.dumps({"status": store_decoded(path, blob)})

    def write_series_cache(self, path, blob, token, managed):
        """Store one finished point-series cache file (see lib/seriescache.py).
        Writer-owned like every other cache file; refuses to replace newer data
        and to write outside the series root. Returns JSON {"status": ...}."""
        from . import seriescache
        root = os.path.realpath(seriescache.SERIES_ROOT)
        real = os.path.realpath(path)
        if not real.startswith(root + os.sep):
            return json.dumps({"status": "error", "reason": "outside series root"})
        try:
            status = seriescache.save(real, blob, token, managed)
        except Exception:
            logger.warning("write_series_cache failed for %s", path, exc_info=True)
            status = "error"
        return json.dumps({"status": status})

    def write_location_file(self, path, data):
        """Store one file of a hot location page (see lib/locationstore.py): atomically, only inside the
        location root and only for a point that is still hot. Returns JSON {"status": ...}."""
        from . import locationstore
        return json.dumps({"status": locationstore.save(path, data)})

    def add_location_zone(self, dirpath, zone, create=False):
        """Keep a hot location's page for one more viewer time zone (`create`: make the point hot first)."""
        from . import locationstore
        return json.dumps({"status": locationstore.add_zone(dirpath, zone, bool(create))})

    def clear_caches(self, kinds):
        """Empty the computed caches named (see lib/cacheclear.py). Returns JSON {"status", "removed": {kind: n}}."""
        from . import cacheclear
        try:
            return json.dumps({"status": "ok", "removed": cacheclear.clear(kinds)})
        except ValueError as e:
            return json.dumps({"status": "error", "reason": str(e)})

    def prune_nbm(self, keep, cutoff):
        """Delete the NBM records (GRIB and decoded) of runs that are neither in `keep` ([[day, cc], ...]) nor
        started at or after `cutoff` (epoch). See nbm.prune."""
        from . import nbm
        try:
            return json.dumps({"status": "ok", "removed": nbm.prune([tuple(k) for k in keep], float(cutoff))})
        except Exception as e:
            logger.warning("pruning old NBM runs failed", exc_info=True)
            return json.dumps({"status": "error", "reason": str(e)})

    def drop_location(self, dirpath):
        """Stop keeping a location page hot (remove its files)."""
        from . import locationstore
        return json.dumps({"status": locationstore.drop(dirpath)})


def store_decoded(path, data):
    """Write one decoded forecast frame (lib/decoded.py) and drop the superseded ones, under the rules of the
    directory it is in: NBM's (lib/nbm.py), ECMWF IFS's (lib/ifs.py) or NAQFC's (lib/aqi.py). Only a decoded file
    in one of those directories is written. Returns "ok" or "error". This is what the writer does for
    write_decoded_grid, and what a caller with no writer to talk to does itself."""
    from . import aqi, decoded, ifs, nbm
    real = os.path.realpath(path)
    for root, module in ((nbm.NBM_DIR, nbm), (ifs.IFS_DIR, ifs), (aqi.NAQFC_DIR, aqi)):
        if real.startswith(os.path.realpath(root) + os.sep) and real.endswith(decoded.SUFFIX):
            try:
                return module.save_decoded(real, data)
            except Exception:
                logger.warning("storing the decoded frame %s failed", path, exc_info=True)
                return "error"
    return "error"


# --- Manager wiring ----------------------------------------------------------

class _CacheManager(BaseManager):
    pass


def run_writer(ready_event=None):
    """Entry point for the writer process: start the manager server and serve
    forever. If `ready_event` is given, set it once the server is listening."""
    writer = _Writer()

    _CacheManager.register("ensure_binary", callable=writer.ensure_binary)
    _CacheManager.register("ensure_binary_many", callable=writer.ensure_binary_many)
    _CacheManager.register("write_bundle_layer", callable=writer.write_bundle_layer)
    _CacheManager.register("write_series_cache", callable=writer.write_series_cache)
    _CacheManager.register("write_decoded_grid", callable=writer.write_decoded_grid)
    _CacheManager.register("fingerprint", callable=writer.fingerprint)
    _CacheManager.register("watch", callable=writer.watch)
    _CacheManager.register("unwatch", callable=writer.unwatch)
    _CacheManager.register("list_watched", callable=writer.list_watched)
    _CacheManager.register("write_location_file", callable=writer.write_location_file)
    _CacheManager.register("add_location_zone", callable=writer.add_location_zone)
    _CacheManager.register("drop_location", callable=writer.drop_location)
    _CacheManager.register("clear_caches", callable=writer.clear_caches)
    _CacheManager.register("prune_nbm", callable=writer.prune_nbm)

    mgr = _CacheManager(
        address=(CACHE_WRITER_HOST, CACHE_WRITER_PORT),
        authkey=CACHE_WRITER_AUTHKEY,
    )
    server = mgr.get_server()
    logger.warning("cache writer listening on %s:%s", CACHE_WRITER_HOST, CACHE_WRITER_PORT)
    if ready_event is not None:
        ready_event.set()
    server.serve_forever()


# --- Client side (used by web workers) --------------------------------------

# Client connection state. `_client` is the live connection; `_client_failed` is WHEN connecting last failed
# (false: it hasn't), so a worker doesn't try again on every call for CONNECT_RETRY_SECONDS after a failure. It is
# only a short pause: a worker that asked while the writer was still starting (the other workers start alongside the
# one that spawns it), or across a writer restart, must reach it once it is back. (Remembering the failure for the
# worker's whole life left that worker without a watch list, a hot cache or pinned tokens.)
_client = None
_client_failed = False
_client_lock = threading.Lock()
CONNECT_RETRY_SECONDS = float(os.environ.get("WR_WRITER_RETRY_SECONDS", "2"))

# What a call over a connection to a writer that has gone away raises (it exited or was restarted).
_DEAD_CONNECTION = (EOFError, ConnectionError, OSError)


class _CacheClient(BaseManager):
    pass


_CacheClient.register("ensure_binary")
_CacheClient.register("ensure_binary_many")
_CacheClient.register("write_bundle_layer")
_CacheClient.register("write_series_cache")
_CacheClient.register("write_decoded_grid")
_CacheClient.register("fingerprint")
_CacheClient.register("watch")
_CacheClient.register("unwatch")
_CacheClient.register("list_watched")
_CacheClient.register("write_location_file")
_CacheClient.register("add_location_zone")
_CacheClient.register("drop_location")
_CacheClient.register("clear_caches")
_CacheClient.register("prune_nbm")

class WriterUnavailable(Exception):
    """Raised when the cache-writer process can't be reached, so callers can
    fall back to fetching inline."""


class WriterOutdated(WriterUnavailable):
    """The writer process is running older code that doesn't know the requested
    operation (e.g. a lingering writer from before an upgrade). It IS a
    WriterUnavailable, so callers' inline fallbacks apply; the server replaces such a
    writer on its next start (see server/__main__.py)."""


def _recently_failed():
    return bool(_client_failed) and time.monotonic() - float(_client_failed) < CONNECT_RETRY_SECONDS


def _get_client():
    """Connect (once per worker process, again after a dead connection) to the writer's manager server.
    Raises WriterUnavailable if it can't connect; the failure is remembered for CONNECT_RETRY_SECONDS so a
    burst of calls doesn't each try."""
    global _client, _client_failed
    if _client is not None:
        return _client
    if _recently_failed():
        raise WriterUnavailable()
    with _client_lock:
        if _client is not None:
            return _client
        if _recently_failed():
            raise WriterUnavailable()
        c = _CacheClient(
            address=(CACHE_WRITER_HOST, CACHE_WRITER_PORT),
            authkey=CACHE_WRITER_AUTHKEY,
        )
        try:
            c.connect()
        except Exception as e:
            _client_failed = time.monotonic()
            raise WriterUnavailable() from e
        _client = c
        _client_failed = False
        return _client


def _drop_client():
    """Forget the connection to a writer that has gone away, so the next call connects afresh. The manager's
    proxies keep one connection per thread per address (BaseProxy._address_to_local), each now dead: drop those
    too."""
    global _client
    from multiprocessing.managers import BaseProxy
    with _client_lock:
        _client = None
        BaseProxy._address_to_local.pop((CACHE_WRITER_HOST, CACHE_WRITER_PORT), None)


def _invoke(name, *args):
    """Call a writer operation, returning its result already fetched. A connection to a writer that has gone away
    (it exited, or restarted: a new one may already be listening) is dropped and the call made once more over a
    fresh one; WriterUnavailable if that fails too. A writer that predates the operation fails to create the proxy
    with a server-side KeyError: that is reported as WriterOutdated instead of an opaque RemoteError."""
    from multiprocessing.managers import RemoteError
    for attempt in (1, 2):
        client = _get_client()
        try:
            return _Fetched(_value(getattr(client, name)(*args)))
        except RemoteError as e:
            if f"KeyError: '{name}'" in str(e):
                raise WriterOutdated(
                    f"the running cache writer is older than this server (no {name!r} operation); "
                    "restart the server") from e
            raise
        except _DEAD_CONNECTION as e:
            _drop_client()
            if attempt == 2:
                raise WriterUnavailable() from e


class _Fetched:
    """A result already read from the writer (inside _invoke, where a dead connection is handled); _value
    returns it as is."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def _getvalue(self):
        return self.value


def _value(proxy):
    """Registered manager methods return an AutoProxy to the result; this
    materializes the real (by-value) return, e.g. the JSON string."""
    try:
        return proxy._getvalue()
    except AttributeError:
        return proxy


def ensure_binary(url, path, force=False, rng=None, headers=None,
                  stamp_expires=True):
    """Have the WRITER process download a binary resource at `url` to `path`
    (atomic). Used for NAQFC GRIB2 files and NBM GRIB records so ALL disk
    writes stay in the one writer. `rng` issues an HTTP Range request (NBM
    per-record reads); `headers` adds request headers (e.g. a source UA);
    `stamp_expires=False` skips Expires-mtime stamping for age-TTL sources
    (NBM). Returns True if the file is present afterward. Raises
    WriterUnavailable if the writer can't be reached (caller may then fall back
    to an inline download)."""
    import json as _json
    resp = _invoke("ensure_binary", url, path, force, rng, headers, stamp_expires)
    try:
        return _json.loads(_value(resp)).get("ok", False)
    except Exception:
        return False


def ensure_binary_many(specs):
    """Have the WRITER process download MANY binary resources CONCURRENTLY (one
    RPC, fanned out over the writer's thread pool). `specs` is a list of dicts
    {url, path, force?, rng?, headers?, stamp_expires?}. Returns a list of
    bools (ok per spec, in order). Used by the NBM fit to fetch all of a
    cycle's per-record byte ranges in parallel instead of one blocking RPC per
    record. Raises WriterUnavailable if the writer can't be reached."""
    import json as _json
    resp = _invoke("ensure_binary_many", list(specs))
    try:
        arr = _json.loads(_value(resp))
        return [bool(r and r.get("ok")) for r in arr]
    except Exception:
        return [False] * len(specs)


def write_bundle_layer(dirpath, data, token, epochs):
    """Have the WRITER process append one layer file to a bundle directory
    (lib/bundlestore.py). Returns the status string ("ok", "dup", "stale",
    "full", "error"). Raises WriterUnavailable if the writer can't be reached
    (the caller may then fall back to an inline write)."""
    resp = _invoke("write_bundle_layer", dirpath, data, token, list(epochs))
    try:
        return json.loads(_value(resp)).get("status", "error")
    except Exception:
        return "error"


def write_decoded_grid(path, blob):
    """Have the WRITER process store one decoded NBM frame (lib/nbm.py). Returns the status string
    (\"ok\" or \"error\"). Raises WriterUnavailable if the writer can't be reached (the caller may then
    write it inline)."""
    resp = _invoke("write_decoded_grid", path, blob)
    try:
        return json.loads(_value(resp)).get("status", "error")
    except Exception:
        return "error"


def write_series_cache(path, blob, token, managed=False):
    """Have the WRITER process store a point-series cache file (lib/seriescache).
    Returns the status string ("ok", "dup", "stale", "error"). Raises
    WriterUnavailable if the writer can't be reached (the caller may then fall
    back to writing inline)."""
    resp = _invoke("write_series_cache", path, blob, token, bool(managed))
    try:
        return json.loads(_value(resp)).get("status", "error")
    except Exception:
        return "error"


def _status(name, *args):
    resp = _invoke(name, *args)
    try:
        return json.loads(_value(resp)).get("status", "error")
    except Exception:
        return "error"


def write_location_file(path, data):
    """Have the WRITER store one hot location page file (lib/locationstore). Returns the status string;
    raises WriterUnavailable if the writer can't be reached."""
    return _status("write_location_file", path, data)


def add_location_zone(dirpath, zone, create=False):
    return _status("add_location_zone", dirpath, zone, bool(create))


def drop_location(dirpath):
    return _status("drop_location", dirpath)


def prune_nbm(keep, cutoff):
    """Have the WRITER delete the files of NBM runs no longer used (see nbm.prune). Returns the number of files
    removed; raises WriterUnavailable if the writer can't be reached."""
    resp = json.loads(_value(_invoke("prune_nbm", [list(k) for k in keep], float(cutoff))))
    return int(resp.get("removed", 0)) if resp.get("status") == "ok" else 0


def clear_caches(kinds):
    """Have the WRITER empty the computed caches named (lib/cacheclear). Returns {kind: entries removed}; raises
    ValueError for an unknown kind, WriterUnavailable if the writer can't be reached."""
    resp = json.loads(_value(_invoke("clear_caches", list(kinds))))
    if resp.get("status") != "ok":
        raise ValueError(resp.get("reason", "clear failed"))
    return resp["removed"]


def watch(url, all_models=None):
    """Add `url` to the hot-cache watch list (held by the writer); `all_models` also keeps every model of
    the legend's dropdown hot for its area (None: leave that as it was). Returns the
    parsed {"ok": ...} dict. Raises WriterUnavailable if the writer can't be reached."""
    return json.loads(_value(_invoke("watch", url, all_models)))


def unwatch(url):
    """Remove `url` from the watch list. Returns {"ok": bool}. Raises WriterUnavailable."""
    return json.loads(_value(_invoke("unwatch", url)))


def list_watched():
    """The watch list as {"urls": [...], "all_models": [...]}. Raises WriterUnavailable."""
    return json.loads(_value(_invoke("list_watched")))


def writer_fingerprint():
    """The source fingerprint of the RUNNING writer. Raises WriterOutdated if it
    predates fingerprints, WriterUnavailable if there is no writer."""
    return json.loads(_value(_invoke("fingerprint")))


def stop_writer():
    """Ask the running writer to exit (the standard manager 'shutdown' request, which
    every writer supports, however old). Raises if there is none to stop."""
    from multiprocessing.connection import Client
    from multiprocessing.managers import dispatch
    conn = Client((CACHE_WRITER_HOST, CACHE_WRITER_PORT), authkey=CACHE_WRITER_AUTHKEY)
    try:
        dispatch(conn, None, "shutdown")
    finally:
        conn.close()
