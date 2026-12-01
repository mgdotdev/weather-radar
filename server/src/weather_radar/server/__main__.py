import logging
import os
import sys
import fcntl
import multiprocessing

from fastapi import FastAPI
from uvicorn import run

from weather_radar.lib import cachewriter

from . import api, app

logger = logging.getLogger()

# Guards against the uvicorn workers each spawning background processes: only
# the worker that wins this file lock spawns the single cache-writer (which also
# holds the hot-cache watch list). The lock fd is kept open for the life of the process
# (releasing it on exit lets a future restart re-elect a spawner).
_LEADER_LOCK_PATH = os.path.join(
    os.environ.get("CACHE_DIR", "/tmp"), "weather-radar-cachewriter.lock"
)
_leader_lock_fd = None
_cache_writer_proc = None


def _try_become_writer_spawner():
    """Return True if this process won the right to spawn the writer."""
    global _leader_lock_fd
    try:
        fd = os.open(_LEADER_LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError):
        return False
    _leader_lock_fd = fd  # keep open to hold the lock
    return True


def _port_open(host, port, timeout=0.25):
    """True if something is already accepting connections at host:port."""
    import socket
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _writer_is_current():
    """True if the writer already listening is running the same code as this server."""
    try:
        return cachewriter.writer_fingerprint() == cachewriter.source_fingerprint()
    except Exception:
        return False        # unreachable, or too old to report a fingerprint


def _stop_stale_writer(wait=10.0):
    """Ask the listening writer to exit and wait for its port to free up. Returns True
    once it is gone (False if it would not stop, in which case the caller keeps using
    it — degraded, but no worse than before)."""
    import time
    try:
        cachewriter.stop_writer()
    except Exception:
        logger.warning("could not ask the stale cache writer to stop", exc_info=True)
        return False
    deadline = time.time() + wait
    while time.time() < deadline:
        if not _port_open(cachewriter.CACHE_WRITER_HOST, cachewriter.CACHE_WRITER_PORT):
            return True
        time.sleep(0.1)
    logger.warning("the stale cache writer did not exit within %.0fs", wait)
    return False


def _start_background_processes():
    """Spawn the single cache-writer process (once across all workers; it also
    holds the hot-cache watch list) and wait until its manager server is
    accepting connections. Workers that don't win the spawner lock connect to them
    lazily on first use.

    Tolerant of an already-running manager (e.g. a stale process after a
    --reload restart, or a socket not yet released): if the port is already
    open, we skip spawning and let workers connect to the existing server,
    avoiding an 'address already in use' crash.
    """
    global _cache_writer_proc
    if not _try_become_writer_spawner():
        logger.warning("background process spawn skipped (another worker owns it)")
        return False

    # Cache writer (owns disk writes, and the hot-cache watch list). An already-listening
    # writer is reused only if it is running THIS code: one left over from an older
    # deploy or a hot reload lacks newer operations, so it is stopped and replaced.
    listening = _port_open(cachewriter.CACHE_WRITER_HOST, cachewriter.CACHE_WRITER_PORT)
    if listening and not _writer_is_current():
        logger.warning("a cache writer from older code is listening; replacing it")
        listening = not _stop_stale_writer()
    if listening:
        logger.warning("cache writer already listening; reusing it")
    else:
        writer_ready = multiprocessing.Event()
        writer = multiprocessing.Process(
            target=cachewriter.run_writer,
            args=(writer_ready,),
            name="cache-writer",
            daemon=True,
        )
        writer.start()
        writer_ready.wait(timeout=10)
        _cache_writer_proc = writer
        logger.warning("cache writer process started (pid=%s)", writer.pid)

    # This worker won the leader lock (whether or not it had to spawn fresh
    # processes vs. reuse existing ones).
    return True


def server():

    logroot = os.environ.get("LOG_DIR", "/tmp")
    filename = os.path.join(logroot, "weather_radar.log")
    logging.basicConfig(
        filename=filename,
        level=getattr(logging, str(os.environ.get("LOG_LEVEL")), logging.WARNING)
    )

    logger.addHandler(logging.StreamHandler(sys.stdout))

    server = FastAPI()

    # Sample data for the Home Assistant preview pages (`fixture=1`). Installed
    # BEFORE access control: the last middleware added is the outermost, so the
    # token check wraps it and sample data is never served without one.
    from weather_radar.server import fixtures
    fixtures.install(server)

    _install_access_control(server)

    # The app is always token-gated. Warn loudly if NOTHING can bootstrap it —
    # no access token exists AND no admin password is configured, which means
    # /admin/tokens is only reachable from localhost (or not at all remotely),
    # so a remote deployment would be fully locked with no way in.
    try:
        from weather_radar.lib import auth as _auth
        if not _auth.access_tokens_configured() and not _auth.admin_password_configured():
            logger.warning(
                "ACCESS CONTROL: no access tokens AND no admin password set. "
                "The app is locked; the only way to mint the first token is "
                "/admin/tokens, which is localhost-only without a password. "
                "Set WR_ADMIN_PASSWORD[_HASH] to manage tokens remotely.")
    except Exception:
        pass

    @server.on_event("startup")
    def _startup():
        # Each uvicorn worker runs this; the file lock ensures exactly one
        # (the "leader") actually spawns the background cache-writer process (which also holds
        # the hot-cache watch list). The leader ALSO runs the single-instance bundle builder,
        # which precomputes watched URLs' animation bundles to disk — built
        # once, shared to all workers via the filesystem (no per-worker work).
        is_leader = _start_background_processes()
        if is_leader:
            from .bundle import start_builder
            start_builder()

    @server.get("/health")
    def _health():
        return {"ok": True}

    server.include_router(api.router)
    server.include_router(app.router)

    return server


def _install_access_control(server):
    """Gate every route behind an access token WHEN tokens are configured.

    A request is allowed if it presents a valid token via `?token=`, the
    `X-Access-Token` header, or the `wr_token` cookie (best-effort — iOS
    WebKit ITP often blocks cross-origin iframe cookies, so the token also
    rides the URL and is threaded into client API calls). When NO access
    tokens are configured the app is open (dev default); localhost is also
    always allowed so a local dev run is never locked out.

    EXEMPT paths (never token-gated): /health, and the admin surface
    (/admin, /api/admin/... and the admin login/token endpoints), which carry
    their OWN password-based auth. This lets an operator reach the admin page
    to mint the first token without already having one.
    """
    from starlette.requests import Request
    from starlette.responses import JSONResponse, RedirectResponse
    from weather_radar.lib import auth

    EXEMPT_PREFIXES = ("/health", "/admin", "/api/admin", "/api/auth",
                       "/not-authorized", "/login")

    @server.middleware("http")
    async def _access_control(request: Request, call_next):
        path = request.url.path
        if _path_exempt(path, EXEMPT_PREFIXES):
            return await call_next(request)

        # The app is ALWAYS token-gated — no exceptions, no "open when no
        # tokens" fallback, no localhost bypass. (Bootstrapping is still
        # possible: the admin surface — /admin*, /api/admin*, /api/auth*, plus
        # /login and /not-authorized — is EXEMPT above and password-gated, so
        # an operator can reach /admin/tokens to mint the first token. If no
        # tokens AND no admin password are configured, nothing is reachable;
        # server() logs a loud warning at startup in that case.)
        supplied = (request.query_params.get("token")
                    or request.headers.get("X-Access-Token")
                    or request.cookies.get("wr_token"))
        if auth.verify_access_token(supplied):
            response = await call_next(request)
            # Best-effort cookie so same-origin navigations don't need the
            # token re-appended (ignored by ITP in cross-origin iframes, which
            # is why the token also threads through the URL/API calls).
            try:
                response.set_cookie("wr_token", supplied, max_age=7 * 24 * 3600,
                                    httponly=True, secure=True, samesite="none")
            except Exception:
                pass
            return response

        # Unauthorized. API / XHR callers get a JSON 401. For a top-level PAGE
        # navigation:
        #   * NO token supplied        -> /login (prompt to authenticate)
        #   * token supplied but WRONG -> /not-authorized (dead-end; a bad/
        #     rotated/revoked token shouldn't re-loop through login, and an
        #     iframe with a stale token gets the clean message)
        accept = request.headers.get("accept", "")
        is_page = (not path.startswith("/api")) and ("text/html" in accept)
        if is_page:
            if supplied:
                return RedirectResponse("/not-authorized", status_code=302)
            from urllib.parse import quote
            nxt = request.url.path
            if request.url.query:
                nxt += "?" + request.url.query
            return RedirectResponse("/login?next=" + quote(nxt, safe=""),
                                    status_code=302)
        return JSONResponse({"error": "unauthorized"}, status_code=401)


def _path_exempt(path, prefixes):
    for p in prefixes:
        if path == p or path.startswith(p + "/"):
            return True
    return False


def main():
    run(server(), host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
