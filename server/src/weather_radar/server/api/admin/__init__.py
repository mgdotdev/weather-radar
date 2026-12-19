"""Admin API for the hot-cache watch-list.

Lets an operator designate app URLs to be kept "hot" — the watch list
(hotcache.py) is what the background builder reads to keep each watched map's
bundle and each watched graph's point series built, so navigating to a watched
URL finds everything already computed.

Access control: these endpoints mutate server state, so they require the
shared admin SESSION (established by the admin password login — see
weather_radar.lib.auth / /api/auth/login). When no admin password is
configured, access falls back to localhost-only (so a bare dev run is usable
but a public deployment isn't wide open by default).
"""

from typing import Optional

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from weather_radar.lib import hotcache
from weather_radar.lib import auth


router = APIRouter(prefix="/admin")

_LOCALHOSTS = {"127.0.0.1", "::1", "localhost"}


def _authorize(request: Request):
    """Raise 401/403 unless the caller is an authenticated admin.

    Admin auth is the shared admin SESSION (set by the admin password login).
    Only when NO admin password is configured does it fall back to
    localhost-only (bootstrapping). No localhost bypass once a password is set.
    """
    session = request.cookies.get("wr_admin")
    if session and auth.verify_admin_session(session):
        return
    if auth.admin_password_configured():
        raise HTTPException(status_code=401, detail="admin login required")
    # Nothing configured: localhost-only bootstrapping.
    client_host = request.client.host if request.client else None
    if client_host not in _LOCALHOSTS:
        raise HTTPException(
            status_code=403,
            detail="admin is localhost-only until WR_ADMIN_PASSWORD[_HASH] is set",
        )


# --- App settings (/admin/settings) ----------------------------------------------------------------------------

def _settings_view():
    from weather_radar.lib import settings, source as forecast_sources
    saved = settings.get(forecast_sources.SETTING)
    return {"forecast_source": {
        "value": forecast_sources.active_name(),
        "saved": saved,                                            # (None: never chosen here)
        "default": forecast_sources.env_default_name(),            # (what applies without a choice)
        "options": [{"name": s.name, "label": s.label, "description": s.description,
                     "attributes": sorted(s.attributes())} for s in forecast_sources.all_sources()],
    }, "keep_all_sources_hot": {
        "value": forecast_sources.keep_all_hot(),
        "saved": settings.get(forecast_sources.SETTING_ALL_HOT),
        "default": False,
        "hot": forecast_sources.hot_names(),                       # (what the hot cache builds, in order)
    }}


@router.get("/settings", response_class=JSONResponse)
def settings_get(request: Request):
    """The app settings: for each, the value in force, what is saved (None: not set here) and the default."""
    _authorize(request)
    return _settings_view()


class SettingsBody(BaseModel):
    # The forecast source every page and request uses ("nbm", "ifs", ...); null clears the choice, so
    # WR_FORECAST_SOURCE applies again. Omitted: unchanged.
    forecast_source: Optional[str] = None
    # Keep every enabled source built in the hot cache, not just the active one. Omitted: unchanged.
    keep_all_sources_hot: Optional[bool] = None
    clear: Optional[list] = None          # names of settings to clear


@router.put("/settings", response_class=JSONResponse)
def settings_put(request: Request, body: SettingsBody):
    """Change settings. Takes effect at once in every worker; the hot cache builds for the new forecast source on its
    next pass (the pages read it on their next request)."""
    _authorize(request)
    from weather_radar.lib import source as forecast_sources
    clear = set(body.clear or ())
    unknown = clear - {"forecast_source", "keep_all_sources_hot"}
    if unknown:
        raise HTTPException(status_code=400, detail="unknown setting(s): %s" % ", ".join(sorted(unknown)))
    try:
        if "forecast_source" in clear:
            forecast_sources.set_active(None)
        elif body.forecast_source is not None:
            forecast_sources.set_active(body.forecast_source)
        if "keep_all_sources_hot" in clear:
            forecast_sources.set_keep_all_hot(None)
        elif body.keep_all_sources_hot is not None:
            forecast_sources.set_keep_all_hot(body.keep_all_sources_hot)
    except forecast_sources.UnknownSource as e:
        raise HTTPException(status_code=400, detail="unknown forecast source %r (one of: %s)"
                            % (str(e), ", ".join(forecast_sources.names())))
    except OSError as e:
        raise HTTPException(status_code=500, detail="could not save the settings: %s" % e)
    return _settings_view()


class ClearBody(BaseModel):
    # Which computed caches to empty (default: all of them; see weather_radar.lib.cacheclear).
    caches: Optional[list] = None


@router.post("/cache/clear", response_class=JSONResponse)
def cache_clear(request: Request, body: ClearBody = None):
    """Empty the COMPUTED caches: the hot location pages, the point series and the map bundles (or the ones named).
    The downloaded forecasts, the watch list and the tokens are never touched. The builder rebuilds the watched
    ones on its next pass. Returns {"removed": {cache: entries}}."""
    _authorize(request)
    from weather_radar.lib import cacheclear
    kinds = (body.caches if body and body.caches else None) or list(cacheclear.KINDS)
    try:
        return {"removed": cacheclear.clear_through_writer(kinds)}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class WatchBody(BaseModel):
    url: str
    # Also keep every model of the legend's dropdown hot for this URL's area. Omitted: leave as it was.
    all_models: Optional[bool] = None


@router.get("/hotcache", response_class=JSONResponse)
def hotcache_list(request: Request):
    """List the currently watched URLs."""
    _authorize(request)
    try:
        return hotcache.list_watched()
    except hotcache.HotCacheUnavailable:
        raise HTTPException(status_code=503, detail="hot-cache unavailable")


@router.get("/hotcache/stream")
def hotcache_stream(request: Request):
    """Server-Sent Events feed of the watch-list, so the admin page gets PUSH
    updates instead of polling. One long-lived connection per client; the
    server polls the watch list locally and emits a `data:` event only when the
    serialized list CHANGES, plus a periodic keepalive comment to hold the
    connection through proxies. Authorized by the admin session (EventSource
    sends the same-origin cookie automatically).
    """
    _authorize(request)

    import json as _json
    import time as _time

    def _snapshot():
        try:
            return hotcache.list_watched()
        except hotcache.HotCacheUnavailable:
            return {"error": "hot cache unavailable"}
        except Exception:
            return {"error": "unavailable"}

    def generate():
        # Tell EventSource to wait 3s before reconnecting if the stream drops.
        yield "retry: 3000\n\n"
        last = None
        last_keepalive = _time.time()
        # Poll the (local, cheap) watch list; push only on change. A keepalive
        # comment every ~15s keeps intermediaries from closing an idle stream.
        while True:
            snap = _snapshot()
            payload = _json.dumps(snap, sort_keys=True)
            now = _time.time()
            if payload != last:
                last = payload
                # The watch list can't be read right now (the writer is starting or restarting): say so as its own
                # event, so the page keeps the list it has instead of drawing an empty one.
                event = "unavailable" if "error" in snap else "watchlist"
                yield "event: " + event + "\ndata: " + payload + "\n\n"
                last_keepalive = now
            elif now - last_keepalive >= 15:
                yield ": keepalive\n\n"
                last_keepalive = now
            _time.sleep(2)

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",   # disable proxy buffering (nginx)
        "Connection": "keep-alive",
    }
    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers=headers)


@router.post("/hotcache", response_class=JSONResponse)
def hotcache_add(request: Request, body: WatchBody):
    """Start keeping a URL hot. Returns {ok, paths} on success."""
    _authorize(request)
    url = (body.url or "").strip()
    if not url:
        raise HTTPException(status_code=400, detail="url is required")
    try:
        result = hotcache.watch(url, body.all_models)
    except hotcache.HotCacheUnavailable:
        raise HTTPException(status_code=503, detail="hot-cache unavailable")
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error", "could not watch url"))
    return result


@router.delete("/hotcache", response_class=JSONResponse)
def hotcache_remove(request: Request, url: str):
    """Stop keeping a URL hot (passed as ?url=)."""
    _authorize(request)
    try:
        return hotcache.unwatch(url)
    except hotcache.HotCacheUnavailable:
        raise HTTPException(status_code=503, detail="hot-cache unavailable")


class PinnedTokenBody(BaseModel):
    url: str                                  # a watched URL (a map, a location or a graph)
    label: str = ""
    ttl_seconds: Optional[float] = None


@router.post("/hotcache/token", response_class=JSONResponse)
def hotcache_token(request: Request, body: PinnedTokenBody):
    """Mint an access token PINNED to one watched URL: it opens that URL (and what its page then asks for, its
    pins' pages included) and nothing else, and stops working when the URL leaves the watch list (see
    weather_radar.server.scope). The secret is returned ONCE, with the URL to open (`url`: the watched URL with
    `token=` added)."""
    _authorize(request)
    from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
    from weather_radar.server import scope
    url = hotcache.normalize_watch_url((body.url or "").strip())
    if not url:
        raise HTTPException(status_code=400, detail="url is required")
    if body.ttl_seconds is not None and body.ttl_seconds <= 0:
        raise HTTPException(status_code=400, detail="ttl_seconds must be positive")
    try:
        watched = hotcache.list_watched()
    except hotcache.HotCacheUnavailable:
        raise HTTPException(status_code=503, detail="hot-cache unavailable")
    if url not in ((watched or {}).get("urls") or ()):
        raise HTTPException(status_code=404, detail="that URL is not on the watch list")
    if not scope.supported(url):
        raise HTTPException(status_code=400,
                            detail="a token can be pinned to a map, location or graph URL only")
    created = auth.generate_token(label=body.label or "pinned: " + url, ttl_seconds=body.ttl_seconds,
                                  hotcache_url=url)
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values=True) + [("token", created["token"])]
    return {"ok": True, "created": created,
            "url": urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))}
