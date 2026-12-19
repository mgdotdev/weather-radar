"""Access tokens pinned to a hot-cache URL: what they may reach (weather_radar.server.scope), how the
access-control middleware enforces it, and how they are stored (weather_radar.lib.auth)."""

import pytest

from weather_radar.lib import auth
from weather_radar.server import scope

MAP = "/map/models/temperature/?lat=47.5&lon=-116.5&width=100&height=60&pins=47.1,-116.1,A;47.2,-116.2,B"
LOCATION = "/location/?lat=47.25&lon=-116.75"
GRAPH = '/graph/?models={"observation":["temperature"]}&lat=46&lon=-115'


def allows(url, method, path, every=False, **q):
    return scope.allows(url, every, method, path, {k: str(v) for k, v in q.items()})


def get(url, path, every=False, **q):
    return allows(url, "GET", path, every, **q)


AREA = dict(lat=47.5, lon=-116.5, width=100, height=60)


class TestMap:
    def test_its_page_and_config(self):
        assert get(MAP, "/map/models/temperature/", **AREA)
        assert get(MAP, "/map/models/temperature/config")
        assert get(MAP, "/map/models/temperature/", **AREA, dt=1800, speed=2)   # display params are free

    def test_its_area_data(self):
        a = dict(AREA, kind="observation")
        assert get(MAP, "/api/models/prefetch/stream", model="temperature", dt=3600, **a)
        assert get(MAP, "/api/models/temperature/type/range", **a)
        assert get(MAP, "/api/models/temperature/type/series/stream", start=1, end=2, dt=3600, **a)

    def test_locked_to_the_area(self):
        """"Center map here", "Capture area" and "Draw observed area" ask for another area: refused."""
        for change in (dict(lat=48.5), dict(lon=-115), dict(width=200), dict(height=30)):
            a = dict(AREA, kind="observation", **change)
            assert not get(MAP, "/api/models/temperature/type/range", **a)
            assert not get(MAP, "/api/models/temperature/type/series/stream", **a)
            assert not get(MAP, "/api/models/prefetch/stream", model="temperature", **a)
            assert not get(MAP, "/map/models/temperature/", **dict(AREA, **change))

    def test_area_must_be_given_to_the_data_endpoints(self):
        assert not get(MAP, "/api/models/temperature/type/range", lat=47.5, lon=-116.5, kind="observation")

    def test_only_its_model(self):
        a = dict(AREA, kind="observation")
        assert not get(MAP, "/api/models/dewpoint/type/range", **a)
        assert not get(MAP, "/map/models/dewpoint/", **AREA)
        assert not get(MAP, "/map/models/dewpoint/config")
        assert not get(MAP, "/api/models/temperature/type/range", **dict(AREA, kind="accumulation"))

    def test_every_model_when_kept_hot_for_every_model(self):
        a = dict(AREA, kind="observation")
        assert get(MAP, "/api/models/dewpoint/type/range", every=True, **a)
        assert get(MAP, "/map/models/dewpoint/config", every=True)
        assert get(MAP, "/map/models/wind/", every=True, **AREA)
        assert get(MAP, "/api/models/wind/type/series/stream", every=True, **dict(AREA, kind="vector"))
        assert get(MAP, "/api/models/aqi/range", every=True, pollutant="ozone-nowcast", **AREA)
        assert get(MAP, "/api/models/aqi/stream", every=True, **AREA)
        assert get(MAP, "/api/models/quantitative-precipitation/type/range", every=True,
                   **dict(AREA, kind="accumulation"))
        assert not get(MAP, "/api/models/aqi/range", every=True, pollutant="nitrogen", **AREA)
        assert not get(MAP, "/api/models/not-a-model/type/range", every=True, **a)
        assert not get(MAP, "/api/models/aqi/range", pollutant="pm25", **AREA)      # not kept for every model

    def test_page_defaults_when_the_url_has_no_size(self):
        from weather_radar.server import app
        url = "/map/models/temperature/?lat=47.5&lon=-116.5"
        assert get(url, "/map/models/temperature/", lat=47.5, lon=-116.5)
        assert get(url, "/api/models/temperature/type/range", lat=47.5, lon=-116.5, kind="observation",
                   width=app._DEFAULT_WIDTH, height=app._DEFAULT_HEIGHT)

    def test_coordinates_may_differ_in_the_last_digit(self):
        a = dict(AREA, lat=47.5000004, width=100.004, kind="observation")
        assert get(MAP, "/api/models/temperature/type/range", **a)


class TestPoints:
    def test_pins_of_a_map(self):
        for lat, lon in ((47.1, -116.1), (47.2, -116.2)):
            assert get(MAP, "/location/", lat=lat, lon=lon, name="x", tz="UTC")
            assert get(MAP, "/graph/", lat=lat, lon=lon, models="{}")
            assert get(MAP, "/forecast/", lat=lat, lon=lon, model="temperature")
            assert get(MAP, "/api/models/outlook", lat=lat, lon=lon, tz="UTC")
            assert get(MAP, "/api/models/now", lat=lat, lon=lon)
            assert get(MAP, "/api/models/observation/params/temperature", lat=lat, lon=lon, dt=0)
            assert get(MAP, "/api/models/observation/params/temperature/minutes", lat=lat, lon=lon)

    def test_not_other_points(self):
        for path in ("/location/", "/graph/", "/forecast/", "/api/models/outlook", "/api/models/now",
                     "/api/models/observation/params/temperature",
                     "/api/models/observation/params/temperature/minutes"):
            assert not get(MAP, path, lat=47.3, lon=-116.3), path
            assert not get(MAP, path), path
            assert not get(MAP, path, lat="x", lon="y"), path

    def test_a_location_url(self):
        assert get(LOCATION, "/location/", lat=47.25, lon=-116.75)
        assert get(LOCATION, "/api/models/outlook", lat=47.25, lon=-116.75, tz="UTC")
        assert get(LOCATION, "/graph/", lat=47.25, lon=-116.75)
        assert not get(LOCATION, "/location/", lat=47.26, lon=-116.75)
        assert not get(LOCATION, "/map/models/temperature/", **AREA)
        assert not get(LOCATION, "/api/models/temperature/type/range", **AREA, kind="observation")

    def test_a_graph_url(self):
        assert get(GRAPH, "/graph/", lat=46, lon=-115)
        assert get(GRAPH, "/api/models/observation/params/temperature/minutes", lat=46, lon=-115)
        assert not get(GRAPH, "/location/", lat=46, lon=-115)           # a graph URL keeps no location page hot
        assert not get(GRAPH, "/api/models/outlook", lat=46, lon=-115)
        assert not get(GRAPH, "/graph/", lat=46.5, lon=-115)

    def test_the_maps_own_point_is_not_a_pin(self):
        assert not get(MAP, "/location/", lat=47.5, lon=-116.5)


class TestNothingElse:
    @pytest.mark.parametrize("path", [
        "/", "/api/", "/api/models/point", "/api/geocode/", "/api/hotcache", "/health", "/admin",
        "/api/admin/hotcache", "/api/auth/tokens", "/login", "/ha-preview/", "/graph-preview/",
    ])
    def test_generic_requests(self, path):
        assert not get(MAP, path, every=True, **AREA, lat2=1)
        assert not get(MAP, path, every=True, lat=47.1, lon=-116.1)

    def test_only_reads(self):
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            assert not allows(MAP, method, "/api/hotcache")
            assert not allows(MAP, method, "/location/", lat=47.1, lon=-116.1)
        assert allows(MAP, "HEAD", "/location/", lat=47.1, lon=-116.1)

    def test_a_url_that_cannot_be_pinned(self):
        assert not scope.supported("/forecast/?model=temperature&lat=1&lon=2")
        assert not scope.supported("/map/models/temperature/")                  # no lat/lon
        assert not get("/forecast/?model=temperature&lat=1&lon=2", "/forecast/", lat=1, lon=2)
        assert scope.supported(MAP) and scope.supported(LOCATION) and scope.supported(GRAPH)


# --- Storage -------------------------------------------------------------------------------------------------

@pytest.fixture
def store(monkeypatch, tmp_path):
    monkeypatch.setattr(auth, "_AUTH_DIR", str(tmp_path))
    monkeypatch.setattr(auth, "_TOKENS_PATH", str(tmp_path / "tokens.json"))
    monkeypatch.setitem(auth._tokens_cache, "mtime", None)
    monkeypatch.setitem(auth._tokens_cache, "tokens", [])
    return tmp_path


class TestStorage:
    def test_pinned_tokens_are_recognizable(self, store, monkeypatch):
        pinned = auth.generate_token("one", hotcache_url=MAP)["token"]
        assert pinned.startswith(auth.PINNED_PREFIX) and len(pinned) > 40
        # a full token never starts with the prefix, even when the random part happens to
        draws = iter(["p_unlucky", "p_again", "fine"])
        monkeypatch.setattr(auth.secrets, "token_urlsafe", lambda n: next(draws))
        assert auth.generate_token("all")["token"] == "fine"

    def test_pinned_and_full(self, store):
        full = auth.generate_token("all")
        pinned = auth.generate_token("one", hotcache_url=MAP)
        assert pinned["scope"] == MAP and full["scope"] is None
        assert auth.token_scope(auth.lookup_access_token(pinned["token"])) == MAP
        assert auth.token_scope(auth.lookup_access_token(full["token"])) is None
        assert auth.lookup_access_token("nope") is None and auth.lookup_access_token("") is None
        assert auth.verify_access_token(pinned["token"])                         # valid, but see lookup/scope

    def test_listed_with_scope_and_no_secret(self, store):
        auth.generate_token("all")
        auth.generate_token("one", hotcache_url=MAP)
        rows = {r["label"]: r for r in auth.list_tokens()}
        assert rows["one"]["scope"] == MAP and rows["all"]["scope"] is None
        assert all("token" not in r for r in rows.values())

    def test_login_never_hands_out_a_pinned_token(self, store):
        full = auth.generate_token("all")
        auth.generate_token("newer, pinned", hotcache_url=MAP)
        assert auth.newest_token() == full["token"]

    def test_only_pinned_tokens_means_no_token_to_hand_out(self, store):
        auth.generate_token("pinned", hotcache_url=MAP)
        assert auth.newest_token() is None

    def test_malformed_scope_is_not_full_access(self, store):
        assert auth.token_scope({"token": "t", "scope": "garbage"}) == ""
        assert auth.token_scope({"token": "t", "scope": {}}) == ""
        assert auth.token_scope({"token": "t", "scope": None}) is None
        assert auth.token_scope({"token": "t"}) is None

    def test_revoke_and_expiry(self, store):
        p = auth.generate_token("one", hotcache_url=MAP)
        assert auth.revoke_token(p["id"])
        assert auth.lookup_access_token(p["token"]) is None
        e = auth.generate_token("old", ttl_seconds=-1, hotcache_url=MAP)
        assert auth.lookup_access_token(e["token"]) is None


# --- The middleware -----------------------------------------------------------------------------------------

@pytest.fixture
def client(store, monkeypatch):
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.testclient import TestClient
    from weather_radar.server.__main__ import _install_access_control

    server = FastAPI()
    _install_access_control(server)

    for path in ("/", "/location/", "/graph/", "/not-authorized", "/login", "/map/models/{model}/"):
        server.get(path, response_class=HTMLResponse)(lambda: "page")
    for path in ("/api/models/point", "/api/geocode/", "/api/models/{model}/type/range"):
        server.get(path)(lambda: {"ok": True})

    from fastapi import Request

    @server.get("/api/models/outlook")
    def _outlook(request: Request):        # says whether the middleware marked the request cache-only
        return {"ok": True, "cache_only": scope.cache_only(request)}
    server.post("/api/hotcache")(lambda: {"ok": True})

    watched = {"urls": frozenset([MAP, LOCATION]), "every": frozenset()}
    monkeypatch.setattr(scope, "watch_state", lambda now=None: (watched["urls"], watched["every"]))
    c = TestClient(server, follow_redirects=False)
    c.watched = watched
    return c


HTML = {"accept": "text/html"}


class TestMiddleware:
    def test_pinned_token_opens_its_pages_and_data(self, client):
        t = auth.generate_token("m", hotcache_url=MAP)["token"]
        assert client.get("/map/models/temperature/", params={**AREA, "token": t}, headers=HTML).status_code == 200
        assert client.get("/api/models/temperature/type/range",
                          params={**AREA, "kind": "observation", "token": t}).status_code == 200
        r = client.get("/location/", params={"lat": 47.1, "lon": -116.1, "token": t}, headers=HTML)
        assert r.status_code == 200
        assert client.get("/api/models/outlook", params={"lat": 47.2, "lon": -116.2, "token": t}).status_code == 200

    def test_pinned_token_only_as_a_query_parameter(self, client):
        """So a reverse proxy can always see (and rate-limit) it: from the header or cookie it is no token."""
        t = auth.generate_token("m", hotcache_url=MAP)["token"]
        at = {"lat": 47.1, "lon": -116.1}
        assert client.get("/api/models/outlook", params=at, headers={"X-Access-Token": t}).status_code == 401
        client.cookies.set("wr_token", t)
        r = client.get("/location/", params=at, headers=HTML)
        assert r.status_code == 302 and r.headers["location"].startswith("/login")
        assert "wr_token=" in r.headers.get("set-cookie", "")             # the stale cookie is cleared
        r = client.get("/api/models/outlook", params=at)
        assert r.status_code == 401
        client.cookies.clear()

    def test_no_cookie_for_a_pinned_token(self, client):
        pinned = auth.generate_token("m", hotcache_url=MAP)["token"]
        full = auth.generate_token("all")["token"]
        at = {"lat": 47.1, "lon": -116.1}
        r = client.get("/api/models/outlook", params={**at, "token": pinned})
        assert r.status_code == 200 and "set-cookie" not in r.headers
        r = client.get("/api/models/outlook", params={**at, "token": full})
        assert "wr_token=" + full in r.headers.get("set-cookie", "")

    def test_query_token_wins_over_a_cookie(self, client):
        pinned = auth.generate_token("m", hotcache_url=MAP)["token"]
        full = auth.generate_token("all")["token"]
        client.cookies.set("wr_token", full)
        r = client.get("/api/models/point", params={"lat": 1, "lon": 2, "token": pinned})
        assert r.status_code == 403                                      # the pinned one decides
        client.cookies.clear()

    def test_generic_requests_are_refused(self, client):
        t = auth.generate_token("m", hotcache_url=MAP)["token"]
        for path, params in (("/api/models/point", {"lat": 47.5, "lon": -116.5}),
                             ("/api/geocode/", {"q": "x"}),
                             ("/api/models/outlook", {"lat": 10, "lon": 10}),
                             ("/api/models/temperature/type/range", {**AREA, "lat": 1, "kind": "observation"})):
            r = client.get(path, params={**params, "token": t})
            assert r.status_code == 403, path
            assert r.json()["error"] == "forbidden"
        assert client.post("/api/hotcache", params={"token": t}, json={"url": "/x"}).status_code == 403

    def test_pages_are_sent_to_not_authorized(self, client):
        t = auth.generate_token("m", hotcache_url=MAP)["token"]
        for path, params in (("/", {}), ("/location/", {"lat": 1, "lon": 2}), ("/graph/", {"lat": 10, "lon": 10})):
            r = client.get(path, params={**params, "token": t}, headers=HTML)
            assert r.status_code == 302 and r.headers["location"] == "/not-authorized", path

    def test_other_pinned_urls_data_is_refused(self, client):
        t = auth.generate_token("loc", hotcache_url=LOCATION)["token"]
        assert client.get("/api/models/outlook", params={"lat": 47.25, "lon": -116.75, "token": t}).status_code == 200
        assert client.get("/api/models/outlook", params={"lat": 47.1, "lon": -116.1, "token": t}).status_code == 403

    def test_stops_working_when_the_url_leaves_the_watch_list(self, client):
        t = auth.generate_token("m", hotcache_url=MAP)["token"]
        args = dict(params={"lat": 47.1, "lon": -116.1, "token": t})
        assert client.get("/api/models/outlook", **args).status_code == 200
        client.watched["urls"] = frozenset([LOCATION])
        assert client.get("/api/models/outlook", **args).status_code == 403

    def test_refused_when_the_watch_list_is_unreachable(self, client, monkeypatch):
        t = auth.generate_token("m", hotcache_url=MAP)["token"]
        monkeypatch.setattr(scope, "watch_state", lambda now=None: None)
        assert client.get("/api/models/outlook",
                          params={"lat": 47.1, "lon": -116.1, "token": t}).status_code == 403

    def test_pinned_requests_are_marked_cache_only(self, client):
        pinned = auth.generate_token("m", hotcache_url=MAP)["token"]
        full = auth.generate_token("all")["token"]
        args = {"lat": 47.1, "lon": -116.1}
        assert client.get("/api/models/outlook", params={**args, "token": pinned}).json()["cache_only"] is True
        assert client.get("/api/models/outlook", params={**args, "token": full}).json()["cache_only"] is False

    def test_full_tokens_are_unchanged(self, client):
        t = auth.generate_token("all")["token"]
        for path, params in (("/api/models/point", {"lat": 1, "lon": 2}), ("/api/geocode/", {"q": "x"}),
                             ("/api/models/outlook", {"lat": 10, "lon": 10})):
            assert client.get(path, params={**params, "token": t}).status_code == 200
        assert client.post("/api/hotcache", params={"token": t}, json={"url": "/x"}).status_code == 200

    def test_a_wrong_token_is_still_unauthorized(self, client):
        auth.generate_token("m", hotcache_url=MAP)
        assert client.get("/api/models/outlook", params={"lat": 47.1, "lon": -116.1, "token": "x"}).status_code == 401


# --- The watch list read ------------------------------------------------------------------------------------

class TestWatchState:
    def test_reads_once_per_ttl(self, monkeypatch):
        from weather_radar.lib import hotcache
        calls = []

        def fake():
            calls.append(1)
            return {"urls": [MAP], "all_models": [MAP]}

        monkeypatch.setattr(hotcache, "list_watched", fake)
        scope.forget_watch_state()
        assert scope.watch_state(now=1000.0) == (frozenset([MAP]), frozenset([MAP]))
        scope.watch_state(now=1002.0)
        assert len(calls) == 1
        scope.watch_state(now=1000.0 + scope.WATCH_TTL_SEC + 1)
        assert len(calls) == 2
        scope.forget_watch_state()

    def test_keeps_the_last_read_briefly_when_the_writer_goes_away(self, monkeypatch):
        from weather_radar.lib import hotcache
        monkeypatch.setattr(hotcache, "list_watched", lambda: {"urls": [MAP], "all_models": []})
        scope.forget_watch_state()
        scope.watch_state(now=1000.0)

        def down():
            raise hotcache.HotCacheUnavailable()

        monkeypatch.setattr(hotcache, "list_watched", down)
        assert scope.watch_state(now=1000.0 + scope.WATCH_TTL_SEC + 1) == (frozenset([MAP]), frozenset())
        assert scope.watch_state(now=1000.0 + scope.WATCH_STALE_SEC + 1) is None
        scope.forget_watch_state()
        assert scope.watch_state() is None


# --- Minting (POST /api/admin/hotcache/token) ----------------------------------------------------------------

@pytest.fixture
def admin(store, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from weather_radar.lib import hotcache
    from weather_radar.server.api import admin as admin_api

    server = FastAPI()
    server.include_router(admin_api.router, prefix="/api")
    monkeypatch.setattr(admin_api, "_authorize", lambda request: None)
    # (the watch list holds normalized URLs: token stripped, query re-encoded)
    watched = {"urls": [hotcache.normalize_watch_url(u) for u in
                        (MAP, LOCATION, GRAPH, "/forecast/?model=temperature&lat=1&lon=2")], "all_models": []}
    monkeypatch.setattr(hotcache, "list_watched", lambda: watched)
    return TestClient(server)


class TestMinting:
    def test_mints_a_pinned_token_and_a_link(self, admin):
        r = admin.post("/api/admin/hotcache/token", json={"url": MAP, "label": "kitchen tablet"})
        assert r.status_code == 200
        body = r.json()
        token = body["created"]["token"]
        from weather_radar.lib import hotcache
        norm = hotcache.normalize_watch_url(MAP)
        assert body["created"]["scope"] == norm and body["created"]["label"] == "kitchen tablet"
        assert body["url"] == norm + "&token=" + token
        assert auth.token_scope(auth.lookup_access_token(token)) == norm
        # and the normalized form is what scope.py reads: the pins survive the re-encoding
        assert scope.allows(norm, False, "GET", "/location/", {"lat": "47.1", "lon": "-116.1"})

    def test_a_token_in_the_url_is_stripped_first(self, admin):
        r = admin.post("/api/admin/hotcache/token", json={"url": LOCATION + "&token=old"})
        from weather_radar.lib import hotcache
        assert r.status_code == 200 and r.json()["created"]["scope"] == hotcache.normalize_watch_url(LOCATION)
        assert "token=old" not in r.json()["url"]

    def test_only_watched_urls(self, admin):
        r = admin.post("/api/admin/hotcache/token", json={"url": "/location/?lat=1&lon=2"})
        assert r.status_code == 404

    def test_only_pinnable_urls(self, admin):
        r = admin.post("/api/admin/hotcache/token", json={"url": "/forecast/?model=temperature&lat=1&lon=2"})
        assert r.status_code == 400

    def test_bad_ttl_and_empty_url(self, admin):
        assert admin.post("/api/admin/hotcache/token", json={"url": MAP, "ttl_seconds": 0}).status_code == 400
        assert admin.post("/api/admin/hotcache/token", json={"url": " "}).status_code == 400

    def test_needs_admin(self, admin, monkeypatch):
        from fastapi import HTTPException
        from weather_radar.server.api import admin as admin_api

        def deny(request):
            raise HTTPException(status_code=401, detail="admin login required")

        monkeypatch.setattr(admin_api, "_authorize", deny)
        assert admin.post("/api/admin/hotcache/token", json={"url": MAP}).status_code == 401
        assert auth.list_tokens() == []


# --- The map page locks itself --------------------------------------------------------------------------------

class _Req:
    def __init__(self, token=None, via="query"):
        self.query_params = {"token": token} if token and via == "query" else {}
        self.headers = {"X-Access-Token": token} if token and via == "header" else {}
        self.cookies = {"wr_token": token} if token and via == "cookie" else {}


class TestMapPageLock:
    @pytest.fixture
    def render(self, monkeypatch):
        from weather_radar.server import app
        seen = {}

        class Template:
            def __init__(self, text):
                pass

            def render(self, context):
                seen.update(context)
                return "page"

        monkeypatch.setattr(app, "Template", Template)
        return lambda request: (app.map("temperature", request=request), seen["pinned_token"])[1]

    def test_locked_for_a_pinned_token(self, store, render):
        t = auth.generate_token("m", hotcache_url=MAP)["token"]
        assert render(_Req(t)) == "true"
        assert render(_Req(t, "header")) == "false"      # (the middleware refuses those anyway)

    def test_not_locked_otherwise(self, store, render):
        full = auth.generate_token("all")["token"]
        assert render(_Req(full)) == "false"
        assert render(_Req("wrong")) == "false"
        assert render(_Req()) == "false"
        assert render(None) == "false"

    def test_the_page_uses_it(self):
        import os
        from weather_radar.server import app
        with open(app.MAP_HTML) as f:
            html = f.read()
        assert "const WR_PINNED = {{pinned_token}}" in html
        # the map's own panning and zooming are switched off, and so is every way to change the area or pins
        assert "dragPan: false, scrollZoom: false" in html
        assert "sel.disabled = true" in html                      # the legend's model dropdown
        for guard in ("if (WR_PINNED && persist) return", "if (WR_PINNED) return"):
            assert guard in html


# --- Cache only: a pinned token never makes the server compute ------------------------------------------------

class _Scoped:
    """A request as the middleware leaves a pinned token's: marked cache-only."""
    def __init__(self, cache_only=True, cookies=None, query=None):
        self.scope = {scope.CACHE_ONLY_KEY: True} if cache_only else {}
        self.cookies = cookies or {}
        self.query_params = query or {}


def _boom(*a, **k):
    raise AssertionError("computed for a cache-only request")


def _body(resp):
    import json as _json
    return _json.loads(resp.body)


class TestCacheOnly:
    @pytest.fixture
    def api(self):
        from weather_radar.server.api import models as api
        return api

    @pytest.fixture
    def no_compute(self, monkeypatch, api):
        """Every way the endpoints compute, made to fail the test if reached."""
        from weather_radar.server import pointseries, pointnow, locationcache
        from weather_radar.lib import nbm
        monkeypatch.setattr(pointseries, "_compute", _boom)
        monkeypatch.setattr(pointseries, "point_series", _boom)
        monkeypatch.setattr(pointseries, "minute_series", _boom)
        monkeypatch.setattr(pointseries, "outlook_series", _boom)
        monkeypatch.setattr(pointnow, "now_view", _boom)
        monkeypatch.setattr(pointnow, "_windowed", _boom)
        monkeypatch.setattr(locationcache, "note_zone", _boom)
        monkeypatch.setattr(nbm, "_grid_for", _boom)
        monkeypatch.setattr(api, "ensemble_class_for", _boom)
        try:
            from weather_radar.lib import aqi
            monkeypatch.setattr(aqi, "fit_area", _boom)
            monkeypatch.setattr(aqi, "fit_area_dense", _boom)
        except ImportError:
            pass

    # The point series (graph, forecast, pin cards)
    def test_series_from_the_cache(self, monkeypatch, api, no_compute):
        from weather_radar.server import pointseries
        from weather_radar.lib import seriescache
        hit = {"type": "FeatureCollection", "features": [{"properties": {"time": 1, "temperature": 2}}]}
        monkeypatch.setattr(pointseries, "_token", lambda kind, param, source=None: 5.0)
        monkeypatch.setattr(seriescache, "get", lambda path, token: hit)
        assert api.models("observation", "temperature", 47.1, -116.1, 3600, request=_Scoped()) == hit
        assert api.minutes("observation", "temperature", 47.1, -116.1, request=_Scoped()) == hit

    def test_series_not_cached_is_not_computed(self, monkeypatch, api, no_compute):
        from weather_radar.server import pointseries
        from weather_radar.lib import seriescache
        monkeypatch.setattr(pointseries, "_token", lambda kind, param, source=None: 5.0)
        monkeypatch.setattr(seriescache, "get", lambda path, token: None)
        for r in (api.models("observation", "temperature", 47.1, -116.1, 3600, request=_Scoped()),
                  api.minutes("observation", "temperature", 47.1, -116.1, request=_Scoped())):
            assert r.status_code == 503 and _body(r)["error"] == "not_computed"

    def test_series_with_no_data_version_is_not_computed(self, monkeypatch, api, no_compute):
        from weather_radar.server import pointseries
        monkeypatch.setattr(pointseries, "_token", lambda kind, param, source=None: None)
        assert api.models("observation", "temperature", 47.1, -116.1, 0, request=_Scoped()).status_code == 503

    # The location page's outlook and now
    def test_outlook_from_the_cached_page(self, monkeypatch, api, no_compute):
        from weather_radar.server import locationcache
        monkeypatch.setattr(locationcache, "cached_outlook", lambda lat, lon, tz, source=None: {"available": True, "z": tz})
        assert api.outlook(47.1, -116.1, "America/Boise", request=_Scoped()) == {"available": True,
                                                                                 "z": "America/Boise"}
        monkeypatch.setattr(locationcache, "cached_outlook", lambda lat, lon, tz, source=None: None)
        assert api.outlook(47.1, -116.1, "America/Boise", request=_Scoped()).status_code == 503

    def test_now_from_the_caches(self, monkeypatch, api, no_compute):
        from weather_radar.server import locationcache
        monkeypatch.setattr(locationcache, "cached_now", lambda lat, lon, tz, source=None: {"now": 1})
        assert api.now(47.1, -116.1, "", request=_Scoped()) == {"now": 1}
        monkeypatch.setattr(locationcache, "cached_now", lambda lat, lon, tz, source=None: None)
        assert api.now(47.1, -116.1, "", request=_Scoped()).status_code == 503

    # The map's area data
    def test_ranges_from_the_bundle(self, monkeypatch, api, no_compute):
        from weather_radar.server import bundle
        rng = {"min": 1, "max": 2, "start": "a", "end": "b", "extent": None}
        monkeypatch.setattr(bundle, "read_bundle_range", lambda *a: rng)
        assert api.ensemble_range("temperature", 47.5, -116.5, 100, 60, "observation", request=_Scoped()) == rng
        assert api.aqi_range(47.5, -116.5, 100, 60, "pm25", request=_Scoped()) == rng
        r = api.prefetch_stream(47.5, -116.5, 100, 60, "temperature", 3600, "observation", request=_Scoped())
        assert r.status_code == 200

    def test_ranges_without_a_bundle_are_not_computed(self, monkeypatch, api, no_compute):
        from weather_radar.server import bundle
        monkeypatch.setattr(bundle, "read_bundle_range", lambda *a: None)
        assert api.ensemble_range("temperature", 47.5, -116.5, 100, 60, "observation",
                                  request=_Scoped()).status_code == 503
        assert api.aqi_range(47.5, -116.5, 100, 60, "pm25", request=_Scoped()).status_code == 503
        assert api.prefetch_stream(47.5, -116.5, 100, 60, "temperature", 3600, "observation",
                                   request=_Scoped()).status_code == 503

    def test_prefetch_streams_the_bundle_line(self, monkeypatch, api, no_compute):
        import asyncio
        import json as _json
        from weather_radar.server import bundle
        monkeypatch.setattr(bundle, "read_bundle_range", lambda *a: {"min": 1})
        r = api.prefetch_stream(47.5, -116.5, 100, 60, "temperature", 3600, "observation", request=_Scoped())

        async def body():
            return b"".join([c if isinstance(c, bytes) else c.encode() async for c in r.body_iterator])

        assert _json.loads(asyncio.run(body())) == {"phase": "bundle", "range": {"min": 1}}

    def test_streams_send_only_what_the_bundle_holds(self, monkeypatch, api, no_compute):
        from weather_radar.server import bundle
        asked = {}

        class Feed:
            held = {100, 200}

            def header_record(self):
                return b"H"

            def upto(self, limit):
                yield b"F100"
                yield b"F200"

        def feed(model, lat, lon, width, height, kind, epochs, source=None):
            asked["epochs"] = list(epochs)
            return Feed()

        monkeypatch.setattr(bundle, "open_bundle_feed", feed)
        monkeypatch.setattr(api, "_gzip_stream", lambda gen: gen)        # (read the records as they are)
        r = api.ensemble_series_stream("temperature", 47.5, -116.5, start=100, end=400, dt=100, times=None,
                                       width=100, height=60, kind="observation", request=_Scoped())
        assert r.status_code == 200
        assert asked["epochs"] == [100, 200, 300, 400]
        r = api.aqi_stream(47.5, -116.5, 100, 60, "pm25", start=100, end=200, dt=100, times=None,
                           request=_Scoped())
        assert r.status_code == 200

    def test_streams_without_a_bundle_are_not_computed(self, monkeypatch, api, no_compute):
        from weather_radar.server import bundle
        monkeypatch.setattr(bundle, "open_bundle_feed", lambda *a: None)
        assert api.ensemble_series_stream("temperature", 47.5, -116.5, start=100, end=400, dt=100, times=None,
                                          width=100, height=60, kind="observation",
                                          request=_Scoped()).status_code == 503
        assert api.aqi_stream(47.5, -116.5, 100, 60, "pm25", start=100, end=200, dt=100, times=None,
                              request=_Scoped()).status_code == 503

    def test_bundle_only_stream_body(self, monkeypatch, api):
        import asyncio
        from weather_radar.server import bundle

        class Feed:
            held = {100}

            def header_record(self):
                return b"H"

            def upto(self, limit):
                yield b"F100"

        monkeypatch.setattr(bundle, "open_bundle_feed", lambda *a: Feed())
        monkeypatch.setattr(api, "_gzip_stream", lambda gen: gen)
        r = api._bundle_only_stream("temperature", 1, 2, 3, 4, "observation", [100, 200])

        async def body():
            return b"".join([c async for c in r.body_iterator])

        assert asyncio.run(body()) == b"HF100"

    def test_not_marked_still_computes(self, monkeypatch, api):
        from weather_radar.server import pointseries
        monkeypatch.setattr(pointseries, "point_series", lambda *a: {"computed": True})
        assert api.models("observation", "temperature", 1, 2, 0, request=_Scoped(cache_only=False)) == {
            "computed": True}
        assert api.models("observation", "temperature", 1, 2, 0) == {"computed": True}

    # The location page
    def test_location_page_cached_only(self, monkeypatch, no_compute):
        from weather_radar.server import app, locationcache
        monkeypatch.setattr(app, "location_page", _boom)
        seen = {}

        def serve(lat, lon, zone, name, tz, theme, source=None):
            seen["zone"] = zone
            return "cached page"

        monkeypatch.setattr(locationcache, "serve_cached_only", serve)
        req = _Scoped(cookies={app.TZ_COOKIE: "America/Denver"})
        assert app.location(47.1, -116.1, request=req) == "cached page"
        assert seen["zone"] == "America/Denver"
        monkeypatch.setattr(locationcache, "serve_cached_only", lambda *a, **k: None)
        r = app.location(47.1, -116.1, request=_Scoped())
        assert r.status_code == 503

    def test_cached_future_falls_back_to_the_servers_zone(self, monkeypatch):
        from weather_radar.server import locationcache
        from weather_radar.lib import locationstore
        files = {("UTC",): {"html": "<p>", "outlook": {"available": True, "now": None}}}
        monkeypatch.setattr(locationcache, "server_zone", lambda: "UTC")
        monkeypatch.setattr(locationstore, "dir_for", lambda lat, lon, source=None: "/d")
        monkeypatch.setattr(locationstore, "future_path", lambda d, z: (z,))
        monkeypatch.setattr(locationstore, "read_json", lambda path: files.get(path))
        monkeypatch.setattr(locationcache, "now_for", lambda lat, lon, z, now, future, source=None: {"now": "N", "air": "A"})
        assert locationcache._cached_future(1, 2, "America/Boise")[0] == "UTC"
        assert locationcache.cached_outlook(1, 2, "America/Boise") == {"available": True, "now": "N", "air": "A"}
        assert locationcache.cached_now(1, 2, None) == {"now": "N", "air": "A"}
        files.clear()
        assert locationcache.cached_outlook(1, 2, "UTC") is None
        assert locationcache.cached_now(1, 2, "UTC") is None
        assert locationcache.serve_cached_only(1, 2, "UTC") is None

    def test_the_map_page_locks_its_time_step(self):
        from weather_radar.server import app
        with open(app.MAP_HTML) as f:
            html = f.read()
        assert "if (WR_PINNED) return     // a pinned token's map plays the step" in html


class TestCacheOnlyEndToEnd:
    """A pinned token through the real middleware and the real /api/models router: the flag reaches the
    endpoint, and a miss is a 503, never a computation."""

    @pytest.fixture
    def real(self, store, monkeypatch):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from weather_radar.server.__main__ import _install_access_control
        from weather_radar.server.api import models as api
        from weather_radar.server import pointseries
        from weather_radar.lib import seriescache

        server = FastAPI()
        _install_access_control(server)
        server.include_router(api.router, prefix="/api")
        monkeypatch.setattr(scope, "watch_state", lambda now=None: (frozenset([MAP]), frozenset()))
        monkeypatch.setattr(pointseries, "_compute", _boom)
        monkeypatch.setattr(pointseries, "_token", lambda kind, param, source=None: 5.0)
        cache = {}
        monkeypatch.setattr(seriescache, "get", lambda path, token: cache.get("hit"))
        c = TestClient(server, raise_server_exceptions=True)
        c.cache = cache
        return c

    def test_pinned_miss_is_503_and_hit_is_served(self, real):
        t = auth.generate_token("m", hotcache_url=MAP)["token"]
        url = "/api/models/observation/params/temperature/minutes"
        params = {"lat": 47.1, "lon": -116.1, "token": t}
        r = real.get(url, params=params)
        assert r.status_code == 503 and r.json()["error"] == "not_computed"
        real.cache["hit"] = {"uom": "degF", "start": 0, "step": 60, "values": [1.0]}
        r = real.get(url, params=params)
        assert r.status_code == 200 and r.json()["values"] == [1.0]

    def test_a_full_token_still_computes_on_a_miss(self, real, monkeypatch):
        from weather_radar.server import pointseries
        monkeypatch.setattr(pointseries, "_compute", lambda *a: {"uom": "", "start": 0, "step": 60,
                                                                 "values": [9.0]})
        monkeypatch.setattr(pointseries, "_store_in_background", lambda *a, **k: None)
        t = auth.generate_token("all")["token"]
        r = real.get("/api/models/observation/params/temperature/minutes",
                     params={"lat": 47.1, "lon": -116.1, "token": t})
        assert r.status_code == 200 and r.json()["values"] == [9.0]
