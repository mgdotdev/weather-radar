"""Hot location pages: the forecast cached as a page per viewer zone, "now" filled in when it is served.

See weather_radar.server.locationcache. Sample series (the fixtures' outlook series) stand in for NBM."""
import json
import time
from urllib.parse import quote

import pytest

from weather_radar.lib import cachewriter, locationstore, outlook
from weather_radar.server import fixtures, locationcache, pointseries

LAT, LON = 47.6588, -117.426
ZONE = "America/Los_Angeles"


@pytest.fixture
def store(monkeypatch, tmp_path):
    """The location store in a temp dir, written inline (no writer), every source's data version fixed."""
    root = tmp_path / "loc"
    monkeypatch.setattr(locationstore, "LOCATION_ROOT", str(root))

    def unavailable(*a, **k):
        raise cachewriter.WriterUnavailable("none")
    for name in ("write_location_file", "add_location_zone", "drop_location"):
        monkeypatch.setattr(cachewriter, name, unavailable)
    monkeypatch.setenv("WR_LOCATION_DEFAULT_TZ", ZONE)          # (the server's zone, for these tests)
    tokens = {"value": 1.0}
    monkeypatch.setattr(pointseries, "_token", lambda kind, attr, source=None: tokens["value"])
    built = []

    def series_for(lat, lon):
        built.append((lat, lon))
        return fixtures._outlook_series(lat, lon)

    def refresh(points, now=None):
        return locationcache.refresh_future(points, now, series_for=series_for)

    def refresh_now(points, now=None):
        def samples(lat, lon, when, hours):
            full = fixtures._outlook_series(lat, lon)
            lo, hi = hours
            return ({k: [(t, v) for t, v in pts if lo <= t <= hi] for k, pts in full.items()
                     if k in pointseries.OUTLOOK_SOURCES}, set(pointseries.OUTLOOK_SOURCES), {})
        return locationcache.refresh_now(points, now, samples_for=samples)

    from types import SimpleNamespace
    return SimpleNamespace(dir=lambda lat=LAT, lon=LON: locationstore.dir_for(lat, lon), calls=built, token=tokens,
                           refresh=refresh, refresh_now=refresh_now)


def _embedded(html):
    """The page's EMBEDDED value (the forecast and "now" the server put in it)."""
    start = html.index("const EMBEDDED = ") + len("const EMBEDDED = ")
    return json.JSONDecoder().raw_decode(html[start:])[0]


# --- which points ---------------------------------------------------------------------------------------------

def test_hot_points_are_watched_locations_and_every_pin_of_every_watched_map():
    pts = locationcache.hot_points([
        f"http://h/location/?lat={LAT}&lon={LON}&tz={ZONE}",
        "http://h/map/models/temperature/?lat=1&lon=2&pins=48.10000,-116.40000,Home;47.8,-116.0,",
        "http://h/map/models/wind/?lat=1&lon=2&pins=48.1,-116.4,Again",            # (the same pin: one point)
        "http://h/location/?lat=95&lon=0", "http://h/location/?lat=x&lon=0", "http://h/graph/?lat=1&lon=2",
        "http://h/location/?lat=1&lon=2&tz=Not/AZone"])
    assert pts == {(LAT, LON): {ZONE}, (48.1, -116.4): set(), (47.8, -116.0): set(), (1.0, 2.0): set()}


# --- the future files -------------------------------------------------------------------------------------------

def test_a_page_is_built_for_each_zone_and_only_rebuilt_when_something_changes(store):
    now = time.time()
    assert store.refresh({(LAT, LON): {ZONE}}, now) == {"built": 1, "fresh": 0, "dropped": 0}
    assert locationstore.zones(store.dir()) == [ZONE]
    assert store.refresh({(LAT, LON): {ZONE}}, now + 60)["fresh"] == 1                     # nothing changed
    store.token["value"] = 2.0                                                                # new data
    assert store.refresh({(LAT, LON): {ZONE}}, now + 120)["built"] == 1
    assert store.refresh({(LAT, LON): {ZONE}}, now + 86400)["built"] == 1                    # a new day there
    assert len(store.calls) == 3


def test_a_point_no_longer_watched_stops_being_kept(store):
    store.refresh({(LAT, LON): {ZONE}, (48.1, -116.4): set()})
    assert locationstore.is_hot(store.dir(48.1, -116.4))
    assert store.refresh({(LAT, LON): {ZONE}})["dropped"] == 1
    assert not locationstore.is_hot(store.dir(48.1, -116.4)) and locationstore.is_hot(store.dir())


def test_a_zone_a_viewer_uses_is_kept_for_a_hot_point_only_and_within_bounds(store, monkeypatch):
    locationcache.note_zone(LAT, LON, "America/Denver")                 # not hot: nothing
    assert not locationstore.is_hot(store.dir())
    store.refresh({(LAT, LON): set()})
    assert locationstore.zones(store.dir()) == [ZONE]                   # (the server's own, from the start)
    for z in ("America/Denver", "America/Denver", "Not/AZone", "../../etc", None):
        locationcache.note_zone(LAT, LON, z)
    assert locationstore.zones(store.dir()) == [ZONE, "America/Denver"]
    monkeypatch.setattr(locationstore, "MAX_ZONES", 3)
    for z in ("Europe/Paris", "Asia/Tokyo"):
        locationcache.note_zone(LAT, LON, z)
    assert locationstore.zones(store.dir()) == [ZONE, "America/Denver", "Europe/Paris"]
    assert store.refresh({(LAT, LON): set()})["built"] == 2                 # (and pages are made for the new ones)


def test_a_pin_gets_a_page_in_the_servers_zone_before_anyone_visits(store):
    assert store.refresh({(48.1, -116.4): set()})["built"] == 1
    assert locationstore.zones(store.dir(48.1, -116.4)) == [ZONE]
    assert locationcache.serve(48.1, -116.4, ZONE) is not None


@pytest.mark.parametrize("env, want", [({"WR_LOCATION_DEFAULT_TZ": "Asia/Tokyo", "TZ": "Europe/Paris"}, "Asia/Tokyo"),
                                       ({"TZ": "Europe/Paris"}, "Europe/Paris"), ({"TZ": ":America/Denver"}, "America/Denver"),
                                       ({"WR_LOCATION_DEFAULT_TZ": "Nope/Nope", "TZ": "Europe/Paris"}, "Europe/Paris")])
def test_the_servers_zone_is_the_configured_one_then_tz(monkeypatch, env, want):
    for k in ("WR_LOCATION_DEFAULT_TZ", "TZ"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert locationcache.server_zone() == want


def test_with_nothing_configured_it_is_the_systems_zone_or_utc(monkeypatch):
    monkeypatch.delenv("WR_LOCATION_DEFAULT_TZ", raising=False)
    monkeypatch.delenv("TZ", raising=False)
    assert locationcache.valid_zone(locationcache.server_zone())


# --- serving -----------------------------------------------------------------------------------------------------

def test_the_served_page_has_the_forecast_and_now_and_the_requests_own_bits_safely(store):
    now = time.time()
    store.refresh({(LAT, LON): {ZONE}}, now)
    html = locationcache.serve(LAT, LON, ZONE, name="</script><b>Home", tz_param=None, theme="dark", now=now)
    assert "WR_SLOT" not in html and "</script><b>" not in html
    assert 'const LOCATION_NAME = "\\u003c/script\\u003e\\u003cb\\u003eHome"' in html
    assert 'const THEME = "dark"' in html and 'const TZ_PARAM = ""' in html
    e = _embedded(html)
    whole = outlook.build(fixtures._outlook_series(LAT, LON), LAT, LON, now, ZONE)
    assert e["outlook"]["daily"] == json.loads(json.dumps(whole["daily"]))
    assert e["now"]["now"] == json.loads(json.dumps(whole["now"]))           # (no now cache: from the future file)
    assert e["now"]["meta"]["from"] == "future-cache"
    assert locationcache.serve(LAT, LON, "Europe/Paris", now=now) is None      # (no page for that zone yet)
    assert locationcache.serve(LAT, LON, "Not/AZone", now=now) is None


def test_now_comes_from_the_now_cache_while_it_covers_the_moment(store):
    now = time.time()
    store.refresh({(LAT, LON): {ZONE}}, now)
    assert store.refresh_now([(LAT, LON)], now) == 1
    e = _embedded(locationcache.serve(LAT, LON, ZONE, now=now))
    assert e["now"]["meta"]["from"] == "now-cache"
    assert e["now"]["now"] == json.loads(json.dumps(outlook.build(fixtures._outlook_series(LAT, LON), LAT, LON, now,
                                                                  ZONE)["now"]))
    assert store.refresh_now([(LAT, LON)], now + 60) == 0                    # still covers this hour and the next
    assert store.refresh_now([(LAT, LON)], now + 3600) == 1                  # an hour on: ready the one after
    later = now + 3 * 3600                                                    # (the loop stopped): fall back
    assert _embedded(locationcache.serve(LAT, LON, ZONE, now=later))["now"]["meta"]["from"] == "future-cache"


def test_new_data_refreshes_now_at_once(store):
    now = time.time()
    store.refresh_now([(LAT, LON)], now)
    store.token["value"] = 3.0
    assert store.refresh_now([(LAT, LON)], now + 10) == 1


def test_a_page_mid_rebuild_is_the_old_one_until_the_new_one_is_complete(store, monkeypatch):
    now = time.time()
    store.refresh({(LAT, LON): {ZONE}}, now)
    old = locationcache.serve(LAT, LON, ZONE, now=now)
    seen = []
    real = locationcache.build_future

    def slow(*a, **k):                                   # a request arrives while the new page is being made
        seen.append(locationcache.serve(LAT, LON, ZONE, now=now))
        return real(*a, **k)
    monkeypatch.setattr(locationcache, "build_future", slow)
    store.token["value"] = 9.0
    store.refresh({(LAT, LON): {ZONE}}, now)
    assert seen == [old]


# --- the route -------------------------------------------------------------------------------------------------

@pytest.fixture
def client(store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import weather_radar.server.app as app_mod
    a = FastAPI()
    a.include_router(app_mod.router)
    return TestClient(a)


def test_a_cached_page_never_shows_the_gathering_message_and_the_uncached_one_does(store):
    import re
    store.refresh({(LAT, LON): {ZONE}})
    hot = locationcache.serve(LAT, LON, ZONE)
    assert re.search(r'<div id="msg"[^>]* hidden>', hot)                       # (hidden before any script runs)
    from weather_radar.server import app
    cold = app.location(lat=LAT, lon=LON)
    assert re.search(r'<div id="msg"[^>]*>Gathering', cold) and not re.search(r'<div id="msg"[^>]* hidden>', cold)
    # and before the first paint (in <head>): the theme, and (only with the forecast in the page) held unseen
    head_hot, head_cold = hot.split("</head>")[0], cold.split("</head>")[0]
    assert 'root.setAttribute("data-theme"' in head_hot and 'root.setAttribute("data-theme"' in head_cold
    assert 'classList.add("preloading")' not in head_cold
    assert 'classList.add("preloading")' not in head_hot          # (its top is server-rendered: nothing to wait for)


def test_the_route_serves_the_cached_page_for_the_remembered_zone_and_notes_new_ones(client, store):
    store.refresh({(LAT, LON): {ZONE}})
    url = f"/location/?lat={LAT}&lon={LON}&name=Home"
    plain = client.get(url).text                                                  # (no zone known: as before)
    assert "const EMBEDDED = null" in plain
    client.cookies.set("wr_tz", quote(ZONE, safe=""))
    hot = client.get(url).text
    assert _embedded(hot)["outlook"]["meta"]["tz"] == ZONE and 'const LOCATION_NAME = "Home"' in hot
    assert "const EMBEDDED = null" in client.get(url + "&fixture=1").text             # (sample data: never cached)
    client.cookies.set("wr_tz", quote("Europe/Paris", safe=""))
    assert "const EMBEDDED = null" in client.get(url).text                        # no page for it yet ...
    assert "Europe/Paris" in locationstore.zones(store.dir())                     # ... but there will be
    store.refresh({(LAT, LON): {ZONE}})
    assert _embedded(client.get(url).text)["outlook"]["meta"]["tz"] == "Europe/Paris"
    assert _embedded(client.get(url + f"&tz={quote(ZONE)}").text)["outlook"]["meta"]["tz"] == ZONE   # (tz= wins)


# --- the page ---------------------------------------------------------------------------------------------------

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch(args=["--no-sandbox"])
        except Exception as e:
            pytest.skip(f"chromium unavailable: {e}")
        yield b
        b.close()


def test_the_cached_page_draws_without_asking_and_drops_what_is_past(browser, store):
    built = time.time() - 3 * 3600 - 600                    # a page made three hours ago (and its now cache)
    store.refresh({(LAT, LON): {ZONE}}, built)
    html = locationcache.serve(LAT, LON, ZONE, name="Home", now=time.time())
    ctx = browser.new_context(viewport={"width": 1100, "height": 900}, timezone_id=ZONE)
    asked, errors = [], []
    pg = ctx.new_page()
    pg.on("pageerror", lambda e: errors.append(str(e)))

    def handle(route):
        if "/location/" in route.request.url:
            return route.fulfill(body=html, content_type="text/html; charset=utf-8")
        asked.append(route.request.url)
        return route.fulfill(status=503, body="")
    ctx.route("http://wr.test/**", handle)
    pg.goto(f"http://wr.test/location/?lat={LAT}&lon={LON}&name=Home", wait_until="load")
    pg.wait_for_selector("#content:not([hidden]) #hero .temp", timeout=15000)
    assert not any("/api/models/outlook" in u for u in asked) and errors == []
    assert pg.evaluate("document.getElementById('msg').hidden")
    assert pg.evaluate("[document.documentElement.classList.contains('preloading'), getComputedStyle(document.body).visibility]") == [False, "visible"]
    first = pg.evaluate("LAST.hourly[0].t")
    assert first == int(time.time() // 3600 * 3600)                      # the past three hours are gone
    assert pg.evaluate("LAST.daily.every((d) => d.end > Date.now() / 1000)")
    assert pg.evaluate("document.cookie").startswith("wr_tz=")
    ctx.close()


# --- through the real cache writer ---------------------------------------------------------------------------

from test_cachewriter import writer   # noqa: E402,F401  (a real writer process)


@pytest.fixture
def writer_store(monkeypatch, tmp_path, request):
    monkeypatch.setattr(locationstore, "LOCATION_ROOT", str(tmp_path / "loc"))   # (before the writer forks)
    return request.getfixturevalue("writer")


def test_the_writer_owns_the_location_files(writer_store):
    cw, _tmp = writer_store
    d = locationstore.dir_for(LAT, LON)
    assert cw.write_location_file(locationstore.now_path(d), b"{}") == "not-hot"   # (a point must be made hot first)
    assert cw.add_location_zone(d, ZONE, True) == "ok" and locationstore.zones(d) == [ZONE]
    assert cw.add_location_zone(d, ZONE) == "dup"
    assert cw.write_location_file(locationstore.now_path(d), b'{"x": 1}') == "ok"
    assert locationstore.read_json(locationstore.now_path(d)) == {"x": 1}
    assert cw.write_location_file("/etc/passwd", b"no") == "error"                  # (only inside the root)
    assert cw.drop_location(d) == "ok" and not locationstore.is_hot(d)


def test_the_first_frame_of_a_cached_dark_page_is_the_finished_page_on_its_dark_background(browser, store):
    """No flash: not the bare page before it is drawn, and not a light page before the dark theme is set."""
    store.refresh({(LAT, LON): {ZONE}})
    html = locationcache.serve(LAT, LON, ZONE, theme="dark")
    ctx = browser.new_context(viewport={"width": 800, "height": 600})
    pg = ctx.new_page()
    # (every animation frame from the very first: is the body shown, the page's background, is the forecast drawn)
    pg.add_init_script("""window.__frames = []; (function tick() { try { if (document.body) window.__frames.push([
        getComputedStyle(document.body).visibility, getComputedStyle(document.documentElement).backgroundColor,
        !!document.querySelector('#hero .temp')]) } catch (e) {} requestAnimationFrame(tick) })()""")
    ctx.route("http://wr.test/**", lambda r: r.fulfill(body=html, content_type="text/html") if "/location/" in r.request.url
              else r.fulfill(status=503, body=""))
    pg.goto(f"http://wr.test/location/?lat={LAT}&lon={LON}", wait_until="load")
    pg.wait_for_timeout(300)
    frames = pg.evaluate("window.__frames")
    shown = [f for f in frames if f[0] == "visible"]
    assert shown and all(f[2] for f in shown)                              # (never shown before it's drawn)
    assert {f[1] for f in frames} == {"rgb(17, 21, 27)"}                    # (dark from the first frame)
    ctx.close()
