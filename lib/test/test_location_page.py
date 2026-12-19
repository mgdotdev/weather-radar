"""The location page (/location/) and its data (/api/models/outlook).

The server half needs FastAPI (skipped without it); the page half runs in a real browser against the real
sample-data answers (fixture=1), so it is exercised the way a user's page is, minus the NBM grids.
"""
import json
import re
from urllib.parse import urlparse, parse_qs

import pytest

for _needed in ("fastapi", "jinja2", "playwright"):          # (the host venv has only some of them: the server container, all)
    pytest.importorskip(_needed)
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import weather_radar.server.api.models as models_mod  # noqa: E402
from weather_radar.server import pointseries  # noqa: E402
import weather_radar.server.app as app_mod  # noqa: E402
from fixture_harness import serve_api, location_html, forecast_html  # noqa: E402
from weather_radar.lib.outlook import whole  # noqa: E402

LAT, LON = 47.67, -116.78
ORIGIN = "http://wr.test"


# --- the data ------------------------------------------------------------------------------------------

def _collection(attribute, values, start=1_800_000_000):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {attribute: v, "time": (start + i * 3600) * 1000, "uom": "x"},
         "geometry": {"type": "Point", "coordinates": [LON, LAT]}} for i, v in enumerate(values)]}


def test_series_are_read_from_the_graph_feature_collections_with_times_in_seconds():
    got = pointseries.outlook_series(LAT, LON, fetch=lambda kind, attr, lat, lon, dt: _collection(attr, [1.0, 2.0, 3.0]))
    assert set(got) == set(pointseries.OUTLOOK_SOURCES) | set(pointseries.OUTLOOK_CURVES)
    assert got["temperature"] == [(1_800_000_000, 1.0), (1_800_003_600, 2.0), (1_800_007_200, 3.0)]


def test_the_attributes_come_from_the_kinds_the_rest_of_the_app_uses_them_from():
    asked = {}
    pointseries.outlook_series(LAT, LON, fetch=lambda kind, attr, lat, lon, dt: asked.setdefault(attr, (kind, dt)) and _collection(attr, [1.0]))
    assert asked["quantitative-precipitation"] == ("accumulation", 3600) and asked["snowfall-amount"][0] == "accumulation"
    assert asked["pm25"][0] == "aqi" and asked["ozone"][0] == "aqi"
    assert asked["temperature"] == ("observation", 3600) and asked["wind-u"][0] == "observation"


def test_one_attribute_failing_or_empty_is_left_out_and_does_not_take_the_rest_down():
    def fetch(kind, attr, lat, lon, dt):
        if attr == "visibility":
            raise RuntimeError("grid unreadable")
        if attr == "pm25":
            return {"type": "FeatureCollection", "features": []}
        return _collection(attr, [5.0, 6.0])
    got = pointseries.outlook_series(LAT, LON, fetch=fetch)
    assert "visibility" not in got and "pm25" not in got and "temperature" in got and "ozone" in got


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(pointseries, "outlook_series",
                        lambda lat, lon, source=None: {"temperature": [(t, 50.0) for t in range(1_800_000_000, 1_800_000_000 + 40 * 3600, 3600)]})
    app = FastAPI()
    app.include_router(models_mod.router, prefix="/api")
    return TestClient(app)


def test_the_endpoint_returns_the_outlook_and_names_what_is_missing(client, monkeypatch):
    import time as _t
    monkeypatch.setattr(_t, "time", lambda: 1_800_000_000 + 5 * 3600 + 600)
    r = client.get("/api/models/outlook", params={"lat": LAT, "lon": LON, "tz": "America/Los_Angeles"})
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True and body["meta"]["tz"] == "America/Los_Angeles"
    assert body["now"]["temp"] == 50.0 and "wind-speed" in body["meta"]["missing"] and "temperature" not in body["meta"]["missing"]
    assert set(body) == {"available", "meta", "window", "now", "air", "hourly", "daily", "notable", "curves", "accum"}


def test_the_endpoint_with_no_data_is_an_empty_outlook_not_an_error(monkeypatch):
    monkeypatch.setattr(pointseries, "outlook_series", lambda lat, lon, source=None: {})
    app = FastAPI()
    app.include_router(models_mod.router, prefix="/api")
    r = TestClient(app).get("/api/models/outlook", params={"lat": 10, "lon": 10})
    assert r.status_code == 200 and r.json()["available"] is False and r.json()["hourly"] == []


@pytest.mark.parametrize("params", [{"lat": 91, "lon": 0}, {"lat": 0, "lon": 181}, {"lat": "x", "lon": 0}, {"lon": 0}])
def test_the_endpoint_rejects_coordinates_that_are_not_on_earth(client, params):
    assert client.get("/api/models/outlook", params=params).status_code == 422


# --- putting request text into a page ------------------------------------------------------------------

def test_script_json_cannot_end_the_script_element_or_the_string():
    evil = '</script><script>alert(1)</script>"\\u2028<!--'
    out = app_mod.script_json(evil)
    assert "<" not in out and ">" not in out and "\u2028" not in out
    assert json.loads(out.replace("\\u003c", "<").replace("\\u003e", ">")) == evil
    assert app_mod.script_json("Coeur d'Alene") == '"Coeur d\'Alene"'


def test_a_place_name_or_model_key_cannot_break_out_of_the_location_or_forecast_page():
    evil = "</script><script>window.__pwned=1</script>"
    for html in (location_html(f"http://h/location/?lat=1&lon=2&name={evil}&tz={evil}"),
                 forecast_html(f"http://h/forecast/?model={evil}&lat=1&lon=2&name={evil}")):
        assert "<script>window.__pwned" not in html and html.count("</script>") == html.count("<script")


def test_the_location_page_is_given_its_place_and_nothing_unescaped():
    html = location_html("http://h/location/?lat=47.67&lon=-116.78&name=Home&tz=America/Boise&theme=dark")
    assert "const LAT = 47.67;" in html and "const LON = -116.78;" in html
    assert 'const LOCATION_NAME = "Home";' in html and 'const TZ_PARAM = "America/Boise";' in html
    assert 'const THEME = "dark";' in html
    assert 'const THEME = "auto";' in location_html("http://h/location/?lat=1&lon=2&theme=<b>")


# --- the page, in a browser ----------------------------------------------------------------------------

import playwright.sync_api as pw  # noqa: E402


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch(args=["--no-sandbox"])
        except Exception as e:
            pytest.skip(f"chromium unavailable: {e}")
        yield b
        b.close()


class Opened:
    def __init__(self, pg, errors, seen):
        self.pg, self.errors, self.seen = pg, errors, seen


@pytest.fixture
def open_page(browser):
    contexts = []

    def go(query="", width=1100, height=900, api=None, wait=True):
        ctx = browser.new_context(viewport={"width": width, "height": height})
        contexts.append(ctx)
        pg = ctx.new_page()
        errors, seen, served = [], [], []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append("console: " + m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)

        def handle(route):
            u = urlparse(route.request.url)
            if u.path == "/frame-host":
                return route.fulfill(body=f'<body style="margin:0"><iframe src="{ORIGIN}/location/?lat={LAT}&lon={LON}&fixture=1&tz=America/Los_Angeles" style="border:0;width:100vw;height:100vh"></iframe>', content_type="text/html")
            if u.path == "/location/":
                return route.fulfill(body=location_html(route.request.url), content_type="text/html; charset=utf-8")
            if api is not None and u.path == "/api/models/outlook":
                seen.append(parse_qs(u.query))
                return api(route)
            if u.path == "/api/models/outlook":
                from weather_radar.server import fixtures
                seen.append(parse_qs(u.query))
                status, _headers, body, media = fixtures.respond(u.path, {k: v[0] for k, v in parse_qs(u.query).items()})
                served.append(json.loads(body))                   # exactly what the page was given
                return route.fulfill(status=status, body=body, content_type=media)
            return serve_api(route)
        ctx.route(f"{ORIGIN}/**", handle)
        pg.goto(f"{ORIGIN}/location/?lat={LAT}&lon={LON}&fixture=1&tz=America/Los_Angeles{query}", wait_until="load")
        if wait:
            pg.wait_for_selector("#content:not([hidden]) #hero .temp", timeout=30000)
        opened = Opened(pg, errors, seen)
        opened.served = served
        return opened
    yield go
    for c in contexts:
        c.close()


def _outlook_for(opened):
    """The data the page was given (the real sample-data answer it received)."""
    return opened.served[-1]


def test_the_page_shows_every_section_from_the_data_with_no_errors(open_page):
    o = open_page("&name=Home")
    pg, data = o.pg, _outlook_for(o)
    assert pg.inner_text("#title") == "Home" and "Home" in pg.title()
    assert pg.inner_text("#hero .temp").replace("°F", "").strip() == str(whole(data["now"]["temp"]))
    assert pg.inner_text("#cond") == data["now"]["condition"]
    assert pg.locator("#notable .note").count() == len(data["notable"]) > 0
    assert pg.locator("#daily .day").count() == len(data["daily"]) >= 3
    assert pg.locator("#hourly").count() == 0 and pg.locator("#daily .hours").count() == len(data["daily"])
    assert pg.locator("#daily .hours:visible").count() == 0                 # (the hours start out hidden)
    assert pg.locator("#chartTemp svg path").count() >= 2 and pg.locator("#chartWind svg path").count() >= 2
    pg.locator("#chartAir").scroll_into_view_if_needed()                     # (a chart is drawn as it comes near the screen)
    pg.wait_for_selector("#chartAir svg path", timeout=5000)
    assert not pg.locator("#airSection").is_hidden() and pg.locator("#chartAir svg path").count() >= 1
    assert o.errors == []


def test_nothing_is_shown_as_null_undefined_or_nan(open_page):
    o = open_page()
    text = o.pg.inner_text("body")
    assert not re.search(r"\b(null|undefined|NaN)\b", text), re.findall(r".{20}\b(?:null|undefined|NaN)\b.{20}", text)


def test_the_daily_rows_match_the_days_in_the_data(open_page):
    o = open_page()
    data = _outlook_for(o)
    dates = o.pg.eval_on_selector_all("#daily .day", "els => els.map(e => e.dataset.date)")
    assert dates == [d["date"] for d in data["daily"]]
    first = o.pg.locator("#daily .day").first.inner_text()
    assert "Today" in first and f"{whole(data['daily'][0]['high'])}°" in first


def test_each_notable_item_says_what_when_and_how_much(open_page):
    o = open_page()
    data = _outlook_for(o)
    kinds = o.pg.eval_on_selector_all("#notable .note", "els => els.map(e => e.dataset.kind)")
    assert kinds == [n["kind"] for n in data["notable"]]
    first = o.pg.locator("#notable .note").first.inner_text()
    assert data["notable"][0]["title"] in first and data["notable"][0]["detail"] in first
    assert re.search(r"(Now|Sun|Mon|Tue|Wed|Thu|Fri|Sat)[^\n]* – ", first)


def test_the_chart_readout_gives_snowfall_when_there_is_snow_but_no_rain(open_page):
    o = open_page()
    pg = o.pg
    svg = pg.locator("#chartTemp svg")
    svg.scroll_into_view_if_needed()
    tips = []
    for precip, snow in ((0, 0.31), (0.05, 0.31), (0.2, 0), (0, 0)):
        pg.evaluate("([p, s]) => { for (const h of LAST.hourly) { h.precip = p; h.snow = s; } renderCharts(LAST); }", [precip, snow])
        pg.wait_for_selector("#chartTemp svg path")
        box = svg.bounding_box()
        pg.mouse.move(5, 5)
        pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        pg.wait_for_function("getComputedStyle(document.querySelector('#chartTemp .tip')).display === 'block'")
        tips.append(pg.inner_text("#chartTemp .tip"))
    assert "0.31 in/hr snow" in tips[0] and "No precipitation" not in tips[0] and "/hr," not in tips[0]
    assert "0.05 in/hr, 0.31 in/hr snow" in tips[1]
    assert "0.20 in/hr" in tips[2] and "snow" not in tips[2]
    assert "No precipitation" in tips[3] and o.errors == []


def test_a_chart_reads_out_the_hour_under_the_pointer_and_under_the_arrow_keys(open_page):
    o = open_page()
    pg = o.pg
    svg = pg.locator("#chartTemp svg")
    svg.scroll_into_view_if_needed()                                  # (the pointer can only reach what is on screen)
    box = svg.bounding_box()
    pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    pg.wait_for_function("getComputedStyle(document.querySelector('#chartTemp .tip')).display === 'block'")
    tip = pg.inner_text("#chartTemp .tip")
    assert "°F" in tip and re.search(r"(Sun|Mon|Tue|Wed|Thu|Fri|Sat)", tip)
    pg.mouse.move(5, 5)
    pg.wait_for_function("getComputedStyle(document.querySelector('#chartTemp .tip')).display === 'none'")
    svg.focus()
    pg.keyboard.press("ArrowRight")
    pg.wait_for_function("getComputedStyle(document.querySelector('#chartTemp .tip')).display === 'block'")
    first = pg.inner_text("#chartTemp .tip")
    pg.keyboard.press("ArrowRight"); pg.keyboard.press("ArrowRight")
    assert pg.inner_text("#chartTemp .tip") != first
    pg.keyboard.press("Escape")
    assert pg.evaluate("getComputedStyle(document.querySelector('#chartTemp .tip')).display") == "none"
    assert "arrow keys" in svg.get_attribute("aria-label") and o.errors == []


def test_dragging_across_a_chart_totals_the_stretch_and_keeps_it_until_cleared(open_page):
    o = open_page()
    pg = o.pg
    svg = pg.locator("#chartTemp svg")
    svg.scroll_into_view_if_needed()
    box = svg.bounding_box()
    y = box["y"] + box["height"] / 2
    pg.mouse.move(box["x"] + box["width"] * 0.2, y); pg.mouse.down()
    pg.mouse.move(box["x"] + box["width"] * 0.5, y, steps=6); pg.mouse.up()
    pg.wait_for_function("getComputedStyle(document.querySelector('#chartTemp .tip')).display === 'block'")
    tip = pg.inner_text("#chartTemp .tip")
    assert " – " in tip and "Temperature" in tip and "average" in tip and ("Precipitation" in tip or "No measurable precipitation" in tip)
    assert pg.evaluate("window.getSelection().toString()") == ""          # the drag selected no text
    assert pg.evaluate("getComputedStyle(document.querySelector('#chartTemp svg')).userSelect") == "none"
    assert pg.locator("#chartTemp svg rect[fill-opacity='0.1']").evaluate("e => e.getAttribute('visibility')") == "visible"
    pg.mouse.move(box["x"] + box["width"] * 0.8, y)                    # moving on does not replace it
    assert pg.inner_text("#chartTemp .tip") == tip
    pg.keyboard.press("Escape")
    assert pg.evaluate("getComputedStyle(document.querySelector('#chartTemp .tip')).display") == "none"
    wind = pg.locator("#chartWind svg").bounding_box()
    pg.locator("#chartWind svg").scroll_into_view_if_needed(); wind = pg.locator("#chartWind svg").bounding_box()
    pg.mouse.move(wind["x"] + wind["width"] * 0.2, wind["y"] + wind["height"] / 2); pg.mouse.down()
    pg.mouse.move(wind["x"] + wind["width"] * 0.6, wind["y"] + wind["height"] / 2, steps=6); pg.mouse.up()
    assert "Wind average" in pg.inner_text("#chartWind .tip")
    assert o.errors == []


def test_the_wind_chart_has_arrows_pointing_where_the_wind_blows(open_page):
    o = open_page()
    data = _outlook_for(o)
    arrows = o.pg.eval_on_selector_all("#chartWind svg g.arrow", "els => els.map(e => ({b: +e.dataset.bearing, t: e.getAttribute('transform')}))")
    assert len(arrows) >= 5
    allowed = {round((h["from"] + 180) % 360) % 360 for h in data["hourly"] if h["from"] is not None}
    assert all(a["b"] % 360 in allowed and f"rotate({a['b']})" in a["t"] for a in arrows)      # blowing TOWARD = coming-from + 180
    assert o.pg.locator("#chartTemp svg g.arrow").count() == 0 and o.errors == []


def _drag(pg, host, a, b):
    svg = pg.locator(f"#{host} svg")
    svg.scroll_into_view_if_needed()
    box = svg.bounding_box()
    y = box["y"] + box["height"] / 2
    pg.mouse.move(box["x"] + box["width"] * a, y); pg.mouse.down()
    pg.mouse.move(box["x"] + box["width"] * b, y, steps=6); pg.mouse.up()
    return box, y


def _axis_labels(pg, host):
    return pg.eval_on_selector_all(f"#{host} svg g.axis text", "els => els.map(e => e.textContent)")


def test_a_tap_in_the_stretch_zooms_to_it_and_a_double_tap_zooms_all_the_way_out(open_page):
    o = open_page()
    pg = o.pg
    before = _axis_labels(pg, "chartTemp")
    box, y = _drag(pg, "chartTemp", 0.3, 0.45)
    pg.wait_for_function("getComputedStyle(document.querySelector('#chartTemp .tip')).display === 'block'")
    pg.mouse.click(box["x"] + box["width"] * 0.375, y)                       # one tap inside the stretch: zoom to it, at once
    assert pg.evaluate("document.querySelector('#chartTemp').dataset.zoomed") == "1"                                # (no wait for a second tap)
    zoomed = _axis_labels(pg, "chartTemp")
    assert any(("AM" in t or "PM" in t) for t in zoomed) and not any(("AM" in t or "PM" in t) for t in before)    # hours now labelled
    assert pg.evaluate("getComputedStyle(document.querySelector('#chartTemp .tip')).display") == "none"           # the stretch is spent
    assert pg.evaluate("document.querySelector('#chartWind').dataset.zoomed") == ""                                 # each chart zooms on its own
    pg.mouse.dblclick(box["x"] + box["width"] * 0.5, y)                      # a double tap: all the way back out
    pg.wait_for_function("document.querySelector('#chartTemp').dataset.zoomed === ''")
    assert _axis_labels(pg, "chartTemp") == before and o.errors == []


def test_a_double_tap_inside_the_stretch_ends_zoomed_out_and_a_tap_outside_lets_go_of_it(open_page):
    o = open_page()
    pg = o.pg
    box, y = _drag(pg, "chartTemp", 0.3, 0.45)
    pg.mouse.dblclick(box["x"] + box["width"] * 0.375, y)                    # in, then straight back out
    pg.wait_for_timeout(600)
    assert pg.evaluate("document.querySelector('#chartTemp').dataset.zoomed") == ""
    box, y = _drag(pg, "chartTemp", 0.3, 0.45)
    pg.mouse.click(box["x"] + box["width"] * 0.8, y)                         # one tap outside: the stretch goes
    assert pg.evaluate("document.querySelector('#chartTemp svg rect[fill-opacity=\"0.1\"]').getAttribute('visibility')") == "hidden"
    pg.wait_for_timeout(500)
    assert pg.evaluate("document.querySelector('#chartTemp').dataset.zoomed") == "" and o.errors == []


def _touch(pg, cdp, kind, x, y):
    pts = [] if kind == "touchEnd" else [{"x": x, "y": y}]
    cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": pts})


def _slide(pg, cdp, x0, x1, y, steps=7):
    _touch(pg, cdp, "touchStart", x0, y)
    for k in range(1, steps + 1):
        _touch(pg, cdp, "touchMove", x0 + (x1 - x0) * k / steps, y)


def test_on_touch_sliding_reads_out_the_hours_and_release_then_retap_and_slide_makes_a_span(open_page):
    o = open_page()
    pg = o.pg
    cdp = pg.context.new_cdp_session(pg)
    svg = pg.locator("#chartTemp svg")
    svg.scroll_into_view_if_needed()
    pg.wait_for_selector("#chartTemp svg path")
    box = svg.bounding_box()
    y = box["y"] + box["height"] / 2
    X = lambda f: box["x"] + box["width"] * f
    tip = lambda: pg.inner_text("#chartTemp .tip")
    sel = "document.querySelector('#chartTemp svg rect[fill-opacity=\"0.1\"]').getAttribute('visibility')"
    left = lambda: pg.evaluate("+document.querySelector('#chartTemp svg rect[fill-opacity=\"0.1\"]').getAttribute('x')")
    # a slide reads out the hours, no span
    _slide(pg, cdp, X(0.3), X(0.58), y)
    seen = tip()
    _touch(pg, cdp, "touchEnd", 0, 0)
    assert "°F" in seen and " – " not in seen and pg.evaluate(sel) == "hidden"
    pg.wait_for_timeout(600)                                               # (past the re-tap window)
    # holding still and sliding is no longer a span: just the readout
    _touch(pg, cdp, "touchStart", X(0.3), y)
    pg.wait_for_timeout(700)
    for k in range(1, 8):
        _touch(pg, cdp, "touchMove", X(0.3 + 0.04 * k), y)
    _touch(pg, cdp, "touchEnd", 0, 0)
    assert pg.evaluate(sel) == "hidden"
    pg.wait_for_timeout(600)
    # slide to the start, let go, touch again there at once: the span starts right away, from where it was let go ...
    _slide(pg, cdp, X(0.2), X(0.3), y)
    _touch(pg, cdp, "touchEnd", 0, 0)
    _touch(pg, cdp, "touchStart", X(0.3) + 3, y)
    assert pg.evaluate(sel) == "visible" and abs(left() - box["width"] * 0.3) < 4
    # ... and follows the finger as it slides
    for k in range(1, 8):
        _touch(pg, cdp, "touchMove", X(0.3 + 0.03 * k), y)
    assert pg.evaluate(sel) == "visible" and abs(left() - box["width"] * 0.3) < 4
    _touch(pg, cdp, "touchEnd", 0, 0)
    assert " – " in tip()
    # one tap inside it zooms; a double tap zooms out
    _touch(pg, cdp, "touchStart", X(0.4), y); _touch(pg, cdp, "touchEnd", 0, 0)
    pg.wait_for_function("document.querySelector('#chartTemp').dataset.zoomed === '1'")
    for _ in range(2):
        _touch(pg, cdp, "touchStart", X(0.5), y); _touch(pg, cdp, "touchEnd", 0, 0)
    pg.wait_for_function("document.querySelector('#chartTemp').dataset.zoomed === ''")
    assert o.errors == []


def test_on_touch_a_retap_too_late_or_too_far_is_not_a_span(open_page):
    o = open_page()
    pg = o.pg
    cdp = pg.context.new_cdp_session(pg)
    svg = pg.locator("#chartTemp svg")
    svg.scroll_into_view_if_needed()
    pg.wait_for_selector("#chartTemp svg path")
    box = svg.bounding_box()
    y = box["y"] + box["height"] / 2
    X = lambda f: box["x"] + box["width"] * f
    sel = "document.querySelector('#chartTemp svg rect[fill-opacity=\"0.1\"]').getAttribute('visibility')"
    _slide(pg, cdp, X(0.2), X(0.3), y); _touch(pg, cdp, "touchEnd", 0, 0)
    pg.wait_for_timeout(600)                                               # too late
    _slide(pg, cdp, X(0.3), X(0.5), y); _touch(pg, cdp, "touchEnd", 0, 0)
    assert pg.evaluate(sel) == "hidden"
    _slide(pg, cdp, X(0.6), X(0.7), y); _touch(pg, cdp, "touchEnd", 0, 0)
    _slide(pg, cdp, X(0.2), X(0.1), y); _touch(pg, cdp, "touchEnd", 0, 0)   # too far from where it let go
    assert pg.evaluate(sel) == "hidden"
    # a quick re-tap after a slide that doesn't move leaves the (short) span it started, and doesn't zoom
    pg.wait_for_timeout(600)
    _slide(pg, cdp, X(0.2), X(0.3), y); _touch(pg, cdp, "touchEnd", 0, 0)
    _touch(pg, cdp, "touchStart", X(0.3) + 20, y); _touch(pg, cdp, "touchEnd", 0, 0)
    pg.wait_for_timeout(300)
    assert pg.evaluate(sel) == "visible" and pg.evaluate("document.querySelector('#chartTemp').dataset.zoomed") == ""
    # while two still TAPS are still the double tap (zoom out), not a span
    pg.mouse.click(5, 5)
    _touch(pg, cdp, "touchStart", X(0.8), y); _touch(pg, cdp, "touchEnd", 0, 0)        # (a tap outside: span gone)
    pg.wait_for_timeout(600)
    _touch(pg, cdp, "touchStart", X(0.6), y); _touch(pg, cdp, "touchEnd", 0, 0)
    _touch(pg, cdp, "touchStart", X(0.6), y); _touch(pg, cdp, "touchEnd", 0, 0)
    assert pg.evaluate(sel) == "hidden"
    assert o.errors == []


def test_enter_zooms_to_the_stretch_and_escape_zooms_out(open_page):
    o = open_page()
    pg = o.pg
    svg = pg.locator("#chartTemp svg")
    svg.focus()
    pg.keyboard.press("ArrowRight")
    for _ in range(8):
        pg.keyboard.press("Shift+ArrowRight")
    pg.keyboard.press("Enter")
    pg.wait_for_function("document.querySelector('#chartTemp').dataset.zoomed === '1'")
    pg.keyboard.press("Escape")
    pg.wait_for_function("document.querySelector('#chartTemp').dataset.zoomed === ''")
    assert o.errors == []


def test_shift_arrows_select_a_stretch_from_the_keyboard(open_page):
    o = open_page()
    pg = o.pg
    svg = pg.locator("#chartTemp svg")
    svg.focus()
    pg.keyboard.press("ArrowRight")
    for _ in range(5):
        pg.keyboard.press("Shift+ArrowRight")
    pg.wait_for_function("document.querySelector('#chartTemp .tip').textContent.includes('hourly readings')")
    assert o.errors == []


def test_the_outlook_totals_precipitation_from_the_cumulative_series():
    from weather_radar.lib import outlook
    t0 = 1_800_000_000 - 1_800_000_000 % 3600
    pts = lambda f: [(t0 + i * 3600, f(i)) for i in range(30)]
    out = outlook.build({"temperature": pts(lambda i: 40.0), "quantitative-precipitation": pts(lambda i: 5.0 + 0.1 * i),
                         "snowfall-amount": pts(lambda i: 0.0 if i < 10 else (i - 10) * 0.5)}, LAT, LON, t0 + 2 * 3600 + 600, "UTC")
    p, sn = out["accum"]["precip"], out["accum"]["snow"]
    assert p[0] == [t0 + 2 * 3600, 0.0] and p[-1][0] == t0 + 29 * 3600
    assert abs(p[-1][1] - 2.7) < 1e-9                                     # 27 hours at 0.1 in (the offset of the cumulative total is gone)
    assert sn[0][1] == 0.0 and abs(sn[-1][1] - 9.5) < 1e-9
    assert all(b[1] >= a[1] for a, b in zip(p, p[1:]))
    assert outlook.build({"temperature": pts(lambda i: 40.0)}, LAT, LON, t0 + 3600, "UTC")["accum"] == {}


def test_a_reset_in_the_source_total_does_not_stall_the_running_totals():
    from weather_radar.lib import outlook
    t0 = 1_800_000_000 - 1_800_000_000 % 3600
    total = lambda i: 0.1 * i if i < 10 else 0.1 * (i - 10)              # the source total starts over at hour 10
    out = outlook.build({"temperature": [(t0 + i * 3600, 30.0) for i in range(20)],
                         "snowfall-amount": [(t0 + i * 3600, total(i)) for i in range(20)]}, LAT, LON, t0 + 600, "UTC")
    snow = out["accum"]["snow"]
    assert abs(snow[9][1] - 0.9) < 1e-9 and abs(snow[-1][1] - 1.8) < 1e-9 and abs(snow[10][1] - 0.9) < 1e-9


def test_a_days_hours_are_built_when_it_is_first_opened(open_page):
    o = open_page()
    pg = o.pg
    pg.wait_for_selector("#daily .day")
    assert pg.locator("#daily .hours .hr").count() == 0                    # (none built while every day is closed)
    pg.locator("#daily .day").nth(1).click()
    pg.wait_for_selector("#daily .hours.open .hr")
    n = pg.locator("#daily .hours .hr").count()
    assert n > 0 and pg.locator("#daily .dayItem").nth(1).locator(".hr").count() == n   # (only that day's)
    pg.locator("#daily .day").nth(1).click(); pg.locator("#daily .day").nth(1).click()  # closed and opened again:
    assert pg.locator("#daily .hours .hr").count() == n                                # built once
    assert o.errors == []


def test_charts_off_the_screen_wait_for_it_with_their_room_kept(open_page):
    o = open_page(width=390, height=640)
    pg = o.pg
    pg.wait_for_selector("#daily .day")
    pg.wait_for_timeout(200)
    for chart in ("chartTemp", "chartWind", "chartAir"):
        assert pg.locator(f"#{chart} svg").count() == 0, chart              # (all below the fold on a phone)
    reserved = pg.evaluate("document.getElementById('chartTemp').getBoundingClientRect().height")
    pg.locator("#chartTemp").scroll_into_view_if_needed()
    pg.wait_for_selector("#chartTemp svg path")
    drawn = pg.evaluate("document.getElementById('chartTemp').getBoundingClientRect().height")
    assert abs(drawn - reserved) < 30, (reserved, drawn)                    # (the room it took barely changes)
    assert o.errors == []


def test_the_top_is_drawn_and_shown_before_the_rest(open_page):
    o = open_page(wait=False)
    pg = o.pg
    pg.wait_for_selector("#hero .temp", timeout=30000)
    # (the hero and the notes come in the same task as the reveal; the days follow on a later frame)
    assert pg.locator("#notable .note").count() >= 1 or pg.locator("#notable").inner_text() != ""
    pg.wait_for_selector("#daily .day")
    assert o.errors == []


def test_the_page_asks_for_the_viewers_zone_and_the_place(open_page):
    o = open_page("&token=abc&name=Pin+One")
    q = o.seen[-1]
    assert q["tz"] == ["America/Los_Angeles"] and float(q["lat"][0]) == LAT and float(q["lon"][0]) == LON
    assert q["token"] == ["abc"] and q["fixture"] == ["1"]                                   # the page's token rides along


def test_the_header_has_no_links_or_buttons(open_page):
    o = open_page()
    assert o.pg.locator("header a, header button, header nav").count() == 0
    assert o.pg.locator("#links, #hotCache, #hotStatus").count() == 0
    assert o.errors == []


def test_without_a_tz_it_uses_the_browsers_zone(browser):
    ctx = browser.new_context(timezone_id="Pacific/Auckland")
    pg = ctx.new_page()
    seen = []
    def handle(route):
        u = urlparse(route.request.url)
        if u.path == "/location/":
            return route.fulfill(body=location_html(route.request.url), content_type="text/html; charset=utf-8")
        if u.path == "/api/models/outlook":
            seen.append(parse_qs(u.query))
        return serve_api(route)
    ctx.route(f"{ORIGIN}/**", handle)
    pg.goto(f"{ORIGIN}/location/?lat={LAT}&lon={LON}&fixture=1")
    pg.wait_for_selector("#hero .temp", timeout=30000)
    assert seen[-1]["tz"] == ["Pacific/Auckland"]
    assert "Pacific/Auckland".replace("_", " ").replace("/", "/") in pg.inner_text("#footnote").replace("_", " ") or "Auckland" in pg.inner_text("#footnote")
    ctx.close()


def test_a_name_that_tries_to_end_the_script_is_shown_as_text_and_runs_nothing(open_page):
    evil = "</script><script>window.__pwned=1</script><b>x</b>"
    o = open_page("&name=" + evil.replace("<", "%3C").replace(">", "%3E").replace("/", "%2F"))
    assert o.pg.evaluate("window.__pwned") is None
    assert o.pg.inner_text("#title") == evil and o.pg.locator("#title b").count() == 0
    assert o.errors == []


def test_the_dark_theme_can_be_asked_for_and_is_the_default_only_when_the_device_prefers_it(open_page, browser):
    assert open_page("&theme=dark").pg.get_attribute("html", "data-theme") == "dark"
    assert open_page("&theme=light").pg.get_attribute("html", "data-theme") == "light"
    ctx = browser.new_context(color_scheme="dark")
    pg = ctx.new_page()
    ctx.route(f"{ORIGIN}/**", lambda r: r.fulfill(body=location_html(r.request.url), content_type="text/html") if urlparse(r.request.url).path == "/location/" else serve_api(r))
    pg.goto(f"{ORIGIN}/location/?lat=1&lon=2&fixture=1")
    assert pg.get_attribute("html", "data-theme") == "dark"
    ctx.close()


def _open_every_day(pg):
    for row in pg.locator("#daily .day").all():
        row.click()


@pytest.mark.parametrize("width", [1100, 390])
def test_every_hour_in_a_days_strip_is_drawn_the_same_way(open_page, width):
    """(The first hour of a day was once styled as a day-by-day row: a 700-px-wide grid with its contents spread
    across it, because both used the class name "day".)"""
    o = open_page(width=width, height=800)
    _open_every_day(o.pg)
    o.pg.wait_for_timeout(400)                                                # (let them finish growing open)
    cells = o.pg.evaluate("""() => [...document.querySelectorAll('#daily .hr')].map(e => {
        const r = e.getBoundingClientRect(), s = getComputedStyle(e)
        return { label: e.querySelector('.t').innerText, w: Math.round(r.width), display: s.display,
                 temp: e.querySelector('.tp').getBoundingClientRect().left - r.left } })""")
    data = _outlook_for(o)
    assert len(cells) == len([h for h in data["hourly"] if data["daily"][0]["start"] <= h["t"] < data["daily"][-1]["end"]]) > 24
    assert cells[0]["label"] == "Now"
    normal = cells[1]
    for c in cells:
        assert (c["w"], c["display"]) == (normal["w"], normal["display"]), c
        assert abs(c["temp"] - normal["temp"]) <= 1, c                     # its contents are stacked in the cell
    assert o.pg.locator("#daily .day").first.evaluate("e => getComputedStyle(e).display") == "grid"   # (rows unchanged)


def test_selecting_a_day_shows_its_hours_and_selecting_it_again_hides_them(open_page):
    o = open_page()
    pg = o.pg
    data = _outlook_for(o)
    row = pg.locator("#daily .day").nth(1)
    panel = pg.locator("#daily .hours").nth(1)
    assert row.get_attribute("aria-expanded") == "false" and panel.is_hidden()
    row.click()
    panel.wait_for(state="visible")                                           # (it grows open, rather than appearing)
    assert row.get_attribute("aria-expanded") == "true"
    day = data["daily"][1]
    assert panel.locator(".hr").count() == len([h for h in data["hourly"] if day["start"] <= h["t"] < day["end"]])
    assert pg.locator("#daily .hours:visible").count() == 1                  # (only that day)
    row.click()
    panel.wait_for(state="hidden")                                            # (and shrinks away)
    assert row.get_attribute("aria-expanded") == "false" and o.errors == []


def test_a_day_opens_from_the_keyboard_and_is_announced_as_a_button(open_page):
    o = open_page()
    row = o.pg.locator("#daily .day").first
    assert row.get_attribute("role") == "button" and row.get_attribute("tabindex") == "0"
    row.focus()
    o.pg.keyboard.press("Enter")
    o.pg.locator("#daily .hours").first.wait_for(state="visible")
    assert row.get_attribute("aria-expanded") == "true"
    o.pg.keyboard.press(" ")
    o.pg.locator("#daily .hours").first.wait_for(state="hidden")
    assert row.get_attribute("aria-expanded") == "false"
    assert o.pg.locator("#" + row.get_attribute("aria-controls")).count() == 1


def test_an_open_day_stays_open_when_the_forecast_refreshes(open_page):
    o = open_page()
    o.pg.locator("#daily .day").nth(2).click()
    before = len(o.served)
    o.pg.evaluate("load(false)")
    o.pg.wait_for_function(f"document.querySelectorAll('#daily .day').length > 0")
    for _ in range(50):                                                       # (until the refresh has been answered)
        if len(o.served) > before:
            break
        o.pg.wait_for_timeout(100)
    o.pg.wait_for_timeout(300)
    assert len(o.served) > before
    assert o.pg.locator("#daily .day").nth(2).get_attribute("aria-expanded") == "true"
    o.pg.locator("#daily .hours").nth(2).wait_for(state="visible")
    assert o.errors == []


def test_the_page_rounds_halves_away_from_zero_like_the_notes_do(open_page):
    o = open_page()
    cases = [-2.5, -1.5, -0.5, -0.4, 0.4, 0.5, 1.5, 2.5, 47.49, -12.51]
    got = o.pg.evaluate("(xs) => xs.map(x => window.__num(x))", cases)
    assert got == [str(whole(x)) for x in cases] == ["-3", "-2", "-1", "0", "0", "1", "2", "3", "47", "-13"]


def test_a_phone_sized_screen_does_not_scroll_sideways(open_page):
    o = open_page(width=360, height=740)
    assert o.pg.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), \
        o.pg.evaluate("[document.documentElement.scrollWidth, window.innerWidth]")
    wide = o.pg.eval_on_selector_all("#chartTemp svg, #chartWind svg", "els => els.map(e => e.getBoundingClientRect().width)")
    assert all(w <= 360 for w in wide) and o.errors == []


def test_a_failed_load_offers_a_retry_that_works(open_page):
    calls = []

    def api(route):
        calls.append(1)
        if len(calls) == 1:
            return route.fulfill(status=500, body="boom")
        return serve_api(route)
    o = open_page(api=api, wait=False)
    o.pg.wait_for_selector("#msg.error button.retry", timeout=15000)
    assert "Couldn't load" in o.pg.inner_text("#msg") and o.pg.is_hidden("#content")
    o.pg.click("button.retry")
    o.pg.wait_for_selector("#content:not([hidden]) #hero .temp", timeout=30000)
    assert o.pg.is_hidden("#msg") and len(calls) == 2


def test_a_place_with_no_data_says_so_instead_of_showing_an_empty_page(open_page):
    empty = {"available": False, "meta": {"lat": 1, "lon": 2, "tz": "UTC", "generated": 1, "missing": []}, "window": None,
             "now": None, "air": None, "hourly": [], "daily": [], "notable": []}
    o = open_page(api=lambda r: r.fulfill(body=json.dumps(empty), content_type="application/json"), wait=False)
    o.pg.wait_for_function("document.getElementById('msg').textContent.includes('no forecast data')", timeout=15000)
    assert o.pg.is_hidden("#content") and o.errors == []


def test_a_calm_week_says_so_and_a_missing_air_grid_hides_the_air_section(open_page):
    from weather_radar.server import fixtures
    base = json.loads(fixtures.respond("/api/models/outlook", {"lat": str(LAT), "lon": str(LON), "tz": "America/Los_Angeles"})[2])
    base.update(notable=[], air=None)
    for h in base["hourly"]:
        h["aqi"] = h["pm25"] = h["ozone"] = None
    o = open_page(api=lambda r: r.fulfill(body=json.dumps(base), content_type="application/json"))
    assert "Nothing out of the ordinary" in o.pg.inner_text("#notable")
    assert o.pg.is_hidden("#airSection") and o.errors == []
    assert not re.search(r"\b(null|undefined|NaN)\b", o.pg.inner_text("body"))


def test_a_stale_window_shows_the_days_but_not_a_made_up_current_temperature(open_page):
    from weather_radar.server import fixtures
    data = json.loads(fixtures.respond("/api/models/outlook", {"lat": str(LAT), "lon": str(LON), "tz": "UTC"})[2])
    data["now"] = None
    o = open_page(api=lambda r: r.fulfill(body=json.dumps(data), content_type="application/json"), wait=False)
    o.pg.wait_for_selector("#content:not([hidden]) #hero .now", timeout=30000)
    assert "aren't available" in o.pg.inner_text("#hero") and o.pg.locator("#daily .day").count() >= 3
    assert o.errors == []



# --- the air-quality curve ------------------------------------------------------------------------------

def test_the_charted_curves_are_asked_for_at_a_fine_step_and_the_readings_at_the_hour():
    asked = []
    pointseries.outlook_series(LAT, LON, fetch=lambda kind, attr, lat, lon, dt: asked.append((attr, dt)) or _collection(attr, [1.0]))
    for attr in ("temperature", "apparent-temperature", "wind-speed", "wind-gust", "pm25", "ozone"):
        assert (attr, 3600) in asked and (attr, 900) in asked, attr                 # (hourly, and every 15 min)
    assert ("dewpoint", 900) not in asked and ("wind-u", 900) not in asked          # (not charted)


def test_the_outlook_carries_each_charted_lines_curve_under_its_lines_key_and_gusts_stay_above_the_wind():
    from weather_radar.lib import outlook
    t0 = 1_800_000_000 - 1_800_000_000 % 3600
    hourly = [(t0 + i * 3600, 40.0 + i) for i in range(24)]
    fine = lambda f: [(t0 + i * 300, f(i)) for i in range(12 * 23 + 1)]
    out = outlook.build({"temperature": hourly, "temperature-curve": fine(lambda i: 40 + i / 12),
                         "apparent-temperature-curve": fine(lambda i: 35 + i / 12),
                         "wind-speed-curve": fine(lambda i: 10.0), "wind-gust-curve": fine(lambda i: 9.0 if i % 2 else 14.0)},
                        LAT, LON, t0 + 600, "UTC")
    assert set(out["curves"]) == {"temp", "feels", "wind", "gust"}
    assert all(b[0] - a[0] == 300 for a, b in zip(out["curves"]["temp"], out["curves"]["temp"][1:]))
    assert min(v for _t, v in out["curves"]["gust"]) == 10.0 and max(v for _t, v in out["curves"]["gust"]) == 14.0


def test_the_temperature_and_wind_charts_are_drawn_from_their_curves(open_page):
    o = open_page()
    data = _outlook_for(o)
    assert set(data["curves"]) >= {"temp", "feels", "wind", "gust"}
    hours = len(data["hourly"])
    for chart in ("chartTemp", "chartWind"):
        segs = o.pg.eval_on_selector_all(f"#{chart} svg path[stroke-width='2']", "els => els.map(e => (e.getAttribute('d').match(/L/g) || []).length)")
        assert len(segs) == 2 and all(n > 3 * hours for n in segs), (chart, segs, hours)   # (15-minute points, not hourly)
    assert o.errors == []


def test_the_outlook_carries_the_air_curve_from_now_to_the_end_of_the_window():
    from weather_radar.lib import outlook
    t0 = 1_800_000_000 - 1_800_000_000 % 3600
    hourly = [(t0 + i * 3600, 40.0 + i) for i in range(48)]
    fine = [(t0 + i * 300, 40.0 + i / 12 + 0.04) for i in range(12 * 47 + 1)]
    out = outlook.build({"temperature": hourly, "pm25": hourly, "pm25-curve": fine}, LAT, LON, t0 + 2 * 3600 + 600, "UTC")
    c = out["curves"]["pm25"]
    assert "ozone" not in out["curves"]
    assert c[0][0] == t0 + 2 * 3600 and c[-1][0] == t0 + 47 * 3600
    assert all(b[0] - a[0] == 300 for a, b in zip(c, c[1:]))                 # a point every five minutes
    assert all(round(v, 2) == v for _t, v in c) and any(round(v, 1) != v for _t, v in c)    # (to 0.01)
    assert [h["t"] for h in out["hourly"]][0] == t0 + 2 * 3600               # (the readouts stay hourly)


def test_an_outlook_without_a_curve_has_none():
    from weather_radar.lib import outlook
    out = outlook.build({"temperature": [(1_800_000_000 + i * 3600, 50.0) for i in range(30)]}, LAT, LON, 1_800_000_000 + 3600, "UTC")
    assert out["curves"] == {}


def test_today_is_not_marked_part_but_a_cut_off_last_day_still_is(open_page):
    o = open_page()
    marks = o.pg.eval_on_selector_all("#daily .day", "els => els.map(e => getComputedStyle(e.querySelector('.dn'), '::after').content)")
    assert marks[0] in ("none", "normal", '""')
    data = _outlook_for(o)
    for m, d in list(zip(marks, data["daily"]))[1:]:
        assert (m == '" (part)"') == bool(d["partial_start"] or d["partial_end"]), (m, d["date"])


def test_an_hours_wind_direction_is_always_on_its_own_line(open_page):
    o = open_page(width=1100)
    _open_every_day(o.pg)
    o.pg.wait_for_timeout(400)
    rows = o.pg.evaluate("""() => [...document.querySelectorAll('#daily .hr .w')].map(w => {
        const speed = w.children[0], dir = w.querySelector('.wd')
        return { text: w.innerText, speedBottom: speed && speed.getBoundingClientRect().bottom,
                 dirTop: dir && dir.getBoundingClientRect().top } })""")
    assert rows and all("mph" in r["text"] for r in rows)
    with_dir = [r for r in rows if r["dirTop"] is not None]
    assert with_dir and all(r["dirTop"] >= r["speedBottom"] - 1 and "\n" in r["text"] for r in with_dir), with_dir[:3]


def test_ozone_is_with_the_current_conditions_and_the_air_section_is_only_the_chart(open_page):
    o = open_page()
    data = _outlook_for(o)
    tiles = {t.split("\n")[0]: t for t in o.pg.locator("#hero .stat").all_inner_texts()}
    assert "Air quality" not in tiles and "PM2.5" in tiles                    # (the old combined tile is now PM2.5 alone)
    assert str(whole(data["air"]["pm25"]["aqi"])) in tiles["PM2.5"] and data["air"]["pm25"]["category"] in tiles["PM2.5"]
    assert "Ozone" in tiles and str(whole(data["air"]["ozone"]["aqi"])) in tiles["Ozone"] and data["air"]["ozone"]["category"] in tiles["Ozone"]
    assert o.pg.locator("#air").count() == 0
    o.pg.locator("#chartAir").scroll_into_view_if_needed()
    o.pg.wait_for_selector("#chartAir svg", timeout=5000)
    assert o.pg.locator("#airSection #chartAir svg").count() == 1 and o.pg.locator("#airSection .card:not(.chart)").count() == 0
    assert o.errors == []


@pytest.mark.parametrize("width", [390, 1000])
def test_inside_a_frame_the_page_has_only_a_small_gap_above_the_title(open_page, width):
    """Home Assistant (and the map's window) put the page in an iframe under their own bar: no big gap of ours."""
    top = lambda pg: pg.evaluate("document.querySelector('header h1').getBoundingClientRect().top")
    alone = open_page(width=width)
    gap_alone = top(alone.pg)
    framed = open_page(width=width)
    framed.pg.goto(ORIGIN + "/frame-host")                  # (a page that holds /location in an iframe)
    inner = framed.pg.frames[-1]
    inner.wait_for_selector("#content:not([hidden]) #hero .temp", timeout=30000)
    assert inner.evaluate("document.documentElement.classList.contains('framed')")
    gap = inner.evaluate("document.querySelector('header h1').getBoundingClientRect().top")
    assert gap <= 10 and gap < gap_alone or width <= 600 and gap <= 10, (gap, gap_alone)
    assert not alone.pg.evaluate("document.documentElement.classList.contains('framed')")
