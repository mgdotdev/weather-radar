"""The graph page: the shared chart (chart.js) drawing each curve's MINUTE series.

/api/models/{kind}/params/{param}/minutes is the same spline and the same blend of the nearest points as the old
point series, at every minute, to 0.01: these check it against that series sampled at 60 s, then the page."""
import json
from urllib.parse import quote, urlparse

import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from weather_radar.lib import aqi, nbm, seriescache
from weather_radar.server import pointseries
import weather_radar.server.api.models as api

LAT, LON = 45.7234, -118.6517


@pytest.fixture
def nbm_grid(monkeypatch):
    """A 6 x 6 patch of NBM cells with rough hourly data for 3 days (temperature) and per-hour snow."""
    cells = np.array([(45.6 + 0.025 * i, -118.8 + 0.035 * j) for i in range(6) for j in range(6)])
    rng = np.random.default_rng(3)
    t0 = 1_800_000_000 - 1_800_000_000 % 3600
    n = 72
    temp = 270 + np.cumsum(rng.normal(0, 0.8, (n, len(cells))), axis=0)
    snow = np.clip(rng.normal(0, 0.004, (n, len(cells))), 0, None)
    grids = {"temperature": temp, "snowfall-amount": snow}

    def load(attr):
        return {"key": ("d", "c", attr), "tree": cKDTree(cells), "init": t0,
                "frames": [(t0 + (h + 1) * 3600, grids[attr][h]) for h in range(n)]}
    monkeypatch.setattr(nbm, "_load_grid", load)
    monkeypatch.setattr(nbm, "grid_mtime", lambda attr: 1.0)
    monkeypatch.setenv("WR_NBM_UPSAMPLE", "1")
    return t0


def _point_values(kind, param, dt=60):
    fc = api._point_series(kind, param, LAT, LON, dt)
    return {f["properties"]["time"] // 1000: f["properties"][param] for f in fc["features"]}


@pytest.mark.parametrize("kind, param", [("observation", "temperature"), ("accumulation", "snowfall-amount")])
def test_the_minute_series_is_the_point_series_at_every_minute_to_a_hundredth(nbm_grid, kind, param):
    got = api._minute_series(kind, param, LAT, LON)
    want = _point_values(kind, param)
    assert got["step"] == 60 and got["uom"] in ("degF", "in") and len(got["values"]) == len(want)
    ts = [got["start"] + 60 * k for k in range(len(got["values"]))]
    assert ts == sorted(want)
    assert all(v == round(want[t], 2) for t, v in zip(ts, got["values"]))          # (the same arithmetic, rounded)
    assert any(round(v, 1) != v for v in got["values"])                              # (0.01, not 0.1)


def test_an_accumulation_never_falls(nbm_grid):
    v = api._minute_series("accumulation", "snowfall-amount", LAT, LON)["values"]
    assert all(b >= a for a, b in zip(v, v[1:]))


def test_the_air_quality_minute_series_is_its_point_series_at_every_minute(monkeypatch):
    t0 = 1_800_000_000 - 1_800_000_000 % 3600
    hours = np.arange(t0, t0 + 24 * 3600 + 1, 3600, dtype=float)
    rng = np.random.default_rng(5)
    fit = {"start": t0, "end": t0 + 24 * 3600,
           "points": [[LON + dx, LAT + dy] for dx in (-0.05, 0, 0.05) for dy in (-0.05, 0, 0.05)],
           "splines": [CubicSpline(hours, 30 + np.cumsum(rng.normal(0, 4, hours.size))) for _ in range(9)]}
    monkeypatch.setattr(aqi, "fit_area_dense", lambda area, pollutant: fit)
    got = api._minute_series("aqi", "pm25", LAT, LON)
    want = _point_values("aqi", "pm25")
    assert got["uom"] == "AQI" and len(got["values"]) == 24 * 60 + 1
    assert all(v == want[got["start"] + 60 * k] for k, v in enumerate(got["values"]))


def test_no_data_is_an_empty_series(monkeypatch):
    monkeypatch.setattr(aqi, "fit_area_dense", lambda area, pollutant: None)
    assert api._minute_series("aqi", "pm25", LAT, LON) == {"uom": "", "start": None, "step": 60, "values": []}


def test_it_is_cached_apart_from_a_60_second_point_series(monkeypatch, tmp_path):
    monkeypatch.setattr(seriescache, "SERIES_ROOT", str(tmp_path))
    assert seriescache.path_for("observation:minutes", "temperature", LAT, LON, 60) != \
        seriescache.path_for("observation", "temperature", LAT, LON, 60)
    calls = []
    monkeypatch.setattr(pointseries, "_token", lambda kind, param, source=None: 5.0)
    monkeypatch.setattr(api, "_minute_series", lambda *a: calls.append(a) or {"uom": "x", "start": 1, "step": 60, "values": [1.0]})
    monkeypatch.setattr(pointseries, "_store_in_background",
                        lambda path, data, token, managed=False: seriescache.save(path, seriescache.pack(data, token), token))
    first = api.minutes("observation", "temperature", LAT, LON)
    second = api.minutes("observation", "temperature", LAT, LON)
    assert first == second and calls == [("observation", "temperature", LAT, LON, "nbm")]   # (the second: a file read)


# --- the page ----------------------------------------------------------------------------------------------------

pw = pytest.importorskip("playwright.sync_api")
ORIGIN = "http://wr.test"


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch(args=["--no-sandbox"])
        except Exception as e:
            pytest.skip(f"chromium unavailable: {e}")
        yield b
        b.close()


@pytest.fixture
def graph(browser):
    from fixture_harness import graph_html, serve_api
    contexts = []

    def go(models=None, extra="", width=1100, height=520, api=None):
        ctx = browser.new_context(viewport={"width": width, "height": height})
        contexts.append(ctx)
        pg = ctx.new_page()
        errors, asked = [], []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)

        def handle(route):
            u = urlparse(route.request.url)
            if u.path == "/graph/":
                return route.fulfill(body=graph_html(route.request.url), content_type="text/html; charset=utf-8")
            asked.append(route.request.url)
            if api is not None and api(route):           # (True: it answered)
                return
            return serve_api(route)
        ctx.route(f"{ORIGIN}/**", handle)
        m = quote(json.dumps(models or {"observation": ["temperature", "apparent-temperature"]}))
        pg.goto(f"{ORIGIN}/graph/?models={m}&lat={LAT}&lon={LON}&fixture=1{extra}", wait_until="load")
        pg.errors, pg.asked = errors, asked
        return pg
    yield go
    for c in contexts:
        c.close()


def _ready(pg):
    pg.wait_for_selector("#graph svg", timeout=15000)
    return pg.locator("#graph svg").bounding_box()


def test_it_draws_each_curve_from_its_minute_series_on_one_axis_the_second_dashed(graph):
    pg = graph()
    _ready(pg)
    assert all("/minutes?" in u for u in pg.asked if "/api/models/" in u) and len(pg.asked) == 2
    paths = pg.eval_on_selector_all("#graph svg path[stroke-width='2']", "els => els.map(e => [e.getAttribute('stroke-dasharray'), e.getAttribute('stroke')])")
    assert [d for d, _ in paths] == [None, "5 4"] and paths[0][1] != paths[1][1]
    assert pg.inner_text("#graph .legend").count("(°F)") == 2
    assert pg.evaluate("typeof Plotly") == "undefined" and pg.errors == []


def test_the_readout_snaps_to_the_minute_and_reads_to_a_hundredth(graph):
    pg = graph()
    box = _ready(pg)
    pg.mouse.move(box["x"] + box["width"] * 0.437, box["y"] + box["height"] / 2)
    tip = pg.inner_text("#graph .tip")
    import re
    assert re.match(r"(Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d{1,2}:\d\d [AP]M", tip)
    assert len(re.findall(r"-?\d+\.\d\d °F", tip)) == 2
    pg.locator("#graph svg").focus()
    a = pg.inner_text("#graph .tip").split("\n")[0]
    pg.keyboard.press("ArrowRight"); pg.keyboard.press("ArrowRight")
    first = pg.inner_text("#graph .tip").split("\n")[0]
    pg.keyboard.press("ArrowRight")
    second = pg.inner_text("#graph .tip").split("\n")[0]
    assert first != second                                          # (one key: the next minute)
    assert pg.errors == []


def test_a_span_is_summarised_zoomed_by_a_tap_and_unzoomed_by_a_double_tap(graph):
    pg = graph(models={"observation": ["temperature"], "accumulation": ["snowfall-amount"]})
    box = _ready(pg)
    y = box["y"] + box["height"] / 2
    pg.mouse.move(box["x"] + box["width"] * 0.3, y); pg.mouse.down()
    pg.mouse.move(box["x"] + box["width"] * 0.45, y, steps=6); pg.mouse.up()
    tip = pg.inner_text("#graph .tip")
    assert "Temperature:" in tip and "average" in tip and "Snowfall amount:" in tip and "in this stretch" in tip
    pg.mouse.click(box["x"] + box["width"] * 0.37, y)
    pg.wait_for_function("document.getElementById('graph').dataset.zoomed === '1'")
    pg.mouse.dblclick(box["x"] + box["width"] * 0.5, y)
    pg.wait_for_function("document.getElementById('graph').dataset.zoomed === ''")
    assert pg.errors == []


def test_it_fills_the_window_without_scrolling_and_clears_the_title(graph):
    for w, h in ((1100, 520), (390, 300), (320, 200)):
        pg = graph(width=w, height=h, extra="&title=Home")
        _ready(pg)
        assert pg.evaluate("[document.documentElement.scrollHeight <= innerHeight, document.documentElement.scrollWidth <= innerWidth]") == [True, True]
        title = pg.locator("#pageTitle").bounding_box()
        legend = pg.locator("#graph .legend").bounding_box()
        assert legend["y"] >= title["y"] + title["height"]           # (the chart starts under the title)
        svg = pg.locator("#graph svg").bounding_box()
        assert svg["y"] + svg["height"] <= h + 1


def test_moving_the_title_down_moves_the_chart_with_it(graph):
    pg = graph(extra="&title=Home")
    _ready(pg)
    before = pg.locator("#graph .legend").bounding_box()["y"]
    pg.evaluate("document.getElementById('pageTitle').style.top = '60px'; window.dispatchEvent(new Event('wr-title-layout'))")
    pg.wait_for_function(f"document.querySelector('#graph .legend').getBoundingClientRect().y > {before + 30}")
    assert pg.errors == []


def test_dark_light_and_the_compact_card(graph):
    dark = graph()
    _ready(dark)
    assert dark.evaluate("document.documentElement.dataset.theme") == "dark"         # (the default, as before)
    light = graph(extra="&dark_mode=false&ha=true")
    _ready(light)
    assert light.evaluate("[document.documentElement.dataset.theme, document.documentElement.classList.contains('ha')]") == ["light", True]


def test_a_failed_load_offers_to_try_again_and_a_curve_with_no_data_is_noted(graph):
    state = {"fail": True}

    def flaky(route):
        if "/minutes" in route.request.url and state["fail"]:
            route.fulfill(status=503, body="")
            return True
        if "dewpoint" in route.request.url:
            route.fulfill(body=json.dumps({"uom": "", "start": None, "step": 60, "values": []}), content_type="application/json")
            return True
        return False
    pg = graph(models={"observation": ["temperature", "dewpoint"]}, api=flaky)
    pg.wait_for_selector("#status button")
    assert "Couldn't load" in pg.inner_text("#status")
    state["fail"] = False
    pg.click("#status button")
    _ready(pg)
    assert "No forecast data for Dewpoint" in pg.inner_text("#graph .legend")


def test_on_touch_a_release_and_retap_makes_a_span_on_the_graph_too(graph):
    pg = graph()
    box = _ready(pg)
    cdp = pg.context.new_cdp_session(pg)
    y = box["y"] + box["height"] / 2
    X = lambda f: box["x"] + box["width"] * f
    touch = lambda kind, x=0: cdp.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [] if kind == "touchEnd" else [{"x": x, "y": y}]})
    touch("touchStart", X(0.2))
    for k in range(1, 6):
        touch("touchMove", X(0.2 + 0.02 * k))
    touch("touchEnd")
    touch("touchStart", X(0.3))
    for k in range(1, 8):
        touch("touchMove", X(0.3 + 0.03 * k))
    touch("touchEnd")
    assert "average" in pg.inner_text("#graph .tip") and pg.errors == []


def _axis(pg):
    return pg.evaluate("""(() => { const s = document.querySelector('#graph svg').getBoundingClientRect(), texts = [...document.querySelectorAll('#graph svg g.axis text')];
        return { bottom: s.bottom, inner: innerHeight, times: texts.filter((t) => /[AP]M$/.test(t.textContent)).map((t) => t.textContent),
                 days: texts.filter((t) => /^[A-Z][a-z]{2}$/.test(t.textContent)).length } })()""")


@pytest.mark.parametrize("zone", ["America/Los_Angeles", "Asia/Kolkata"])
def test_the_times_along_the_axis_are_on_the_local_clock(graph, browser, zone):
    from fixture_harness import graph_html, serve_api
    ctx = browser.new_context(viewport={"width": 1000, "height": 560}, timezone_id=zone)
    ctx.route(f"{ORIGIN}/**", lambda r: r.fulfill(body=graph_html(r.request.url), content_type="text/html") if "/graph/" in r.request.url else serve_api(r))
    pg = ctx.new_page()
    m = quote(json.dumps({"observation": ["temperature"]}))
    pg.goto(f"{ORIGIN}/graph/?models={m}&lat={LAT}&lon={LON}&fixture=1&title=Home")
    _ready(pg)
    a = _axis(pg)
    assert len(a["times"]) >= 8 and a["days"] >= 3
    h24 = [int(x.split(" ")[0]) % 12 + (12 if x.endswith("PM") else 0) for x in a["times"]]
    steps = {(b - a_) % 24 for a_, b in zip(h24, h24[1:])}
    assert len(steps) == 1, a["times"]                                                # (evenly spaced ...)
    step = steps.pop()
    assert step in (1, 2, 3, 4, 6, 12) and all(h % step == 0 for h in h24), a["times"]   # (... on the LOCAL clock)
    ctx.close()


def test_the_graph_never_runs_past_the_window_even_with_a_wrapped_legend(graph):
    pg = graph(models={"observation": ["temperature", "apparent-temperature", "dewpoint"]}, extra="&title=Home", width=420, height=360)
    _ready(pg)
    a = _axis(pg)
    assert pg.locator("#graph .legend").bounding_box()["height"] > 30                  # (it did wrap)
    assert a["bottom"] <= a["inner"] and a["days"] >= 3


@pytest.mark.parametrize("width", [300, 390, 1000])
def test_an_eleven_day_forecast_in_a_small_card_still_names_its_days(graph, width):
    """A real forecast is ~11 days: in a Home Assistant card each day is narrower than a name, and they used to all be
    left out, leaving the axis with no labels at all. Now every 2nd or 3rd is named."""
    start = 1_800_000_000 - 1_800_000_000 % 86400
    n = 11 * 24 * 60
    series = {"uom": "degF", "start": start, "step": 60, "values": [round(40 + 10 * __import__("math").sin(i / 700), 2) for i in range(n)]}

    def long(route):
        if "/minutes" in route.request.url:
            route.fulfill(body=json.dumps(series), content_type="application/json")
            return True
        return False
    pg = graph(models={"observation": ["temperature"]}, width=width, height=300, extra="&ha=true", api=long)
    _ready(pg)
    a = _axis(pg)
    assert a["days"] >= 3 and a["bottom"] <= a["inner"], (width, a)
    xs = pg.evaluate("[...document.querySelectorAll('#graph svg g.axis text')].filter((t) => /^[A-Z][a-z]{2}$/.test(t.textContent)).map((t) => t.getBoundingClientRect())"
                     ".map((r) => [r.left, r.right])")
    assert all(b[0] >= a_[1] for a_, b in zip(xs, xs[1:]))                            # (and they never overlap)
