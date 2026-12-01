"""Real-browser smoke test of the map page (headless Chromium via Playwright).

`node --check` and string tests can't catch runtime errors in the page's script
(e.g. touching a not-yet-initialized `let` during startup, which once aborted
the whole load handler and broke the page). This loads the REAL page for a real
URL — pins, pin boxes, legend position — with only the API answered by stubs,
and fails on any uncaught page error. Skipped unless Playwright, its Chromium
and network access to the map library CDN are available.
"""
import json
import os
import re
import time
from urllib.parse import urlparse, parse_qs

import pytest

pw = pytest.importorskip("playwright.sync_api")
pytest.importorskip("jinja2")
pytest.importorskip("fastapi")

from fixture_harness import serve_api, map_html, graph_html, forecast_html   # noqa: E402

ORIGIN = "http://localhost:8000"
LAT, LON, W, H = 48.145506, -116.391332, 201.90, 183.69
# The URL from a real session (6 pins, pin boxes, legend position).
QUERY = ("lat=48.145506&lon=-116.391332&width=201.90&height=183.69&dt=900"
         "&pins=47.77877%2C-116.70459%2CHome%3B48.65516%2C-116.65461%2CBeehive+Lake%3B"
         "47.43378%2C-115.75997%2CStevens+Lake%3B48.18882%2C-116.08184%2CScotchman%27s%3B"
         "47.67359%2C-116.78221%2CCoeur+d%27Alene%3B48.27823%2C-116.55037%2CSandpoint"
         "&pinBoxes=%3B%3B-203%2C34%3B%3B-187%2C-27%3B-201%2C-9"
         "&legendLat=47.79725&legendLon=-115.67787")
MODEL = "air-quality-pm25"


def _lattice(n=14):
    return [[LON - 1.4 + 2.8 * i / (n - 1), LAT - 1.2 + 2.4 * j / (n - 1)]
            for j in range(n) for i in range(n)]


def _stub_api(route):
    """Answer the page's data API from the real sample-data module (server/fixtures.py),
    for every layer — the same responses `fixture=1` gives a user."""
    return serve_api(route)


@pytest.fixture(scope="module")
def page_html():
    import weather_radar.server.app as app
    return app.map(MODEL, width=W, height=H, lat=LAT, lon=LON, dt=900)


@pytest.fixture
def page(page_html):
    errors, console = [], []
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch(args=["--no-sandbox", "--use-gl=angle",
                                              "--use-angle=swiftshader", "--ignore-gpu-blocklist"])
        except Exception as e:                       # browser not installed
            pytest.skip(f"chromium unavailable: {e}")
        ctx = browser.new_context(viewport={"width": 1400, "height": 900})
        pg = ctx.new_page()
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: console.append((m.type, m.text)))

        def handle(route):
            path = urlparse(route.request.url).path
            if re.fullmatch(r"/map/models/[^/]+/", path):          # any layer, as the real route renders it
                return route.fulfill(body=map_html(route.request.url), content_type="text/html; charset=utf-8")
            if path == "/graph/":
                return route.fulfill(body=graph_html(route.request.url), content_type="text/html; charset=utf-8")
            if path == "/forecast/":
                return route.fulfill(body=forecast_html(route.request.url), content_type="text/html; charset=utf-8")
            return _stub_api(route)
        ctx.route(f"{ORIGIN}/**", handle)
        try:
            pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{QUERY}", wait_until="load", timeout=45000)
            pg.wait_for_function("typeof maplibregl !== 'undefined'", timeout=15000)
        except Exception as e:
            pytest.skip(f"map library not reachable: {e}")
        try:
            pg.wait_for_selector("#legend", state="visible", timeout=20000)
        except Exception:
            if any("WebGL" in t for _, t in console) or any("WebGL" in e for e in errors):
                pytest.skip("WebGL unavailable in this browser")
            raise
        pg.wait_for_timeout(2500)                    # let pins restore + frames load
        yield pg, errors, console
        browser.close()


def _click(pg, element_id, shift=False):
    """Click through the DOM (a scaled legend can extend past the viewport edge)."""
    pg.evaluate("([id, shift]) => document.getElementById(id).dispatchEvent("
                "new MouseEvent('click', {bubbles: true, shiftKey: shift}))", [element_id, shift])


def _label(pg, element_id):
    return pg.inner_text(f"#{element_id}").strip()


def _url_param(pg, name):
    return pg.evaluate("(n) => new URL(location.href).searchParams.get(n)", name)


def _width(pg, selector):
    return pg.evaluate("(s) => document.querySelector(s).getBoundingClientRect().width", selector)


class TestRealPage:
    def test_loads_without_uncaught_errors_and_restores_the_pins(self, page):
        pg, errors, _ = page
        assert errors == []
        assert pg.evaluate("document.querySelectorAll('#pins > div').length") >= 6

    def test_frames_load_and_render_values_into_the_pins(self, page):
        """Guards against a vacuous pass: the stream must be consumed and the
        field sampled, i.e. pins show numbers, not the empty-state dash."""
        pg, errors, _ = page
        pg.wait_for_function(
            "[...document.querySelectorAll('#pins > div')].some("
            "d => /\\(PM2\\.5\\): *[0-9]/.test(d.textContent))", timeout=45000)
        assert errors == []

    def test_renaming_a_pin_commits_cleanly(self, page):
        """Real UI: click a pin's name, type, press Enter. The editor used to throw
        ("node to be removed is no longer a child") because removing the focused
        input fires `blur`, which committed a second time."""
        pg, errors, _ = page
        pg.wait_for_function("document.querySelectorAll('#pins [title=\"Click to rename\"]').length >= 6", timeout=30000)
        name = pg.locator('#pins [title="Click to rename"]').first
        name.click()
        pg.keyboard.press("Control+A")
        pg.keyboard.type("Renamed pin")
        pg.keyboard.press("Enter")
        pg.wait_for_function("[...document.querySelectorAll('#pins [title=\"Click to rename\"]')]"
                             ".some(e => e.textContent === 'Renamed pin')", timeout=8000)
        assert "Renamed" in pg.evaluate("new URL(location.href).searchParams.get('pins')")
        assert pg.evaluate("document.querySelectorAll('#pins input[type=text]').length") == 0   # editor closed
        assert errors == []

    def test_escape_cancels_a_pin_rename_without_errors(self, page):
        pg, errors, _ = page
        pg.wait_for_function("document.querySelectorAll('#pins [title=\"Click to rename\"]').length >= 6", timeout=30000)
        before = pg.locator('#pins [title="Click to rename"]').first.text_content()
        pg.locator('#pins [title="Click to rename"]').first.click()
        pg.keyboard.type("zzz"); pg.keyboard.press("Escape")
        pg.wait_for_timeout(300)
        assert pg.locator('#pins [title="Click to rename"]').first.text_content() == before
        assert errors == []

    def test_cursor_box_appears_on_hover_and_matches_a_pin_box(self, page):
        pg, errors, _ = page
        pg.mouse.move(400, 400)
        pg.mouse.move(420, 410)
        pg.wait_for_timeout(300)
        assert pg.evaluate("getComputedStyle(document.getElementById('cursorReadout')).display") == "block"
        cursor_w = _width(pg, "#cursorReadout")
        pin_w = pg.evaluate("""() => {
            const boxes = [...document.querySelectorAll('#pins > div')].filter(
              d => getComputedStyle(d).width === '190px');
            return boxes.length ? boxes[0].getBoundingClientRect().width : null }""")
        assert pin_w is not None and abs(cursor_w - pin_w) < 1.0
        assert errors == []

    def test_setting_hides_the_cursor_box_and_persists(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings")
        pg.uncheck("#showCursorBox")
        pg.mouse.move(500, 500); pg.mouse.move(520, 505)
        pg.wait_for_timeout(300)
        assert pg.evaluate("getComputedStyle(document.getElementById('cursorReadout')).display") == "none"
        assert "cursorBox=0" in pg.url
        pg.check("#showCursorBox")
        pg.mouse.move(540, 520); pg.mouse.move(560, 525)
        pg.wait_for_timeout(300)
        assert pg.evaluate("getComputedStyle(document.getElementById('cursorReadout')).display") == "block"
        assert "cursorBox" not in pg.url
        assert errors == []

    def test_cursor_box_scales_with_pin_size_like_the_pins(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings")
        for _ in range(4):                           # 1.00x -> 2.00x (Shift = coarse 0.25 step)
            pg.click("#pinSizeUp", modifiers=["Shift"])
        pg.mouse.move(300, 300); pg.mouse.move(310, 305)
        pg.wait_for_timeout(300)
        cursor_w = _width(pg, "#cursorReadout")
        pin_w = pg.evaluate("""() => {
            const b = [...document.querySelectorAll('#pins > div')].filter(
              d => getComputedStyle(d).width === '190px')[0];
            return b.getBoundingClientRect().width }""")
        assert abs(cursor_w - 380) < 2 and abs(cursor_w - pin_w) < 2, (cursor_w, pin_w)
        assert errors == []

    def test_scrubber_handle_tracks_the_cursor_at_a_non_default_legend_size(self, page):
        pg, errors, _ = page
        # (click through the DOM: a 2x legend can extend past the viewport edge)
        for _ in range(4):                           # legend 1.00x -> 2.00x (coarse steps)
            _click(pg, "legendSizeUp", shift=True)
        pg.wait_for_timeout(300)
        box = pg.evaluate("""() => { const b = document.getElementById('timeScrubber')
              .getBoundingClientRect(); return {left: b.left, top: b.top, width: b.width, height: b.height} }""")
        y = box["top"] + box["height"] / 2
        target_x = box["left"] + box["width"] * 0.5
        # a press-drag on the track moves the playhead to the pointer
        pg.mouse.move(target_x, y); pg.mouse.down(); pg.mouse.move(target_x + 1, y); pg.mouse.up()
        pg.wait_for_timeout(300)
        # where the playhead is DRAWN on screen (scaled) should be ~ under the cursor
        cx = pg.evaluate("""() => { const b = document.getElementById('scPlayhead')
              .getBoundingClientRect(); return b.left + b.width / 2 }""")
        assert abs(cx - target_x) < 12, (cx, target_x)
        assert errors == []


class TestSizeSteps:
    """Pin and legend size: fine 0.05 clicks, Shift = coarse 0.25, hold to repeat."""

    @pytest.mark.parametrize("up,label,param", [("pinSizeUp", "pinSizeLabel", "pinSize"),
                                                ("legendSizeUp", "legendSizeLabel", "legendSize")])
    def test_a_click_is_one_fine_step(self, page, up, label, param):
        pg, errors, _ = page
        pg.click("#tabSettings")
        _click(pg, up)
        assert _label(pg, label) == "1.05×" and _url_param(pg, param) == "1.05"
        _click(pg, up)
        assert _label(pg, label) == "1.10×" and _url_param(pg, param) == "1.1"
        assert errors == []

    @pytest.mark.parametrize("up,down,label,param", [
        ("pinSizeUp", "pinSizeDown", "pinSizeLabel", "pinSize"),
        ("legendSizeUp", "legendSizeDown", "legendSizeLabel", "legendSize")])
    def test_no_floating_point_noise_after_many_steps(self, page, up, down, label, param):
        pg, _, _ = page
        pg.click("#tabSettings")
        for _ in range(7):
            _click(pg, up)                                   # 1.35: classic 0.05*n drift
        assert _url_param(pg, param) == "1.35" and _label(pg, label) == "1.35×"
        for _ in range(3):
            _click(pg, down)
        assert _url_param(pg, param) == "1.2"
        for _ in range(4):
            _click(pg, down)
        assert _label(pg, label) == "1.00×"
        assert _url_param(pg, param) is None                     # back at the default: omitted

    def test_shift_click_is_the_coarse_step(self, page):
        pg, _, _ = page
        pg.click("#tabSettings")
        _click(pg, "pinSizeUp", shift=True)
        assert _label(pg, "pinSizeLabel") == "1.25×"
        _click(pg, "pinSizeDown", shift=True); _click(pg, "pinSizeDown", shift=True)
        assert _label(pg, "pinSizeLabel") == "0.75×"
        _click(pg, "pinSizeUp")
        assert _label(pg, "pinSizeLabel") == "0.80×"           # fine steps resume from there

    @pytest.mark.parametrize("up,down,label,lo,hi", [
        ("pinSizeUp", "pinSizeDown", "pinSizeLabel", "0.50×", "3.00×"),
        ("legendSizeUp", "legendSizeDown", "legendSizeLabel", "0.50×", "3.00×")])
    def test_stays_within_the_range(self, page, up, down, label, lo, hi):
        pg, _, _ = page
        pg.click("#tabSettings")
        for _ in range(12):
            _click(pg, down, shift=True)
        assert _label(pg, label) == lo
        for _ in range(20):
            _click(pg, up, shift=True)
        assert _label(pg, label) == hi

    def test_holding_a_button_repeats_and_releasing_stops(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings")
        pg.hover("#pinSizeUp")
        pg.mouse.down()
        # Wait for the CONDITION, not a fixed time (the repeat rate depends on how
        # busy the machine is): holding must keep stepping — at least 3 fine steps.
        pg.wait_for_function(
            "parseFloat(document.getElementById('pinSizeLabel').textContent) >= 1.15", timeout=15000)
        pg.mouse.up()
        settled = _label(pg, "pinSizeLabel")
        pg.wait_for_timeout(600)
        assert _label(pg, "pinSizeLabel") == settled             # stopped on release
        assert errors == []

    def test_any_value_in_the_url_is_honoured(self, page):
        pg, errors, _ = page
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{QUERY}&pinSize=1.35&legendSize=0.65")
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_function("document.querySelectorAll('#pins > div').length >= 6", timeout=30000)
        assert _width(pg, "#legend") == pytest.approx(360 * 0.65, abs=1.5)
        pin_w = pg.evaluate("""() => [...document.querySelectorAll('#pins > div')].filter(
            d => getComputedStyle(d).width === '190px')[0].getBoundingClientRect().width""")
        assert pin_w == pytest.approx(190 * 1.35, abs=1.5)
        pg.click("#tabSettings")
        assert _label(pg, "pinSizeLabel") == "1.35×" and _label(pg, "legendSizeLabel") == "0.65×"
        _click(pg, "pinSizeUp")                                  # steps continue from the odd value
        assert _label(pg, "pinSizeLabel") == "1.40×"
        assert errors == []


class TestFloatingScrubber:
    """The "Floating scrub bar" setting moves the play button + scrubber + time
    label out of the legend into a bar at the bottom-center of the map."""

    VIEW_W = 1400

    def _inside(self, pg, element_id, container):
        return pg.evaluate("([a, c]) => document.getElementById(a).closest('#' + c) !== null",
                           [element_id, container])

    def _rect(self, pg, selector):
        return pg.evaluate("""(s) => { const b = document.querySelector(s).getBoundingClientRect()
            return {left: b.left, right: b.right, top: b.top, bottom: b.bottom, width: b.width} }""", selector)

    def test_docked_in_the_legend_by_default(self, page):
        pg, errors, _ = page
        for el in ("timeScrubber", "playPause", "timeSliderLabel"):
            assert self._inside(pg, el, "legend") and not self._inside(pg, el, "scrubberFloatBar")
        assert pg.evaluate("getComputedStyle(document.getElementById('scrubberFloatBar')).display") == "none"
        assert errors == []

    def test_the_setting_floats_it_to_the_bottom_center_and_back(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings")
        pg.check("#floatScrubber")
        for el in ("timeScrubber", "playPause", "timeSliderLabel"):     # all three travel together
            assert self._inside(pg, el, "scrubberFloatBar") and not self._inside(pg, el, "legend")
        bar = self._rect(pg, "#scrubberFloatBar")
        assert abs((bar["left"] + bar["right"]) / 2 - self.VIEW_W / 2) < 2          # centered
        assert 840 <= bar["bottom"] <= 880 and bar["width"] <= 761                  # at the bottom
        assert "floatScrubber=1" in pg.url
        pg.uncheck("#floatScrubber")
        for el in ("timeScrubber", "playPause", "timeSliderLabel"):
            assert self._inside(pg, el, "legend") and not self._inside(pg, el, "scrubberFloatBar")
        assert "floatScrubber" not in pg.url
        assert pg.evaluate("getComputedStyle(document.getElementById('scrubberFloatBar')).display") == "none"
        assert errors == []

    def test_docking_back_restores_the_original_order_in_the_controls_panel(self, page):
        pg, _, _ = page
        before = pg.evaluate("[...document.getElementById('panelControls').children].map(c => c.id || c.tagName)")
        pg.click("#tabSettings")
        pg.check("#floatScrubber"); pg.uncheck("#floatScrubber")
        after = pg.evaluate("[...document.getElementById('panelControls').children].map(c => c.id || c.tagName)")
        assert before == after

    def test_it_starts_floating_when_the_url_says_so(self, page):
        pg, errors, _ = page
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{QUERY}&floatScrubber=1")
        pg.wait_for_selector("#scrubberFloatBar", state="visible", timeout=30000)
        assert self._inside(pg, "timeScrubber", "scrubberFloatBar")
        pg.click("#tabSettings")
        assert pg.is_checked("#floatScrubber")
        assert errors == []

    def test_it_matches_the_legends_translucent_look(self, page):
        """Same fill, corner radius and shadow as the legend panel."""
        pg, errors, _ = page
        pg.click("#tabSettings"); pg.check("#floatScrubber")
        look = lambda sel: pg.evaluate("""(s) => { const c = getComputedStyle(document.querySelector(s))
            return {bg: c.backgroundColor, radius: c.borderRadius, shadow: c.boxShadow} }""", sel)
        assert look("#scrubberFloatBar") == look("#legend")
        assert errors == []

    def test_playback_controls_still_work_while_floating(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings"); pg.check("#floatScrubber")
        before = pg.inner_text("#playPause")
        pg.click("#playPause")
        assert pg.inner_text("#playPause") != before
        pg.click("#playPause")
        assert pg.inner_text("#playPause") == before
        assert errors == []

    def test_dragging_tracks_the_cursor_and_ignores_the_legend_size(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings"); pg.check("#floatScrubber")
        for _ in range(4):                                                # then the legend to 2x
            _click(pg, "legendSizeUp", shift=True)                        # (via the DOM: a 2x legend can leave the window)
        assert _label(pg, "legendSizeLabel") == "2.00×"
        bar = self._rect(pg, "#scrubberFloatBar")
        assert bar["width"] == pytest.approx(min(760, self.VIEW_W - 32), abs=1)   # NOT scaled by the legend
        sc = self._rect(pg, "#timeScrubber")
        y = (sc["top"] + sc["bottom"]) / 2
        for frac in (0.25, 0.5, 0.75):
            x = sc["left"] + sc["width"] * frac
            pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 1, y); pg.mouse.up()
            pg.wait_for_timeout(200)
            head = pg.evaluate("(() => { const b = document.getElementById('scPlayhead').getBoundingClientRect(); return b.left + b.width / 2 })()")
            assert abs(head - x) < 14, (frac, head, x)
        assert errors == []

    def test_it_fits_a_narrow_viewport(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings"); pg.check("#floatScrubber")
        pg.set_viewport_size({"width": 480, "height": 320})
        pg.wait_for_timeout(400)
        bar = self._rect(pg, "#scrubberFloatBar")
        assert bar["left"] >= 0 and bar["right"] <= 480 and bar["bottom"] <= 320
        assert bar["width"] == pytest.approx(480 - 32, abs=1)
        sc = self._rect(pg, "#timeScrubber")
        assert sc["width"] > 150                                            # still usable
        assert errors == []


class TestMapControls:
    """Scale bar top-right; the basemap credit button hidden unless asked for."""

    def _count(self, pg, selector):
        return pg.evaluate("(s) => document.querySelectorAll(s).length", selector)

    def test_scale_bar_is_top_right_and_nowhere_else(self, page):
        pg, errors, _ = page
        assert self._count(pg, ".maplibregl-ctrl-top-right .maplibregl-ctrl-scale") == 1
        assert self._count(pg, ".maplibregl-ctrl-bottom-left .maplibregl-ctrl-scale") == 0
        r = pg.evaluate("""() => { const b = document.querySelector('.maplibregl-ctrl-scale').getBoundingClientRect()
            return {right: b.right, top: b.top, vw: innerWidth} }""")
        assert r["vw"] - r["right"] < 30 and r["top"] < 30           # hugging the top-right corner
        assert errors == []

    def test_no_attribution_button_by_default(self, page):
        pg, errors, _ = page
        assert self._count(pg, ".maplibregl-ctrl-attrib") == 0
        assert self._count(pg, ".maplibregl-ctrl-attrib-button") == 0
        assert errors == []

    def test_settings_checkbox_brings_the_credit_button_back_collapsed_and_removes_it(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings")
        pg.check("#showAttribution")
        assert self._count(pg, ".maplibregl-ctrl-bottom-right .maplibregl-ctrl-attrib-button") == 1
        assert "attribution=1" in pg.url
        assert not pg.evaluate("document.querySelector('.maplibregl-ctrl-attrib').classList.contains('maplibregl-compact-show')")
        pg.uncheck("#showAttribution")
        assert self._count(pg, ".maplibregl-ctrl-attrib") == 0 and "attribution" not in pg.url
        assert errors == []

    def test_the_credit_text_is_reachable_when_enabled(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings"); pg.check("#showAttribution")
        pg.click(".maplibregl-ctrl-attrib-button")                    # expand
        pg.wait_for_function("document.querySelector('.maplibregl-ctrl-attrib-inner') && "
                             "/OpenStreetMap/.test(document.querySelector('.maplibregl-ctrl-attrib-inner').textContent)",
                             timeout=20000)
        assert errors == []

    def test_it_starts_enabled_collapsed_when_the_url_says_so(self, page):
        pg, errors, _ = page
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{QUERY}&attribution=1")
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_selector(".maplibregl-ctrl-attrib-button", state="attached", timeout=15000)
        pg.wait_for_timeout(800)
        assert self._count(pg, ".maplibregl-ctrl-attrib") == 1
        assert not pg.evaluate("document.querySelector('.maplibregl-ctrl-attrib').classList.contains('maplibregl-compact-show')")
        pg.click("#tabSettings")
        assert pg.is_checked("#showAttribution")
        assert errors == []


class TestViewCenter:
    """?mapLat/?mapLon: where the map is LOOKING. Set from the URL, kept current as the
    map moves, and separate from the data area's center (lat/lon)."""

    BASE = "lat=48.145506&lon=-116.391332&width=201.90&height=183.69&dt=900"   # no pins/legend params: clear to drag

    def _open(self, pg, extra="", size=(1400, 900)):
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{self.BASE}{extra}")
        pg.wait_for_function("(() => { try { return !!window.WRLive } catch (e) { return false } })()", timeout=30000)
        pg.wait_for_timeout(500)

    def _view(self, pg):
        return pg.evaluate("window.WRLive.view()")

    def _param(self, pg, name):
        return pg.evaluate("(n) => new URL(location.href).searchParams.get(n)", name)

    def _settle(self, pg, timeout=8000):
        """Wait until the map has stopped moving (a released drag glides on inertia) and the
        URL shows exactly where it stopped — the page writes it once more when movement ends."""
        pg.wait_for_function("""() => { const v = window.WRLive.view(), now = performance.now()
            const w = window.__settle || (window.__settle = {lat: v.lat, lon: v.lon, since: now})
            if (Math.abs(w.lat - v.lat) > 1e-9 || Math.abs(w.lon - v.lon) > 1e-9) { w.lat = v.lat; w.lon = v.lon; w.since = now }
            const p = new URL(location.href).searchParams
            const la = parseFloat(p.get('mapLat')), lo = parseFloat(p.get('mapLon'))
            return now - w.since > 400 && Math.abs(la - v.lat) < 1e-4 && Math.abs(lo - v.lon) < 1e-4 }""",
                             timeout=timeout, polling=100)
        pg.evaluate("delete window.__settle")

    def _drag(self, pg, dx, dy, hold_ms=0, release=True):
        pg.mouse.move(800, 600); pg.mouse.down()
        for i in range(1, 11):
            pg.mouse.move(800 + dx * i / 10, 600 + dy * i / 10)
        if hold_ms:
            pg.wait_for_timeout(hold_ms)
        if release:
            pg.mouse.up()

    def test_it_defaults_to_the_area_center_and_adds_no_params(self, page):
        pg, errors, _ = page
        self._open(pg)
        v = self._view(pg)
        assert (v["lat"], v["lon"]) == pytest.approx((48.145506, -116.391332), abs=1e-4)
        assert self._param(pg, "mapLat") is None and self._param(pg, "mapLon") is None
        assert errors == []

    def test_the_url_sets_where_the_map_looks_without_changing_the_area(self, page):
        pg, errors, _ = page
        self._open(pg, "&mapLat=47.9&mapLon=-115.9&zoom=9")
        v = self._view(pg)
        assert (v["lat"], v["lon"], v["zoom"]) == pytest.approx((47.9, -115.9, 9.0), abs=1e-3)
        assert self._param(pg, "lat") == "48.145506" and self._param(pg, "lon") == "-116.391332"   # the data area is untouched
        assert errors == []

    def test_one_axis_overrides_only_that_axis(self, page):
        pg, _, _ = page
        self._open(pg, "&mapLat=47.9")
        v = self._view(pg)
        assert (v["lat"], v["lon"]) == pytest.approx((47.9, -116.391332), abs=1e-3)

    @pytest.mark.parametrize("extra", ["&mapLat=999&mapLon=abc", "&mapLat=&mapLon=", "&mapLat=47.9&mapLon=-999", "&mapLat=NaN"])
    def test_invalid_values_are_ignored_instead_of_breaking_the_page(self, page, extra):
        pg, errors, _ = page
        self._open(pg, extra)
        v = self._view(pg)
        assert abs(v["lat"]) <= 90 and abs(v["lon"]) <= 180
        assert errors == []

    def test_panning_updates_the_url_while_you_drag_and_when_you_let_go(self, page):
        pg, errors, _ = page
        self._open(pg)
        self._drag(pg, 160, 100, hold_ms=500, release=False)                  # still holding the mouse
        assert self._param(pg, "mapLat") is not None                         # the URL followed DURING the drag
        pg.mouse.up()
        self._settle(pg)
        v = self._view(pg)
        assert float(self._param(pg, "mapLat")) == pytest.approx(v["lat"], abs=1e-4)
        assert float(self._param(pg, "mapLon")) == pytest.approx(v["lon"], abs=1e-4)
        assert abs(v["lat"] - 48.145506) > 0.01 or abs(v["lon"] + 116.391332) > 0.01           # it really moved
        assert self._param(pg, "lat") == "48.145506"                          # panning never changes the data area
        assert errors == []

    def test_a_reload_comes_back_to_the_same_view(self, page):
        pg, errors, _ = page
        self._open(pg)
        self._drag(pg, -140, 90)
        self._settle(pg)
        before = self._view(pg); url = pg.url
        pg.goto(url)
        pg.wait_for_function("(() => { try { return !!window.WRLive } catch (e) { return false } })()", timeout=30000)
        after = self._view(pg)
        assert (after["lat"], after["lon"]) == pytest.approx((before["lat"], before["lon"]), abs=2e-4)
        assert errors == []

    def test_moving_back_onto_the_area_center_removes_the_params(self, page):
        pg, _, _ = page
        self._open(pg, "&mapLat=47.9&mapLon=-115.9")
        assert self._param(pg, "mapLat") == "47.9"
        pg.evaluate("window.WRLive.center(48.145506, -116.391332)")
        pg.wait_for_timeout(300)
        assert self._param(pg, "mapLat") is None and self._param(pg, "mapLon") is None

    def test_the_view_survives_a_model_switch(self, page):
        pg, errors, _ = page
        self._open(pg, "&mapLat=47.9&mapLon=-115.9")
        with pg.expect_navigation():
            pg.select_option("#modelSelect", "temperature")
        pg.wait_for_function("(() => { try { return !!window.WRLive } catch (e) { return false } })()", timeout=30000)
        v = self._view(pg)
        assert (v["lat"], v["lon"]) == pytest.approx((47.9, -115.9), abs=1e-3)
        assert "/map/models/temperature/" in pg.url and self._param(pg, "mapLat") == "47.9"
        assert errors == []

    def test_recentering_the_area_moves_both_and_leaves_no_view_override(self, page):
        pg, errors, _ = page
        self._open(pg, "&mapLat=47.9&mapLon=-115.9")
        pg.mouse.click(700, 450, button="right")
        pg.click("#ctxCenterHere")
        pg.wait_for_timeout(1800)                                             # the 500 ms ease + reload
        v = self._view(pg)
        assert float(self._param(pg, "lat")) == pytest.approx(v["lat"], abs=1e-3)       # area follows the new center
        assert float(self._param(pg, "lon")) == pytest.approx(v["lon"], abs=1e-3)
        assert self._param(pg, "mapLat") is None and self._param(pg, "mapLon") is None
        assert errors == []

    def test_both_params_are_carried_by_every_model_switch_path(self, page):
        import re
        html = open(os.path.join(os.path.dirname(__file__), "..", "..", "server", "src", "weather_radar",
                                 "server", "app", "map.html"), encoding="utf-8").read()
        lists = re.findall(r'for \(const k of \[("lat", "lon".*?)\]\) \{', html, re.S)
        assert len(lists) == 2
        assert all('"mapLat"' in l and '"mapLon"' in l for l in lists)


class TestZoomHook:
    """WRLive.zoom: zoom the view in place (what ?zoom describes)."""

    URL = "lat=48.145506&lon=-116.391332&width=201.90&height=183.69&dt=900"

    def _open(self, pg, extra=""):
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{self.URL}{extra}")
        pg.wait_for_function("(() => { try { return !!window.WRLive } catch (e) { return false } })()", timeout=30000)
        pg.wait_for_timeout(400)

    def _zoom_param(self, pg):
        return pg.evaluate("new URL(location.href).searchParams.get('zoom')")

    def test_zooms_in_place_and_updates_the_url(self, page):
        pg, errors, _ = page
        self._open(pg)
        pg.evaluate("window.__marker = 5")
        pg.evaluate("window.WRLive.zoom(9.25)")
        assert pg.evaluate("window.WRLive.view().zoom") == pytest.approx(9.25, abs=1e-6)
        assert self._zoom_param(pg) == "9.25"
        assert pg.evaluate("window.__marker") == 5                      # nothing reloaded
        assert errors == []

    def test_it_keeps_the_view_center_while_zooming(self, page):
        pg, _, _ = page
        self._open(pg, "&mapLat=47.9&mapLon=-115.9")
        pg.evaluate("window.WRLive.zoom(10)")
        v = pg.evaluate("window.WRLive.view()")
        assert (v["lat"], v["lon"]) == pytest.approx((47.9, -115.9), abs=1e-4)

    @pytest.mark.parametrize("bad", ["NaN", "Infinity", "99", "-3", "'abc'"])
    def test_invalid_zoom_is_ignored(self, page, bad):
        pg, errors, _ = page
        self._open(pg, "&zoom=8")
        pg.evaluate(f"window.WRLive.zoom({bad})")
        assert pg.evaluate("window.WRLive.view().zoom") == pytest.approx(8.0, abs=1e-6)
        assert errors == []

    @pytest.mark.parametrize("blank", ["null", "undefined", "''"])
    def test_blank_means_the_default_and_removes_the_parameter(self, page, blank):
        pg, _, _ = page
        self._open(pg, "&zoom=10")
        pg.evaluate(f"window.WRLive.zoom({blank})")
        assert pg.evaluate("window.WRLive.view().zoom") == pytest.approx(7.65, abs=1e-6)
        assert self._zoom_param(pg) is None

    def test_a_mouse_wheel_still_writes_the_zoom_to_the_url(self, page):
        pg, errors, _ = page
        self._open(pg)
        pg.mouse.move(800, 600)
        pg.mouse.wheel(0, -400)
        pg.wait_for_function("window.WRLive.view().zoom > 7.8", timeout=8000)
        pg.wait_for_function("(() => { const z = new URL(location.href).searchParams.get('zoom'); return !!z && Math.abs(parseFloat(z) - window.WRLive.view().zoom) < 0.01 })()", timeout=8000)
        assert errors == []


class TestLegendPanels:
    """Speed and Time live under the legend's Settings tab; Contour stays under Controls."""

    def _panel_of(self, pg, el_id):
        return pg.evaluate("(id) => { const p = document.getElementById(id).closest('#panelControls, #panelSettings'); return p && p.id }", el_id)

    def test_speed_and_time_are_in_settings_and_contour_stays_in_controls(self, page):
        pg, errors, _ = page
        for el in ("speedDown", "speedLabel", "speedUp", "dtDown", "dtLabel", "dtUp"):
            assert self._panel_of(pg, el) == "panelSettings", el
        for el in ("stepDown", "stepLabel", "stepUp", "playPause", "timeScrubber"):
            assert self._panel_of(pg, el) == "panelControls", el
        assert errors == []

    def test_they_show_with_the_settings_tab_and_not_with_controls(self, page):
        pg, _, _ = page
        assert not pg.is_visible("#speedUp") and not pg.is_visible("#dtUp")
        pg.click("#tabSettings")
        assert pg.is_visible("#speedUp") and pg.is_visible("#dtUp")
        assert not pg.is_visible("#playPause")
        pg.click("#tabControls")
        assert not pg.is_visible("#speedUp") and pg.is_visible("#playPause")

    def test_they_come_first_in_settings_above_the_sizes(self, page):
        pg, _, _ = page
        order = pg.evaluate("""() => [...document.querySelectorAll('#panelSettings span')]
            .map(s => s.textContent.trim()).filter(t => ['Speed', 'Time', 'Pin size', 'Legend size'].includes(t))""")
        assert order == ["Speed", "Time", "Pin size", "Legend size"]

    def test_the_buttons_still_work_from_their_new_place(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings")
        s0, d0 = pg.inner_text("#speedLabel"), pg.inner_text("#dtLabel")
        pg.click("#speedUp"); pg.click("#dtUp")
        s1, d1 = pg.inner_text("#speedLabel"), pg.inner_text("#dtLabel")
        assert s1 != s0 and d1 != d0
        pg.click("#speedDown"); pg.click("#dtDown")
        assert (pg.inner_text("#speedLabel"), pg.inner_text("#dtLabel")) == (s0, d0)
        assert errors == []

    def test_they_still_work_with_the_floating_scrub_bar(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings"); pg.check("#floatScrubber")
        assert self._panel_of(pg, "speedUp") == "panelSettings"
        before = pg.inner_text("#speedLabel"); pg.click("#speedUp")
        assert pg.inner_text("#speedLabel") != before
        assert errors == []

    def test_a_taller_tab_near_the_bottom_stays_fully_on_screen(self, page):
        pg, errors, _ = page
        # (this page's legend is anchored low on the map, so the taller Settings tab would run off the bottom)
        bottom = pg.evaluate("window.innerHeight")
        r = pg.evaluate("(() => { const b = document.getElementById('legend').getBoundingClientRect(); return [b.top, b.bottom] })()")
        assert r[1] <= bottom
        pg.click("#tabSettings")
        pg.wait_for_timeout(300)
        for el in ("showAttribution", "lockLayout", "floatScrubber"):                 # the LAST options in the panel
            box = pg.evaluate("(id) => { const b = document.getElementById(id).getBoundingClientRect(); return [b.top, b.bottom] }", el)
            assert 0 <= box[0] and box[1] <= bottom, (el, box, bottom)
        pg.click("#tabControls")
        pg.wait_for_timeout(300)
        assert pg.evaluate("document.getElementById('legend').getBoundingClientRect().bottom") <= bottom
        assert errors == []


class TestScaleBarSetting:
    URL = "lat=48.145506&lon=-116.391332&width=201.90&height=183.69&dt=900"

    def _scale_count(self, pg):
        return pg.evaluate("document.querySelectorAll('.maplibregl-ctrl-scale').length")

    def _param(self, pg):
        return pg.evaluate("new URL(location.href).searchParams.get('scaleBar')")

    def test_shown_by_default_with_a_ticked_box_in_settings(self, page):
        pg, errors, _ = page
        assert self._scale_count(pg) == 1
        pg.click("#tabSettings")
        assert pg.is_checked("#showScaleBar") and self._param(pg) is None
        assert errors == []

    def test_unticking_removes_it_and_records_that_in_the_url_and_ticking_restores_it(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings")
        pg.uncheck("#showScaleBar")
        assert self._scale_count(pg) == 0 and self._param(pg) == "0"
        pg.check("#showScaleBar")
        assert self._scale_count(pg) == 1 and self._param(pg) is None
        assert errors == []

    def test_toggling_repeatedly_never_leaves_two_of_them(self, page):
        pg, _, _ = page
        pg.click("#tabSettings")
        for _ in range(4):
            pg.uncheck("#showScaleBar"); pg.check("#showScaleBar")
        assert self._scale_count(pg) == 1

    def test_the_url_can_start_it_hidden(self, page):
        pg, errors, _ = page
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{self.URL}&scaleBar=0")
        pg.wait_for_function("(() => { try { return !!window.WRLive } catch (e) { return false } })()", timeout=30000)
        assert self._scale_count(pg) == 0
        pg.click("#tabSettings")
        assert not pg.is_checked("#showScaleBar")
        assert errors == []

    def test_the_live_hook_toggles_it_and_keeps_the_box_in_step(self, page):
        pg, _, _ = page
        pg.evaluate("window.WRLive.scaleBar(false)")
        pg.click("#tabSettings")
        assert self._scale_count(pg) == 0 and not pg.is_checked("#showScaleBar")
        pg.evaluate("window.WRLive.scaleBar(true)")
        assert self._scale_count(pg) == 1 and pg.is_checked("#showScaleBar")

    def test_it_survives_a_model_switch_on_both_paths(self, page):
        import re
        html = open(os.path.join(os.path.dirname(__file__), "..", "..", "server", "src", "weather_radar",
                                 "server", "app", "map.html"), encoding="utf-8").read()
        lists = re.findall(r'for \(const k of \[("lat", "lon".*?)\]\) \{', html, re.S)
        assert len(lists) == 2 and all('"scaleBar"' in l for l in lists)

    def test_hiding_it_leaves_no_empty_control_box_behind(self, page):
        pg, errors, _ = page
        pg.click("#tabSettings"); pg.uncheck("#showScaleBar")
        pg.wait_for_timeout(300)
        assert pg.evaluate("document.querySelectorAll('.maplibregl-ctrl-top-right .maplibregl-ctrl').length") == 0
        assert errors == []


class TestPinModal:
    """A pin box's graph and forecast buttons show those pages in a window over the map."""

    GRAPH_BTN = '#pins span[title^="Open forecast graph"]'
    FORECAST_BTN = '#pins span[title^="Open 7-day forecast"]'

    def _new_pages(self, pg):
        opened = []
        pg.context.on("page", lambda p: opened.append(p))
        return opened

    def _open(self, pg, which, nth=0):
        # (a JS click: the pin boxes overlap each other and the legend, which would intercept a mouse click)
        pg.locator(which).nth(nth).dispatch_event("click")
        pg.wait_for_selector("#pageModal.open", timeout=5000)

    def _label(self, pg):
        """The window's accessible name: there is no visible title bar to read it from."""
        return pg.get_attribute("#pageModal", "aria-label")

    def _frame_url(self, pg):
        return pg.evaluate("(document.getElementById('pageModalFrame') || {getAttribute: () => null}).getAttribute('src')")

    def _is_open(self, pg):
        return pg.evaluate("document.getElementById('pageModal').classList.contains('open')")

    def test_the_graph_button_opens_a_modal_not_a_new_tab(self, page):
        pg, errors, _ = page
        opened = self._new_pages(pg)
        self._open(pg, self.GRAPH_BTN)
        pg.wait_for_timeout(500)
        assert opened == [] and len(pg.context.pages) == 1                    # nothing was opened or navigated away
        assert pg.url.startswith(f"{ORIGIN}/map/models/")
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self._frame_url(pg)); q = parse_qs(u.query)
        assert u.path == "/graph/" and {"lat", "lon", "models"} <= set(q)
        models = json.loads(q["models"][0])
        assert len(models) == 1 and [len(v) for v in models.values()] == [1] and all(models.values())   # {kind: [attribute]}
        assert errors == []

    def test_the_forecast_button_opens_a_modal_titled_with_the_pins_name(self, page):
        pg, errors, _ = page
        opened = self._new_pages(pg)
        self._open(pg, self.FORECAST_BTN)
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self._frame_url(pg)); q = parse_qs(u.query)
        assert u.path == "/forecast/" and q["name"][0] and self._label(pg) == f"Forecast — {q['name'][0]}"
        assert {"model", "lat", "lon"} <= set(q)
        pg.wait_for_timeout(300)
        assert opened == [] and len(pg.context.pages) == 1
        assert errors == []

    def test_the_graph_is_titled_for_its_pin_and_the_page_really_loads_in_the_frame(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        assert self._label(pg).startswith("Graph — ")
        frame = pg.frame_locator("#pageModalFrame")
        frame.locator("body").wait_for(timeout=15000)
        pg.wait_for_function("document.getElementById('pageModalLoading').style.display === 'none'", timeout=15000)

    # the six pins in QUERY, in order (note the apostrophes)
    PIN_NAMES = ["Home", "Beehive Lake", "Stevens Lake", "Scotchman's", "Coeur d'Alene", "Sandpoint"]

    def test_each_pins_name_becomes_its_graphs_title(self, page):
        from urllib.parse import urlparse, parse_qs
        pg, errors, _ = page
        assert pg.locator(self.GRAPH_BTN).count() == len(self.PIN_NAMES)
        for i, name in enumerate(self.PIN_NAMES):
            self._open(pg, self.GRAPH_BTN, nth=i)
            assert parse_qs(urlparse(self._frame_url(pg)).query)["title"] == [name]       # (apostrophes survive the URL)
            pg.keyboard.press("Escape")
        assert errors == []

    def test_the_title_shows_in_the_graphs_own_editable_title(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN, nth=3)                                           # Scotchman's
        frame = pg.frame_locator("#pageModalFrame")
        frame.locator("#pageTitleText").wait_for(timeout=15000)
        assert frame.locator("#pageTitleText").inner_text() == "Scotchman's"
        assert "Untitled" not in frame.locator("body").inner_text()

    def test_a_name_with_markup_is_shown_as_text_never_run(self, page):
        from urllib.parse import quote
        pg, errors, _ = page
        evil = '<img src=x onerror="window.__pwned=1"> & "q"'
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?lat=48.145506&lon=-116.391332&width=201.90&height=183.69&dt=900"
                f"&pins=47.77877%2C-116.70459%2C{quote(evil, safe='')}")
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_timeout(2500)
        self._open(pg, self.GRAPH_BTN)
        frame = pg.frame_locator("#pageModalFrame")
        frame.locator("#pageTitleText").wait_for(timeout=15000)
        assert frame.locator("#pageTitleText").inner_text() == evil
        assert pg.evaluate("window.__pwned === undefined")
        assert pg.frames[-1].evaluate("window.__pwned === undefined")
        assert errors == []

    def test_the_forecast_page_still_gets_the_name_as_before(self, page):
        from urllib.parse import urlparse, parse_qs
        pg, _, _ = page
        self._open(pg, self.FORECAST_BTN, nth=3)
        q = parse_qs(urlparse(self._frame_url(pg)).query)
        assert q["name"] == ["Scotchman's"] and "title" not in q

    def test_it_is_a_proper_dialog_and_focus_moves_into_it(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        attrs = pg.evaluate("""() => { const m = document.getElementById('pageModal')
            return {role: m.getAttribute('role'), modal: m.getAttribute('aria-modal'), hidden: m.getAttribute('aria-hidden'),
                    label: m.getAttribute('aria-label'), labelledby: m.getAttribute('aria-labelledby'),
                    frame: document.getElementById('pageModalFrame').title, active: document.activeElement.id} }""")
        assert attrs["label"].startswith("Graph — ") and attrs["frame"] == attrs["label"] and attrs["labelledby"] is None
        assert (attrs["role"], attrs["modal"], attrs["hidden"], attrs["active"]) == ("dialog", "true", "false", "pageModalClose")

    def test_there_is_no_title_bar_and_the_page_fills_the_whole_window(self, page):
        pg, _, _ = page
        self._open(pg, self.FORECAST_BTN)
        for gone in ("#pageModalBar", "#pageModalTitle", "#pageModalNewTab"):
            assert pg.query_selector(gone) is None, gone
        r = pg.evaluate("""() => { const b = (id) => { const r = document.getElementById(id).getBoundingClientRect()
                                   return [r.left, r.top, r.right, r.bottom] }
                                   return {panel: b('pageModalPanel'), frame: b('pageModalFrame')} }""")
        assert r["frame"] == r["panel"]                                          # the page starts at the very top: nothing above it

    def test_the_close_button_is_a_white_outlined_square_with_the_windows_corners_and_no_fill(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        pg.evaluate("document.getElementById('pageModalClose').blur()")                      # (look at it unfocused)
        r = pg.evaluate("""() => { const b = document.getElementById('pageModalClose'); const c = getComputedStyle(b)
            const p = getComputedStyle(document.getElementById('pageModalPanel')); const box = b.getBoundingClientRect()
            return {w: box.width, h: box.height, bg: c.backgroundColor, color: c.color, bw: c.borderTopWidth, bs: c.borderTopStyle, bc: c.borderTopColor,
                    radius: [c.borderTopLeftRadius, c.borderTopRightRadius, c.borderBottomLeftRadius, c.borderBottomRightRadius],
                    panelRadius: p.borderTopLeftRadius, shadow: c.boxShadow} }""")
        assert r["w"] == r["h"] > 0                                                           # a square...
        assert r["radius"] == [r["panelRadius"]] * 4 and r["panelRadius"] != "0px"            # ...with the window's rounded corners
        assert (r["bs"], r["bc"]) == ("solid", "rgb(255, 255, 255)") and float(r["bw"][:-2]) >= 1   # a white border
        assert r["bg"] == "rgba(0, 0, 0, 0)" and r["color"] == "rgb(255, 255, 255)"            # transparent fill, white X
        assert "rgba(0, 0, 0" in r["shadow"]                                                  # dark hairlines: legible on the light forecast page

    def test_the_close_button_gives_feedback_on_hover(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        pg.hover("#pageModalClose")
        assert pg.evaluate("getComputedStyle(document.getElementById('pageModalClose')).backgroundColor") != "rgba(0, 0, 0, 0)"

    def test_the_close_button_floats_over_the_top_right_corner_of_the_page(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        r = pg.evaluate("""() => { const p = document.getElementById('pageModalPanel').getBoundingClientRect()
            const c = document.getElementById('pageModalClose').getBoundingClientRect()
            const top = document.elementFromPoint((c.left + c.right) / 2, (c.top + c.bottom) / 2)
            return {dx: p.right - c.right, dy: c.top - p.top, topmost: top && top.id} }""")
        assert 0 <= r["dx"] <= 16 and 0 <= r["dy"] <= 16                         # tucked into the corner
        assert r["topmost"] == "pageModalClose"                                  # and above the page, so it can be clicked

    def test_the_x_button_closes_it_and_removes_the_frame(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        pg.click("#pageModalClose")
        assert not self._is_open(pg) and pg.query_selector("#pageModalFrame") is None
        assert pg.get_attribute("#pageModal", "aria-hidden") == "true"

    def test_there_is_no_extra_frame_on_the_page_until_the_window_opens(self, page):
        pg, _, _ = page
        frames_before = len(pg.frames)
        assert pg.query_selector("#pageModalFrame") is None
        self._open(pg, self.GRAPH_BTN)
        assert len(pg.frames) == frames_before + 1
        pg.keyboard.press("Escape")
        pg.wait_for_timeout(300)
        assert len(pg.frames) == frames_before                               # and it is gone again once closed

    def test_escape_closes_it(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        pg.keyboard.press("Escape")
        assert not self._is_open(pg)

    def test_escape_closes_it_even_while_the_page_inside_has_focus(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        frame = pg.frame_locator("#pageModalFrame")
        frame.locator("body").wait_for(timeout=15000)
        pg.wait_for_function("document.getElementById('pageModalLoading').style.display === 'none'", timeout=15000)
        frame.locator("body").click()                                          # focus is now INSIDE the iframe
        pg.keyboard.press("Escape")
        pg.wait_for_function("!document.getElementById('pageModal').classList.contains('open')", timeout=3000)

    def test_clicking_the_backdrop_closes_it_but_clicking_the_window_does_not(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        pg.click("#pageModalPanel", position={"x": 300, "y": 300})              # inside the window
        assert self._is_open(pg)
        pg.mouse.click(3, 3)                                                    # the dimmed margin around it
        assert not self._is_open(pg)

    def test_it_covers_the_map_so_the_map_does_not_react(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        before = pg.evaluate("window.WRLive.view()")
        pg.mouse.move(700, 450); pg.mouse.down(); pg.mouse.move(500, 350, steps=6); pg.mouse.up()
        pg.mouse.wheel(0, -400)
        pg.wait_for_timeout(400)
        assert pg.evaluate("window.WRLive.view()") == before                    # dragging/zooming hit the overlay, not the map

    def test_opening_another_replaces_the_page_and_the_title(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        first = self._frame_url(pg)
        self._open(pg, self.FORECAST_BTN, nth=1)
        assert self._frame_url(pg) != first and "/forecast/" in self._frame_url(pg)
        assert self._label(pg).startswith("Forecast — ")

    def test_closing_then_reopening_works_repeatedly(self, page):
        pg, errors, _ = page
        for _ in range(3):
            self._open(pg, self.GRAPH_BTN)
            pg.keyboard.press("Escape")
            assert not self._is_open(pg)
        assert errors == []

    def test_a_small_frame_gets_a_window_that_fits_inside_it(self, page):
        pg, _, _ = page
        pg.set_viewport_size({"width": 376, "height": 375})                     # a phone-sized Home Assistant card
        pg.wait_for_timeout(300)
        self._open(pg, self.GRAPH_BTN)
        r = pg.evaluate("""() => { const p = document.getElementById('pageModalPanel').getBoundingClientRect()
            const c = document.getElementById('pageModalClose').getBoundingClientRect()
            return {panel: [p.left, p.top, p.right, p.bottom], close: [c.left, c.top, c.right, c.bottom],
                    w: window.innerWidth, h: window.innerHeight} }""")
        l, t, rr, b = r["panel"]
        assert 0 <= l and 0 <= t and rr <= r["w"] and b <= r["h"]
        assert (rr - l) >= r["w"] - 12 and (b - t) >= r["h"] - 12                # (it uses nearly the whole card)
        cl, ct, cr, cb = r["close"]
        assert 0 <= cl and cr <= r["w"] and 0 <= ct and cb <= r["h"]            # the close button is reachable

    def test_a_big_screen_gets_a_centered_window_with_margins(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        l, rr, w = pg.evaluate("""() => { const p = document.getElementById('pageModalPanel').getBoundingClientRect()
            return [p.left, p.right, window.innerWidth] }""")
        assert 100 < l and rr < w - 100 and abs((l + rr) / 2 - w / 2) < 2

    MODEBAR = """() => { const m = document.querySelector('.modebar'); if (!m) return null
        const r = m.getBoundingClientRect()
        const labels = [...document.querySelectorAll('.xtick text, .xtick tspan')].map(e => e.getBoundingClientRect().bottom)
        return {left: r.left, right: r.right, top: r.top, bottom: r.bottom, w: innerWidth, h: innerHeight,
                labelsBottom: Math.max(...labels)} }"""

    def _modebar(self, pg, frame_page):
        frame_page.wait_for_function("typeof Plotly !== 'undefined' && !!document.querySelector('.js-plotly-plot .main-svg')", timeout=20000)
        pg.mouse.move(400, 300); pg.mouse.move(420, 320)                           # the toolbar shows on hover
        frame_page.wait_for_function("!!document.querySelector('.modebar') && document.querySelector('.modebar').getBoundingClientRect().width > 0", timeout=5000)
        return frame_page.evaluate(self.MODEBAR)

    def _assert_bottom_center_and_clear(self, m):
        assert abs((m["left"] + m["right"]) / 2 - m["w"] / 2) < 6                  # centered
        assert m["bottom"] > m["h"] - 20 and m["top"] > m["h"] * 0.85               # in the bottom band
        assert m["top"] >= m["labelsBottom"] - 1                                    # NOT on top of the axis labels

    def test_the_graphs_toolbar_in_the_window_is_at_the_bottom_center(self, page):
        pg, errors, _ = page
        self._open(pg, self.GRAPH_BTN)
        pg.frame_locator("#pageModalFrame").locator("body").wait_for(timeout=15000)
        pg.wait_for_function("document.getElementById('pageModalLoading').style.display === 'none'", timeout=15000)
        self._assert_bottom_center_and_clear(self._modebar(pg, pg.frames[-1]))
        assert errors == []

    GRAPH = f"{ORIGIN}/graph/?models=%7B%22observation%22%3A%5B%22temperature%22%5D%7D&lat=48.1&lon=-116.2&fixture=1"

    @pytest.mark.parametrize("extra,size", [("", (1000, 700)), ("&ha=true", (1000, 700)), ("&ha=true", (480, 300))])
    def test_every_graph_page_has_the_toolbar_at_the_bottom_center_clear_of_the_labels(self, page, extra, size):
        """The default everywhere (no URL option): the full layout and Home Assistant's compact one."""
        pg, _, _ = page
        g = pg.context.new_page()
        g.set_viewport_size({"width": size[0], "height": size[1]})
        g.goto(self.GRAPH + extra)
        self._assert_bottom_center_and_clear(self._modebar(g, g))
        g.close()

    def test_no_page_url_carries_a_toolbar_option(self, page):
        pg, _, _ = page
        self._open(pg, self.GRAPH_BTN)
        assert "modebar" not in self._frame_url(pg)
        pg.keyboard.press("Escape")
        self._open(pg, self.FORECAST_BTN)
        assert "modebar" not in self._frame_url(pg)
        pg.keyboard.press("Escape")
        pg.mouse.click(700, 450, button="right")
        with pg.context.expect_page() as popup:
            pg.click("#ctxSeeGraph")
        assert "modebar" not in popup.value.url
        popup.value.close()

    def test_the_right_click_menu_still_opens_a_new_tab(self, page):
        """Only the pin buttons use the modal; the context menu is unchanged."""
        pg, _, _ = page
        opened = self._new_pages(pg)
        pg.mouse.click(700, 450, button="right")
        with pg.context.expect_page() as popup:
            pg.click("#ctxSeeGraph")
        assert "/graph/" in popup.value.url and not self._is_open(pg)
        assert "title=" not in popup.value.url                                    # (a point on the map has no name)
        popup.value.close()
        assert len(opened) == 1

    def test_the_token_and_sample_data_flag_are_forwarded_to_the_page(self, page):
        pg, _, _ = page
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{QUERY}&token=TESTTOKEN&fixture=1")
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_timeout(2500)
        self._open(pg, self.FORECAST_BTN)
        from urllib.parse import urlparse, parse_qs
        q = parse_qs(urlparse(self._frame_url(pg)).query)
        assert q["token"] == ["TESTTOKEN"] and q["fixture"] == ["1"]


class TestGraphToolbarTooltips:
    """The toolbar's button tooltips used to open DOWNWARD, past the bottom edge: the page grew a
    scrollbar while you hovered a button and lost it when you left (a flicker). They open upward,
    and the page can't scroll at all."""

    GRAPH = f"{ORIGIN}/graph/?models=%7B%22observation%22%3A%5B%22temperature%22%5D%7D&lat=48.1&lon=-116.2&fixture=1"
    OVERFLOW = "() => { const d = document.documentElement; return {v: d.scrollHeight - d.clientHeight, h: d.scrollWidth - d.clientWidth} }"
    TIP = """(i) => { const b = document.querySelectorAll('.modebar-btn')[i]; const r = b.getBoundingClientRect()
        const a = getComputedStyle(b, '::after')
        const top = r.top + parseFloat(a.top)
        const h = parseFloat(a.height) + parseFloat(a.paddingTop) + parseFloat(a.paddingBottom)
        return {top, bottom: top + h, btnTop: r.top, label: a.content} }"""

    def _hover_every_button(self, pg, frame):
        frame.wait_for_function("typeof Plotly !== 'undefined' && !!document.querySelector('.js-plotly-plot .main-svg')", timeout=20000)
        pg.mouse.move(400, 300); pg.mouse.move(420, 320)
        frame.wait_for_function("!!document.querySelector('.modebar-btn') && document.querySelector('.modebar-btn').getBoundingClientRect().width > 0", timeout=5000)
        results = []
        n = frame.evaluate("document.querySelectorAll('.modebar-btn').length")
        assert n >= 6
        for i in range(n):
            box = frame.locator(".modebar-btn").nth(i).bounding_box()
            pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=3)
            worst = {"v": 0, "h": 0}
            for _ in range(5):                                                      # sample while the tooltip fades in
                pg.wait_for_timeout(60)
                o = frame.evaluate(self.OVERFLOW)
                worst = {"v": max(worst["v"], o["v"]), "h": max(worst["h"], o["h"])}
            results.append((worst, frame.evaluate(self.TIP, i)))
        return results

    def _check(self, results):
        for worst, tip in results:
            assert worst == {"v": 0, "h": 0}, (tip["label"], worst)                  # hovering never makes the page overflow
            assert tip["top"] >= 0, tip                                              # the tooltip is on the page...
            assert tip["bottom"] <= tip["btnTop"], tip                               # ...and above its button, not below it

    @pytest.mark.parametrize("extra,size", [("", (1000, 700)), ("&ha=true", (1000, 700)), ("&ha=true", (480, 300))])
    def test_hovering_any_toolbar_button_never_overflows_the_page(self, page, extra, size):
        pg, _, _ = page
        g = pg.context.new_page()
        g.set_viewport_size({"width": size[0], "height": size[1]})
        g.goto(self.GRAPH + extra)
        self._check(self._hover_every_button(g, g))
        g.close()

    def test_and_in_the_pop_up_window_where_it_was_seen(self, page):
        pg, errors, _ = page
        pg.locator('#pins span[title^="Open forecast graph"]').first.dispatch_event("click")
        pg.wait_for_selector("#pageModal.open", timeout=5000)
        pg.frame_locator("#pageModalFrame").locator("body").wait_for(timeout=15000)
        self._check(self._hover_every_button(pg, pg.frames[-1]))
        assert errors == []

    def test_the_graph_page_cannot_scroll_at_all(self, page):
        pg, _, _ = page
        g = pg.context.new_page()
        g.set_viewport_size({"width": 700, "height": 500})
        g.goto(self.GRAPH)
        g.wait_for_function("typeof Plotly !== 'undefined' && !!document.querySelector('.main-svg')", timeout=20000)
        assert g.evaluate("[getComputedStyle(document.documentElement).overflow, getComputedStyle(document.body).overflow]") == ["hidden", "hidden"]
        g.mouse.wheel(0, 600)
        g.wait_for_timeout(200)
        assert g.evaluate("[window.scrollX, window.scrollY]") == [0, 0]
        g.close()

    def test_the_tooltips_arrow_is_visible_and_points_down_at_the_button(self, page):
        pg, _, _ = page
        g = pg.context.new_page()
        g.set_viewport_size({"width": 1000, "height": 700})
        g.goto(self.GRAPH)
        g.wait_for_function("typeof Plotly !== 'undefined' && !!document.querySelector('.main-svg')", timeout=20000)
        g.mouse.move(400, 300); g.mouse.move(420, 320); g.wait_for_timeout(300)
        box = g.locator(".modebar-btn").nth(3).bounding_box()
        g.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=3)
        g.wait_for_timeout(300)
        arrow = g.evaluate("""() => { const c = getComputedStyle(document.querySelectorAll('.modebar-btn')[3], '::before')
            return {top: c.borderTopColor, bottom: c.borderBottomColor} }""")
        assert arrow["top"] == "rgb(105, 115, 138)" and arrow["bottom"] == "rgba(0, 0, 0, 0)"     # a downward-pointing triangle
        g.close()


class TestGraphNamespace:
    """`graph.<name>=<value>` on the map URL customizes every graph the map opens."""

    GRAPH_BTN = '#pins span[title^="Open forecast graph"]'
    FORECAST_BTN = '#pins span[title^="Open 7-day forecast"]'

    def _load(self, pg, extra):
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{QUERY}&{extra}")
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_timeout(2500)

    def _pin_graph_query(self, pg, nth=0):
        from urllib.parse import urlparse, parse_qs
        pg.locator(self.GRAPH_BTN).nth(nth).dispatch_event("click")
        pg.wait_for_selector("#pageModal.open", timeout=5000)
        src = pg.evaluate("document.getElementById('pageModalFrame').getAttribute('src')")
        pg.keyboard.press("Escape")
        return {k: v[0] for k, v in parse_qs(urlparse(src).query, keep_blank_values=True).items()}

    def _menu_graph_url(self, pg):
        pg.mouse.click(700, 450, button="right")
        with pg.context.expect_page() as popup:
            pg.click("#ctxSeeGraph")
        return popup.value

    def test_every_graph_setting_reaches_the_pins_graph(self, page):
        pg, errors, _ = page
        self._load(pg, "graph.titleSize=40&graph.titleX=120&graph.titleY=60&graph.dark_mode=false&graph.dt=900&graph.ha=true")
        q = self._pin_graph_query(pg)
        assert (q["titleSize"], q["titleX"], q["titleY"], q["dark_mode"], q["dt"], q["ha"]) == ("40", "120", "60", "false", "900", "true")
        assert errors == []

    def test_the_graph_page_really_applies_the_title_size_and_position(self, page):
        pg, _, _ = page
        self._load(pg, "graph.titleSize=40&graph.titleX=120&graph.titleY=60")
        pg.locator(self.GRAPH_BTN).first.dispatch_event("click")
        pg.wait_for_selector("#pageModal.open", timeout=5000)
        frame = pg.frame_locator("#pageModalFrame")
        frame.locator("#pageTitleText").wait_for(timeout=15000)
        css = frame.locator("#pageTitle").evaluate("e => [e.style.fontSize, e.style.left, e.style.top]")
        assert css == ["40px", "120px", "60px"]

    def test_the_right_click_graph_gets_them_too(self, page):
        pg, _, _ = page
        self._load(pg, "graph.titleSize=33&graph.dark_mode=false")
        g = self._menu_graph_url(pg)
        assert "titleSize=33" in g.url and "dark_mode=false" in g.url
        g.close()

    def test_the_map_decides_what_the_graph_is_of_and_who_may_see_it(self, page):
        pg, _, _ = page
        self._load(pg, "token=REAL&fixture=1&graph.lat=0&graph.lon=0&graph.models=%7B%7D&graph.token=evil&graph.fixture=0")
        import json
        q = self._pin_graph_query(pg)
        assert q["token"] == "REAL" and q["fixture"] == "1"
        assert q["lat"] != "0" and q["lon"] != "0" and json.loads(q["models"]) != {}
        for reserved in ("graph.lat", "graph.lon", "graph.models", "graph.token", "graph.fixture"):
            assert reserved not in q

    def test_a_pins_name_wins_over_the_global_title_which_names_the_rest(self, page):
        pg, _, _ = page
        self._load(pg, "graph.title=Global")
        assert self._pin_graph_query(pg, nth=3)["title"] == "Scotchman's"          # the pin's own name
        g = self._menu_graph_url(pg)                                                # a point on the map: no name
        assert "title=Global" in g.url
        g.close()

    def test_special_characters_survive_the_trip(self, page):
        pg, _, _ = page
        self._load(pg, "graph.title=A%20%26%20B%20%27q%27%20%3Cb%3E")
        g = self._menu_graph_url(pg)
        g.locator("#pageTitleText").wait_for(timeout=15000)
        assert g.locator("#pageTitleText").inner_text() == "A & B 'q' <b>"            # as text, not markup
        g.close()

    def test_empty_values_and_empty_names_are_skipped(self, page):
        pg, _, _ = page
        self._load(pg, "graph.titleSize=&graph.dt=&graph.=x&graph.titleX=5")
        q = self._pin_graph_query(pg)
        assert "titleSize" not in q and "dt" not in q and "" not in q and q["titleX"] == "5"

    def test_nothing_else_from_the_map_url_leaks_into_the_graph(self, page):
        pg, _, _ = page
        self._load(pg, "titleSize=99&graph=xyz&zoom=7&legendSize=0.5&graph.titleX=5")
        q = self._pin_graph_query(pg)
        assert q["titleX"] == "5"
        for stray in ("titleSize", "graph", "zoom", "legendSize", "pins", "width", "height", "pinSize"):
            assert stray not in q, stray
        assert set(q) == {"models", "lat", "lon", "title", "titleX"}          # exactly: what the map sets + what was asked for

    def test_the_forecast_page_is_not_affected(self, page):
        from urllib.parse import urlparse, parse_qs
        pg, _, _ = page
        self._load(pg, "graph.titleSize=40&graph.dark_mode=false")
        pg.locator(self.FORECAST_BTN).first.dispatch_event("click")
        pg.wait_for_selector("#pageModal.open", timeout=5000)
        q = parse_qs(urlparse(pg.evaluate("document.getElementById('pageModalFrame').getAttribute('src')")).query)
        assert not any(k in q for k in ("titleSize", "dark_mode", "graph.titleSize"))

    def test_the_settings_survive_switching_layers(self, page):
        pg, errors, _ = page
        self._load(pg, "graph.titleSize=40&graph.dark_mode=false")
        with pg.expect_navigation():
            pg.select_option("#modelSelect", "temperature")
        pg.wait_for_function("(() => { try { return !!window.WRLive } catch (e) { return false } })()", timeout=30000)
        q = pg.evaluate("Object.fromEntries(new URL(location.href).searchParams)")
        assert q["graph.titleSize"] == "40" and q["graph.dark_mode"] == "false"
        assert errors == []


class TestGraphScalesWithTheWindow:
    """Type, legend and margins follow the window's size, so a small window keeps its room for the data.
    (They used to be fixed: 24px type and 80/80/100/120 margins gave a 375x375 window 215x155px of data
    and a 320x240 one 160x20.)"""

    GRAPH = f"{ORIGIN}/graph/?models=%7B%22observation%22%3A%5B%22temperature%22%5D%7D&lat=48.1&lon=-116.2&fixture=1&title=Beehive%20Lake"
    METRICS = """() => { const l = document.getElementById('graph')._fullLayout
        const pill = document.getElementById('pageTitle').getBoundingClientRect()
        const mb = document.querySelector('.modebar')
        const ticks = [...document.querySelectorAll('.xtick text, .ytick text')]
        return {w: innerWidth, h: innerHeight, plot: [l._size.w, l._size.h], font: l.font.size, margin: {l: l._size.l, r: l._size.r, t: l._size.t, b: l._size.b},
                pillBottom: pill.bottom, pillTop: pill.top, tick: ticks.length ? parseFloat(getComputedStyle(ticks[0]).fontSize) : null,
                legend: (() => { const t = document.querySelector('.legendtext'); return t ? parseFloat(getComputedStyle(t).fontSize) : null })()} }"""

    def _open(self, pg, size, extra=""):
        g = pg.context.new_page()
        g.set_viewport_size({"width": size[0], "height": size[1]})
        g.goto(self.GRAPH + extra)
        g.wait_for_function("typeof Plotly !== 'undefined' && !!document.querySelector('.scatterlayer .trace') && !!document.querySelector('.xtick text')", timeout=20000)
        g.wait_for_timeout(300)
        return g

    # (window, compact?, min share of the width, min share of the height) the data area must get
    CASES = [((1100, 700), "", 0.85, 0.70), ((700, 500), "", 0.80, 0.65), ((375, 375), "", 0.75, 0.60),
             ((320, 240), "", 0.75, 0.45), ((480, 300), "&ha=true", 0.80, 0.45), ((376, 188), "&ha=true", 0.80, 0.50)]

    @pytest.mark.parametrize("size,extra,min_w,min_h", CASES)
    def test_the_data_gets_a_sensible_share_of_the_window(self, page, size, extra, min_w, min_h):
        pg, _, _ = page
        g = self._open(pg, size, extra)
        m = g.evaluate(self.METRICS)
        assert m["plot"][0] / size[0] >= min_w, m
        assert m["plot"][1] / size[1] >= min_h, m
        g.close()

    def test_type_follows_the_window_and_a_big_window_keeps_its_size(self, page):
        pg, _, _ = page
        fonts = {}
        for size in ((1100, 700), (700, 500), (375, 375), (320, 240)):
            g = self._open(pg, size)
            m = g.evaluate(self.METRICS)
            fonts[size] = m["font"]
            assert m["tick"] == m["font"] and m["legend"] == m["font"]           # axes AND legend actually use it
            g.close()
        assert fonts[(1100, 700)] == 24                                          # unchanged where it was fine
        assert fonts[(1100, 700)] > fonts[(700, 500)] > fonts[(375, 375)] > fonts[(320, 240)] >= 9

    def test_the_compact_layout_stays_compact(self, page):
        pg, _, _ = page
        for size in ((1000, 700), (480, 300), (376, 188)):
            g = self._open(pg, size, "&ha=true")
            assert 9 <= g.evaluate(self.METRICS)["font"] <= 12
            g.close()

    def test_resizing_the_window_refits_it(self, page):
        pg, _, _ = page
        g = self._open(pg, (1100, 700))
        big = g.evaluate(self.METRICS)
        g.set_viewport_size({"width": 375, "height": 375})
        g.wait_for_function("document.getElementById('graph')._fullLayout.font.size < 20", timeout=5000)
        small = g.evaluate(self.METRICS)
        assert small["font"] == 13 and small["margin"]["l"] < big["margin"]["l"] and small["margin"]["t"] < big["margin"]["t"]
        assert small["plot"][0] / 375 >= 0.75 and small["plot"][1] / 375 >= 0.60
        g.close()

    def test_the_highest_label_is_not_hidden_under_the_title(self, page):
        pg, _, _ = page
        g = self._open(pg, (375, 375))
        m = g.evaluate(self.METRICS)
        assert m["margin"]["t"] >= m["pillBottom"], m                            # the plot starts below the title pill
        g.close()

    def test_a_bigger_title_pushes_the_plot_down_but_never_past_a_third_of_the_window(self, page):
        pg, _, _ = page
        g = self._open(pg, (375, 375), "&titleSize=48")
        m = g.evaluate(self.METRICS)
        assert m["margin"]["t"] >= min(m["pillBottom"], 375 / 3) - 1 and m["margin"]["t"] <= 375 / 3 + 1
        g.close()

    def test_a_title_dragged_out_of_the_way_gives_the_room_back(self, page):
        pg, _, _ = page
        top = self._open(pg, (375, 375)).evaluate(self.METRICS)["margin"]["t"]
        g = self._open(pg, (375, 375), "&titleX=100&titleY=250")
        assert g.evaluate(self.METRICS)["margin"]["t"] < top
        g.close()

    def test_dragging_the_titles_resize_grip_refits_the_plot(self, page):
        pg, _, _ = page
        g = self._open(pg, (375, 375))
        before = g.evaluate(self.METRICS)
        box = g.locator("#pageTitleGrip").bounding_box()
        x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        g.mouse.move(x, y); g.mouse.down(); g.mouse.move(x + 30, y + 40, steps=6); g.mouse.up()
        g.wait_for_function(f"document.getElementById('graph')._fullLayout._size.t > {before['margin']['t']}", timeout=5000)
        after = g.evaluate(self.METRICS)
        assert after["pillBottom"] > before["pillBottom"] and after["margin"]["t"] >= after["pillBottom"]
        g.close()

    @pytest.mark.parametrize("size", [(375, 375), (320, 240), (700, 500)])
    def test_the_toolbar_is_one_row_clear_of_the_labels_where_there_is_room(self, page, size):
        pg, _, _ = page
        g = self._open(pg, size)
        g.mouse.move(size[0] / 2, size[1] / 2); g.mouse.move(size[0] / 2 + 5, size[1] / 2 + 5)
        g.wait_for_function("!!document.querySelector('.modebar') && document.querySelector('.modebar').getBoundingClientRect().width > 0", timeout=5000)
        r = g.evaluate("""() => { const m = document.querySelector('.modebar').getBoundingClientRect()
            const labels = [...document.querySelectorAll('.xtick text, .xtick tspan')].map(e => e.getBoundingClientRect().bottom)
            return {h: m.height, left: m.left, right: m.right, top: m.top, w: innerWidth, labels: Math.max(...labels)} }""")
        assert r["h"] <= 40 and r["left"] >= 0 and r["right"] <= r["w"]            # a single row, inside the window
        assert r["top"] >= r["labels"] - 1                                         # and not on top of the date labels
        g.close()

    def test_a_very_short_window_does_not_spend_a_band_on_the_toolbar(self, page):
        pg, _, _ = page
        short = self._open(pg, (376, 188), "&ha=true").evaluate(self.METRICS)
        taller = self._open(pg, (376, 260), "&ha=true").evaluate(self.METRICS)
        assert short["margin"]["b"] < taller["margin"]["b"] - 20                   # under 200px: no 34px band


class TestGraphReportsToTheMap:
    """Dragging or resizing a graph's title records `graph.titleX/titleY/titleSize` in the MAP's URL
    (the one a Home Assistant card uses), so the setting applies to every graph."""

    GRAPH_BTN = '#pins span[title^="Open forecast graph"]'

    def _load(self, pg, extra=""):
        pg.goto(f"{ORIGIN}/map/models/{MODEL}/?{QUERY}" + (f"&{extra}" if extra else ""))
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_timeout(2500)

    def _open_graph(self, pg, nth=0):
        pg.locator(self.GRAPH_BTN).nth(nth).dispatch_event("click")
        pg.wait_for_selector("#pageModal.open", timeout=5000)
        f = pg.frame_locator("#pageModalFrame")
        f.locator("#pageTitleText").wait_for(timeout=15000)
        pg.wait_for_function("document.getElementById('pageModalLoading').style.display === 'none'", timeout=15000)
        pg.wait_for_timeout(300)
        return f

    def _map_params(self, pg):
        return pg.evaluate("Object.fromEntries(new URL(location.href).searchParams)")

    def _graph_params(self, pg):
        return pg.evaluate("Object.fromEntries(new URL(document.getElementById('pageModalFrame').contentWindow.location.href).searchParams)")

    def _drag(self, pg, locator, dx, dy, at=(20, 10)):
        box = locator.bounding_box()
        x, y = box["x"] + at[0], box["y"] + at[1]
        pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + dx, y + dy, steps=8); pg.mouse.up()
        pg.wait_for_timeout(300)

    def _grip(self, f):
        return f.locator("#pageTitleGrip")

    def test_dragging_the_title_records_its_position_on_the_map(self, page):
        pg, errors, _ = page
        self._load(pg)
        f = self._open_graph(pg)
        assert "graph.titleX" not in self._map_params(pg)
        self._drag(pg, f.locator("#pageTitle"), 80, 60)
        g, m = self._graph_params(pg), self._map_params(pg)
        assert m["graph.titleX"] == g["titleX"] and m["graph.titleY"] == g["titleY"]       # the same numbers the graph saved
        assert int(m["graph.titleX"]) > 14 and int(m["graph.titleY"]) > 10                 # and it really moved
        assert errors == []

    def test_resizing_the_title_records_its_size_on_the_map(self, page):
        pg, _, _ = page
        self._load(pg)
        f = self._open_graph(pg)
        grip = self._grip(f).bounding_box()
        pg.mouse.move(grip["x"] + 5, grip["y"] + 5); pg.mouse.down(); pg.mouse.move(grip["x"] + 5, grip["y"] + 45, steps=6); pg.mouse.up()
        pg.wait_for_timeout(300)
        g, m = self._graph_params(pg), self._map_params(pg)
        assert m["graph.titleSize"] == g["titleSize"] and int(m["graph.titleSize"]) > 20
        assert "graph.titleX" not in m                                                    # only what changed

    def test_the_setting_then_applies_to_every_graph(self, page):
        pg, _, _ = page
        self._load(pg)
        f = self._open_graph(pg, nth=0)
        self._drag(pg, f.locator("#pageTitle"), 90, 70)
        recorded = {k: self._map_params(pg)[k] for k in ("graph.titleX", "graph.titleY")}
        pg.keyboard.press("Escape")
        self._open_graph(pg, nth=2)                                                       # a DIFFERENT pin
        g = self._graph_params(pg)
        assert (g["titleX"], g["titleY"]) == (recorded["graph.titleX"], recorded["graph.titleY"])
        assert g["title"] == "Stevens Lake"                                               # (its own name, though)

    def test_going_back_to_the_default_size_removes_the_setting(self, page):
        pg, _, _ = page
        self._load(pg, "graph.titleSize=30")
        f = self._open_graph(pg)
        assert self._graph_params(pg)["titleSize"] == "30"
        grip = self._grip(f).bounding_box()
        pg.mouse.move(grip["x"] + 5, grip["y"] + 5); pg.mouse.down(); pg.mouse.move(grip["x"] + 5, grip["y"] - 15, steps=6); pg.mouse.up()   # up 20px = -10px of type = 20 (the default)
        pg.wait_for_timeout(300)
        assert "titleSize" not in self._graph_params(pg)
        assert "graph.titleSize" not in self._map_params(pg)

    def test_editing_the_title_text_is_not_a_global_setting(self, page):
        pg, _, _ = page
        self._load(pg)
        f = self._open_graph(pg)
        f.locator("#pageTitle").click()
        pg.keyboard.type("Renamed"); pg.keyboard.press("Enter")
        pg.wait_for_timeout(300)
        assert self._graph_params(pg)["title"] == "Renamed"
        assert not any(k.startswith("graph.title") for k in self._map_params(pg))         # nothing about the title text on the map

    def test_a_graph_in_a_new_tab_reports_to_its_map_too(self, page):
        pg, _, _ = page
        self._load(pg)
        pg.mouse.click(700, 450, button="right")
        with pg.context.expect_page() as popup:
            pg.click("#ctxSeeGraph")
        g = popup.value
        g.wait_for_selector("#pageTitleText", timeout=15000)
        g.wait_for_timeout(500)
        box = g.locator("#pageTitle").bounding_box()
        g.mouse.move(box["x"] + 20, box["y"] + 10); g.mouse.down(); g.mouse.move(box["x"] + 120, box["y"] + 90, steps=8); g.mouse.up()
        g.wait_for_timeout(400)
        m = self._map_params(pg)
        assert int(m["graph.titleX"]) > 14 and "graph.titleY" in m
        g.close()

    def test_a_graph_with_no_map_around_it_just_works(self, page):
        pg, _, _ = page
        g = pg.context.new_page()
        errors = []
        g.on("pageerror", lambda e: errors.append(str(e)))
        g.goto(f"{ORIGIN}/graph/?models=%7B%22observation%22%3A%5B%22temperature%22%5D%7D&lat=48.1&lon=-116.2&fixture=1")
        g.wait_for_selector("#pageTitleText", timeout=15000)
        assert g.evaluate("[window.opener, window.parent === window]") == [None, True]
        box = g.locator("#pageTitle").bounding_box()
        g.mouse.move(box["x"] + 20, box["y"] + 10); g.mouse.down(); g.mouse.move(box["x"] + 90, box["y"] + 60, steps=6); g.mouse.up()
        g.wait_for_timeout(300)
        assert "titleX=" in g.url and errors == []
        g.close()

    def test_only_those_three_numeric_settings_are_ever_accepted(self, page):
        pg, errors, _ = page
        self._load(pg)
        pg.evaluate("""() => window.postMessage({type: 'wr-graph-settings', settings: {
            titleX: '12', titleY: '34.5', titleSize: 'abc', lat: '0', token: 'evil', title: 'x', models: '{}', 'graph.lat': '1', fixture: '0' }}, location.origin)""")
        pg.wait_for_timeout(200)
        m = self._map_params(pg)
        assert (m["graph.titleX"], m["graph.titleY"]) == ("12", "34.5")                   # the valid ones
        for bad in ("graph.titleSize", "graph.lat", "graph.token", "graph.title", "graph.models", "graph.fixture", "graph.graph.lat"):
            assert bad not in m, bad
        assert m["lat"] == "48.145506" and "token" not in m                                 # nothing outside the namespace was touched
        assert errors == []

    @pytest.mark.parametrize("message", [
        "null", "'text'", "{type: 'something-else', settings: {titleX: '5'}}", "{type: 'wr-graph-settings'}",
        "{type: 'wr-graph-settings', settings: 'titleX=5'}", "{type: 'wr-graph-settings', settings: {titleX: 5}}",
        "{type: 'wr-graph-settings', settings: {titleX: ''}}", "{type: 'wr-graph-settings', settings: {titleX: 'NaN-ish'}}"])
    def test_malformed_messages_are_ignored_without_errors(self, page, message):
        pg, errors, _ = page
        self._load(pg)
        pg.evaluate(f"() => window.postMessage({message}, location.origin)")
        pg.wait_for_timeout(200)
        assert not any(k.startswith("graph.") for k in self._map_params(pg))
        assert errors == []

    def test_a_message_from_another_origin_is_ignored(self, page):
        pg, errors, _ = page
        self._load(pg)
        pg.evaluate("""() => window.dispatchEvent(new MessageEvent('message', {origin: 'http://evil.example',
            data: {type: 'wr-graph-settings', settings: {titleX: '999'}}}))""")
        pg.wait_for_timeout(200)
        assert "graph.titleX" not in self._map_params(pg) and errors == []


class TestGraphDateAxis:
    """The date axis names the weekday, in a format that fits: in full where there is room, abbreviated
    as it tightens, never rotated or overlapping (Plotly rotates EVERY label if two collide)."""

    GRAPH = f"{ORIGIN}/graph/?models=%7B%22observation%22%3A%5B%22temperature%22%5D%7D&lat=48.1&lon=-116.2&fixture=1&title=Beehive%20Lake"
    TICKS = r"""() => { const gd = document.getElementById('graph'); const ax = gd._fullLayout.xaxis
        const texts = [...document.querySelectorAll('.xtick text')]
        return texts.map((t, i) => { const r = t.getBoundingClientRect(); const v = ax._vals.find(v => Math.abs(ax.l2p(v.x) + gd._fullLayout._size.l - (r.left + r.right) / 2) < 3) || null
            const spans = [...t.querySelectorAll('tspan')].map(s => s.textContent).filter(Boolean)
            return {lines: spans.length ? spans : [t.textContent], text: t.textContent, left: r.left, right: r.right,
                    rotated: /rotate\(/.test(t.getAttribute('transform') || ''), x: v ? v.x : null} }) }"""
    WEEKDAYS = {"Mon": "Monday", "Tue": "Tuesday", "Wed": "Wednesday", "Thu": "Thursday", "Fri": "Friday", "Sat": "Saturday", "Sun": "Sunday"}

    def _open(self, pg, size, extra=""):
        g = pg.context.new_page()
        g.errors = []
        g.on("pageerror", lambda e: g.errors.append(str(e)))
        g.set_viewport_size({"width": size[0], "height": size[1]})
        g.goto(self.GRAPH + extra)
        g.wait_for_function("typeof Plotly !== 'undefined' && !!document.querySelector('.scatterlayer .trace') && !!document.querySelector('.xtick text')", timeout=20000)
        g.wait_for_timeout(600)
        return g

    def _range(self, g, start, end):
        g.evaluate("(r) => Plotly.relayout('graph', {'xaxis.range': r})", [start, end])
        g.wait_for_timeout(800)

    def _ticks(self, g):
        return g.evaluate(self.TICKS)

    def _expected_weekday(self, g, x):
        return g.evaluate("(x) => new Date(x).toLocaleDateString('en-US', {weekday: 'short', timeZone: 'UTC'})", x)   # (the axis' internal value is local wall time)

    def _is_dated(self, tick):
        return bool(tick["lines"]) and any(w in tick["text"] for w in list(self.WEEKDAYS) + list(self.WEEKDAYS.values()))

    def _assert_clean(self, g, ticks):
        assert ticks and not any(t["rotated"] for t in ticks), [t["text"] for t in ticks]            # never rotated
        for a, b in zip(ticks, ticks[1:]):
            assert a["right"] <= b["left"] + 0.5, (a["text"], b["text"])                             # never overlapping
        assert g.errors == []

    def _assert_weekdays_are_right(self, g, ticks):
        dated = [t for t in ticks if self._is_dated(t)]
        assert dated
        for t in dated:
            wd = self._expected_weekday(g, t["x"])
            assert wd in t["text"] or self.WEEKDAYS[wd] in t["text"], (t["text"], wd)                 # the weekday is the REAL one

    @pytest.mark.parametrize("size", [(1100, 700), (700, 500), (375, 375), (320, 240)])
    def test_every_size_names_the_weekday_without_rotating_or_overlapping(self, page, size):
        pg, _, _ = page
        g = self._open(pg, size)
        ticks = self._ticks(g)
        self._assert_clean(g, ticks)
        self._assert_weekdays_are_right(g, ticks)
        assert self._is_dated(ticks[0]) or self._is_dated(ticks[1])                                   # the date is on the axis
        g.close()

    @pytest.mark.parametrize("size", [(1100, 700), (375, 375)])
    def test_a_long_forecast_still_names_the_weekday_and_the_month(self, page, size):
        pg, _, _ = page
        g = self._open(pg, size)
        self._range(g, "2026-12-01 00:00", "2026-12-12 00:00")                                         # eleven days
        ticks = self._ticks(g)
        self._assert_clean(g, ticks)
        self._assert_weekdays_are_right(g, ticks)
        assert all("Dec" in t["text"] for t in ticks) and not any("00:00" in t["text"] for t in ticks)  # daily ticks: a date, no clock time
        g.close()

    @pytest.mark.parametrize("size", [(1100, 700), (375, 375)])
    def test_the_weekday_is_right_across_a_month_and_a_year(self, page, size):
        pg, _, _ = page
        g = self._open(pg, size)
        self._range(g, "2026-12-29 00:00", "2027-01-05 00:00")
        ticks = self._ticks(g)
        self._assert_clean(g, ticks)
        self._assert_weekdays_are_right(g, ticks)
        assert any("Jan" in t["text"] for t in ticks) and any("Dec" in t["text"] for t in ticks)
        g.close()

    def test_zoomed_in_the_first_tick_carries_the_full_weekday_and_the_rest_are_bare_times(self, page):
        pg, _, _ = page
        g = self._open(pg, (1100, 700))
        self._range(g, "2026-12-01 10:00", "2026-12-01 16:00")
        ticks = self._ticks(g)
        self._assert_clean(g, ticks)
        assert "Tuesday, Dec 1" in ticks[0]["text"] and ticks[0]["lines"][0] == "10:00"
        assert all(len(t["lines"]) == 1 for t in ticks[1:])                                           # a bare "11:00", "12:00" ...
        g.close()

    def test_sub_day_ticks_show_the_date_where_the_day_changes(self, page):
        pg, _, _ = page
        g = self._open(pg, (1100, 700))
        self._range(g, "2026-12-01 20:00", "2026-12-02 06:00")                                         # across midnight
        ticks = self._ticks(g)
        self._assert_clean(g, ticks)
        dated = [t for t in ticks if self._is_dated(t)]
        assert len(dated) == 2 and "00:00" in dated[1]["text"] and "Wed" in dated[1]["text"]            # the first tick, and the new day
        g.close()

    def test_the_format_follows_the_window_when_it_is_resized(self, page):
        pg, _, _ = page
        g = self._open(pg, (1100, 700))
        wide = [t["text"] for t in self._ticks(g)]
        g.set_viewport_size({"width": 375, "height": 375})
        g.wait_for_function("(() => { const t = document.querySelectorAll('.xtick text'); return t.length > 0 && !/00:00/.test([...t].map(e => e.textContent).join()) })()", timeout=6000)
        ticks = self._ticks(g)
        self._assert_clean(g, ticks)
        self._assert_weekdays_are_right(g, ticks)
        assert [t["text"] for t in ticks] != wide
        g.close()

    def test_choosing_the_format_settles_instead_of_redrawing_forever(self, page):
        pg, _, _ = page
        g = self._open(pg, (700, 500))
        g.evaluate("window.__redraws = 0; document.getElementById('graph').on('plotly_afterplot', () => { window.__redraws++ })")
        g.wait_for_timeout(1500)
        assert g.evaluate("window.__redraws") == 0
        g.close()

    def test_the_hover_readout_and_the_data_are_untouched(self, page):
        pg, _, _ = page
        g = self._open(pg, (1100, 700))
        assert g.evaluate("document.getElementById('graph').data.length") == 1
        assert g.evaluate("document.getElementById('graph')._fullLayout.xaxis.hoverformat") in ("", None)
        g.close()
