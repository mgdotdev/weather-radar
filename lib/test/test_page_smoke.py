"""Real-browser smoke test of the map page (headless Chromium via Playwright).

`node --check` and string tests can't catch runtime errors in the page's script
(e.g. touching a not-yet-initialized `let` during startup, which once aborted
the whole load handler and broke the page). This loads the REAL page for a real
URL — pins, pin boxes, legend position — with only the API answered by stubs,
and fails on any uncaught page error. Skipped unless Playwright, its Chromium
and network access to the map library CDN are available.
"""
import json
import math
import os
import re
import time
from urllib.parse import urlparse, parse_qs

import pytest

pw = pytest.importorskip("playwright.sync_api")
pytest.importorskip("jinja2")
pytest.importorskip("fastapi")

from fixture_harness import serve_api, map_html, graph_html, forecast_html, location_html   # noqa: E402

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
            if path == "/location/":
                return route.fulfill(body=location_html(route.request.url), content_type="text/html; charset=utf-8")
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

    # Each pin box's text (the span under its name), every pin.
    PIN_TEXTS = """() => [...document.querySelectorAll('#pins > div')].filter(d => getComputedStyle(d).width === '190px')
        .map(d => [...d.querySelectorAll('span')].map(e => e.innerText).filter(t => t && t !== '\u00d7' && !/^\\p{Extended_Pictographic}/u.test(t)))"""
    COORDS = re.compile(r"-?\d+\.\d{4}, -?\d+\.\d{4}")

    def _pin_texts(self, pg):
        boxes = pg.evaluate(self.PIN_TEXTS)
        assert len(boxes) >= 2, boxes
        return ["\n".join(t) for t in boxes]

    def test_pins_show_their_coordinates_by_default(self, page):
        pg, errors, _ = page
        assert pg.is_checked("#showPinCoords")
        assert all(self.COORDS.search(t) for t in self._pin_texts(pg))
        assert errors == []

    def test_the_setting_hides_every_pins_coordinates_at_once_and_keeps_the_value(self, page):
        pg, errors, _ = page
        before = self._pin_texts(pg)
        pg.click("#tabSettings")
        pg.uncheck("#showPinCoords")
        pg.wait_for_function("(() => { const s = [...document.querySelectorAll('#pins span')].map(e => e.innerText).join(' ')"
                             "; return !/-?\\d+\\.\\d{4}, -?\\d+\\.\\d{4}/.test(s) })()", timeout=5000)
        after = self._pin_texts(pg)
        assert not any(self.COORDS.search(t) for t in after)
        for b, a in zip(before, after):                                     # the name and the value are still there
            assert a and b.startswith(a.split("\n")[0])
            assert re.search(r"\d", a)
        assert "pinCoords=0" in pg.url
        pg.check("#showPinCoords")
        pg.wait_for_function("(() => /-?\\d+\\.\\d{4}, -?\\d+\\.\\d{4}/.test([...document.querySelectorAll('#pins span')].map(e => e.innerText).join(' ')))()",
                             timeout=5000)
        assert all(self.COORDS.search(t) for t in self._pin_texts(pg))
        assert "pinCoords" not in pg.url                                     # on is the default: not written
        assert errors == []

    def test_a_url_with_the_setting_off_opens_with_no_coordinates(self, page):
        pg, errors, _ = page
        pg.goto(pg.url + "&pinCoords=0")
        pg.wait_for_function("document.querySelectorAll('#pins span').length > 0", timeout=30000)
        pg.wait_for_timeout(500)
        assert not pg.is_checked("#showPinCoords")
        assert not any(self.COORDS.search(t) for t in self._pin_texts(pg))
        assert errors == []

    def test_it_does_not_hide_the_cursor_boxs_coordinates(self, page):
        """(the setting is about the pins; the cursor box has its own)"""
        pg, errors, _ = page
        pg.click("#tabSettings"); pg.uncheck("#showPinCoords")
        pg.mouse.move(500, 500); pg.mouse.move(520, 505)
        pg.wait_for_timeout(300)
        assert self.COORDS.search(pg.inner_text("#cursorReadout"))
        assert errors == []

    def test_the_wrlive_hook_switches_it_in_place(self, page):
        pg, errors, _ = page
        pg.evaluate("window.WRLive.pinCoords(false)")
        assert not pg.is_checked("#showPinCoords") and "pinCoords=0" in pg.url
        assert not any(self.COORDS.search(t) for t in self._pin_texts(pg))
        pg.evaluate("window.WRLive.pinCoords(true)")
        assert pg.is_checked("#showPinCoords") and all(self.COORDS.search(t) for t in self._pin_texts(pg))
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


class TestFramesAreStoredCompactly:
    """A streamed frame is kept as the int16s it arrived as, not as an array of numbers: a large area at a fine step
    holds thousands of frames (a 275 x 412 km card at 5 minutes for 10 days is 2,881 frames x ~18,000 points x 4 for
    the wind), which as numbers filled a phone browser's memory. The values are decoded when a frame is read."""

    HANDLER_START = "            const handleRecord = (payload) => {"
    HANDLER_END = "            for (;;) {"

    @staticmethod
    def _source():
        import weather_radar.server.app as app
        return open(app.MAP_HTML, encoding="utf-8").read() if hasattr(app, "MAP_HTML") else app.map(MODEL, width=W, height=H, lat=LAT, lon=LON, dt=900)

    def _run(self, js_body):
        """Run the page's own record handler, frameVals and normalizeFrame (copied out verbatim) in Node."""
        import shutil, subprocess
        node = shutil.which("node")
        if not node:
            pytest.skip("node is not installed")
        html = self._source()
        grab = lambda a, b: html[html.index(a):html.index(b, html.index(a))]
        handler = grab(self.HANDLER_START, self.HANDLER_END)
        helpers = grab("      // A frame's values, as numbers (null where missing)", "      function normalizeFrame(data) {")
        normalize = grab("      function normalizeFrame(data) {", "      // Snap an epoch onto the frame grid.")
        prelude = """let kind = "observation", model = "temperature"
const store = new Map(); const apiClient = { put: (k, v) => store.set(k, v) }
const keyOf = (t) => "k" + t
let gen = 0, loadGeneration = 0, myToken = 0, fillToken = 0
let gridCoords = null, gridUom = "", gridN = 0, scale = 10, offset = 0, sentinel = -32768
const header = (coords, sc, off, sen) => handleRecord(new TextEncoder().encode(JSON.stringify({ type: "grid", uom: "mph", coords, scale: sc, offset: off, sentinel: sen })))
const frame = (epoch, ints) => { const p = new Uint8Array(8 + 2 * ints.length), dv = new DataView(p.buffer)
  dv.setUint32(4, epoch, false); ints.forEach((v, i) => dv.setInt16(8 + 2 * i, v, true)); handleRecord(p) }
"""
        r = subprocess.run([node, "-e", prelude + handler + helpers + normalize + js_body], capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr[-800:]
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_a_frame_is_kept_as_int16s(self):
        out = self._run("""header([[0, 0], [1, 1], [2, 2]], 10, 0, -32768); frame(1000, [123, -32768, -50])
const rec = store.get("k1000")
console.log(JSON.stringify({ isInt16: rec.raw instanceof Int16Array, raw: Array.from(rec.raw), hasVals: "vals" in rec }))""")
        assert out == {"isInt16": True, "raw": [123, -32768, -50], "hasVals": False}

    def test_reading_it_gives_the_same_values_as_before_with_missing_ones_dropped(self):
        out = self._run("""header([[0, 0], [1, 1], [2, 2], [3, 3]], 10, 5, -32768); frame(1000, [123, -32768, -50, 0])
const f = normalizeFrame(store.get("k1000"))
console.log(JSON.stringify(f.points.map(p => [p.lon, p.v])))""")
        assert out == [[0, 17.3], [2, 0.0], [3, 5.0]]                  # stored / scale + offset; the sentinel is missing

    def test_the_wind_reads_back_its_four_components(self):
        out = self._run("""kind = "vector"
const lat = [[0, 0], [1, 1]]
header([...lat, ...lat, ...lat, ...lat], 10, 0, -32768); frame(1000, [30, -40, 40, 30, 120, 150, 15, -32768])
const f = normalizeFrame(store.get("k1000"))
console.log(JSON.stringify({ speed: f.points.map(p => +p.v.toFixed(6)), gust: f.points.map(p => p.g),
                             u: f.vector.u.map(p => p.v), v: f.vector.v.map(p => p.v), spread: f.vector.spread }))""")
        assert out == {"speed": [5.0, 5.0], "gust": [12.0, 15.0], "u": [3.0, -4.0], "v": [4.0, 3.0], "spread": None}

    def test_a_frame_with_values_is_still_read_as_it_is(self):
        """(the empty-frame placeholders and anything else that stores `vals` directly)"""
        out = self._run("""const f = normalizeFrame({ coords: [[0, 0], [1, 1]], vals: [2.5, null], uom: "mph" })
console.log(JSON.stringify(f.points.map(p => p.v)))""")
        assert out == [2.5]

    def test_thousands_of_large_frames_fit_in_a_fraction_of_the_memory(self):
        """2,881 frames of 18,000 x 4 values: what the old arrays of numbers took 1.6+ GB for."""
        out = self._run("""kind = "vector"
const N = 18000, F = 2881, lat = []; for (let i = 0; i < N; i++) lat.push([i, i])
header([...lat, ...lat, ...lat, ...lat], 10, 0, -32768)
const ints = []; for (let i = 0; i < 4 * N; i++) ints.push((i * 7) % 300)
const before = process.memoryUsage(); for (let f = 0; f < F; f++) frame(1000 + 300 * f, ints)
const after = process.memoryUsage(), mb = (a, b, k) => (a[k] - b[k]) / 1048576
console.log(JSON.stringify({ mb: mb(after, before, "heapUsed") + mb(after, before, "arrayBuffers"), frames: store.size }))""")
        assert out["frames"] == 2881
        assert out["mb"] < 600, out                                   # 2 bytes a value: ~400 MB, not 1.6 GB and up


class TestForecastCoversTheWholeForecast:
    """The pin's daily forecast shows every day the data covers (as far as the graph and the map go: NBM's
    eleven days), not just the first seven."""

    HOURS = 264

    def _open(self, page, query="model=temperature&lat=48.1&lon=-116.4"):
        import time as _t
        pg, errors, _ = page
        t0 = int(_t.time()) // 3600 * 3600
        feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [-116.4, 48.1]},
                  "properties": {"time": t0 + h * 3600, "temperature": 30 + 10 * ((h % 24) / 24), "uom": "degF"}}
                 for h in range(self.HOURS + 1)]
        body = json.dumps({"type": "FeatureCollection", "features": [
            {**f, "properties": {**f["properties"], "time": __import__("datetime").datetime.fromtimestamp(
                f["properties"]["time"], __import__("datetime").timezone.utc).isoformat()}} for f in feats]})
        pg.context.route(re.compile(r".*/api/models/observation/params/temperature.*"),
                         lambda r: r.fulfill(body=body, content_type="application/json"))
        pg.goto(f"{ORIGIN}/forecast/?{query}", wait_until="load")
        pg.wait_for_selector("#cards .card", timeout=20000)
        return pg, errors

    def _days(self):
        """Local days an 11-day hourly series touches (as the page groups them)."""
        import datetime as _d, time as _t
        t0 = int(_t.time()) // 3600 * 3600
        return len({_d.datetime.fromtimestamp(t0 + h * 3600).date() for h in range(self.HOURS + 1)})

    def test_every_day_of_an_eleven_day_forecast_is_shown(self, page):
        pg, errors = self._open(page)
        n = pg.locator("#cards .card").count()
        assert n == self._days() and n >= 11, n
        assert errors == []

    def test_a_url_can_still_ask_for_fewer_days(self, page):
        pg, errors = self._open(page, "model=temperature&lat=48.1&lon=-116.4&days=5")
        assert pg.locator("#cards .card").count() == 5
        assert errors == []

    def test_the_pins_button_and_the_menu_open_the_location_page_not_the_forecast(self, page):
        pg, _, _ = page
        assert pg.query_selector("#ctxForecast") is None and pg.inner_text("#ctxLocation") == "Location overview"
        titles = pg.evaluate("[...document.querySelectorAll('#pins span[title]')].map(e => e.title)")
        graphs = titles.count("Open forecast graph for this point")
        assert graphs >= 2 and titles.count("Open the location overview for this point") == graphs     # one per pin box
        assert not any("daily forecast" in t or "7-day" in t for t in titles)


class TestLocationOverviewMenuEntry:
    def test_the_right_click_menu_opens_the_location_overview_for_the_spot_clicked(self, page):
        from urllib.parse import urlparse, parse_qs
        pg, errors, _ = page
        pg.mouse.click(700, 450, button="right")
        pg.wait_for_selector("#ctxLocation", state="visible", timeout=5000)
        with pg.context.expect_page() as opened:
            pg.click("#ctxLocation")
        tab = opened.value
        u = urlparse(tab.url)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        assert u.path == "/location/" and abs(float(q["lat"]) - LAT) < 2.5 and abs(float(q["lon"]) - LON) < 3.5
        assert pg.evaluate("getComputedStyle(document.getElementById('contextMenu')).display") == "none"       # the menu closed
        assert errors == []
        tab.close()


class TestLegendIsOnTop:
    """The legend is above everything drawn on the map (pins, their boxes, the cursor box), so nothing covers
    it; the menus, drawing tools and windows that are opened on purpose stay above the legend."""

    Z = """(id) => { const e = document.getElementById(id); return e ? parseInt(getComputedStyle(e).zIndex, 10) : null }"""

    def _z(self, pg, element_id):
        return pg.evaluate(self.Z, element_id)

    def _pin_box_centre(self, pg):
        """The centre of the first pin's info box (the box that holds its coordinates)."""
        return pg.evaluate("""() => {
          const span = [...document.querySelectorAll('#pins span')].find(e => /-?\\d+\\.\\d{4}, -?\\d+\\.\\d{4}/.test(e.innerText))
          const b = span.parentElement.getBoundingClientRect()
          return { x: (b.left + b.right) / 2, y: (b.top + b.bottom) / 2, w: b.width, h: b.height }
        }""")

    def test_a_pin_box_over_the_legend_is_hidden_behind_it(self, page):
        pg, errors, _ = page
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_function("document.querySelectorAll('#pins span').length > 0", timeout=30000)
        c = self._pin_box_centre(pg)
        # put the legend over the middle of a pin box, as if it had been dragged there
        pg.evaluate("([x, y]) => { const l = document.getElementById('legend'); l.style.left = (x - 60) + 'px'; l.style.top = (y - 30) + 'px' }",
                    [c["x"], c["y"]])
        pg.wait_for_timeout(200)
        inside = pg.evaluate("""([x, y]) => { const e = document.elementFromPoint(x, y); return !!(e && e.closest('#legend')) }""",
                             [c["x"], c["y"]])
        assert inside, "a pin box is drawn over the legend"
        assert errors == []

    def test_a_pin_marker_over_the_legend_is_hidden_behind_it(self, page):
        pg, errors, _ = page
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_function("document.querySelectorAll('#pins > div').length > 0", timeout=30000)
        p = pg.evaluate("""() => { const b = document.querySelector('#pins > div').getBoundingClientRect()
                                 return { x: (b.left + b.right) / 2, y: (b.top + b.bottom) / 2 } }""")
        pg.evaluate("([x, y]) => { const l = document.getElementById('legend'); l.style.left = (x - 60) + 'px'; l.style.top = (y - 30) + 'px' }",
                    [p["x"], p["y"]])
        pg.wait_for_timeout(200)
        assert pg.evaluate("""([x, y]) => { const e = document.elementFromPoint(x, y); return !!(e && e.closest('#legend')) }""",
                           [p["x"], p["y"]])
        assert errors == []

    def test_it_is_above_the_pins_their_connector_lines_and_the_cursor_box(self, page):
        pg, _, _ = page
        legend = self._z(pg, "legend")
        assert legend is not None
        assert legend > self._z(pg, "cursorReadout")
        assert legend > self._z(pg, "pinLines")
        assert pg.evaluate("""(z) => { const m = document.querySelector('#pins > div'); return parseInt(getComputedStyle(m).zIndex, 10) < z }""", legend)
        assert pg.evaluate("""(z) => { const span = [...document.querySelectorAll('#pins span')].find(e => /\\d+\\.\\d{4}/.test(e.innerText))
                              return parseInt(getComputedStyle(span.parentElement).zIndex, 10) < z }""", legend)

    def test_the_floating_scrub_bar_is_level_with_it(self, page):
        """It is the legend's own controls moved out, so the pins must not cover it either."""
        pg, _, _ = page
        assert self._z(pg, "scrubberFloatBar") == self._z(pg, "legend")
        assert self._z(pg, "scrubberFloatBar") > self._z(pg, "cursorReadout")

    @pytest.mark.parametrize("element_id", ["contextMenu", "drawRect", "drawHint", "addrSearchPanel", "pageModal", "spinner"])
    def test_what_is_opened_on_purpose_stays_above_it(self, page, element_id):
        pg, _, _ = page
        assert self._z(pg, element_id) > self._z(pg, "legend"), element_id

    def test_the_context_menu_opened_over_the_legend_is_not_covered_by_it(self, page):
        pg, errors, _ = page
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        b = pg.evaluate("""() => { const r = document.getElementById('legend').getBoundingClientRect()
                                 return { x: r.left + 30, y: r.top + 30 } }""")
        pg.evaluate("""([x, y]) => { const m = document.getElementById('contextMenu'); m.style.display = 'block'
                                    m.style.left = x + 'px'; m.style.top = y + 'px' }""", [b["x"], b["y"]])
        assert pg.evaluate("""([x, y]) => { const e = document.elementFromPoint(x + 8, y + 8); return !!(e && e.closest('#contextMenu')) }""",
                           [b["x"], b["y"]])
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
        # (the legend moves itself back on screen after the tab changes: wait for that, however busy the machine is)
        fits = """(h) => ["showAttribution", "lockLayout", "floatScrubber"].every(id => {
            const b = document.getElementById(id).getBoundingClientRect(); return b.top >= 0 && b.bottom <= h })"""
        try:
            pg.wait_for_function(fits, arg=bottom, timeout=10000)
        except Exception:
            pass                                                                       # (the assertions below say what is wrong)
        for el in ("showAttribution", "lockLayout", "floatScrubber"):                 # the LAST options in the panel
            box = pg.evaluate("(id) => { const b = document.getElementById(id).getBoundingClientRect(); return [b.top, b.bottom] }", el)
            assert 0 <= box[0] and box[1] <= bottom, (el, box, bottom)
        pg.click("#tabControls")
        try:
            pg.wait_for_function("(h) => document.getElementById('legend').getBoundingClientRect().bottom <= h", arg=bottom, timeout=10000)
        except Exception:
            pass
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
    LOCATION_BTN = '#pins span[title^="Open the location overview"]'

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

    def test_the_location_button_opens_a_modal_titled_with_the_pins_name(self, page):
        pg, errors, _ = page
        opened = self._new_pages(pg)
        self._open(pg, self.LOCATION_BTN)
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self._frame_url(pg)); q = parse_qs(u.query)
        assert u.path == "/location/" and q["name"][0] and self._label(pg) == f"Location — {q['name'][0]}"
        assert {"lat", "lon"} <= set(q) and "model" not in q
        frame = pg.frame_locator("#pageModalFrame")
        assert frame.locator("#title").inner_text(timeout=30000) == q["name"][0]     # (the page itself loads)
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

    def test_the_location_page_gets_the_pins_name(self, page):
        from urllib.parse import urlparse, parse_qs
        pg, _, _ = page
        self._open(pg, self.LOCATION_BTN, nth=3)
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
        self._open(pg, self.LOCATION_BTN)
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
        self._open(pg, self.LOCATION_BTN, nth=1)
        assert self._frame_url(pg) != first and "/location/" in self._frame_url(pg)
        assert self._label(pg).startswith("Location — ")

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
        self._open(pg, self.LOCATION_BTN)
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
        self._open(pg, self.LOCATION_BTN)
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
    LOCATION_BTN = '#pins span[title^="Open the location overview"]'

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

    def test_the_location_page_is_not_affected(self, page):
        from urllib.parse import urlparse, parse_qs
        pg, _, _ = page
        self._load(pg, "graph.titleSize=40&graph.dark_mode=false")
        pg.locator(self.LOCATION_BTN).first.dispatch_event("click")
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
        across = sorted(ticks, key=lambda t: t["left"])                  # (neighbours ON SCREEN: Plotly may reuse label elements out of order)
        for a, b in zip(across, across[1:]):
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
        # the readout names the moment in words ("Mon Dec 7, 8:22 PM"), whatever format the axis labels settle on
        assert g.evaluate("document.getElementById('graph')._fullLayout.xaxis.hoverformat") == "%a %b %-d, %-I:%M %p"
        g.close()


class TestWindArrows:
    """The wind layer: arrows that travel with the wind, at the wind's speed in the timeline's time."""

    MPS = 0.44704

    def _open(self, ctx, query="", dt=3600, speed=1, size=(1100, 750), model="wind"):
        for other in ctx.pages:                       # park every other page: a second animating map would starve this one of frames
            if other.url.startswith(ORIGIN):
                other.goto("about:blank")
        pg = ctx.new_page()
        pg._wind_test = True
        pg.errors = []
        pg.on("pageerror", lambda e: pg.errors.append(str(e)))
        pg.set_viewport_size({"width": size[0], "height": size[1]})
        pg.goto(f"{ORIGIN}/map/models/{model}/?lat={LAT}&lon={LON}&width={W}&height={H}&dt={dt}&speed={speed}&fixture=1{query}",
                wait_until="load", timeout=45000)
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_function("window.__wind && window.__wind().count > 20", timeout=30000)
        return pg

    def _pause(self, pg):
        _click(pg, "playPause")
        pg.wait_for_timeout(300)

    def _track(self, pg, ms=500):
        """Two snapshots of the arrows `ms` apart; the arrows alive (and not re-seeded) in both."""
        a = pg.evaluate("window.__wind()")
        pg.wait_for_timeout(ms)
        b = pg.evaluate("window.__wind()")
        before = {(x["id"], x["gen"]): x for x in a["arrows"]}                            # the SAME arrow: its slot and its seeding
        pairs = [(before[(x["id"], x["gen"])], x) for x in b["arrows"]
                 if (x["id"], x["gen"]) in before and x["age"] - before[(x["id"], x["gen"])]["age"] > 100
                 and not x["dying"] and not before[(x["id"], x["gen"])]["dying"]]           # (one fading out at the data's edge has stopped)
        return a, b, pairs

    # Each arrow across one animation frame, against a REFERENCE: its start position carried through the
    # same wind field (window.__windAt) in fine 5-second midpoint steps, for exactly the forecast time the
    # frame advanced it (its age difference x the arrows' rate). Where the arrow really ended up must
    # match where the air would have.
    FRAME_REF_JS = r"""() => new Promise(res => requestAnimationFrame(() => {
      const a = window.__wind()
      requestAnimationFrame(() => {
        const b = window.__wind(), before = new Map(a.arrows.map(x => [x.id + ':' + x.gen, x])), out = []
        const MPS = 0.44704, kLat = 1 / 110540, kLon = (lat) => 1 / (111320 * Math.cos(lat * Math.PI / 180))
        for (const x of b.arrows) {
          const o = before.get(x.id + ':' + x.gen)
          if (!o || o.dying || x.dying || !(x.age > o.age)) continue
          let T = (x.age - o.age) * a.rate, lon = o.lon, lat = o.lat, ok = true    // forecast seconds to cover
          while (T > 1e-9 && ok) {
            const h = Math.min(5, T)
            const w0 = window.__windAt(lon, lat); if (!w0) { ok = false; break }
            const mLat = lat + w0[1] * MPS * h / 2 * kLat, mLon = lon + w0[0] * MPS * h / 2 * kLon(lat)
            const w1 = window.__windAt(mLon, mLat); if (!w1) { ok = false; break }
            lat += w1[1] * MPS * h * kLat; lon += w1[0] * MPS * h * kLon(mLat); T -= h
          }
          if (ok) out.push({ start: [o.lon, o.lat], end: [x.lon, x.lat], ref: [lon, lat] })
        }
        res({ rate: a.rate, out })
      })
    }))"""

    def _metres(self, p, q):
        return ((q[0] - p[0]) * 111320 * math.cos(math.radians((p[1] + q[1]) / 2)), (q[1] - p[1]) * 110540)

    def _assert_moves_with_the_wind(self, pg, frames=6):
        """Returns the arrows' rate (forecast seconds per real ms) after checking every arrow's step."""
        checked, rate = [], None
        for _ in range(frames):
            r = pg.evaluate(self.FRAME_REF_JS)
            rate = r["rate"]
            for row in r["out"]:
                want = self._metres(row["start"], row["ref"]); got = self._metres(row["start"], row["end"])
                dist = math.hypot(*want)
                if dist < 20:                                                       # (calm arrows move too little to judge)
                    continue
                assert math.hypot(got[0] - want[0], got[1] - want[1]) < 0.02 * dist, row   # same distance AND direction, to 2%
                checked.append(math.hypot(*got) / dist)
            pg.wait_for_timeout(150)
        assert len(checked) >= 100, len(checked)
        assert sorted(checked)[len(checked) // 2] == pytest.approx(1.0, abs=0.005)
        return rate

    def _expected_move(self, p0, p1, rate):
        """Metres east/north an arrow should have moved: the wind it felt x the forecast time that passed.
        (`age` advances by exactly the real time the arrows were integrated over.)"""
        d_age = p1["age"] - p0["age"]
        u, v = (p0["u"] + p1["u"]) / 2, (p0["v"] + p1["v"]) / 2
        return u * self.MPS * rate * d_age, v * self.MPS * rate * d_age

    def _actual_move(self, p0, p1):
        import math
        return ((p1["lon"] - p0["lon"]) * 111320 * math.cos(math.radians((p0["lat"] + p1["lat"]) / 2)),
                (p1["lat"] - p0["lat"]) * 110540)

    @pytest.mark.parametrize("dt, speed", [(3600, 1), (900, 1), (1800, 2)])
    def test_arrows_move_at_the_winds_speed_in_forecast_time(self, page, dt, speed):
        pg0, _, _ = page
        pg = self._open(pg0.context, dt=dt, speed=speed)
        self._pause(pg)
        rate = self._assert_moves_with_the_wind(pg)
        assert rate == pytest.approx(dt * speed / 1000, rel=1e-6)                         # forecast seconds per real ms
        assert pg.errors == []
        pg.close()

    def test_a_faster_wind_carries_its_arrow_proportionally_faster(self, page):
        pg = self._open(page[0].context)
        self._pause(pg)
        d = pg.evaluate("window.__wind()")
        speeds = sorted(math.hypot(a["u"], a["v"]) for a in d["arrows"] if not a["dying"])
        assert speeds[-1] > 2 * max(speeds[0], 0.5)        # winds that differ a lot are on the map...
        self._assert_moves_with_the_wind(pg)                # ...and each arrow covers exactly its own air's path
        pg.close()

    def test_the_wind_from_the_west_moves_arrows_east_and_from_the_south_moves_them_north(self, page):
        pg = self._open(page[0].context)
        self._pause(pg)
        checked = 0
        for _ in range(6):                                  # single frames: metres of travel, so no turns in between
            a, b = pg.evaluate(self.FRAME_PAIR_JS)
            before = {(x["id"], x["gen"]): x for x in a["arrows"]}
            for x in b["arrows"]:
                o = before.get((x["id"], x["gen"]))
                if not o or o["dying"] or x["dying"] or not x["age"] > o["age"]:
                    continue
                ax, ay = self._actual_move(o, x)
                if abs(o["u"]) > 1:
                    assert (ax > 0) == (o["u"] > 0), (o, x)
                    checked += 1
                if abs(o["v"]) > 1:
                    assert (ay > 0) == (o["v"] > 0), (o, x)
                    checked += 1
            pg.wait_for_timeout(150)
        assert checked >= 100
        pg.close()

    def test_they_keep_flowing_while_paused_and_can_be_frozen(self, page):
        pg = self._open(page[0].context)
        self._pause(pg)
        _, _, flowing = self._track(pg, 900)
        assert any(abs(p1["lon"] - p0["lon"]) > 1e-4 or abs(p1["lat"] - p0["lat"]) > 1e-4 for p0, p1 in flowing)
        pg.close()
        pg = self._open(page[0].context, "&windPause=freeze")
        self._pause(pg)
        _, _, still = self._track(pg, 900)
        assert still and all(p0["lon"] == p1["lon"] and p0["lat"] == p1["lat"] for p0, p1 in still)
        pg.close()

    def test_a_reduced_motion_preference_keeps_the_arrows_still(self, page):
        ctx = page[0].context.browser.new_context(viewport={"width": 1100, "height": 750}, reduced_motion="reduce")
        import re as _re
        from urllib.parse import urlparse as _up
        def handle(route):
            if _re.fullmatch(r"/map/models/[^/]+/", _up(route.request.url).path):
                return route.fulfill(body=map_html(route.request.url), content_type="text/html; charset=utf-8")
            return serve_api(route)
        ctx.route(f"{ORIGIN}/**", handle)
        pg = self._open(ctx)
        self._pause(pg)
        a = pg.evaluate("window.__wind()")
        pg.wait_for_timeout(1200)
        b = pg.evaluate("window.__wind()")
        pos = lambda d: {(x["id"], x["gen"]): (x["lon"], x["lat"]) for x in d["arrows"]}
        assert a["count"] > 20 and pos(a) == {k: v for k, v in pos(b).items() if k in pos(a)}
        ctx.close()

    def test_the_field_blends_toward_the_next_frame_while_playing(self, page):
        pg = self._open(page[0].context)
        blends = [pg.evaluate("window.__wind().blend") for _ in range(1)]
        samples = []
        for _ in range(26):
            samples.append(pg.evaluate("window.__wind().blend"))
            pg.wait_for_timeout(100)
        assert min(samples) < 0.25 and max(samples) > 0.75                                # sweeps 0 -> 1 within a tick
        rises = [b - a for a, b in zip(samples, samples[1:]) if b >= a]
        assert len(rises) >= 15                                                            # smoothly, not in one jump
        pg.close()

    def test_arrows_steered_by_the_wind_stay_inside_the_data(self, page):
        pg = self._open(page[0].context)
        d = pg.evaluate("window.__wind()")
        half_lon = (W / 2) / (111.32 * __import__("math").cos(__import__("math").radians(LAT))) * 1.12
        half_lat = (H / 2) / 111.32 * 1.12
        steered = [a for a in d["arrows"] if not a["dying"]]                   # (one leaving the data carries on past it, fading)
        assert len(steered) > 20 and all(abs(a["lon"] - LON) <= half_lon and abs(a["lat"] - LAT) <= half_lat for a in steered)
        pg.close()

    def test_more_arrows_in_a_bigger_window_and_none_over_the_controls_layer(self, page):
        small = self._open(page[0].context, size=(500, 400))
        n_small = small.evaluate("window.__wind().count")
        small.close()
        big = self._open(page[0].context, size=(1100, 750))
        n_big = big.evaluate("window.__wind().count")
        assert 40 <= n_small < n_big <= 1400 and n_big > 3 * n_small
        z = big.evaluate("(() => { const c = document.getElementById('windCanvas'); const cs = getComputedStyle(c); return [cs.pointerEvents, c.parentElement.className] })()")
        assert z[0] == "none"                                                              # clicks reach the map and the pins
        big.close()

    # Each isolated, fully drawn arrow: its path (screen, tail first), its head size, and the alpha of
    # the canvas pixels around it. Isolated = no other arrow's path comes within `clear` px of it.
    ARROWS_JS = r"""(clear) => {
      const c = document.getElementById('windCanvas'), dpr = window.devicePixelRatio || 1
      const ctx = c.getContext('2d'), W = c.width / dpr, H = c.height / dpr
      const drawn = window.__wind({ paths: true }).arrows.filter(a => a.path && a.fade > 0.02)
      // (only around the ends that get measured: the tip, where the head is, and the tail)
      const ends = (a) => [a.path[0], a.path[a.path.length - 1]]
      const near = (a, o) => ends(a).some(p => o.path.some(q => Math.hypot(p[0] - q[0], p[1] - q[1]) < clear + a.head))
      const out = []
      for (const a of drawn) {
        if (a.dying || !(a.fade > 0.9) || a.path.length < 4) continue
        let arc = 0
        for (let i = 1; i < a.path.length; i++) arc += Math.hypot(a.path[i][0] - a.path[i - 1][0], a.path[i][1] - a.path[i - 1][1])
        if (arc < 0.9 * a.len) continue                                                  // (cut short at the data's edge)
        const xs = a.path.map(p => p[0]), ys = a.path.map(p => p[1])
        const x0 = Math.floor(Math.min(...xs) - 30), y0 = Math.floor(Math.min(...ys) - 30)
        const x1 = Math.ceil(Math.max(...xs) + 30), y1 = Math.ceil(Math.max(...ys) + 30)
        if (x0 < 0 || y0 < 0 || x1 > W || y1 > H) continue
        if (drawn.some(o => o !== a && near(a, o))) continue
        const img = ctx.getImageData(x0 * dpr, y0 * dpr, (x1 - x0) * dpr, (y1 - y0) * dpr)
        const ink = [], reach = a.head + 4
        const toPath = (px, py) => { let best = Infinity
          for (let i = 1; i < a.path.length; i++) { const p = a.path[i - 1], q = a.path[i]
            const dx = q[0] - p[0], dy = q[1] - p[1], L = dx * dx + dy * dy || 1
            const t = Math.max(0, Math.min(1, ((px - p[0]) * dx + (py - p[1]) * dy) / L))
            best = Math.min(best, Math.hypot(px - p[0] - t * dx, py - p[1] - t * dy)) }
          return best }
        for (let y = 0; y < img.height; y++) for (let x = 0; x < img.width; x++) {
          const al = img.data[(y * img.width + x) * 4 + 3]
          const px = x0 + (x + 0.5) / dpr, py = y0 + (y + 0.5) / dpr
          if (al >= 40 && toPath(px, py) <= reach) ink.push([px, py])
        }
        out.push({ path: a.path, head: a.head, len: a.len, ink })
      }
      return out
    }"""

    @staticmethod
    def _wing_extent(arrow, at_tip=True):
        """How far the ink spreads sideways from the arrow's line near one end: the head's wings at the
        tip; just the stroke at the tail."""
        path = arrow["path"]
        end, prev = (path[-1], path[-2]) if at_tip else (path[0], path[1])
        k = 2 if len(path) > 2 else 1
        back = path[-1 - k] if at_tip else path[k]
        dx, dy = end[0] - back[0], end[1] - back[1]
        L = math.hypot(dx, dy) or 1
        ux, uy = dx / L, dy / L
        reach = arrow["head"] * 1.1
        side = []
        for x, y in arrow["ink"]:
            along = (x - end[0]) * ux + (y - end[1]) * uy               # >0 beyond the end, <0 toward the body
            if -reach <= along <= 1:
                side.append(abs(-(x - end[0]) * uy + (y - end[1]) * ux))
        side.sort()
        return side[int(0.97 * (len(side) - 1))] if side else 0.0

    def _isolated(self, pg, clear=12, snapshots=1):
        """Isolated arrows, pooled over a few snapshots (arrows keep being re-seeded, even when frozen)."""
        out = []
        for i in range(snapshots):
            if i:
                pg.wait_for_timeout(2500)
            out += [a for a in pg.evaluate(self.ARROWS_JS, clear) if len(a["ink"]) > 30]
        return out

    def test_each_arrow_bends_along_the_wind_it_travels_in(self, page):
        # An arrow's body is the path it travelled (see the snake test), so it follows the wind of the time it
        # was made in: judge it against the wind now only for arrows seeded since the timeline was paused,
        # when the field no longer changes.
        pg = self._open(page[0].context, "&windPause=freeze")
        self._pause(pg)
        old = {(a["id"], a["gen"]) for a in pg.evaluate("window.__wind()")["arrows"]}
        pg.wait_for_function("""(old) => window.__wind().arrows.filter(a => a.drawn && !old.includes(a.id + ':' + a.gen)).length >= 120""",
                             arg=[f"{i}:{g}" for i, g in old], timeout=60000)
        pg.wait_for_timeout(300)
        d = pg.evaluate("window.__wind({paths: true})")
        d["arrows"] = [a for a in d["arrows"] if (a["id"], a["gen"]) not in old]
        checked = bent = 0
        for a in d["arrows"]:
            g = a["geo"]
            if not g or len(g) < 5 or a["dying"]:
                continue
            for (lon0, lat0), (lon1, lat1) in zip(g, g[1:]):
                mid = ((lon0 + lon1) / 2, (lat0 + lat1) / 2)
                w = pg.evaluate("([lo, la]) => window.__windAt(lo, la)", list(mid))
                if not w or math.hypot(*w) < 2:
                    continue
                east = (lon1 - lon0) * 111320 * math.cos(math.radians(mid[1])); north = (lat1 - lat0) * 110540
                diff = math.degrees(math.atan2(east, north) - math.atan2(w[0], w[1]))
                diff = (diff + 180) % 360 - 180
                assert abs(diff) < 8, (a["id"], diff)                      # each piece of the body runs WITH the wind there
                checked += 1
            a0 = math.atan2(g[1][0] - g[0][0], g[1][1] - g[0][1]); a1 = math.atan2(g[-1][0] - g[-2][0], g[-1][1] - g[-2][1])
            bent += abs((math.degrees(a1 - a0) + 180) % 360 - 180) > 3
            if checked > 400:
                break
        assert checked > 200
        assert bent >= 5                                                      # and some really do curve
        pg.close()

    # The head's screen track, sampled every animation frame for `ms`, then each arrow's drawn body.
    TRACKS_JS = r"""(ms) => new Promise(res => {
      const tracks = new Map(), t0 = performance.now()
      const tick = () => {
        const d = window.__wind()
        for (const a of d.arrows) {
          if (a.dying || !(a.fade > 0.3)) continue
          const k = a.id + ':' + a.gen, t = tracks.get(k) || tracks.set(k, []).get(k), q = t[t.length - 1]
          if (!q || Math.hypot(a.x - q[0], a.y - q[1]) > 0.4) t.push([a.x, a.y])
        }
        if (performance.now() - t0 < ms) return requestAnimationFrame(tick)
        const end = window.__wind({ paths: true })
        res({ tracks: [...tracks], arrows: end.arrows.filter(a => a.path && !a.dying).map(a => ({ key: a.id + ':' + a.gen, path: a.path, len: a.len })) })
      }
      requestAnimationFrame(tick)
    })"""

    @staticmethod
    def _off_the_track(track, path):
        """How far (px) the body's points, as far back as the head was watched, lie from the head's track.
        The body runs tail first, so walk it from the head. Returns the largest such gap, or None."""
        def seg_dist(q, a, b):
            dx, dy = b[0] - a[0], b[1] - a[1]
            n = dx * dx + dy * dy
            t = 0.0 if n == 0 else max(0.0, min(1.0, ((q[0] - a[0]) * dx + (q[1] - a[1]) * dy) / n))
            return math.hypot(q[0] - a[0] - t * dx, q[1] - a[1] - t * dy)
        watched = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(track, track[1:]))
        if watched < 12 or len(track) < 4:
            return None
        worst, arc = 0.0, 0.0
        for a, b in zip(reversed(path[1:]), reversed(path[:-1])):                    # from the head backward
            arc += math.hypot(b[0] - a[0], b[1] - a[1])
            if arc > 0.9 * watched:
                break
            worst = max(worst, min(seg_dist(b, track[i], track[i + 1]) for i in range(len(track) - 1)))
        return worst

    def test_the_body_stays_on_the_path_the_head_travelled(self, page):
        """Like a snake: when the wind turns, the head turns and the body stays on the way it came."""
        pg = self._open(page[0].context, "&windSpeed=0.1", dt=3600, speed=8)            # slow arrows in a changing wind
        r = pg.evaluate(self.TRACKS_JS, 7000)
        tracks = dict((k, t) for k, t in r["tracks"])
        gaps = []
        for a in r["arrows"]:
            g = self._off_the_track(tracks.get(a["key"], []), a["path"])
            if g is not None:
                gaps.append(g)
        assert len(gaps) >= 15, len(gaps)
        gaps.sort()
        assert gaps[len(gaps) * 9 // 10] < 2.5, gaps                                  # 9 in 10 within 2.5 px of the head's path
        pg.close()

    def test_the_arrows_are_never_more_opaque_than_seven_tenths(self, page):
        pg = self._open(page[0].context, "&windPause=freeze&windGusts=1")
        self._pause(pg)
        pg.wait_for_timeout(800)
        assert float(pg.evaluate("getComputedStyle(document.getElementById('windCanvas')).opacity")) == pytest.approx(0.7)
        d = pg.evaluate("window.__wind()")
        assert max(a["alpha"] for a in d["arrows"] if a["alpha"] is not None) > 0.9      # (arrows still reach full strength on the canvas)
        pg.close()

    def test_an_arrows_length_is_measured_along_its_curve(self, page):
        pg = self._open(page[0].context, "&windPause=freeze")
        self._pause(pg)
        pg.wait_for_timeout(800)
        d = pg.evaluate("window.__wind({paths: true})")
        arcs = [(sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(a["path"], a["path"][1:])), a["len"])
                for a in d["arrows"] if a["path"] and not a["dying"]]
        assert len(arcs) > 50
        assert all(arc <= length * 1.03 + 1 for arc, length in arcs)          # never longer than asked
        full = [arc / length for arc, length in arcs if arc > 0.9 * length]
        assert len(full) >= 0.8 * len(arcs)                                  # (shorter only where the data ends)
        assert all(32 <= length <= 80 for _, length in arcs)                 # the default 32..80 px
        pg.close()

    def test_the_head_is_at_the_tip(self, page):
        pg = self._open(page[0].context, "&windPause=freeze&windHead=1", size=(1400, 900))
        self._pause(pg)
        pg.wait_for_timeout(1200)
        rows = self._isolated(pg)
        assert len(rows) >= 4, len(rows)
        for a in rows:
            tip, tail = self._wing_extent(a, True), self._wing_extent(a, False)
            assert tip > tail + 0.25 * a["head"], (tip, tail, a["head"])       # the wings spread the ink at the tip only
        pg.close()

    @pytest.mark.parametrize("param, value", [("windLength", 2.0), ("windLength", 0.5), ("windHead", 2.0)])
    def test_the_length_and_head_settings_scale_what_is_drawn(self, page, param, value):
        base = self._open(page[0].context, "&windPause=freeze", size=(1400, 900))
        self._pause(base)
        base.wait_for_timeout(1200)
        b = base.evaluate("window.__wind({paths: true})")
        b_iso = self._isolated(base, snapshots=3) if param == "windHead" else []
        base.close()
        pg = self._open(page[0].context, f"&windPause=freeze&{param}={value}", size=(1400, 900))
        self._pause(pg)
        pg.wait_for_timeout(1200)
        d = pg.evaluate("window.__wind({paths: true})")
        med = lambda xs: sorted(xs)[len(xs) // 2]
        if param == "windLength":
            arc = lambda arrows: [sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(a["path"], a["path"][1:]))
                                  for a in arrows if a["path"] and not a["dying"]]
            assert med(arc(d["arrows"])) / med(arc(b["arrows"])) == pytest.approx(value, rel=0.15)
            assert med([a["head"] for a in d["arrows"] if a["head"]]) == pytest.approx(med([a["head"] for a in b["arrows"] if a["head"]]), rel=0.02)
        else:
            # each arrow's head is (6 px + a tenth of its speed's base length, at most 14 px) x the setting
            for a in d["arrows"]:
                if a["head"]:
                    assert a["head"] == pytest.approx(min(14.0, 6 + 0.1 * a["len"]) * value, rel=1e-6)
            for a in b["arrows"]:
                if a["head"]:
                    assert a["head"] == pytest.approx(min(14.0, 6 + 0.1 * a["len"]) * 0.5, rel=1e-6)      # (the default: 0.5x)
            iso = self._isolated(pg, snapshots=3)
            assert len(iso) >= 3 and len(b_iso) >= 3
            ratio = med([self._wing_extent(a) for a in iso]) / med([self._wing_extent(a) for a in b_iso])
            assert ratio > 1.5                                                # the drawn wings really are bigger
            assert med([a["len"] for a in d["arrows"] if a["len"]]) == pytest.approx(med([a["len"] for a in b["arrows"] if a["len"]]), rel=0.1)
        pg.close()

    def test_the_settings_are_in_the_settings_tab_on_the_wind_layer_only(self, page):
        pg = self._open(page[0].context)
        assert not pg.evaluate("""(id) => { let el = document.getElementById(id)
            for (; el && el.id !== 'panelSettings'; el = el.parentElement) if (getComputedStyle(el).display === 'none') return true
            return false }""", "windLengthUp")                  # shown on the wind layer
        assert pg.inner_text("#windLengthLabel") == "1.00×" and pg.inner_text("#windHeadLabel") == "0.50×"   # the defaults
        assert _url_param(pg, "windHead") is None
        _click(pg, "windLengthUp"); _click(pg, "windLengthUp")
        _click(pg, "windHeadUp", shift=True)
        assert _url_param(pg, "windLength") == "1.1" and _url_param(pg, "windHead") == "0.75"
        assert pg.inner_text("#windLengthLabel") == "1.10×" and pg.inner_text("#windHeadLabel") == "0.75×"
        _click(pg, "windHeadDown", shift=True)
        assert _url_param(pg, "windHead") is None                                                 # back to the default: unwritten
        pg.wait_for_timeout(400)
        lens = [a["len"] for a in pg.evaluate("window.__wind()")["arrows"] if a["len"]]
        assert lens and min(lens) >= 32 * 1.1 - 0.01 and max(lens) <= 80 * 1.1 + 0.01            # applied at once, no reload
        for _ in range(60):
            _click(pg, "windHeadDown")
        assert _url_param(pg, "windHead") == "0.25"                                               # clamped at the bottom
        _click(pg, "windLengthDown"); _click(pg, "windLengthDown")
        assert _url_param(pg, "windLength") is None                                               # back to 1: dropped from the URL
        url = pg.url
        pg.reload(wait_until="load", timeout=90000); pg.wait_for_function("window.__wind && window.__wind().count > 20", timeout=60000)
        assert pg.inner_text("#windHeadLabel") == "0.25×"                                         # kept across a reload
        pg.close()

    def test_at_1x_an_arrow_covers_its_airs_distance_in_forecast_time(self, page):
        """The user's own check: at 1x, an arrow in a 3 mph wind moves 3 miles between t=0 and t=3600 s
        on the timeline. The animation runs dt=3600 forecast seconds per 1000 ms tick here, so the arrows
        run 3.6 forecast seconds per real ms, and every arrow follows its own air's path at that rate."""
        pg = self._open(page[0].context, dt=3600, speed=1)
        self._pause(pg)
        rate = self._assert_moves_with_the_wind(pg)
        assert rate * 1000 == pytest.approx(3600)                                   # one tick (1000 ms) = one forecast hour
        miles = 3 * (rate * 1000) / 3600                                            # 3 mph over that hour
        assert miles == pytest.approx(3.0)
        pg.close()

    @pytest.mark.parametrize("mult, dt, speed", [(5, 900, 1), (0.2, 3600, 2), (20, 900, 5)])
    def test_the_multiplier_scales_that_distance_whatever_the_animation_does(self, page, mult, dt, speed):
        pg = self._open(page[0].context, f"&windSpeed={mult}", dt=dt, speed=speed)
        self._pause(pg)
        timeline = pg.evaluate("window.__wind().timelineRate")
        assert timeline == pytest.approx(dt * speed / 1000)
        rate = self._assert_moves_with_the_wind(pg) if mult * timeline >= 0.5 else pg.evaluate("window.__wind().rate")
        assert rate == pytest.approx(mult * timeline)                               # mult x the forecast clock's pace
        pg.close()

    def test_the_forecast_still_blends_at_the_animations_pace_whatever_the_multiplier(self, page):
        pg = self._open(page[0].context, "&windSpeed=0.01")
        samples = []
        for _ in range(26):
            samples.append(pg.evaluate("window.__wind().blend"))
            pg.wait_for_timeout(100)
        assert min(samples) < 0.25 and max(samples) > 0.75                         # still sweeps through each tick
        pg.close()

    def test_the_arrow_speed_setting(self, page):
        pg = self._open(page[0].context)
        assert pg.inner_text("#windSpeedLabel") == "1×" and _url_param(pg, "windSpeed") is None
        assert pg.query_selector("#windSpeedAuto") is None                          # (no separate "auto" any more)
        _click(pg, "windSpeedUp")
        assert (_url_param(pg, "windSpeed"), pg.inner_text("#windSpeedLabel")) == ("2", "2×")
        assert pg.evaluate("window.__wind().rate") == pytest.approx(2 * pg.evaluate("window.__wind().timelineRate"))   # at once
        _click(pg, "windSpeedDown")
        assert _url_param(pg, "windSpeed") is None and pg.inner_text("#windSpeedLabel") == "1×"   # 1x again: unwritten
        _click(pg, "windSpeedDown")
        assert (_url_param(pg, "windSpeed"), pg.inner_text("#windSpeedLabel")) == ("0.5", "0.5×")
        _click(pg, "windSpeedDown", shift=True)                                     # Shift: a factor of ten
        assert (_url_param(pg, "windSpeed"), pg.inner_text("#windSpeedLabel")) == ("0.05", "0.05×")
        for _ in range(10):
            _click(pg, "windSpeedDown")
        assert _url_param(pg, "windSpeed") == "0.01"                               # the floor
        for _ in range(10):
            _click(pg, "windSpeedUp", shift=True)
        assert (_url_param(pg, "windSpeed"), pg.inner_text("#windSpeedLabel")) == ("100", "100×")   # the ceiling
        pg.reload(wait_until="load", timeout=90000); pg.wait_for_function("window.__wind && window.__wind().count > 20", timeout=60000)
        assert pg.inner_text("#windSpeedLabel") == "100×"                          # kept across a reload
        pg.close()

    def test_at_a_fixed_multiplier_the_arrows_follow_the_animations_speed(self, page):
        pg = self._open(page[0].context, "&windSpeed=2")
        self._pause(pg)
        before = pg.evaluate("window.__wind().rate")
        _click(pg, "speedUp")                                                       # 1x -> 2x playback
        assert pg.evaluate("window.__wind().rate") == pytest.approx(2 * before)
        _click(pg, "dtDown")                                                        # 1 h -> 30 min per tick
        assert pg.evaluate("window.__wind().rate") == pytest.approx(before)
        pg.close()

    @pytest.mark.parametrize("value", ["0", "-5", "abc", ""])
    def test_a_bad_arrow_speed_in_the_url_means_1x(self, page, value):
        pg = self._open(page[0].context, f"&windSpeed={value}")
        assert pg.inner_text("#windSpeedLabel") == "1×"
        assert pg.evaluate("window.__wind().rate") == pytest.approx(pg.evaluate("window.__wind().timelineRate"))
        assert pg.errors == []
        pg.close()

    # ---- gusts ----------------------------------------------------------------------------------------

    def test_gusts_are_off_unless_asked_for(self, page):
        pg = self._open(page[0].context)
        d = pg.evaluate("window.__wind()")
        assert d["gustsShown"] is False and d["gustCount"] == 0
        assert pg.evaluate("document.getElementById('windGusts').checked") is False and _url_param(pg, "windGusts") is None
        pg.close()

    GUST_MARGIN_MPH = 10 * 1.150779                     # a real gust: 10 kt over the sustained wind

    def _chance(self, w, g, sd):
        """P(gust >= sustained + 10 kt) from NBM's gust (mean) and its ensemble spread, as a normal."""
        z = (math.hypot(*w) + self.GUST_MARGIN_MPH - g) / max(sd, 0.5)
        return 0.5 * (1 - math.erf(z / math.sqrt(2)))

    def test_each_arrows_chance_of_being_a_gust_comes_from_the_data_where_it_started(self, page):
        pg = self._open(page[0].context, "&windGusts=1")
        self._pause(pg)                                         # (the field holds still, so the start's data is still there)
        pg.wait_for_timeout(2000)                               # (a frame already on its way when pausing lands first)
        frame = pg.evaluate("window.__wind().frameT")
        before = pg.evaluate("() => { const d = window.__wind(); return d.arrows.concat(d.gusts).map(a => a.id + ':' + a.gen) }")
        # (wait for new arrows to have started since, as many as the check needs: how many come in a given time
        # depends on how many frames a busy machine draws)
        pg.wait_for_function("""(before) => { const old = new Set(before), d = window.__wind()
            return d.arrows.concat(d.gusts).filter(a => a.chance !== null && !old.has(a.id + ':' + a.gen)).length >= 60 }""",
                             arg=before, timeout=90000)
        assert pg.evaluate("window.__wind().frameT") == frame   # (the same frame all along)
        rows = pg.evaluate("""(before) => { const old = new Set(before), d = window.__wind()
            return d.arrows.concat(d.gusts).filter(a => a.chance !== null && !old.has(a.id + ':' + a.gen))
            .map(a => ({ kind: a.kind, chance: a.chance, w: window.__windAt(a.spawnLon, a.spawnLat),
                         g: window.__gustAt(a.spawnLon, a.spawnLat), sd: window.__gustSpreadAt(a.spawnLon, a.spawnLat) })) }""", before)
        checked = 0
        for r in rows:
            if not r["w"] or r["g"] is None or r["sd"] is None:
                continue
            assert r["chance"] == pytest.approx(self._chance(r["w"], r["g"], r["sd"]), abs=1e-6)
            checked += 1
        assert checked >= 30
        assert len({round(r["chance"], 2) for r in rows}) > 15                   # (a real range of odds, not one number)
        pg.close()

    def test_the_share_of_gust_arrows_matches_the_datas_chance(self, page):
        pg = self._open(page[0].context, "&windGusts=1")
        spawns = pg.evaluate("""() => new Promise(res => {
          const seen = new Set(), out = [], t0 = performance.now()
          const tick = () => {
            const d = window.__wind()
            for (const a of d.arrows.concat(d.gusts)) {
              const k = a.id + ':' + a.gen
              if (seen.has(k) || a.chance === null) continue
              seen.add(k); out.push([a.kind, a.chance])
            }
            if (performance.now() - t0 > 20000) return res(out)
            setTimeout(tick, 100)
          }
          tick() })""")
        assert len(spawns) >= 250, len(spawns)
        def check(group):
            share = sum(k == "gust" for k, _ in group) / len(group)
            mean = sum(c for _, c in group) / len(group)
            sigma = math.sqrt(sum(c * (1 - c) for _, c in group)) / len(group)    # (each arrow its own coin)
            assert abs(share - mean) <= 4 * sigma + 1e-9, (len(group), share, mean, sigma)
        check(spawns)                                                              # overall...
        for lo in (0.0, 0.25, 0.5, 0.75):                                          # ...and band by band
            band = [x for x in spawns if lo <= x[1] < lo + 0.25 or (lo == 0.75 and x[1] == 1.0)]
            if len(band) >= 30:
                check(band)
        pg.close()

    def test_with_gusts_off_every_arrow_is_a_wind_arrow(self, page):
        pg = self._open(page[0].context)
        pg.wait_for_timeout(3000)
        d = pg.evaluate("window.__wind()")
        assert d["gustCount"] == 0 and all(a["kind"] == "wind" and a["chance"] is None for a in d["arrows"])
        pg.close()

    def test_a_gust_arrow_goes_the_winds_way_at_the_gusts_speed(self, page):
        pg = self._open(page[0].context, "&windGusts=1")
        pg.wait_for_function("window.__wind().gustCount > 20", timeout=30000)
        self._pause(pg)
        rows = pg.evaluate("""() => window.__wind().gusts.filter(a => !a.dying).map(a => {
            const w = window.__windAt(a.lon, a.lat), g = window.__gustAt(a.lon, a.lat)
            return { u: a.u, v: a.v, w, g } })""")
        checked = 0
        for r in rows:
            if not r["w"] or r["g"] is None or math.hypot(*r["w"]) < 1:
                continue
            assert math.hypot(r["u"], r["v"]) == pytest.approx(r["g"], rel=1e-6, abs=1e-6)           # the gust's speed
            turn = math.degrees(math.atan2(r["u"], r["v"]) - math.atan2(*r["w"]))
            assert abs((turn + 180) % 360 - 180) < 1e-6                                              # the wind's direction
            checked += 1
        assert checked >= 50
        pg.close()

    # A gust arrow's reference path: through the same field, the wind's direction at the gust's speed.
    GUST_REF_JS = r"""() => new Promise(res => requestAnimationFrame(() => {
      const a = window.__wind()
      requestAnimationFrame(() => {
        const b = window.__wind(), before = new Map(a.gusts.map(x => [x.id + ':' + x.gen, x])), out = []
        const MPS = 0.44704, kLat = 1 / 110540, kLon = (lat) => 1 / (111320 * Math.cos(lat * Math.PI / 180))
        const vel = (lon, lat) => { const w = window.__windAt(lon, lat), g = window.__gustAt(lon, lat)
          if (!w || g === null) return null; const s = Math.hypot(w[0], w[1]); return s > 1e-6 ? [w[0] / s * g, w[1] / s * g] : [0, 0] }
        for (const x of b.gusts) {
          const o = before.get(x.id + ':' + x.gen)
          if (!o || o.dying || x.dying || !(x.age > o.age)) continue
          let T = (x.age - o.age) * a.rate, lon = o.lon, lat = o.lat, ok = true
          while (T > 1e-9 && ok) {
            const h = Math.min(5, T), w0 = vel(lon, lat); if (!w0) { ok = false; break }
            const mLat = lat + w0[1] * MPS * h / 2 * kLat, mLon = lon + w0[0] * MPS * h / 2 * kLon(lat)
            const w1 = vel(mLon, mLat); if (!w1) { ok = false; break }
            lat += w1[1] * MPS * h * kLat; lon += w1[0] * MPS * h * kLon(mLat); T -= h
          }
          if (ok) out.push({ start: [o.lon, o.lat], end: [x.lon, x.lat], ref: [lon, lat] })
        }
        res({ rate: a.rate, out })
      })
    }))"""

    def test_gust_arrows_travel_at_the_gusts_speed(self, page):
        pg = self._open(page[0].context, "&windGusts=1")
        pg.wait_for_function("window.__wind().gustCount > 20", timeout=30000)
        self._pause(pg)
        checked = []
        for _ in range(6):
            r = pg.evaluate(self.GUST_REF_JS)
            for row in r["out"]:
                want = self._metres(row["start"], row["ref"]); got = self._metres(row["start"], row["end"])
                dist = math.hypot(*want)
                if dist < 20:
                    continue
                assert math.hypot(got[0] - want[0], got[1] - want[1]) < 0.02 * dist, row
                checked.append(math.hypot(*got) / dist)
            pg.wait_for_timeout(150)
        assert len(checked) >= 100
        pg.close()

    def test_every_arrow_is_outlined_in_black(self, page):
        pg = self._open(page[0].context, "&windGusts=1&windPause=freeze", size=(1400, 900))
        pg.wait_for_function("window.__wind().gustCount > 20", timeout=30000)
        self._pause(pg)
        pg.wait_for_timeout(1500)
        res = pg.evaluate(r"""() => {
          const c = document.getElementById('windCanvas'), dpr = window.devicePixelRatio || 1, ctx = c.getContext('2d')
          const d = window.__wind({ paths: true })
          // the 7x7 pixels around a point on the line: its coloured core and its outline (the canvas holds
          // only the arrows, so nothing of the map gets in)
          const patch = (x, y) => { const p = ctx.getImageData(Math.round(x * dpr) - 3, Math.round(y * dpr) - 3, 7, 7).data, out = []
            for (let i = 0; i < 49; i++) out.push(Array.from(p.slice(i * 4, i * 4 + 4))); return out }
          const mids = (set) => set.filter(a => a.path && a.alpha > 0.95 && a.path.length > 4).map(a => {
            const i = Math.floor(a.path.length / 2), q = a.path[i], r = a.path[i + 1]   // (the curve runs through the midpoints)
            return patch((q[0] + r[0]) / 2, (q[1] + r[1]) / 2) })
          return { gust: mids(d.gusts), wind: mids(d.arrows) } }""")
        black = lambda px: px[3] > 200 and max(px[:3]) < 30
        blue = lambda px: px[3] > 200 and px[2] > px[0] + 30
        light = lambda px: px[3] > 200 and min(px[:3]) > 200
        for kind in ("gust", "wind"):
            pts = res[kind]
            assert len(pts) >= 15, (kind, len(pts))
            ok = sum(1 for pt in pts if any(map(black, pt)) and any(map(blue, pt)) and not any(map(light, pt)))
            assert ok >= 0.7 * len(pts), (kind, ok, len(pts))                     # a blue line outlined in black
        pg.close()

    def test_a_gust_arrow_is_at_least_as_dark_as_the_wind_where_it_is(self, page):
        pg = self._open(page[0].context, "&windGusts=1&windPause=freeze")
        pg.wait_for_function("window.__wind().gustCount > 20", timeout=30000)
        self._pause(pg)
        top = float(pg.inner_text("#legendMax"))
        rows = pg.evaluate("() => window.__wind().gusts.filter(a => a.rgb).map(a => ({ rgb: a.rgb, w: window.__windAt(a.lon, a.lat) }))")
        lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
        checked = darker = 0
        for r in rows:
            if not r["w"]:
                continue
            wind_colour = self._blues(min(math.hypot(*r["w"]) / top, 1.0))       # a wind arrow's colour there
            assert lum(r["rgb"]) <= lum(wind_colour) + 1.5, (r["rgb"], wind_colour)
            checked += 1; darker += lum(r["rgb"]) < lum(wind_colour) - 5
        assert checked >= 20 and darker >= 0.8 * checked, (checked, darker)      # (and clearly darker, mostly)
        pg.close()

    def test_the_gusts_setting_switches_them_on_and_off_smoothly(self, page):
        pg = self._open(page[0].context)
        self._pause(pg)                 # (playing, a loaded machine's software GPU can stall frames for seconds)
        # switch them on, and look at the gust arrows on the very first frame they exist
        first = pg.evaluate("""() => new Promise(res => {
          const c = document.getElementById('windGusts'); c.checked = true; c.dispatchEvent(new Event('change', {bubbles: true}))
          const t0 = performance.now()
          const look = () => { const g = window.__wind().gusts
            if (g.length || performance.now() - t0 > 10000) res(g); else requestAnimationFrame(look) }   // (gives up after 10 s)
          requestAnimationFrame(look) })""")
        assert _url_param(pg, "windGusts") == "1"
        assert len(first) >= 1                                                      # (they appear as arrows start afresh)
        assert all(a["fadeIn"] <= 100 / 300 + 1e-9 for a in first), max(a["fadeIn"] for a in first)   # from nothing: one frame's step at most
        pg.wait_for_timeout(2500)
        assert any(a["fadeIn"] >= 1 for a in pg.evaluate("window.__wind().gusts"))
        off_at = pg.evaluate("""() => { const c = document.getElementById('windGusts'); c.checked = false
            c.dispatchEvent(new Event('change', {bubbles: true})); return window.__wind().clock }""")
        assert _url_param(pg, "windGusts") is None
        pg.wait_for_function(f"window.__wind().clock > {off_at}", timeout=30000)                   # (a frame has run)
        going = pg.evaluate("window.__wind().gusts")
        assert going and all(a["fadingOut"] for a in going)                                          # they fade away...
        # ...and are gone within 2.5 s of the ARROWS' time (a fade takes at most 1.8 s), however slowly the
        # browser happens to be producing frames
        pg.wait_for_function(f"window.__wind().gustCount === 0 || window.__wind().clock - {off_at} > 2500", timeout=90000)
        left = pg.evaluate("window.__wind()")
        assert left["gustCount"] == 0, (left["clock"] - off_at, [(a["fadeOut"], a["dying"]) for a in left["gusts"][:5]])
        assert pg.evaluate("window.__wind().count") > 20                                            # the wind arrows stay
        pg.close()

    def test_the_cursor_box_shows_the_wind_and_the_gusts(self, page):
        pg = self._open(page[0].context, "&windPause=freeze")
        pg.mouse.move(600, 400); pg.wait_for_timeout(400)
        text = pg.inner_text("#cursorReadout")
        assert re.search(r"Wind: \d+mph (?:N|NNE|NE|ENE|E|ESE|SE|SSE|S|SSW|SW|WSW|W|WNW|NW|NNW)\nGusts: \d+mph \(\d+%\)", text), text
        w, g = (int(x) for x in re.findall(r"(\d+)mph", text)[:2])
        assert g >= w                                                                                # (gusts outpace the wind)
        pg.close()

    def test_a_pin_shows_the_wind_the_gust_and_the_chance_of_a_real_gust_there(self, page):
        pg = self._open(page[0].context, "&windPause=freeze&pins=48.1%2C-116.4%2CHome%3B47.8%2C-116.0%2CLake")
        self._pause(pg)
        pg.wait_for_timeout(800)
        checked = 0
        for lat, lon in ((48.1, -116.4), (47.8, -116.0)):
            where = f"{lat:.4f}, {lon:.4f}"                                                       # (each box shows its pin's coordinates)
            text = pg.evaluate("(w) => [...document.querySelectorAll('#pins span')].map(e => e.innerText).find(t => t.includes(w))", where)
            m = re.search(r"Wind: (\d+)mph (?:N|NNE|NE|ENE|E|ESE|SE|SSE|S|SSW|SW|WSW|W|WNW|NW|NNW)\nGusts: (\d+)mph \((\d+)%\)", text)
            assert m, text
            pt = pg.evaluate("([lo, la]) => window.__readoutPoint(lo, la)", [lon, lat])              # the data the pin reads
            assert int(m.group(1)) == round(pt["v"]) and int(m.group(2)) == round(pt["g"])
            z = (pt["v"] + 10 * 1.150779 - pt["g"]) / max(pt["sd"], 0.5)
            assert int(m.group(3)) == round(100 * 0.5 * (1 - math.erf(z / math.sqrt(2))))           # P(gust >= wind + 10 kt)
            checked += 1
        assert checked == 2
        pg.close()

    def test_off_the_wind_layer_pins_read_as_before(self, page):
        pg = page[0]
        text = pg.inner_text("#pins")                       # (the shared page is on air quality)
        assert "Wind:" not in text and "Gusts:" not in text and re.search(r"Air Quality \(PM2\.5\): \d", text), text

    BLUES = [(0.0, (158, 202, 225)), (0.25, (107, 174, 214)), (0.5, (66, 146, 198)), (0.75, (33, 113, 181)), (1.0, (8, 48, 107))]

    def _blues(self, t):
        t = max(0.0, min(1.0, t))
        for (p0, c0), (p1, c1) in zip(self.BLUES, self.BLUES[1:]):
            if p0 <= t <= p1:
                f = (t - p0) / (p1 - p0)
                return tuple(int(a + (b - a) * f) for a, b in zip(c0, c1))

    def test_arrows_are_coloured_on_the_snowfall_blues_by_speed(self, page):
        import weather_radar.server.app as app
        assert [tuple(int(x) for x in re.findall(r"\d+", c)) for c in app._RAMP_BLUES[1::2]] == [c for _, c in self.BLUES]
        pg = self._open(page[0].context, "&windPause=freeze")
        self._pause(pg)
        top = float(pg.inner_text("#legendMax"))
        arrows = [a for a in pg.evaluate("window.__wind()")["arrows"] if a["rgb"]]
        assert len(arrows) > 50
        for a in arrows:
            want = self._blues(math.hypot(a["u"], a["v"]) / top)
            assert all(abs(x - y) <= 1 for x, y in zip(a["rgb"], want)), (a["rgb"], want)
        pg.close()

    def test_gust_arrows_use_the_winds_colour_scale_topping_out_at_its_maximum(self, page):
        pg = self._open(page[0].context, "&windGusts=1&windPause=freeze")
        pg.wait_for_function("window.__wind().gustCount > 20", timeout=30000)
        self._pause(pg)
        top = float(pg.inner_text("#legendMax"))                                   # (the WIND's maximum)
        gusts = [a for a in pg.evaluate("window.__wind()")["gusts"] if a["rgb"]]
        assert len(gusts) > 20
        over = under = 0
        for a in gusts:
            speed = math.hypot(a["u"], a["v"])
            want = self._blues(min(speed / top, 1.0))                              # faster than the top: the top colour
            assert all(abs(x - y) <= 1 for x, y in zip(a["rgb"], want)), (speed, a["rgb"], want)
            over += speed > top; under += speed < top
        assert over >= 1 and under >= 1, (over, under)                             # (both cases were on the map)
        assert float(pg.inner_text("#legendMax")) == top                           # the scale stays the wind's
        pg.close()

    def test_near_calm_arrows_are_all_but_invisible(self, page):
        pg = self._open(page[0].context, "&windPause=freeze")
        self._pause(pg)
        top = float(pg.inner_text("#legendMax"))
        rows = []
        for _ in range(4):                                                     # a few snapshots, for arrows at many speeds
            rows += [a for a in pg.evaluate("window.__wind()")["arrows"] if a["alpha"] is not None and not a["dying"]]
            pg.wait_for_timeout(1500)
        for a in rows:
            speed = math.hypot(a["u"], a["v"])
            calm = self._ease(speed / top / 0.25)
            assert a["alpha"] == pytest.approx(a["fade"] * calm, abs=1e-9)    # strength = its fade x how windy it is
            if speed < 0.02 * top:
                assert a["alpha"] < 0.01                                       # still air: invisible
            if speed >= 0.25 * top:
                assert a["alpha"] == pytest.approx(a["fade"], abs=1e-9)        # a real wind: unaffected
        speeds = sorted(math.hypot(a["u"], a["v"]) / top for a in rows)
        assert speeds[0] < 0.25 < speeds[-1]                                   # (both kinds were seen)
        e = self._ease
        assert e(0.02 / 0.25) < 0.01 and e(0.1 / 0.25) < 0.4 and e(1.0) == 1.0  # ~0 at 2% of the scale, full from 25%
        pg.close()

    SECTIONS_JS = r"""() => [...document.querySelectorAll('#panelSettings .setSection')].map(sec => ({
        id: sec.id, title: sec.querySelector('.setHead').textContent.trim(), shown: getComputedStyle(sec).display !== 'none',
        controls: [...sec.querySelectorAll('button[id], input[id]')].map(e => e.id) }))"""

    def test_settings_for_every_layer_come_first_then_the_layers_own(self, page):
        pg = self._open(page[0].context)
        secs = pg.evaluate(self.SECTIONS_JS)
        assert [x["id"] for x in secs] == ["globalSettings", "windSettings"]
        every, wind = secs
        assert every["title"] == "All layers" and every["shown"]
        for c in ("speedUp", "speedDown", "dtUp", "dtDown", "pinSizeUp", "legendSizeUp", "showAreaBox", "showCursorBox",
                  "floatScrubber", "showScaleBar", "showAttribution", "lockLayout"):
            assert c in every["controls"], c
        assert wind["title"] == "Wind Vectors" and wind["shown"]                     # under the layer's own name
        assert set(wind["controls"]) == {"windLengthUp", "windLengthDown", "windHeadUp", "windHeadDown", "windSpeedUp", "windSpeedDown",
                                         "windGusts"}
        assert not any(c.startswith("wind") for c in every["controls"])             # no arrow settings among the global ones
        pg.close()

    def test_a_layer_without_settings_of_its_own_shows_only_the_global_ones_and_the_wind_section_returns_with_wind(self, page):
        import weather_radar.server.app as app
        ctx = page[0].context
        def config(route):
            m = re.search(r"/map/models/([^/]+)/config", route.request.url).group(1)
            route.fulfill(body=json.dumps(app.map_model_config(m)), content_type="application/json")
        ctx.route(re.compile(r".*/map/models/[^/]+/config.*"), config)
        for other in ctx.pages:
            if other.url.startswith(ORIGIN):
                other.goto("about:blank")
        pg = ctx.new_page()
        pg.goto(f"{ORIGIN}/map/models/temperature/?lat={LAT}&lon={LON}&width={W}&height={H}&fixture=1", wait_until="load", timeout=45000)
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        shown = lambda: {x["id"]: x["shown"] for x in pg.evaluate(self.SECTIONS_JS)}
        assert shown() == {"globalSettings": True, "windSettings": False}
        pg.select_option("#modelSelect", "wind")
        pg.wait_for_function("window.__wind().running", timeout=60000)
        assert shown() == {"globalSettings": True, "windSettings": True}
        assert pg.evaluate(self.SECTIONS_JS)[1]["title"] == "Wind Vectors"
        pg.select_option("#modelSelect", "air-quality-pm25")
        pg.wait_for_function("document.getElementById('legendUnits').textContent === '(AQI)'", timeout=60000)
        assert shown() == {"globalSettings": True, "windSettings": False}
        pg.close()

    def test_the_settings_are_hidden_on_other_layers_and_kept_through_a_switch(self, page):
        import weather_radar.server.app as app
        ctx = page[0].context
        def config(route):
            m = re.search(r"/map/models/([^/]+)/config", route.request.url).group(1)
            route.fulfill(body=json.dumps(app.map_model_config(m)), content_type="application/json")
        ctx.route(re.compile(r".*/map/models/[^/]+/config.*"), config)
        for other in ctx.pages:
            if other.url.startswith(ORIGIN):
                other.goto("about:blank")
        pg = ctx.new_page()
        pg.goto(f"{ORIGIN}/map/models/temperature/?lat={LAT}&lon={LON}&width={W}&height={H}&fixture=1&windLength=1.5",
                wait_until="load", timeout=45000)
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        hidden = """(id) => { let el = document.getElementById(id)
            for (; el && el.id !== 'panelSettings'; el = el.parentElement) if (getComputedStyle(el).display === 'none') return true
            return false }"""                                                                  # (hidden by its section, not by the tab)
        assert all(pg.evaluate(hidden, i) for i in ("windLengthUp", "windLengthLabel", "windHeadDown"))
        pg.select_option("#modelSelect", "wind")
        pg.wait_for_function("window.__wind().running && window.__wind().count > 20", timeout=60000)
        assert not pg.evaluate(hidden, "windLengthUp") and pg.inner_text("#windLengthLabel") == "1.50×"
        assert _url_param(pg, "windLength") == "1.5"
        pg.select_option("#modelSelect", "temperature")
        pg.wait_for_function("document.getElementById('legendUnits').textContent === '(degF)'", timeout=60000)
        assert pg.evaluate(hidden, "windHeadUp") and _url_param(pg, "windLength") == "1.5"   # hidden again, the setting kept
        pg.close()

    @staticmethod
    def _ease(x):                                              # what the page uses: smootherstep
        x = max(0.0, min(1.0, x))
        return x * x * x * (x * (x * 6 - 15) + 10)

    def test_the_fade_curve_starts_and_ends_without_a_jump(self):
        e, h = self._ease, 1e-4
        assert (e(0), e(0.5), e(1)) == (0.0, 0.5, 1.0)
        xs = [i / 1000 for i in range(1001)]
        assert all(e(b) >= e(a) for a, b in zip(xs, xs[1:]))                     # only ever rises
        assert (e(h) - e(0)) / h < 1e-6 and (e(1) - e(1 - h)) / h < 1e-6        # flat at both ends: no jump in how fast it changes
        assert max((e(b) - e(a)) / (b - a) for a, b in zip(xs, xs[1:])) <= 1.875 + 1e-9

    def test_every_arrows_strength_is_the_curve_of_its_fade_levels(self, page):
        pg = self._open(page[0].context)
        self._pause(pg)
        seen = {"in": 0, "full": 0, "out": 0}
        for _ in range(6):
            for a in pg.evaluate("window.__wind()")["arrows"]:
                if a["fade"] is None:
                    continue
                assert a["fade"] == pytest.approx(self._ease(min(a["fadeIn"], a["fadeOut"])), abs=1e-9)
                seen["out" if a["fadingOut"] else "in" if a["fadeIn"] < 1 else "full"] += 1
            pg.wait_for_timeout(700)
        assert min(seen.values()) >= 5, seen                                          # arrows at every stage
        pg.close()

    # Two snapshots on consecutive animation frames, for the fade rule's frame-by-frame check.
    FRAME_PAIR_JS = """() => new Promise(res => requestAnimationFrame(() => {
        const a = window.__wind(); requestAnimationFrame(() => res([a, window.__wind()])) }))"""

    @pytest.mark.parametrize("query, needs", [("", "distance"), ("&windSpeed=5", "cap")])
    def test_each_frame_fades_an_arrow_by_the_fraction_of_its_length_it_moved(self, page, query, needs):
        """The rule, exactly: per frame a fade advances by (px moved / arrow length), but by at least
        (ms / 1800) and at most (ms / 300). At 5x many arrows are fast enough to meet the 300 ms limit."""
        pg = self._open(page[0].context, query)
        self._pause(pg)
        checked = {"in": 0, "out": 0, "floor": 0, "cap": 0, "distance": 0}
        for _ in range(12):
            a, b = pg.evaluate(self.FRAME_PAIR_JS)
            before = {(x["id"], x["gen"]): x for x in a["arrows"]}
            for x in b["arrows"]:
                o = before.get((x["id"], x["gen"]))
                if not o or o["fade"] is None or x["fade"] is None:
                    continue
                ms, px = x["age"] - o["age"], x["travelled"] - o["travelled"]
                if ms <= 0:
                    continue
                by_distance = px / max(x["len"], 1)
                step = min(ms / 300, max(ms / 1800, by_distance))
                kind = "floor" if step == ms / 1800 and by_distance < ms / 1800 else "cap" if step == ms / 300 else "distance"
                if 0 < o["fadeIn"] < 1 and x["fadeIn"] < 1:
                    assert x["fadeIn"] - o["fadeIn"] == pytest.approx(step, abs=1e-9), (o, x)
                    checked["in"] += 1; checked[kind] += 1
                if o["fadingOut"] and 0 < x["fadeOut"] < o["fadeOut"]:
                    assert o["fadeOut"] - x["fadeOut"] == pytest.approx(step, abs=1e-9), (o, x)
                    checked["out"] += 1; checked[kind] += 1
            pg.wait_for_timeout(150)
        assert checked["in"] >= 20 and checked["out"] >= 5 and checked[needs] >= 10, checked
        pg.close()

    def _fade_in_times(self, pg, ms=10000, until=1e9):
        """Fade-ins seen finishing, for `ms` at most (or until `until` of them have: a busy machine draws
        fewer frames, so a fixed time can see too few)."""
        return pg.evaluate("""([ms, until]) => new Promise(res => {
          const t0 = performance.now(), born = new Map(), done = []
          const tick = () => {
            for (const a of window.__wind().arrows) {
              const k = a.id + ':' + a.gen
              if (!born.has(k)) born.set(k, a.fadeIn < 0.15 && !a.fadingOut ? { lo: a.len, hi: a.len, before: a.travelled } : null)   // (seen within its first 15%)
              const b = born.get(k)
              if (b) { b.lo = Math.min(b.lo, a.len); b.hi = Math.max(b.hi, a.len) }
              // (it finished somewhere between the last sample before and this one: `before` .. `travelled`)
              if (b && a.fadeIn >= 1) { born.set(k, null); done.push({ age: a.age, travelled: a.travelled, before: b.before, len: a.len, lo: b.lo, hi: b.hi }) }
              else if (b) b.before = a.travelled
            }
            if (done.length >= until || performance.now() - t0 > ms) return res(done)
            setTimeout(tick, 30)
          }
          tick() })""", [ms, until])

    def test_faster_arrows_fade_in_sooner_over_about_one_arrow_length(self, page):
        pg = self._open(page[0].context)
        self._pause(pg)
        done = self._fade_in_times(pg)
        assert len(done) >= 30, len(done)
        # The "one arrow length" outcome holds where travel, not the 1.8 s floor, sets every frame's step:
        # arrows moving well over a body length per 1.8 s, and not so fast that the 300 ms cap applies.
        free = [d for d in done if 400 < d["age"] < 1700 and d["travelled"] / d["age"] * 1800 > 1.5 * d["hi"]]
        assert len(free) >= 8, len(free)
        for d in free:
            # one arrow length of travel (its length follows its speed, so: within the lengths it had meanwhile).
            # It finished between two samples, so the travel at that moment lies in [before, travelled].
            assert d["before"] <= 1.2 * d["hi"] and d["travelled"] >= 0.8 * d["lo"], d
        rate = lambda d: d["travelled"] / d["age"]                                  # on-screen speed, px per ms
        done.sort(key=rate)
        third = len(done) // 3
        slow, fast = done[:third], done[-third:]
        med = lambda xs: sorted(xs)[len(xs) // 2]
        assert med([d["age"] for d in fast]) < 0.75 * med([d["age"] for d in slow])  # the fast ones are in sooner
        assert all(d["age"] <= 1800 + 120 for d in done) and all(d["age"] >= 300 - 20 for d in done)  # within the bounds (+ polling lag)
        pg.close()

    def test_frozen_and_very_slow_arrows_still_fade_in_within_the_cap(self, page):
        for query in ("&windPause=freeze", "&windSpeed=0.01"):
            pg = self._open(page[0].context, query)
            self._pause(pg)
            done = self._fade_in_times(pg, 60000, until=12)
            assert len(done) >= 10, (query, len(done))
            # exactly 1800 ms by the rule; seen up to a polling interval plus one (<=100 ms) frame later
            assert all(1800 - 20 <= d["age"] <= 1800 + 120 for d in done), (query, [round(d["age"]) for d in done])
            pg.close()

    def test_panning_the_map_is_not_travel(self, page):
        pg = self._open(page[0].context, "&windPause=freeze")
        self._pause(pg)
        pg.wait_for_timeout(500)
        before = {(a["id"], a["gen"]): a["travelled"] for a in pg.evaluate("window.__wind()")["arrows"]}
        pg.mouse.move(700, 450); pg.mouse.down(); pg.mouse.move(520, 330, steps=12); pg.mouse.up()     # drag the map
        pg.wait_for_timeout(300)
        after = pg.evaluate("window.__wind()")["arrows"]
        same = [(before[(a["id"], a["gen"])], a["travelled"]) for a in after if (a["id"], a["gen"]) in before]
        assert len(same) >= 20
        assert all(b == t for b, t in same)                                       # frozen arrows travelled nowhere
        pg.close()

    def test_an_arrows_strength_never_jumps_from_frame_to_frame(self, page):
        pg = self._open(page[0].context, "&windSpeed=5")                            # (fast: many arrows at the 300 ms floor)
        self._pause(pg)
        traces = pg.evaluate("""() => new Promise(res => {
          const traces = new Map(), t0 = performance.now()
          const tick = () => {
            for (const a of window.__wind().arrows) {
              if (a.fade === null) continue
              const k = a.id + ':' + a.gen
              if (!traces.has(k)) { if (traces.size >= 60) continue; traces.set(k, []) }
              traces.get(k).push([a.age, a.fade])
            }
            if (performance.now() - t0 > 6000) return res([...traces.values()])
            setTimeout(tick, 150)
          }
          tick() })""")
        steps = 0
        for t in traces:
            for (a0, f0), (a1, f1) in zip(t, t[1:]):
                # the fastest a fade can go is 300 ms end to end; the curve is at most 15/8 steep
                assert abs(f1 - f0) <= 1.875 * max(0.0, a1 - a0) / 300 + 0.03, (a0, f0, a1, f1)
                steps += 1
        assert steps > 100
        pg.close()

    def test_an_arrow_reaching_the_edge_of_the_data_carries_on_past_it_and_fades_away(self, page):
        pg = self._open(page[0].context, size=(1400, 900))
        self._pause(pg)                                         # (paused: the field holds still, the arrows still drift)
        traces = pg.evaluate("""() => new Promise(res => {
          const seen = new Map(), t0 = performance.now()
          const tick = () => {
            for (const a of window.__wind().arrows) {
              const k = a.id + ':' + a.gen
              if (!seen.has(k)) seen.set(k, [])
              seen.get(k).push({ dying: a.dying, fade: a.fade, drawn: a.drawn, lon: a.lon, lat: a.lat, u: a.u, v: a.v, age: a.age,
                                 inside: window.__windAt(a.lon, a.lat) !== null })
            }
            if (performance.now() - t0 > 15000) return res([...seen.values()].filter(t => t.some(x => x.dying)))
            setTimeout(tick, 60)
          }
          tick() })""")
        assert len(traces) >= 5, len(traces)                                                       # some do reach the edge
        went_past = 0
        for t in traces:
            i = next(k for k, x in enumerate(t) if x["dying"])
            if i > 0 and t[i - 1]["fade"] is not None and t[i]["fade"] is not None:
                # no blink as it leaves: no faster than the quickest fade (300 ms end to end, curve <= 15/8 steep)
                dt_ms = max(0.0, t[i]["age"] - t[i - 1]["age"])
                assert abs(t[i]["fade"] - t[i - 1]["fade"]) <= 1.875 * dt_ms / 300 + 0.03
            after = []                                         # one sample per frame (a stalled frame repeats itself)
            for x in t[i:]:
                if not after or x["age"] != after[-1]["age"]:
                    after.append(x)
            assert all(x["dying"] for x in after)
            assert len({(round(x["u"], 9), round(x["v"], 9)) for x in after}) == 1                 # keeps its last wind...
            moves = [(b["lon"] - a["lon"], b["lat"] - a["lat"]) for a, b in zip(after, after[1:])
                     if (b["lon"], b["lat"]) != (a["lon"], a["lat"])]
            if len(after) >= 3:
                assert moves                                                                         # ...and keeps going,
                u, v = after[0]["u"], after[0]["v"]
                for dlon, dlat in moves:                                                            # straight along it
                    east = dlon * 111320 * math.cos(math.radians(after[0]["lat"])); north = dlat * 110540
                    turn = math.degrees(math.atan2(east, north) - math.atan2(u, v))
                    assert abs((turn + 180) % 360 - 180) < 1.0
            fades = [x["fade"] for x in after if x["fade"] is not None]
            assert all(b <= a + 1e-9 for a, b in zip(fades, fades[1:]))                            # only ever fainter
            went_past += any(not x["inside"] and x["drawn"] and (x["fade"] or 0) > 0.02 for x in after)
        assert went_past >= 3, went_past                                                           # seen past the edge, still showing
        pg.close()

    def test_an_arrow_past_the_edge_is_gone_once_faded_and_starts_again_inside(self, page):
        pg = self._open(page[0].context, size=(1400, 900))
        self._pause(pg)
        events = pg.evaluate("""() => new Promise(res => {
          const last = new Map(), out = [], t0 = performance.now()
          const tick = () => {
            for (const a of window.__wind().arrows) {
              const prev = last.get(a.id)
              if (prev && prev.gen !== a.gen && prev.dying) out.push({ was: prev.fade, now_inside: window.__windAt(a.lon, a.lat) !== null })
              last.set(a.id, { gen: a.gen, dying: a.dying, fade: a.fade })
            }
            if (performance.now() - t0 > 15000) return res(out)
            setTimeout(tick, 40)
          }
          tick() })""")
        assert len(events) >= 3, events
        assert all(e["was"] is None or e["was"] < 0.1 for e in events), events                    # replaced only once (nearly) faded
        assert all(e["now_inside"] for e in events)                                                # the new one starts in the data
        pg.close()


class TestWindLayerInThePage:
    """The wind layer alongside the rest of the page: the layer switch, pins, graphs and forecasts."""

    PINS = "&pins=48.1%2C-116.4%2CHome%3B47.8%2C-116.0%2CLake"

    def _open(self, ctx, model="wind", extra=""):
        import weather_radar.server.app as app
        for other in ctx.pages:
            if other.url.startswith(ORIGIN):
                other.goto("about:blank")
        def config(route):                               # the live layer switch asks the server for its config
            m = re.search(r"/map/models/([^/]+)/config", route.request.url).group(1)
            route.fulfill(body=json.dumps(app.map_model_config(m)), content_type="application/json")
        ctx.route(re.compile(r".*/map/models/[^/]+/config.*"), config)
        pg = ctx.new_page()
        pg.errors = []
        pg.on("pageerror", lambda e: pg.errors.append(str(e)))
        pg.goto(f"{ORIGIN}/map/models/{model}/?lat={LAT}&lon={LON}&width={W}&height={H}&dt=3600&fixture=1{self.PINS}{extra}",
                wait_until="load", timeout=45000)
        pg.wait_for_selector("#legend", state="visible", timeout=30000)
        pg.wait_for_timeout(2500)
        return pg

    def test_a_slow_stream_from_the_layer_left_behind_cannot_blank_the_layer_switched_back_to(self, page):
        """A fill that finishes after a layer switch must not mark the new layer's frames empty. (The real
        server keeps a stream open after its last frame while it saves what it computed; switching layers
        in that moment once left the wind layer with empty frames: no arrows, and pins with no data.)"""
        import weather_radar.server.app as app
        ctx = page[0].context
        for other in ctx.pages:
            if other.url.startswith(ORIGIN):
                other.goto("about:blank")
        def config(route):
            m = re.search(r"/map/models/([^/]+)/config", route.request.url).group(1)
            route.fulfill(body=json.dumps(app.map_model_config(m)), content_type="application/json")
        ctx.route(re.compile(r".*/map/models/[^/]+/config.*"), config)
        pg = ctx.new_page()
        # temperature's frames all arrive at once, but its stream stays open 4 s more before it ends
        pg.add_init_script("""(() => { const f = window.fetch
          window.fetch = async (...a) => { const r = await f(...a)
            if (!String(a[0]).includes('/api/models/temperature/type/series/stream') || !r.body) return r
            const data = new Uint8Array(await r.arrayBuffer())
            const body = new ReadableStream({ start(c) { c.enqueue(data); setTimeout(() => c.close(), 4000) } })
            return new Response(body, { status: r.status, headers: r.headers }) } })()""")
        pg.goto(f"{ORIGIN}/map/models/wind/?lat={LAT}&lon={LON}&width={W}&height={H}&dt=3600&fixture=1{self.PINS}",
                wait_until="load", timeout=45000)
        pg.wait_for_function("window.__wind && window.__wind().count > 20", timeout=60000)
        pg.select_option("#modelSelect", "temperature")
        pg.wait_for_function("document.getElementById('legendUnits').textContent === '(degF)'", timeout=60000)
        pg.wait_for_timeout(5500)                                                  # (temperature settled)
        _click(pg, "dtDown")                                                       # a new temperature fill, its stream held open
        pg.wait_for_timeout(500)
        pg.select_option("#modelSelect", "wind")                                   # ...switched away from mid-stream
        pg.wait_for_function("document.getElementById('legendUnits').textContent === '(mph)'", timeout=60000)
        pg.wait_for_timeout(1500)
        readings = []
        for _ in range(30):                                                         # 15 s of playback through the frames
            readings.append(pg.evaluate("[...document.querySelectorAll('#pins span')].map(e => e.innerText).find(t => t.includes('48.1000'))"))
            pg.wait_for_timeout(500)
        blank = [r for r in readings if r and "Wind: —" in r]
        assert not blank, f"{len(blank)} of {len(readings)} readings had no data: {blank[0]!r}"
        assert any(re.search(r"Wind: \d+mph", r or "") for r in readings)
        pg.close()

    def test_pins_read_the_wind_speed_in_mph(self, page):
        pg = self._open(page[0].context)
        text = pg.inner_text("#pins")
        assert re.search(r"Wind: \d+mph (?:N|NNE|NE|ENE|E|ESE|SE|SSE|S|SSW|SW|WSW|W|WNW|NW|NNW)\nGusts: \d+mph \(\d+%\)", text), text         # the wind and its direction, then the gusts
        assert pg.errors == []
        pg.close()

    def test_the_legend_is_the_speed_scale_the_arrows_are_coloured_by(self, page):
        pg = self._open(page[0].context)
        assert pg.inner_text("#legendUnits") == "(mph)"
        assert (pg.inner_text("#legendMin"), pg.inner_text("#legendMax")) == ("0.0", "30.0")
        bar = pg.evaluate("document.getElementById('legendBar').style.background")
        assert "rgb(158, 202, 225)" in bar and "rgb(8, 48, 107)" in bar                          # the snowfall total's blues
        pg.close()

    def test_switching_to_a_wash_stops_the_arrows_and_switching_back_restores_them(self, page):
        pg = self._open(page[0].context)
        assert pg.evaluate("window.__wind().running") is True
        pg.select_option("#modelSelect", "temperature")
        pg.wait_for_function("document.getElementById('legendUnits').textContent === '(degF)'", timeout=60000)
        pg.wait_for_timeout(800)
        assert pg.evaluate("window.__wind().running") is False
        assert pg.evaluate("(() => { const c = document.getElementById('windCanvas'); return !c || c.style.display === 'none' })()")   # gone (or hidden)
        assert pg.evaluate("window.__wind().count") == 0
        pg.select_option("#modelSelect", "wind")
        pg.wait_for_function("document.getElementById('legendUnits').textContent === '(mph)'", timeout=60000)
        pg.wait_for_function("window.__wind().running && window.__wind().count > 20", timeout=60000)
        assert pg.evaluate("document.getElementById('windCanvas').style.display") != "none"
        assert pg.errors == []
        pg.close()

    def test_starting_on_a_wash_has_no_arrows_until_the_wind_layer_is_chosen(self, page):
        pg = self._open(page[0].context, model="temperature")
        assert pg.evaluate("window.__wind().running") is False and pg.evaluate("window.__wind().count") == 0
        pg.select_option("#modelSelect", "wind")
        pg.wait_for_function("window.__wind().running && window.__wind().count > 20", timeout=60000)
        assert pg.errors == []
        pg.close()

    def test_a_pins_graph_is_of_the_wind_speed(self, page):
        pg = self._open(page[0].context)
        pg.locator('#pins span[title^="Open forecast graph"]').first.dispatch_event("click")
        pg.wait_for_selector("#pageModal.open", timeout=5000)
        src = pg.evaluate("document.getElementById('pageModalFrame').src")
        from urllib.parse import urlparse, parse_qs
        models = json.loads(parse_qs(urlparse(src).query)["models"][0])
        assert models == {"observation": ["wind-speed"]}
        pg.close()

    COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

    @classmethod
    def _from(cls, east, north):
        """Independent reference: the compass point the wind blows FROM."""
        if round(math.hypot(east, north)) == 0:
            return ""
        toward = math.degrees(math.atan2(east, north))                  # bearing it blows TOWARD, 0 = north
        return cls.COMPASS[int(((toward + 180) % 360) / 22.5 + 0.5) % 16]

    def test_the_direction_is_where_the_wind_comes_from_on_sixteen_points(self, page):
        pg = self._open(page[0].context, extra="&windPause=freeze")
        cases = []
        for i, name in enumerate(self.COMPASS):
            frm = math.radians(i * 22.5)                                  # from this bearing ...
            cases.append((name, -10 * math.sin(frm), -10 * math.cos(frm)))  # ... blowing toward the opposite one
        got = pg.evaluate("(cs) => cs.map(([_, e, n]) => window.__windFrom(e, n))", cases)
        assert got == [c[0] for c in cases]
        # a wind from the north blows south; one from the west blows east
        assert pg.evaluate("[window.__windFrom(0, -8), window.__windFrom(8, 0), window.__windFrom(0, 8), window.__windFrom(-8, 0)]") == ["N", "W", "S", "E"]
        # either side of a boundary between two points (11.25 deg is half-way from N to NNE)
        b = lambda d: [-10 * math.sin(math.radians(d)), -10 * math.cos(math.radians(d))]
        assert pg.evaluate("([a, c]) => [window.__windFrom(...a), window.__windFrom(...c)]", [b(11.0), b(11.5)]) == ["N", "NNE"]
        assert pg.evaluate("([a, c]) => [window.__windFrom(...a), window.__windFrom(...c)]", [b(348.5), b(349.0)]) == ["NNW", "N"]
        # calm, and missing data: no direction
        assert pg.evaluate("[window.__windFrom(0.2, -0.2), window.__windFrom(NaN, 3), window.__windFrom(null, 3)]") == ["", "", ""]
        pg.close()

    def test_each_pin_reads_the_direction_of_the_wind_at_its_spot(self, page):
        pg = self._open(page[0].context, extra="&windPause=freeze")
        _click(pg, "playPause")                                             # (hold the frame: what the pins read stays put)
        pg.wait_for_timeout(800)
        seen = set()
        for lat, lon in ((48.1, -116.4), (47.8, -116.0)):                   # the class's two pins
            p = pg.evaluate("([lo, la]) => window.__readoutPoint(lo, la)", [lon, lat])
            want = self._from(p["u"], p["n"])
            assert want, p
            text = pg.evaluate("(w) => [...document.querySelectorAll('#pins span')].map(e => e.innerText).find(t => t.includes(w))",
                               f"{lat:.4f}, {lon:.4f}")
            m = re.search(r"Wind: (\d+)mph (\S+)\n", text)
            assert m and m.group(2) == want, (text, want, p)
            assert int(m.group(1)) == round(math.hypot(p["u"], p["n"]))  # (and its speed is the same wind's)
            seen.add(want)
        pg.close()

    def _graph_models(self, pg):
        pg.locator('#pins span[title^="Open forecast graph"]').first.dispatch_event("click")
        pg.wait_for_selector("#pageModal.open", timeout=5000)
        src = pg.evaluate("document.getElementById('pageModalFrame').src")
        from urllib.parse import urlparse, parse_qs
        return json.loads(parse_qs(urlparse(src).query)["models"][0])

    def test_with_gusts_shown_a_pins_graph_has_the_gusts_too(self, page):
        pg = self._open(page[0].context, extra="&windGusts=1")
        assert self._graph_models(pg) == {"observation": ["wind-speed", "wind-gust"]}
        pg.close()

    def test_turning_gusts_on_after_opening_adds_them_to_the_next_graph(self, page):
        pg = self._open(page[0].context)
        pg.click("#tabSettings"); pg.check("#windGusts")
        assert self._graph_models(pg) == {"observation": ["wind-speed", "wind-gust"]}
        pg.close()

    def test_the_watched_url_of_a_wind_map_with_gusts_pre_warms_the_gust_graphs_too(self):
        from weather_radar.server import pointseries
        url = f"{ORIGIN}/map/models/wind/?lat={LAT}&lon={LON}&width={W}&height={H}&dt=3600&windGusts=1{self.PINS}"
        targets = pointseries.targets_for_url(url)
        assert {(k, a) for k, a, *_ in targets} == {("observation", "wind-speed"), ("observation", "wind-gust")}
        steps = lambda attr: sorted(dt for k, a, _la, _lo, dt in targets if a == attr)
        assert steps("wind-gust") == steps("wind-speed")                    # (at every step the speed is warmed at)

    def test_a_pins_forecast_is_of_the_wind_speed(self):
        html = forecast_html("http://h/forecast/?model=wind&lat=48.1&lon=-116.4")
        assert 'wind-speed' in html and '"vector"' not in html and "vector" not in html.split("<script", 1)[-1]
        assert 'observation' in html

    def test_the_watched_url_of_a_wind_map_pre_warms_the_speed_graphs(self):
        from weather_radar.server import pointseries
        url = f"{ORIGIN}/map/models/wind/?lat={LAT}&lon={LON}&width={W}&height={H}&dt=3600{self.PINS}"
        assert {(k, a) for k, a, *_ in pointseries.targets_for_url(url)} == {("observation", "wind-speed")}


class TestGraphPolish:
    """Readable names and units, a second axis for a second unit, a "Now" marker, one readout for every curve,
    a loading message, and a retry when the forecast can't be loaded."""

    BASE = f"{ORIGIN}/graph/?lat=48.1&lon=-116.2&fixture=1&models="

    def _open(self, pg, models, route=None, size=(900, 500)):
        import json as _json
        from urllib.parse import quote
        g = pg.context.new_page()
        g.errors = []
        g.on("pageerror", lambda e: g.errors.append(str(e)))
        if route:
            g.route("**/api/models/**", route)
        g.set_viewport_size({"width": size[0], "height": size[1]})
        g.goto(self.BASE + quote(_json.dumps(models)))
        return g

    def _drawn(self, g, n):
        g.wait_for_function(f"(() => {{ const d = document.getElementById('graph').data; return d && d.length === {n} && !!document.querySelector('.scatterlayer .trace') }})()", timeout=20000)

    def test_curves_have_readable_names_and_units(self, page):
        pg, _, _ = page
        g = self._open(pg, {"observation": ["temperature", "wind-speed"]})
        self._drawn(g, 2)
        names = g.evaluate("document.getElementById('graph').data.map(t => t.name)")
        assert names == ["Temperature (°F)", "Wind speed (mph)"] and g.errors == []
        g.close()

    def test_a_second_unit_gets_its_own_axis_on_the_right_and_one_unit_does_not(self, page):
        pg, _, _ = page
        g = self._open(pg, {"observation": ["temperature", "wind-speed"]})
        self._drawn(g, 2)
        assert g.evaluate("document.getElementById('graph').data.map(t => t.yaxis)") == ["y", "y2"]
        assert g.evaluate("document.getElementById('graph')._fullLayout.yaxis2.side") == "right"
        assert g.locator(".y2tick").count() > 0
        g.close()
        g = self._open(pg, {"observation": ["temperature", "dewpoint"]})
        self._drawn(g, 2)
        assert g.evaluate("document.getElementById('graph').data.map(t => t.yaxis)") == ["y", "y"]
        assert g.locator(".y2tick").count() == 0
        g.close()

    def test_the_readout_shows_every_curve_at_the_pointers_time(self, page):
        pg, _, _ = page
        g = self._open(pg, {"observation": ["temperature", "wind-speed"]})
        self._drawn(g, 2)
        assert g.evaluate("document.getElementById('graph')._fullLayout.hovermode") == "x unified"
        g.mouse.move(450, 250); g.mouse.move(455, 252)
        g.wait_for_selector(".hoverlayer .legend", timeout=5000)
        text = g.evaluate("document.querySelector('.hoverlayer').textContent")       # (SVG: no innerText)
        assert "°F" in text and "mph" in text and re.search(r"(Sun|Mon|Tue|Wed|Thu|Fri|Sat) \w{3} \d+, \d+:\d\d [AP]M", text), text
        g.close()

    def test_a_now_line_marks_the_present_when_the_forecast_spans_it(self, page):
        pg, _, _ = page
        g = self._open(pg, {"observation": ["temperature"]})
        self._drawn(g, 1)
        lay = g.evaluate("(() => { const l = document.getElementById('graph').layout; return {shapes: l.shapes, notes: l.annotations.map(a => a.text)} })()")
        assert len(lay["shapes"]) == 1 and lay["shapes"][0]["line"]["dash"] == "dot" and "Now" in lay["notes"]
        g.close()

    def test_it_says_it_is_loading_then_gets_out_of_the_way(self, page):
        pg, _, _ = page
        held = []
        g = self._open(pg, {"observation": ["temperature"]}, route=lambda r: held.append(r))
        g.wait_for_selector("#status:not([hidden])", timeout=10000)
        assert "Loading" in g.inner_text("#status")
        for r in held:
            r.fallback()
        self._drawn(g, 1)
        assert g.locator("#status").is_hidden() and g.errors == []
        g.close()

    def test_a_failed_load_offers_a_retry_that_works(self, page):
        pg, _, _ = page
        calls = []
        def route(r):
            calls.append(1)
            if len(calls) == 1:
                return r.fulfill(status=503, body="down")
            return r.fallback()
        g = self._open(pg, {"observation": ["temperature"]}, route=route)
        g.wait_for_selector("#status button", timeout=10000)
        assert "Couldn't load" in g.inner_text("#status")
        g.click("#status button")
        self._drawn(g, 1)
        assert g.locator("#status").is_hidden() and g.errors == []
        g.close()

    def test_the_toolbar_has_no_logo_and_no_select_tools(self, page):
        pg, _, _ = page
        g = self._open(pg, {"observation": ["temperature"]})
        self._drawn(g, 1)
        g.mouse.move(450, 250)
        g.wait_for_selector(".modebar", timeout=5000)
        assert g.locator(".modebar a[href*='plotly']").count() == 0
        assert g.locator(".modebar-btn[data-attr='dragmode'][data-val='select'], .modebar-btn[data-val='lasso']").count() == 0
        assert g.locator(".modebar-btn[data-val='zoom']").count() == 1                     # (zoom and pan stay)
        g.close()

    def test_dark_mode_still_turns_the_whole_graph_dark(self, page):
        """(Dark mode inverts the plot's colours, so the plot must paint its own light background to be inverted.)"""
        pg, _, _ = page
        g = self._open(pg, {"observation": ["temperature"]})
        self._drawn(g, 1)
        g.close()
        import json as _json
        from urllib.parse import quote
        g = pg.context.new_page()
        g.goto(self.BASE + quote(_json.dumps({"observation": ["temperature"]})) + "&dark_mode=true")
        self._drawn(g, 1)
        g.wait_for_timeout(300)
        # the colour the plot's background is PAINTED, after the page's inversion filter
        r, gr, b = g.evaluate("""() => { const bg = document.querySelector('.main-svg .bg') || document.querySelector('.main-svg rect')
            const c = getComputedStyle(bg).fill.match(/\\d+(\\.\\d+)?/g).slice(0, 3).map(Number)
            const f = getComputedStyle(document.querySelector('.plot-container')).filter
            const inv = Number((f.match(/invert\\(([\\d.]+)/) || [0, 0])[1])
            return c.map(v => v * (1 - inv) + (255 - v) * inv) }""")
        assert r + gr + b < 3 * 128, (r, gr, b)                                              # dark, not white
        g.close()
