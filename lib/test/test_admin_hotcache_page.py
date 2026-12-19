"""The hot-cache admin page, in a real browser (headless Chromium via Playwright) against the real page; only
the admin API is stubbed (an in-memory watch list that behaves like the server's).

Covers the "every model" checkbox: on the add form and on each watched map URL."""
import json
import re
from urllib.parse import urlparse, parse_qs

import pytest

pw = pytest.importorskip("playwright.sync_api")
pytest.importorskip("fastapi")
pytest.importorskip("jinja2")                    # (the server app, which the builder and the admin page come from, needs it)

from weather_radar.lib import hotcache          # noqa: E402

ORIGIN = "http://admin.test"
MAP = "http://h/map/models/temperature/?lat=48.1&lon=-116.4&width=200&height=180&dt=1800"
MAP2 = "http://h/map/models/wind/?lat=47.0&lon=-116.0&width=100&height=100"
GRAPH = "http://h/graph/?models=%7B%7D&lat=48.1&lon=-116.4"


@pytest.fixture(scope="module")
def admin_html():
    import weather_radar.server.app as app
    return open(app.ADMIN_HTML, encoding="utf-8").read()


@pytest.fixture
def page(admin_html):
    """(page, posts): the admin page with a stubbed API; `posts` lists the bodies POSTed to it."""
    wl = hotcache.WatchList()
    posts = []
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch(args=["--no-sandbox"])
        except Exception as e:                                           # no browser installed
            pytest.skip(f"no Chromium: {e}")
        ctx = browser.new_context(viewport={"width": 1300, "height": 900})

        def api(route):
            req = route.request
            if req.url.endswith("/stream"):                              # the live feed: open and silent, as a real one is
                return                                                   # (a request nobody answers just stays pending)
            if req.method == "POST":
                body = json.loads(req.post_data)
                posts.append(body)
                res = json.loads(wl.watch(body["url"], body.get("all_models")))
                return route.fulfill(status=200 if res["ok"] else 400, content_type="application/json",
                                     body=json.dumps(res if res["ok"] else {"detail": res["error"]}))
            if req.method == "DELETE":
                url = parse_qs(urlparse(req.url).query)["url"][0]
                return route.fulfill(content_type="application/json", body=wl.unwatch(url))
            return route.fulfill(content_type="application/json", body=wl.list_watched())

        ctx.route(re.compile(r".*/api/admin/hotcache.*"), api)
        ctx.route(re.compile(r".*(tile|openstreetmap).*"), lambda r: r.fulfill(status=404, body=""))
        ctx.route(ORIGIN + "/admin/hotcache", lambda r: r.fulfill(content_type="text/html", body=admin_html))
        pg = ctx.new_page()
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(ORIGIN + "/admin/hotcache", wait_until="load")
        pg.wait_for_selector("#addBtn")
        pg.errors = errors
        yield pg, posts, wl
        browser.close()


def _add(pg, url, ticked=False):
    pg.fill("#url", url)
    (pg.check if ticked else pg.uncheck)("#allModels")
    pg.click("#addBtn")
    pg.wait_for_selector(f"#rows a[href='{url}']")                        # (the message is cleared again as the list redraws)


def _row(pg, fragment):
    return pg.locator("#rows tr", has=pg.locator(f"a[href*='{fragment}']"))


class TestEveryModelCheckbox:
    def test_the_form_has_it_unticked_with_an_explanation(self, page):
        pg, _, _ = page
        assert pg.locator("#allModels").count() == 1 and not pg.is_checked("#allModels")
        text = pg.inner_text("#allModelsHint").lower()
        assert "every model" in pg.inner_text("label[for=allModels]").lower()
        assert "legend" in text and "bundle" in text

    def test_adding_with_it_ticked_sends_the_flag_and_the_row_shows_it_ticked(self, page):
        pg, posts, _ = page
        _add(pg, MAP, ticked=True)
        assert posts == [{"url": MAP, "all_models": True}]
        assert _row(pg, "temperature").locator("input.everyModel").is_checked()

    def test_adding_with_it_unticked_does_not_say_anything_about_it(self, page):
        pg, posts, _ = page
        _add(pg, MAP, ticked=False)
        assert posts == [{"url": MAP}]                                    # (so watching again never switches it off)
        assert not _row(pg, "temperature").locator("input.everyModel").is_checked()

    def test_the_row_checkbox_switches_it_on_and_off_for_that_url_only(self, page):
        pg, posts, wl = page
        _add(pg, MAP); _add(pg, MAP2)
        box = _row(pg, "temperature").locator("input.everyModel")
        box.check()
        pg.wait_for_function("/every model/i.test(document.getElementById('msg').textContent)")
        assert posts[-1] == {"url": MAP, "all_models": True}
        assert json.loads(wl.list_watched())["all_models"] == [hotcache.normalize_watch_url(MAP)]
        assert not _row(pg, "wind").locator("input.everyModel").is_checked()
        box.uncheck()
        pg.wait_for_function("/one model/i.test(document.getElementById('msg').textContent)")
        assert posts[-1] == {"url": MAP, "all_models": False}
        assert json.loads(wl.list_watched())["all_models"] == []

    def test_a_graph_has_no_checkbox_since_it_has_no_models_to_switch_between(self, page):
        pg, _, _ = page
        _add(pg, GRAPH)
        row = _row(pg, "graph")
        assert row.locator("input.everyModel").count() == 0
        assert "\u2014" in row.inner_text()

    def test_a_failed_change_puts_the_checkbox_back(self, page):
        pg, posts, wl = page
        _add(pg, MAP)
        pg.context.route(re.compile(r".*/api/admin/hotcache$"), lambda r: r.fulfill(status=503, content_type="application/json",
                                                                                 body=json.dumps({"detail": "hot-cache unavailable"}))
                         if r.request.method == "POST" else r.fallback())
        box = _row(pg, "temperature").locator("input.everyModel")
        box.check()
        pg.wait_for_selector("#msg.err")
        assert not box.is_checked()
        assert "hot-cache unavailable" in pg.inner_text("#msg")

    def test_the_boxes_come_from_the_servers_list_after_a_reload(self, page):
        pg, _, wl = page
        _add(pg, MAP, ticked=True); _add(pg, MAP2)
        pg.reload(wait_until="load")
        pg.wait_for_selector("#rows tr a")
        assert _row(pg, "temperature").locator("input.everyModel").is_checked()
        assert not _row(pg, "wind").locator("input.everyModel").is_checked()

    def test_the_empty_state_spans_the_whole_table(self, page):
        pg, _, _ = page
        assert pg.get_attribute("#rows td.empty", "colspan") == "4"
        assert pg.locator("thead th").count() == 4
        assert pg.errors == []

    def test_no_script_errors_through_all_of_it(self, page):
        pg, _, _ = page
        _add(pg, MAP, ticked=True); _add(pg, GRAPH)
        _row(pg, "temperature").locator("input.everyModel").uncheck()
        assert pg.errors == []


class TestWatchListUnavailable:
    """The page asked a worker that can't reach the cache writer right now (it is starting or restarting): the list
    already shown stays, with a message, and is never replaced by "No URLs are being kept hot yet"."""

    @pytest.mark.parametrize("event", ["unavailable", "watchlist"])     # (the stream's event; also an old server's)
    def test_the_list_stays_and_a_message_says_why(self, admin_html, event):
        wl = hotcache.WatchList()
        wl.watch(MAP)
        listed = json.loads(wl.list_watched())
        gets = []
        with pw.sync_playwright() as p:
            try:
                browser = p.chromium.launch(args=["--no-sandbox"])
            except Exception as e:
                pytest.skip(f"no Chromium: {e}")
            ctx = browser.new_context(viewport={"width": 1300, "height": 900})

            def api(route):
                req = route.request
                if req.url.endswith("/stream"):
                    body = ("retry: 60000\n\n"
                            "event: watchlist\ndata: " + json.dumps(listed) + "\n\n"
                            "event: " + event + "\ndata: " + json.dumps({"error": "hot cache unavailable"}) + "\n\n")
                    return route.fulfill(content_type="text/event-stream", body=body)
                gets.append(1)
                if len(gets) == 1:
                    return route.fulfill(content_type="application/json", body=json.dumps(listed))
                return route.fulfill(status=503, content_type="application/json",
                                     body=json.dumps({"detail": "hot-cache unavailable"}))

            ctx.route(re.compile(r".*/api/admin/hotcache.*"), api)
            ctx.route(re.compile(r".*(tile|openstreetmap).*"), lambda r: r.fulfill(status=404, body=""))
            ctx.route(ORIGIN + "/admin/hotcache", lambda r: r.fulfill(content_type="text/html", body=admin_html))
            pg = ctx.new_page()
            errors = []
            pg.on("pageerror", lambda e: errors.append(str(e)))
            pg.goto(ORIGIN + "/admin/hotcache", wait_until="load")
            pg.wait_for_selector(f"#rows a[href='{MAP}']")
            pg.wait_for_function("() => (document.getElementById('msg').textContent || '').length > 0", timeout=10000)
            pg.wait_for_timeout(500)
            assert pg.locator(f"#rows a[href='{MAP}']").count() == 1
            assert "No URLs" not in pg.inner_text("#rows")
            assert "unavailable" in pg.inner_text("#msg").lower()
            assert errors == []
            browser.close()
