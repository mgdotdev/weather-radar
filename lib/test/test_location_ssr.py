"""The location page's top, rendered by the server (locationssr) and by the page's own script, must be identical.

Two renderers of the same sections can drift; these render the same data both ways in a browser and compare the
markup exactly (both serialized by the browser), across zones (half- and quarter-hour offsets too) and moments
(just after a local midnight too), and check the number formatting against JavaScript's own."""
import json
import time
from datetime import datetime

import pytest

from weather_radar.server import locationcache, locationssr
from test_location_cache import store, browser, LAT, LON   # noqa: F401  (fixtures)

pytest.importorskip("playwright.sync_api")


def _open(browser, html, now, zone):
    ctx = browser.new_context(viewport={"width": 1000, "height": 900}, timezone_id=zone)
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    from datetime import timezone
    at = datetime.fromtimestamp(now, timezone.utc)
    pg.clock.install(time=at)                  # (the page trims what's past by its own clock: the same moment)
    pg.clock.pause_at(at)
    ctx.route("http://wr.test/**", lambda r: r.fulfill(body=html, content_type="text/html") if "/location/" in r.request.url
              else r.fulfill(status=503, body=""))
    pg.goto(f"http://wr.test/location/?lat={LAT}&lon={LON}", wait_until="domcontentloaded")
    pg.clock.run_for(50)                       # (the frame after the first, when the days are wired up)
    return ctx, pg, errors


SECTIONS = """() => ({ hero: document.getElementById('hero').innerHTML, notable: document.getElementById('notable').innerHTML,
                     daily: document.getElementById('daily').innerHTML })"""
REDRAWN = """() => { renderHero(LAST); renderNotable(LAST); renderDaily(LAST);
  return { hero: document.getElementById('hero').innerHTML, notable: document.getElementById('notable').innerHTML,
           daily: document.getElementById('daily').innerHTML } }"""


def _moments():
    t = time.time()
    h = int(t // 3600) * 3600
    return [h + 1234, h + 3 * 3600 + 59, h + 26 * 3600 + 3599]


@pytest.mark.parametrize("zone", ["America/Los_Angeles", "UTC", "Asia/Kolkata", "Pacific/Chatham", "America/St_Johns"])
def test_the_servers_top_of_the_page_is_exactly_what_the_page_renders(browser, store, zone):
    for now in _moments():
        store.refresh({(LAT, LON): {zone}}, now - 1800)                  # (a page built half an hour before)
        html = locationcache.serve(LAT, LON, zone, name="Home", now=now)
        ctx, pg, errors = _open(browser, html, now, zone)
        ssr = pg.evaluate(SECTIONS)
        assert ssr["hero"] and ssr["daily"] and "WR_SLOT" not in html
        js = pg.evaluate(REDRAWN)
        for part in ("hero", "notable", "daily"):
            assert ssr[part] == js[part], (zone, now, part)
        assert errors == []
        ctx.close()


def test_just_after_a_local_midnight_the_new_day_is_today_both_ways(browser, store):
    from zoneinfo import ZoneInfo
    zone = "America/Los_Angeles"
    t = datetime.fromtimestamp(time.time(), ZoneInfo(zone))
    midnight = datetime(t.year, t.month, t.day, tzinfo=ZoneInfo(zone)).timestamp() + 86400
    now = midnight + 120
    store.refresh({(LAT, LON): {zone}}, midnight - 3 * 3600)             # built yesterday evening
    html = locationcache.serve(LAT, LON, zone, now=now)
    ctx, pg, _errors = _open(browser, html, now, zone)
    ssr = pg.evaluate(SECTIONS)
    assert ssr == pg.evaluate(REDRAWN)
    assert pg.evaluate("document.querySelector('#daily .day').dataset.date") == datetime.fromtimestamp(now, ZoneInfo(zone)).date().isoformat()
    ctx.close()


def test_with_no_conditions_now_and_nothing_notable_both_ways_agree(browser, store, monkeypatch):
    from weather_radar.server import fixtures
    real = fixtures._outlook_series

    def calm_and_stale(lat, lon):
        s = real(lat, lon)
        return {k: v for k, v in s.items() if k not in ("temperature", "apparent-temperature")}   # (no "now" base)
    monkeypatch.setattr(fixtures, "_outlook_series", calm_and_stale)
    now = time.time()
    store.refresh({(LAT, LON): {"UTC"}}, now)
    html = locationcache.serve(LAT, LON, "UTC", now=now)
    ctx, pg, _errors = _open(browser, html, now, "UTC")
    assert pg.evaluate(SECTIONS) == pg.evaluate(REDRAWN)
    ctx.close()


def test_the_day_rows_it_rendered_open_and_close_as_the_pages_do(browser, store):
    now = time.time()
    store.refresh({(LAT, LON): {"UTC"}}, now)
    html = locationcache.serve(LAT, LON, "UTC", now=now)
    ctx, pg, errors = _open(browser, html, now, "UTC")
    pg.locator("#daily .day").nth(1).click()
    pg.clock.run_for(400)
    assert pg.locator("#daily .hours.open .hr").count() > 0
    assert pg.locator("#daily .day").nth(1).get_attribute("aria-expanded") == "true"
    assert errors == []
    ctx.close()


def test_numbers_are_written_as_javascript_writes_them(browser):
    ctx = browser.new_context()
    pg = ctx.new_page()
    pg.set_content("<html></html>")
    vals = [0.125, 0.375, 1.005, 2.675, -0.125, -1.5, 1.5, 2.5, -2.5, 0.0049, 0.005, 0.0951, 0.995, 10.25, 1e-7,
            33.333333333333336, 66.66666666666667, 100.0, 3.0, -0.0004, 12345.675]
    js = pg.evaluate("""(vs) => vs.map((v) => [v.toFixed(1), v.toFixed(2), v.toFixed(4), String(Math.round(v)), `${v}`])""", vals)
    for v, (f1, f2, f4, r, s) in zip(vals, js):
        assert (locationssr.to_fixed(v, 1), locationssr.to_fixed(v, 2), locationssr.to_fixed(v, 4)) == (f1, f2, f4), v
        assert str(locationssr.js_round(v)) == r and locationssr.js_num_str(v) == s, v
    ctx.close()
