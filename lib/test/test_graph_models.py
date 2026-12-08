"""The graph page's `models` parameter: what it accepts, and that a crafted one can't run script in the page.

It used to be written into the page's script exactly as it came (`const MODELS = {{weather_models}}`), so a URL like
/graph/?models={}</script><script>...</script> ran that script with the page's token in hand.
"""
import json
import re

import pytest

pytest.importorskip("jinja2")
pytest.importorskip("fastapi")
import weather_radar.server.app as app  # noqa: E402


def _page(models, **kw):
    return app.graph(models=models, lat=48.1, lon=-116.4, **kw)


def _script_value(html):
    m = re.search(r"const MODELS = (.*)\n", html)
    return json.loads(m.group(1))


@pytest.mark.parametrize("models", [
    {"observation": ["temperature"]},
    {"observation": ["wind-speed", "wind-gust"]},
    {"observation": ["temperature", "dewpoint"], "accumulation": ["snowfall-amount"]},
    {"aqi": ["pm25-nowcast"]},
    {},
])
def test_what_the_map_and_the_preview_send_is_accepted_and_reaches_the_page_unchanged(models):
    html = _page(json.dumps(models))
    assert isinstance(html, str) and _script_value(html) == models


def test_whitespace_and_key_order_do_not_matter():
    html = _page('{ "accumulation" : ["snowfall-amount"],\n "observation": ["temperature"] }')
    assert _script_value(html) == {"accumulation": ["snowfall-amount"], "observation": ["temperature"]}


@pytest.mark.parametrize("models, why", [
    ('{}</script><script>window.__pwned=1</script>', "JSON"),
    ('{"observation": ["temperature"]};window.__pwned=1', "JSON"),
    ("{observation: ['temperature']}", "JSON"),                          # a JavaScript literal, not JSON
    ('["temperature"]', "object"),
    ('"temperature"', "object"),
    ('{"observation": "temperature"}', "list"),
    ('{"observation": [1]}', "list"),
    ('{"obs</script>": ["temperature"]}', "kind"),
    ('{"observation": ["../../admin"]}', "list"),
    ('{"observation": ["a b"]}', "list"),
    (json.dumps({"observation": [f"a{i}" for i in range(33)]}), "at most"),
])
def test_anything_else_is_refused_with_a_400_that_says_why(models, why):
    r = _page(models)
    assert not isinstance(r, str) and r.status_code == 400
    body = r.body.decode()
    assert why in body
    assert "<script" not in body.lower()                 # the refusal page has no script, and quotes nothing raw


def test_the_refusal_page_escapes_what_it_quotes():
    body = _page('{"<img src=x onerror=alert(1)>": []}').body.decode()
    assert "<img" not in body and "&lt;img" in body


def test_the_value_in_the_script_cannot_close_the_script_even_if_a_name_rule_were_loosened(monkeypatch):
    monkeypatch.setattr(app, "_GRAPH_NAME", re.compile(r".{1,200}", re.S))
    html = _page(json.dumps({"observation": ["</script><script>window.__pwned=1</script>"]}))
    assert "</script><script>window.__pwned" not in html
    assert _script_value(html) == {"observation": ["</script><script>window.__pwned=1</script>"]}


def test_every_other_value_in_the_graph_script_is_a_number_or_a_fixed_word():
    html = _page('{"observation": ["temperature"]}', dark_mode=False, dt=900, ha=True)
    assert "const LAT = 48.1\n" in html and "const LON = -116.4\n" in html
    assert "document.documentElement.dataset.theme = false ?" in html and "if (true) document.documentElement" in html


# --- in a browser ---------------------------------------------------------------------------------------

def test_a_crafted_graph_url_runs_nothing_and_a_normal_one_still_draws():
    pw = pytest.importorskip("playwright.sync_api")
    from urllib.parse import quote, urlparse
    from fixture_harness import serve_api, graph_html
    origin = "http://wr.test"
    with pw.sync_playwright() as p:
        try:
            b = p.chromium.launch(args=["--no-sandbox"])
        except Exception as e:
            pytest.skip(f"chromium unavailable: {e}")
        ctx = b.new_context()

        def handle(route):
            u = urlparse(route.request.url)
            if u.path == "/graph/":
                r = app.graph(models=__import__("urllib.parse").parse.parse_qs(u.query)["models"][0], lat=48.1, lon=-116.4)
                if isinstance(r, str):
                    return route.fulfill(body=r, content_type="text/html; charset=utf-8")
                return route.fulfill(status=r.status_code, body=r.body, content_type="text/html; charset=utf-8")
            return serve_api(route)
        ctx.route(f"{origin}/**", handle)
        pg = ctx.new_page()
        evil = '{}</script><script>window.__pwned=1</script>'
        resp = pg.goto(f"{origin}/graph/?lat=48.1&lon=-116.4&fixture=1&models=" + quote(evil))
        assert resp.status == 400 and pg.evaluate("window.__pwned") is None
        assert "can't be shown" in pg.inner_text("body")
        pg.goto(f"{origin}/graph/?lat=48.1&lon=-116.4&fixture=1&models=" + quote('{"observation": ["temperature", "wind-speed"]}'))
        pg.wait_for_function("document.querySelectorAll('#graph svg path[stroke-width=\"2\"]').length === 2", timeout=30000)
        b.close()
