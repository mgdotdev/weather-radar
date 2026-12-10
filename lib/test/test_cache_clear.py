"""The admin "Clear cache" button: it empties the COMPUTED caches (location pages, point series, map bundles) and
nothing else, through the cache writer, behind the admin login."""
import json
import os

import pytest

from weather_radar.lib import bundlestore, cacheclear, locationstore, seriescache


@pytest.fixture
def caches(monkeypatch, tmp_path):
    """Each cache root under a temp dir, with something in it, and the things that must survive next to them."""
    roots = {"locations": tmp_path / "loc", "series": tmp_path / "series", "bundles": tmp_path / "bundles"}
    monkeypatch.setattr(locationstore, "LOCATION_ROOT", str(roots["locations"]))
    monkeypatch.setattr(seriescache, "SERIES_ROOT", str(roots["series"]))
    monkeypatch.setattr(bundlestore, "BUNDLE_ROOT", str(roots["bundles"]))
    for d in roots.values():
        d.mkdir()
    (roots["locations"] / "abc").mkdir(); (roots["locations"] / "abc" / "now.json").write_text("{}")
    (roots["locations"] / "def").mkdir()
    for i in range(3):
        (roots["series"] / f"s{i}.json.gz").write_bytes(b"x")
    (roots["bundles"] / "b1").mkdir(); (roots["bundles"] / "b1" / "00001.bin.gz").write_bytes(b"x")
    keep = {"grib": tmp_path / "weather-radar-nbm" / "rec.grib2", "decoded": tmp_path / "weather-radar-nbm" / "rec.grib2.f32",
            "watch": tmp_path / "weather-radar-hotcache-urls.json", "tokens": tmp_path / "auth" / "tokens.json"}
    for p in keep.values():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"keep")
    return roots, keep


def test_it_empties_the_computed_caches_and_only_them(caches):
    roots, keep = caches
    assert cacheclear.clear() == {"locations": 2, "series": 3, "bundles": 1}
    assert all(d.is_dir() and not os.listdir(d) for d in roots.values())          # (empty, but there)
    assert all(p.read_bytes() == b"keep" for p in keep.values())
    assert cacheclear.clear() == {"locations": 0, "series": 0, "bundles": 0}       # (again: nothing to do)


def test_one_cache_can_be_cleared_alone_and_an_unknown_one_clears_nothing(caches):
    roots, _keep = caches
    assert cacheclear.clear(["series"]) == {"series": 3}
    assert os.listdir(roots["locations"]) and os.listdir(roots["bundles"])
    with pytest.raises(ValueError):
        cacheclear.clear(["bundles", "everything"])
    assert os.listdir(roots["bundles"])                                            # (refused before removing any)


def test_a_missing_cache_directory_is_simply_nothing_to_clear(caches, monkeypatch, tmp_path):
    monkeypatch.setattr(bundlestore, "BUNDLE_ROOT", str(tmp_path / "never-made"))
    assert cacheclear.clear(["bundles"]) == {"bundles": 0}


# --- through the real cache writer -------------------------------------------------------------------------

from test_cachewriter import writer   # noqa: E402,F401  (a real writer process)


@pytest.fixture
def writer_caches(caches, request):
    return caches, request.getfixturevalue("writer")          # (the roots are patched before the writer forks)


def test_the_writer_does_the_clearing(writer_caches):
    (roots, keep), (cw, _tmp) = writer_caches
    assert cw.clear_caches(["locations", "bundles"]) == {"locations": 2, "bundles": 1}
    assert not os.listdir(roots["locations"]) and os.listdir(roots["series"])
    with pytest.raises(ValueError):
        cw.clear_caches(["tokens"])
    assert keep["tokens"].read_bytes() == b"keep"


# --- the API -------------------------------------------------------------------------------------------------

@pytest.fixture
def client(caches, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from weather_radar.lib import auth, cachewriter
    import weather_radar.server.api.admin as admin

    def no_writer(*a, **k):
        raise cachewriter.WriterUnavailable("none")
    monkeypatch.setattr(cachewriter, "clear_caches", no_writer)
    monkeypatch.setattr(auth, "admin_password_configured", lambda: True)
    monkeypatch.setattr(auth, "verify_admin_session", lambda s: s == "good")
    a = FastAPI()
    a.include_router(admin.router, prefix="/api")
    return TestClient(a), caches[0]


def test_it_needs_the_admin_login(client):
    c, roots = client
    assert c.post("/api/admin/cache/clear", json={}).status_code == 401
    c.cookies.set("wr_admin", "bad")
    assert c.post("/api/admin/cache/clear", json={}).status_code == 401
    assert os.listdir(roots["series"])                                             # (nothing cleared)


def test_signed_in_it_clears_and_says_how_much(client):
    c, roots = client
    c.cookies.set("wr_admin", "good")
    r = c.post("/api/admin/cache/clear", json={})
    assert r.status_code == 200 and r.json() == {"removed": {"locations": 2, "series": 3, "bundles": 1}}
    r = c.post("/api/admin/cache/clear", json={"caches": ["series", "nope"]})
    assert r.status_code == 400


# --- the button ----------------------------------------------------------------------------------------------

pw = pytest.importorskip("playwright.sync_api")
from test_admin_hotcache_page import page, admin_html   # noqa: E402,F401  (the admin page with a stubbed API)


def _stub_clear(pg, status=200, removed=None):
    asked = []

    def handle(route):
        asked.append(route.request.method)
        body = {"removed": removed or {"locations": 4, "series": 120, "bundles": 1}} if status == 200 else {"detail": "boom"}
        route.fulfill(status=status, content_type="application/json", body=json.dumps(body))
    pg.context.route("**/api/admin/cache/clear", handle)
    return asked


def test_the_button_asks_first_then_clears_and_reports(page):
    pg, _posts, _wl = page
    asked = _stub_clear(pg)
    pg.once("dialog", lambda d: d.dismiss())                       # "Cancel": nothing happens
    pg.click("#clearBtn")
    pg.wait_for_timeout(300)
    assert asked == [] and pg.inner_text("#clearMsg") == ""
    pg.once("dialog", lambda d: d.accept())
    pg.click("#clearBtn")
    pg.wait_for_function("document.getElementById('clearMsg').textContent.startsWith('Cleared')")
    assert asked == ["POST"]
    assert pg.inner_text("#clearMsg") == "Cleared: 4 location pages, 120 point series, 1 map bundle."
    assert not pg.is_disabled("#clearBtn") and pg.errors == []


def test_a_failure_is_reported(page):
    pg, _posts, _wl = page
    _stub_clear(pg, status=500)
    pg.once("dialog", lambda d: d.accept())
    pg.click("#clearBtn")
    pg.wait_for_function("document.getElementById('clearMsg').textContent.startsWith('Clear failed')")
    assert "boom" in pg.inner_text("#clearMsg")
