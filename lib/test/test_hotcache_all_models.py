"""Keeping EVERY model of the legend's dropdown hot for a watched map URL.

A watched map URL keeps one model's bundle (and its pins' series) built. With the "every model" flag
set on it the builder also builds the others for the same area, so switching models in the legend is cheap."""
import json
from urllib.parse import urlparse, parse_qsl

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jinja2")                    # (the server app, which the builder and the admin page come from, needs it)

from weather_radar.lib import hotcache                                  # noqa: E402
import weather_radar.server.bundle as bundle                            # noqa: E402
from weather_radar.server.app import MODEL_CATALOG                      # noqa: E402

AREA = "?lat=48.1&lon=-116.4&width=200&height=180&dt=1800&pins=47.7,-116.7,Home"
MAP = "http://h/map/models/temperature/" + AREA
WIND = "http://h/map/models/wind/" + AREA
GRAPH = "http://h/graph/?models=%7B%7D&lat=48.1&lon=-116.4"
NORM = hotcache.normalize_watch_url(MAP)            # what the watch list stores (the query re-encoded)


def _model_of(url):
    return urlparse(url).path.split("/")[3]


class TestOtherModelUrls:
    def test_every_other_model_of_the_dropdown_is_listed_in_its_order(self):
        urls = bundle._other_model_urls(MAP)
        assert [_model_of(u) for u in urls] == [k for k in MODEL_CATALOG if k != "temperature"]

    def test_the_url_itself_is_not_among_them(self):
        assert MAP not in bundle._other_model_urls(MAP)
        assert "temperature" not in {_model_of(u) for u in bundle._other_model_urls(MAP)}

    def test_only_the_model_changes(self):
        for u in bundle._other_model_urls(MAP):
            a, b = urlparse(u), urlparse(MAP)
            assert (a.scheme, a.netloc, a.params, a.fragment) == (b.scheme, b.netloc, b.params, b.fragment)
            assert parse_qsl(a.query) == parse_qsl(b.query)                  # the area, dt, pins ... are all kept
            assert a.path == f"/map/models/{_model_of(u)}/"

    def test_each_one_builds_a_different_bundle_of_the_same_area(self):
        own = bundle._params_for_url(MAP)
        seen = {(own["model"], own["kind"])}
        keys = {bundle._bundle_key(own["model"], own["lat"], own["lon"], own["width"], own["height"], own["kind"])}
        for u in bundle._other_model_urls(MAP):
            p = bundle._params_for_url(u)
            assert (p["lat"], p["lon"], p["width"], p["height"], p["dt"]) == (own["lat"], own["lon"], own["width"], own["height"], own["dt"])
            assert (p["model"], p["kind"]) not in seen                       # nothing is built twice
            seen.add((p["model"], p["kind"]))
            keys.add(bundle._bundle_key(p["model"], p["lat"], p["lon"], p["width"], p["height"], p["kind"]))
        assert len(keys) == len(seen) == len(MODEL_CATALOG)                  # one bundle per dropdown entry

    def test_every_kind_in_the_dropdown_is_covered(self):
        kinds = {bundle._params_for_url(u)["kind"] for u in bundle._other_model_urls(MAP)}
        assert {"observation", "accumulation", "vector", "aqi"} <= kinds

    def test_it_works_from_any_model_the_wind_layer_included(self):
        urls = bundle._other_model_urls(WIND)
        assert "wind" not in {_model_of(u) for u in urls}
        assert len(urls) == len(MODEL_CATALOG) - 1
        assert bundle._params_for_url(urls[0])["kind"] == "observation"      # temperature, the first in the dropdown

    def test_an_unknown_model_in_the_url_still_gets_all_the_known_ones(self):
        urls = bundle._other_model_urls("http://h/map/models/something-new/" + AREA)
        assert [_model_of(u) for u in urls] == list(MODEL_CATALOG)

    def test_a_graph_or_other_url_has_none(self):
        assert bundle._other_model_urls(GRAPH) == []
        assert bundle._other_model_urls("http://h/health") == []
        assert bundle._other_model_urls("http://h/map/models/temperature/") == []     # no lat/lon: not bundleable


@pytest.fixture
def pass_log(monkeypatch):
    """Record what a builder pass does, in order, instead of doing it."""
    from weather_radar.server import pointseries
    log = []
    monkeypatch.setattr(bundle, "build_for_url", lambda url, source=None: log.append(("build", url)) or True)
    monkeypatch.setattr(pointseries, "warm_url", lambda url, all_models=False, sources=None:
                        None if all_models else log.append(("warm", url)))   # (pins' location pages: test_location_prewarm)
    return log


def _listing(monkeypatch, urls, every=None):
    out = {"urls": urls}
    if every is not None:
        out["all_models"] = every
    monkeypatch.setattr(hotcache, "list_watched", lambda: out)


class TestBuilderPass:
    def test_an_unflagged_url_is_built_and_warmed_as_before(self, pass_log, monkeypatch):
        _listing(monkeypatch, [MAP, GRAPH], every=[])
        bundle._build_pass()
        assert pass_log == [("build", MAP), ("warm", MAP), ("build", GRAPH), ("warm", GRAPH)]

    def test_a_listing_without_the_key_is_still_understood(self, pass_log, monkeypatch):
        _listing(monkeypatch, [MAP])                      # (what an older writer sends)
        bundle._build_pass()
        assert pass_log == [("build", MAP), ("warm", MAP)]

    def test_a_flagged_url_gets_every_other_model_built_and_its_pins_warmed(self, pass_log, monkeypatch):
        _listing(monkeypatch, [MAP], every=[MAP])
        bundle._build_pass()
        others = bundle._other_model_urls(MAP)
        assert pass_log[:2] == [("build", MAP), ("warm", MAP)]
        assert pass_log[2:] == [step for u in others for step in (("build", u), ("warm", u))]
        assert len(others) == len(MODEL_CATALOG) - 1

    def test_what_is_open_is_refreshed_before_the_other_models_are_built(self, pass_log, monkeypatch):
        """A long first build of everything must not delay the refresh of the models in use."""
        other = "http://h/map/models/snowfall-amount/?lat=47.0&lon=-116.0&width=100&height=100"
        _listing(monkeypatch, [MAP, other], every=[MAP])
        bundle._build_pass()
        built = [u for what, u in pass_log if what == "build"]
        assert built[:2] == [MAP, other]                  # both watched URLs first ...
        assert built[2:] == bundle._other_model_urls(MAP)  # ... then the extra models of the flagged one

    def test_only_the_flagged_url_gets_them(self, pass_log, monkeypatch):
        other = "http://h/map/models/snowfall-amount/?lat=47.0&lon=-116.0&width=100&height=100"
        _listing(monkeypatch, [MAP, other], every=[other])
        bundle._build_pass()
        built = [u for what, u in pass_log if what == "build"]
        assert built == [MAP, other] + bundle._other_model_urls(other)

    def test_a_flagged_graph_url_adds_nothing(self, pass_log, monkeypatch):
        _listing(monkeypatch, [GRAPH], every=[GRAPH])
        bundle._build_pass()
        assert pass_log == [("build", GRAPH), ("warm", GRAPH)]

    def test_a_flag_on_a_url_that_is_not_watched_is_ignored(self, pass_log, monkeypatch):
        _listing(monkeypatch, [MAP], every=[WIND])
        bundle._build_pass()
        assert pass_log == [("build", MAP), ("warm", MAP)]

    def test_one_model_failing_does_not_stop_the_rest(self, pass_log, monkeypatch):
        from weather_radar.server import pointseries
        calls = []

        def build(url, source=None):
            calls.append(url)
            if _model_of(url) == "dewpoint":
                raise RuntimeError("no data for that")
            return True
        monkeypatch.setattr(bundle, "build_for_url", build)
        monkeypatch.setattr(pointseries, "warm_url", lambda url, all_models=False, sources=None: (_ for _ in ()).throw(RuntimeError("x")))
        _listing(monkeypatch, [MAP], every=[MAP])
        bundle._build_pass()
        assert [_model_of(u) for u in calls] == list(MODEL_CATALOG)           # all 17 were tried

    def test_the_flag_is_read_again_every_pass(self, pass_log, monkeypatch):
        _listing(monkeypatch, [MAP], every=[MAP])
        bundle._build_pass()
        n_on = len(pass_log)
        pass_log.clear()
        _listing(monkeypatch, [MAP], every=[])
        bundle._build_pass()
        assert n_on == 2 * len(MODEL_CATALOG) and len(pass_log) == 2


class TestAdminApi:
    @pytest.fixture
    def client(self, monkeypatch, tmp_path):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from weather_radar.server.api import admin
        wl = hotcache.WatchList()
        monkeypatch.setattr(hotcache, "WATCHLIST_PATH", str(tmp_path / "w.json"))
        monkeypatch.setattr(admin, "_authorize", lambda request: None)
        monkeypatch.setattr(hotcache, "watch", lambda url, all_models=None: json.loads(wl.watch(url, all_models)))
        monkeypatch.setattr(hotcache, "unwatch", lambda url: json.loads(wl.unwatch(url)))
        monkeypatch.setattr(hotcache, "list_watched", lambda: json.loads(wl.list_watched()))
        app = FastAPI()
        app.include_router(admin.router, prefix="/api")
        return TestClient(app)

    def test_adding_with_the_box_ticked_keeps_every_model_hot(self, client):
        r = client.post("/api/admin/hotcache", json={"url": MAP, "all_models": True})
        assert r.status_code == 200 and r.json() == {"ok": True}
        assert client.get("/api/admin/hotcache").json() == {"urls": [NORM], "all_models": [NORM]}

    def test_adding_without_it_does_not_and_does_not_switch_it_off_later(self, client):
        client.post("/api/admin/hotcache", json={"url": MAP})
        assert client.get("/api/admin/hotcache").json()["all_models"] == []
        client.post("/api/admin/hotcache", json={"url": MAP, "all_models": True})
        client.post("/api/admin/hotcache", json={"url": MAP})                  # e.g. the map's "Add to Hot Cache"
        assert client.get("/api/admin/hotcache").json()["all_models"] == [NORM]

    def test_it_can_be_turned_off_for_a_url(self, client):
        client.post("/api/admin/hotcache", json={"url": MAP, "all_models": True})
        client.post("/api/admin/hotcache", json={"url": MAP, "all_models": False})
        assert client.get("/api/admin/hotcache").json() == {"urls": [NORM], "all_models": []}

    def test_a_bad_url_is_still_refused(self, client):
        r = client.post("/api/admin/hotcache", json={"url": "http://h/map/models/temperature/?width=1", "all_models": True})
        assert r.status_code == 400

    def test_a_value_that_is_not_a_boolean_is_refused(self, client):
        r = client.post("/api/admin/hotcache", json={"url": MAP, "all_models": "sometimes"})
        assert r.status_code == 422

    def test_removing_the_url_removes_the_flag(self, client):
        client.post("/api/admin/hotcache", json={"url": MAP, "all_models": True})
        client.delete("/api/admin/hotcache", params={"url": MAP})
        assert client.get("/api/admin/hotcache").json() == {"urls": [], "all_models": []}


class TestRealBundlesAreBuilt:
    """The builder pass with the REAL builders over synthetic grids (NBM and NAQFC): a flagged URL ends up with a
    bundle on disk for every model of the dropdown, air quality included, each of its own kind; an unflagged
    one with just its own."""

    @pytest.fixture
    def world(self, monkeypatch, tmp_path):
        import time
        import numpy as np
        from scipy.spatial import cKDTree
        from weather_radar.lib import nbm, bundlestore
        from weather_radar.server import pointseries

        monkeypatch.setattr(bundle, "BUNDLE_DIR", str(tmp_path / "bundles"))
        monkeypatch.setattr(bundlestore, "BUNDLE_ROOT", str(tmp_path / "bundles"))
        monkeypatch.setenv("WR_FORECAST_SOURCES", "nbm")      # (these grids are the NBM's)
        monkeypatch.setattr(pointseries, "warm_url", lambda url, all_models=False, sources=None: {})
        monkeypatch.setattr(nbm, "latest_cycle", lambda force=False: ("20261111", "12"))
        monkeypatch.setattr(nbm, "_published_hours", lambda d, c: list(range(1, 49)))
        monkeypatch.setattr(nbm, "grid_mtime", lambda attr: 1.0)

        n, hours = 3, 8
        t0 = int(time.time()) // 3600 * 3600
        cells = [(47.9 + i * 0.1, -116.5 + j * 0.1) for i in range(n) for j in range(n)]
        tree = cKDTree(np.array(cells, dtype=float))

        def grid(attr):
            def value(c, h):
                if attr == "wind-direction":
                    return 200.0 + 10 * h
                if attr == "wind-gust-spread":
                    return 2.0 + 0.1 * c
                if attr in ("snowfall-amount", "quantitative-precipitation"):
                    return 0.1 * (h + 1) + 0.01 * c
                if attr in ("wind-speed", "wind-gust"):
                    return 5.0 + 0.1 * c + 0.2 * h
                return 280.0 + 0.1 * c + h
            return {"key": ("20261111", "12", attr), "tree": tree, "init": t0 - 3600, "retry_at": None,
                    "frames": [(t0 + h * 3600, np.array([value(c, h) for c in range(n * n)], dtype=float)) for h in range(hours)]}
        grids = {attr: grid(attr) for attr in nbm.ELEMENTS}
        monkeypatch.setattr(nbm, "_load_grid", lambda attr: grids.get(attr))

        # NAQFC (air quality): a synthetic hourly concentration grid for each pollutant on the same cells
        from weather_radar.lib import aqi
        naqfc = {"size": 1, "tree": tree,
                 "frames": [(t0 + h * 3600, np.array([8.0 + c + 0.5 * h for c in range(n * n)], dtype=float)) for h in range(hours)]}
        monkeypatch.setattr(aqi, "ensure_grid", lambda pollutant="pm25": naqfc if pollutant in aqi.POLLUTANTS else None)
        monkeypatch.setattr(aqi, "_prior_frames", lambda pollutant: None)
        monkeypatch.setattr(aqi, "disk_cycle_token", lambda pollutant: 1_796_000_000.0)
        monkeypatch.setattr(aqi, "cycle_token_in_use", lambda pollutant: 1_796_000_000.0)
        return tmp_path / "bundles"

    @staticmethod
    def _built(root):
        import os
        from weather_radar.lib import bundlestore
        out = set()
        for d in os.listdir(root) if os.path.isdir(root) else []:
            for _, _, meta in bundlestore.layers(os.path.join(root, d)):
                m = meta.get("meta", {}) if isinstance(meta, dict) else {}
                out.add((m.get("model"), m.get("kind")))
        return out

    URL = "http://h/map/models/temperature/?lat=48.0&lon=-116.4&width=20&height=20&dt=3600"

    def test_an_unflagged_url_builds_only_its_own_model(self, world, monkeypatch):
        _listing(monkeypatch, [self.URL], every=[])
        bundle._build_pass()
        assert self._built(world) == {("temperature", "observation")}

    def test_a_flagged_url_builds_every_model_of_the_dropdown_each_of_its_own_kind(self, world, monkeypatch):
        _listing(monkeypatch, [self.URL], every=[self.URL])
        bundle._build_pass()
        built = self._built(world)
        wanted = {(attr, kind) for kind, _label, attr in MODEL_CATALOG.values()}      # all 17, air quality included
        assert built == wanted, (sorted(wanted - built), sorted(built - wanted))
        assert ("wind", "vector") in built and ("snowfall-amount", "accumulation") in built
        assert ("quantitative-precipitation", "observation") in built          # the rate layer is its own bundle
        assert {m for m, k in built if k == "aqi"} == {"pm25", "ozone", "pm25-nowcast", "ozone-nowcast"}

    def test_each_air_quality_bundle_is_a_full_forecast_in_aqi_units(self, world, monkeypatch):
        _listing(monkeypatch, [self.URL], every=[self.URL])
        bundle._build_pass()
        for key in ("air-quality-pm25", "air-quality-ozone", "air-quality-pm25-nowcast", "air-quality-ozone-nowcast"):
            p = bundle._params_for_url(self.URL.replace("/temperature/", f"/{key}/"))
            assert p["kind"] == "aqi"
            rng = bundle.read_bundle_range(p["model"], p["lat"], p["lon"], p["width"], p["height"], p["kind"])
            assert rng is not None and rng["uom"] == "AQI" and rng["max"] == 300, key

    def test_a_second_pass_finds_everything_fresh_and_builds_nothing(self, world, monkeypatch):
        _listing(monkeypatch, [self.URL], every=[self.URL])
        bundle._build_pass()
        calls = []
        real = bundle.build_bundle
        monkeypatch.setattr(bundle, "build_bundle", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
        bundle._build_pass()
        assert calls == []                                     # all 17 are current: nothing is rebuilt

    def test_the_bundles_are_what_switching_models_would_read(self, world, monkeypatch):
        """Each model's bundle sits where the live endpoint looks for that model, at this area."""
        _listing(monkeypatch, [self.URL], every=[self.URL])
        bundle._build_pass()
        for key, (kind, _label, attr) in MODEL_CATALOG.items():
            p = bundle._params_for_url(self.URL.replace("/temperature/", f"/{key}/"))
            assert bundle.read_bundle_range(p["model"], p["lat"], p["lon"], p["width"], p["height"], p["kind"]) is not None, key
