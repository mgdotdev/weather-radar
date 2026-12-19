"""Forecast sources injected into the pipeline (lib/source.py): the active one (an admin setting, else the
environment), what each one serves, the cache keys per source, the API and page wiring, the admin settings page,
and the hot cache building the active source."""
import pytest

from weather_radar.lib import source as sources
from weather_radar.lib import seriescache, locationstore
from weather_radar.lib.area import MapCoordinate, CoordinateArea


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(sources.ENV_DEFAULT, raising=False)
    monkeypatch.delenv(sources.ENV_ENABLED, raising=False)


# --- Selection ----------------------------------------------------------------------------------------------

class TestSelection:
    def test_registered(self):
        assert sources.names() == ["nbm", "ifs"]
        assert sources.active_name() == "nbm"

    def test_default_from_env(self, monkeypatch):
        monkeypatch.setenv(sources.ENV_DEFAULT, "IFS")
        assert sources.active_name() == "ifs"
        assert sources.get(None).name == "ifs" and sources.get("").name == "ifs"
        assert sources.get("nbm").name == "nbm"

    def test_bad_env_default_falls_back(self, monkeypatch):
        monkeypatch.setenv(sources.ENV_DEFAULT, "gfs")
        assert sources.active_name() == "nbm"

    def test_the_admin_setting_wins_over_the_env_default(self, monkeypatch):
        monkeypatch.setenv(sources.ENV_DEFAULT, "nbm")
        assert sources.set_active("ifs") == "ifs" and sources.active_name() == "ifs"
        assert sources.set_active(None) == "nbm"                      # (cleared: the env default again)

    def test_the_setting_is_seen_by_every_process(self):
        from weather_radar.lib import settings
        sources.set_active("ifs")
        settings._cache.update(key=None, values={})                    # (another worker: nothing in memory)
        assert sources.active_name() == "ifs"

    def test_an_unknown_choice_is_refused(self):
        with pytest.raises(sources.UnknownSource):
            sources.set_active("gfs")
        with pytest.raises(sources.UnknownSource):
            sources.normalize("gfs")

    def test_a_saved_choice_switched_off_is_ignored(self, monkeypatch):
        sources.set_active("ifs")
        monkeypatch.setenv(sources.ENV_ENABLED, "nbm")
        assert sources.active_name() == "nbm"

    def test_enabled_list(self, monkeypatch):
        monkeypatch.setenv(sources.ENV_ENABLED, "nbm")
        assert sources.names() == ["nbm"]
        with pytest.raises(sources.UnknownSource):
            sources.get("ifs")
        monkeypatch.setenv(sources.ENV_ENABLED, "ifs")
        monkeypatch.setenv(sources.ENV_DEFAULT, "nbm")         # (not enabled: the first enabled one)
        assert sources.active_name() == "ifs"


class TestSettingsFile:
    def test_round_trip_and_unknown_names(self, tmp_path):
        from weather_radar.lib import settings
        p = str(tmp_path / "s.json")
        assert settings.load(p) == {}
        assert settings.update({"forecast_source": "ifs"}, p) == {"forecast_source": "ifs"}
        assert settings.get("forecast_source", path=p) == "ifs"
        assert settings.update({"forecast_source": None}, p) == {}
        with pytest.raises(ValueError):
            settings.update({"nope": 1}, p)

    def test_an_unreadable_file_means_the_defaults(self, tmp_path):
        from weather_radar.lib import settings
        p = tmp_path / "s.json"
        p.write_text("{not json")
        assert settings.load(str(p)) == {}

    def test_written_private(self, tmp_path):
        import os, stat
        from weather_radar.lib import settings
        p = str(tmp_path / "s.json")
        settings.update({"forecast_source": "nbm"}, p)
        assert stat.S_IMODE(os.stat(p).st_mode) == 0o600


class TestCapabilities:
    def test_nbm(self):
        nbm = sources.get("nbm")
        assert nbm.supports("visibility") and nbm.supports("wind") and nbm.supports("wind-gust")
        assert nbm.vectors()["wind"][:2] == ("wind-u", "wind-v")

    def test_ifs(self):
        ifs = sources.get("ifs")
        assert ifs.supports("temperature") and ifs.supports("snowfall-amount") and ifs.supports("wind")
        assert not ifs.supports("visibility") and not ifs.supports("apparent-temperature")
        assert ifs.vectors() == {"wind": ("wind-u", "wind-v")}
        info = ifs.info()
        assert info["name"] == "ifs" and "temperature" in info["attributes"]


# --- Injection ------------------------------------------------------------------------------------------------

class _FakeSource(sources.ForecastSource):
    name = "fake"
    cache_tag = "fake"

    def __init__(self):
        self.calls = []

    def attributes(self):
        return frozenset({"temperature"})

    def fit_area_dense(self, area, attribute, accumulate=False, upsample=None):
        import numpy as np
        from scipy.interpolate import CubicSpline
        self.calls.append((attribute, accumulate))
        sp = CubicSpline([0.0, 3600.0, 7200.0], [1.0, 2.0, 3.0])
        return {"start": 0, "end": 7200, "points": [MapCoordinate(47.0, -116.0)], "splines": [sp],
                "units": "degF", "nonneg": False}

    def grid_mtime(self, attribute):
        return 0.0


def test_the_ensemble_fits_through_the_source_it_is_given():
    from weather_radar.lib.models.nbm_model import NBMObservationEnsemble, NBMAccumulationEnsemble
    fake = _FakeSource()
    area = CoordinateArea(MapCoordinate(47.0, -116.0), 1, 1)
    m = list(NBMObservationEnsemble(area, "temperature", fake).iter_points())
    assert len(m) == 1 and m[0].predict_epoch(3600) == pytest.approx(2.0)
    list(NBMAccumulationEnsemble(area, "temperature", fake).iter_points())
    assert fake.calls == [("temperature", False), ("temperature", True)]


# --- Cache keys -------------------------------------------------------------------------------------------------

class TestCacheKeys:
    def test_series_nbm_keys_are_unchanged(self):
        import hashlib, os
        sig = "|".join(["v%d" % seriescache.FORMAT_VERSION, "observation", "temperature", "47.000000",
                        "-116.000000", "3600"])
        expected = hashlib.sha256(sig.encode()).hexdigest()[:20] + ".json.gz"
        assert os.path.basename(seriescache.path_for("observation", "temperature", 47, -116, 3600)) == expected
        assert seriescache.path_for("observation", "temperature", 47, -116, 3600, source="nbm") == \
            seriescache.path_for("observation", "temperature", 47, -116, 3600)

    def test_series_ifs_keys_differ_but_air_quality_is_shared(self):
        a = seriescache.path_for("observation", "temperature", 47, -116, 3600, source="nbm")
        b = seriescache.path_for("observation", "temperature", 47, -116, 3600, source="ifs")
        assert a != b
        assert seriescache.path_for("aqi", "pm25", 47, -116, 3600, source="nbm") == \
            seriescache.path_for("aqi", "pm25", 47, -116, 3600, source="ifs")

    def test_the_active_source_moves_the_key(self, monkeypatch):
        nbm = seriescache.path_for("observation", "temperature", 47, -116, 3600)
        sources.set_active("ifs")
        assert seriescache.path_for("observation", "temperature", 47, -116, 3600) == \
            seriescache.path_for("observation", "temperature", 47, -116, 3600, source="ifs") != nbm

    def test_location_dirs(self):
        assert locationstore.dir_for(47, -116) == locationstore.dir_for(47, -116, source="nbm")
        assert locationstore.dir_for(47, -116, source="ifs") != locationstore.dir_for(47, -116, source="nbm")

    def test_bundles(self):
        pytest.importorskip("fastapi")
        from weather_radar.server import bundle
        k = bundle._bundle_key
        assert k("temperature", 47, -116, 100, 60, "observation") == k("temperature", 47, -116, 100, 60, "observation", "nbm")
        assert k("temperature", 47, -116, 100, 60, "observation", "ifs") != k("temperature", 47, -116, 100, 60, "observation")
        assert k("pm25", 47, -116, 100, 60, "aqi", "ifs") == k("pm25", 47, -116, 100, 60, "aqi")


# --- The hot cache builds every source ---------------------------------------------------------------------------

def test_the_builder_builds_the_active_source_only(monkeypatch):
    pytest.importorskip("jinja2")
    from weather_radar.server import bundle
    built = []
    monkeypatch.setattr(bundle, "_bundle_is_fresh", lambda *a: False)
    monkeypatch.setattr(bundle, "build_bundle", lambda model, lat, lon, w, h, kind, dt, source: built.append((model, source)) or "/d")
    url = "http://x/map/models/{}/?lat=47.7&lon=-116.7&width=100&height=60"
    for key in ("temperature", "visibility", "air-quality-pm25"):
        assert bundle.build_for_url(url.format(key)) is True
    assert built == [("temperature", "nbm"), ("visibility", "nbm"), ("pm25", "nbm")]
    built.clear()
    sources.set_active("ifs")
    for key in ("temperature", "visibility", "air-quality-pm25"):
        assert bundle.build_for_url(url.format(key)) is True             # (the IFS has no visibility: nothing to build)
    assert built == [("temperature", "ifs"), ("pm25", "ifs")]


def test_series_are_warmed_for_the_active_source(monkeypatch):
    pytest.importorskip("jinja2")
    from weather_radar.server import pointseries
    seen = []
    monkeypatch.setattr(pointseries, "warm", lambda kind, attr, lat, lon, dt, source=None: seen.append((kind, source)) or "fresh")
    pointseries.warm_url("http://x/location/?lat=47.7&lon=-116.7")
    assert {s for _k, s in seen} == {"nbm"}
    seen.clear()
    sources.set_active("ifs")
    pointseries.warm_url("http://x/location/?lat=47.7&lon=-116.7")
    assert {s for k, s in seen if k != "aqi"} == {"ifs"} and seen


# --- API and pages --------------------------------------------------------------------------------------------------

@pytest.fixture
def client(monkeypatch):
    pytest.importorskip("jinja2")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from weather_radar.server.api import models as api
    from weather_radar.server import app as pages
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    app.include_router(pages.router)
    return TestClient(app)


def test_the_api_uses_the_active_source_and_ignores_a_query_parameter(client, monkeypatch):
    from weather_radar.server import pointseries
    got = []
    monkeypatch.setattr(pointseries, "point_series", lambda *a: got.append(a) or {"features": []})
    client.get("/api/models/observation/params/temperature", params={"lat": 47, "lon": -116})
    r = client.get("/api/models/observation/params/temperature", params={"lat": 47, "lon": -116, "source": "ifs"})
    assert r.status_code == 200 and got[0][-1] == "nbm" and got[1][-1] == "nbm"
    sources.set_active("ifs")
    client.get("/api/models/observation/params/temperature", params={"lat": 47, "lon": -116, "source": "nbm"})
    assert got[2][-1] == "ifs"


def _page_json(html, name):
    import json, re
    m = re.search(r"const %s = (.*?);?\n" % name, html)
    return json.loads(m.group(1))


def test_the_map_lists_only_the_active_sources_layers_and_has_no_selector(client):
    nbm = client.get("/map/models/temperature/")
    assert "visibility" in {o["value"] for o in _page_json(nbm.text, "modelOptions")}
    sources.set_active("ifs")
    r = client.get("/map/models/temperature/", params={"source": "nbm"})        # (a parameter changes nothing)
    assert r.status_code == 200
    opts = {o["value"] for o in _page_json(r.text, "modelOptions")}
    assert "temperature" in opts and "snowfall-amount" in opts and "air-quality-pm25" in opts
    assert "visibility" not in opts and "apparent-temperature" not in opts
    for page in (nbm.text, r.text):
        assert "sourceSelect" not in page and "sourceOptions" not in page and "WR_SOURCE" not in page


def test_a_layer_the_active_source_lacks_goes_to_one_it_has(client):
    sources.set_active("ifs")
    r = client.get("/map/models/visibility/", params={"lat": 47, "lon": -116}, follow_redirects=False)
    assert r.status_code == 302
    assert r.headers["location"].startswith("http://testserver/map/models/temperature/?")
    assert "lat=47" in r.headers["location"] and "source" not in r.headers["location"]


def test_the_location_page_names_its_source_but_offers_no_choice(client):
    sources.set_active("ifs")
    r = client.get("/location/", params={"lat": 47, "lon": -116})
    assert r.status_code == 200 and 'id="source"' not in r.text and "WR_SOURCE" not in r.text
    assert _page_json(r.text, "SOURCE") == {"name": "ifs", "label": "ECMWF IFS"}


# --- The admin settings page ----------------------------------------------------------------------------------

@pytest.fixture
def admin(monkeypatch):
    pytest.importorskip("jinja2")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from weather_radar.server.api import admin as admin_api
    from weather_radar.server import app as pages
    monkeypatch.setattr(admin_api, "_authorize", lambda request: None)
    monkeypatch.setattr(pages, "_admin_authed", lambda request: True)
    app = FastAPI()
    app.include_router(admin_api.router, prefix="/api")
    app.include_router(pages.router)
    return TestClient(app)


def test_settings_api(admin, monkeypatch):
    monkeypatch.setenv(sources.ENV_DEFAULT, "nbm")
    body = admin.get("/api/admin/settings").json()["forecast_source"]
    assert (body["value"], body["saved"], body["default"]) == ("nbm", None, "nbm")
    assert [o["name"] for o in body["options"]] == ["nbm", "ifs"]
    body = admin.put("/api/admin/settings", json={"forecast_source": "ifs"}).json()["forecast_source"]
    assert (body["value"], body["saved"]) == ("ifs", "ifs") and sources.active_name() == "ifs"
    r = admin.put("/api/admin/settings", json={"forecast_source": "gfs"})
    assert r.status_code == 400 and sources.active_name() == "ifs"
    body = admin.put("/api/admin/settings", json={"clear": ["forecast_source"]}).json()["forecast_source"]
    assert (body["value"], body["saved"]) == ("nbm", None)
    assert admin.put("/api/admin/settings", json={"clear": ["nope"]}).status_code == 400


def test_settings_api_needs_the_admin(monkeypatch):
    pytest.importorskip("jinja2")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from weather_radar.server.api import admin as admin_api
    from weather_radar.lib import auth
    monkeypatch.setattr(auth, "admin_password_configured", lambda: True)
    app = FastAPI(); app.include_router(admin_api.router, prefix="/api")
    c = TestClient(app)
    assert c.get("/api/admin/settings").status_code == 401
    assert c.put("/api/admin/settings", json={"forecast_source": "ifs"}).status_code == 401
    assert sources.active_name() == "nbm"


def test_settings_page(admin):
    r = admin.get("/admin/settings")
    assert r.status_code == 200 and "Forecast source" in r.text and "/api/admin/settings" in r.text
    assert "/admin/settings" in admin.get("/admin").text


# --- Keep all sources hot ----------------------------------------------------------------------------------------

class TestKeepAllSourcesHot:
    def test_off_by_default_the_active_source_only(self):
        assert sources.keep_all_hot() is False and sources.hot_names() == ["nbm"]

    def test_on_every_source_the_active_one_first(self):
        sources.set_keep_all_hot(True)
        assert sources.hot_names() == ["nbm", "ifs"]
        sources.set_active("ifs")
        assert sources.hot_names() == ["ifs", "nbm"]
        sources.set_keep_all_hot(None)
        assert sources.hot_names() == ["ifs"]

    def test_only_enabled_sources(self, monkeypatch):
        sources.set_keep_all_hot(True)
        monkeypatch.setenv(sources.ENV_ENABLED, "nbm")
        assert sources.hot_names() == ["nbm"]

    def test_the_builder_passes_the_shown_source_first_then_the_others(self, monkeypatch):
        pytest.importorskip("jinja2")
        from weather_radar.lib import hotcache
        from weather_radar.server import bundle, pointseries, locationcache
        url = "http://h/map/models/temperature/?lat=47.7&lon=-116.7&width=100&height=60&pins=47.7%2C-116.7%2CHome"
        log = []
        monkeypatch.setattr(hotcache, "list_watched", lambda: {"urls": [url], "all_models": []})
        monkeypatch.setattr(bundle, "build_for_url", lambda u, source=None: log.append(("build", source)) or True)
        monkeypatch.setattr(pointseries, "warm_url", lambda u, all_models=False, sources=None:
                            log.append(("warm", tuple(sources or ()), all_models)))
        monkeypatch.setattr(locationcache, "refresh_future", lambda points, sources=None, keep=None:
                            log.append(("pages", tuple(sources), tuple(keep))))
        bundle._build_pass()
        assert log == [("build", "nbm"), ("warm", ("nbm",), False), ("warm", ("nbm",), True),
                       ("pages", ("nbm",), ("nbm",))]
        log.clear()
        sources.set_active("ifs")
        sources.set_keep_all_hot(True)
        bundle._build_pass()
        assert log == [("build", "ifs"), ("warm", ("ifs",), False), ("warm", ("ifs",), True),
                       ("pages", ("ifs",), ("ifs", "nbm")),
                       ("build", "nbm"), ("warm", ("nbm",), False), ("warm", ("nbm",), True),
                       ("pages", ("nbm",), ("ifs", "nbm"))]

    def test_a_location_page_kept_for_another_source_is_not_dropped(self, monkeypatch, tmp_path):
        pytest.importorskip("jinja2")
        from weather_radar.server import locationcache
        monkeypatch.setattr(locationstore, "LOCATION_ROOT", str(tmp_path))
        monkeypatch.setattr(locationcache, "build_future", lambda *a, **k: {"sig": "x"})
        monkeypatch.setattr(locationcache, "_data_sig", lambda name=None: [1.0])
        points = {(47.7, -116.7): set()}
        locationcache.refresh_future(points, series_for=lambda la, lo: {}, sources=["ifs"])
        ifs_dir = locationstore.dir_for(47.7, -116.7, source="ifs")
        import os
        assert os.path.isdir(ifs_dir)
        locationcache.refresh_future(points, series_for=lambda la, lo: {}, sources=["nbm"], keep=["nbm", "ifs"])
        assert os.path.isdir(ifs_dir)                                         # (kept: it is still hot)
        locationcache.refresh_future(points, series_for=lambda la, lo: {}, sources=["nbm"])
        assert not os.path.isdir(ifs_dir)                                     # (no longer kept: dropped)


def test_settings_api_keep_all_sources_hot(admin):
    body = admin.get("/api/admin/settings").json()["keep_all_sources_hot"]
    assert (body["value"], body["saved"], body["hot"]) == (False, None, ["nbm"])
    body = admin.put("/api/admin/settings", json={"keep_all_sources_hot": True}).json()
    assert body["keep_all_sources_hot"]["value"] is True and body["keep_all_sources_hot"]["hot"] == ["nbm", "ifs"]
    assert body["forecast_source"]["value"] == "nbm"                          # (the other setting: unchanged)
    body = admin.put("/api/admin/settings", json={"forecast_source": "ifs", "keep_all_sources_hot": False}).json()
    assert body["forecast_source"]["value"] == "ifs" and body["keep_all_sources_hot"]["hot"] == ["ifs"]
    admin.put("/api/admin/settings", json={"keep_all_sources_hot": True})
    body = admin.put("/api/admin/settings", json={"clear": ["forecast_source", "keep_all_sources_hot"]}).json()
    assert body["forecast_source"]["value"] == "nbm" and body["keep_all_sources_hot"]["value"] is False


# --- A watched URL with a layer a source doesn't have ---------------------------------------------------------

def test_a_layer_a_source_lacks_is_skipped_not_fitted_and_never_breaks_a_pass(monkeypatch, caplog, tmp_path):
    """Watched URLs that use layers the IFS has no data for (visibility, apparent temperature, gusts): a builder pass
    with the IFS shown and every source kept hot runs through, the IFS is never asked to fit those layers, and
    nothing is logged as a failure. Their series are just empty (the location page lists them as missing)."""
    pytest.importorskip("jinja2")
    import logging
    from weather_radar.lib import hotcache, bundlestore
    from weather_radar.server import bundle, locationcache, pointseries
    urls = [
        "http://h/map/models/visibility/?lat=47.7&lon=-116.7&width=100&height=60&pins=47.7%2C-116.7%2CHome",
        "http://h/map/models/wind/?lat=47.7&lon=-116.7&width=100&height=60&windGusts=1&pins=47.7%2C-116.7%2CHome",
        "http://h/map/models/apparent-temperature/?lat=47.7&lon=-116.7&width=100&height=60",
        "http://h/graph/?models=%7B%22observation%22%3A%5B%22visibility%22%2C%22wind-gust%22%5D%7D&lat=47.7&lon=-116.7",
        "http://h/location/?lat=47.7&lon=-116.7",
    ]
    monkeypatch.setattr(locationstore, "LOCATION_ROOT", str(tmp_path / "loc"))
    monkeypatch.setattr(seriescache, "SERIES_ROOT", str(tmp_path / "series"))
    monkeypatch.setattr(bundle, "BUNDLE_DIR", str(tmp_path / "b"))
    monkeypatch.setattr(bundlestore, "BUNDLE_ROOT", str(tmp_path / "b"))
    monkeypatch.setattr(hotcache, "list_watched", lambda: {"urls": urls, "all_models": [urls[0]]})
    ifs = sources.get("ifs")
    asked = []

    def fit(self, area, attribute, *a, **k):
        asked.append(attribute)
        return None                                          # (no data: the point is what is asked for)
    monkeypatch.setattr(type(ifs), "fit_area", fit)
    monkeypatch.setattr(type(ifs), "fit_area_dense", fit)
    monkeypatch.setattr(type(ifs), "cycle_token",
                        lambda self, a: 1.0 if self.supports(self.vectors().get(a, (a,))[0]) else 0.0)
    sources.set_active("ifs")
    sources.set_keep_all_hot(True)
    caplog.set_level(logging.WARNING)

    bundle._build_pass()
    locationcache.refresh_now(list(locationcache.hot_points(urls)))

    assert asked and all(ifs.supports(a) for a in asked), sorted(set(a for a in asked if not ifs.supports(a)))
    assert [r.getMessage() for r in caplog.records if r.exc_info] == []
    assert pointseries.point_series("observation", "visibility", 47.7, -116.7, 3600, "ifs") == \
        {"type": "FeatureCollection", "features": []}
    assert pointseries.minute_series("observation", "wind-gust", 47.7, -116.7, "ifs")["values"] == []
