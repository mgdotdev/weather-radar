"""The hot cache and the location page: what a watched URL keeps warm for it, and when the builder does it."""
import pytest

pytest.importorskip("jinja2")
from weather_radar.server import pointseries, bundle  # noqa: E402

PINS = "&pins=48.1%2C-116.4%2CHome%3B47.8%2C-116.0%2CLake"
MAP = "http://h/map/models/temperature/?lat=48.1&lon=-116.4&width=200&height=180&dt=3600" + PINS


def test_a_location_url_keeps_every_series_its_page_reads_warm():
    got = pointseries.targets_for_url("http://h/location/?lat=47.67&lon=-116.78&name=Home&theme=dark")
    assert {(k, a) for k, a, *_ in got} == set(pointseries.OUTLOOK_SOURCES.values())
    assert all((la, lo) == (47.67, -116.78) for _k, _a, la, lo, _dt in got)
    # (the weather and air series hourly; the charted lines' smooth curves at a finer step, as well)
    assert {(a, dt) for _k, a, _la, _lo, dt in got if dt != pointseries.OUTLOOK_STEP} == \
        {(a, pointseries.OUTLOOK_CURVE_STEP) for a in ("temperature", "apparent-temperature", "wind-speed",
                                                         "wind-gust", "pm25", "ozone")}
    assert len(got) == len(pointseries.OUTLOOK_SOURCES) + len(pointseries.OUTLOOK_CURVES) == 20


def test_the_location_targets_are_exactly_what_the_page_fetches():
    """(what the builder warms must be what /api/models/outlook then reads, or the warm is wasted)"""
    asked = []
    pointseries.outlook_series(47.67, -116.78, fetch=lambda kind, attr, lat, lon, dt: asked.append((kind, attr, lat, lon, dt)))
    assert sorted(asked) == sorted(pointseries.location_targets(47.67, -116.78))


@pytest.mark.parametrize("url", ["http://h/location/?lat=95&lon=0", "http://h/location/?lat=x&lon=0", "http://h/location/?lon=3",
                                 "http://h/location/?lat=10&lon=-200"])
def test_a_location_url_with_no_real_place_keeps_nothing_warm(url):
    assert pointseries.targets_for_url(url) == []


def test_a_maps_pins_get_their_location_page_only_when_the_map_is_kept_hot_for_every_model():
    plain = pointseries.targets_for_url(MAP)
    every = pointseries.targets_for_url(MAP, all_models=True)
    assert {a for _k, a, *_ in plain} == {"temperature"}
    extra = set(every) - set(plain)
    want = set(pointseries.location_targets(48.1, -116.4)) | set(pointseries.location_targets(47.8, -116.0))
    assert extra == want - set(plain)                     # (the pins' hourly temperature was warmed already)
    assert set(plain) <= set(every)


def test_the_builder_warms_every_maps_pins_location_pages_after_the_other_models(monkeypatch):
    from weather_radar.lib import hotcache
    other = "http://h/map/models/wind/?lat=1&lon=2"
    plain_map = "http://h/map/models/dewpoint/?lat=3&lon=4&pins=3%2C4%2CX"
    monkeypatch.setattr(hotcache, "list_watched", lambda: {"urls": [MAP, plain_map], "all_models": [MAP]})
    monkeypatch.setattr(bundle, "_other_model_urls", lambda url: [other] if url == MAP else [])
    calls = []
    monkeypatch.setattr(bundle, "build_for_url", lambda url, source=None: calls.append(("build", url)))
    monkeypatch.setattr(pointseries, "warm_url", lambda url, all_models=False, sources=None: calls.append(("warm", url, all_models)))
    from weather_radar.server import locationcache
    monkeypatch.setattr(locationcache, "refresh_future", lambda points, sources=None, keep=None: calls.append(("pages", sorted(points))))
    bundle._build_pass()
    assert calls == [("build", MAP), ("warm", MAP, False), ("build", plain_map), ("warm", plain_map, False),
                     ("build", other), ("warm", other, False), ("warm", MAP, True), ("warm", plain_map, True),
                     ("pages", [(3.0, 4.0), (47.8, -116.0), (48.1, -116.4)])]


def test_warm_url_warms_each_location_series_once(monkeypatch):
    monkeypatch.setenv("WR_FORECAST_SOURCES", "nbm")      # (every source's: test_forecast_source)
    seen = []
    monkeypatch.setattr(pointseries, "warm", lambda *t: seen.append(t) or "built")
    counts = pointseries.warm_url("http://h/location/?lat=47.67&lon=-116.78")
    assert counts == {"built": 20} and len(set(seen)) == 20
