"""The wind layer on the server side: catalog, styling, sample data, bundles and pin graphs."""
import gzip
import json
import math
import struct

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jinja2")

from weather_radar.lib import framing as F                      # noqa: E402
import weather_radar.server.app as app                          # noqa: E402
from weather_radar.server import fixtures as fx                 # noqa: E402
from weather_radar.server import bundle, pointseries            # noqa: E402
from weather_radar.server.api.models import ensemble_class_for  # noqa: E402
from weather_radar.lib.models.nbm_model import NBMVectorEnsemble  # noqa: E402

Q = {"lat": "48.1", "lon": "-116.4", "width": "200", "height": "180", "dt": "3600"}
START = 1_800_000_000 // 3600 * 3600


@pytest.fixture(autouse=True)
def _fixed_clock(monkeypatch):
    monkeypatch.setattr(fx.time, "time", lambda: 1_800_000_000 + 0.0)


def _decode(body):
    recs = list(F.iter_records(gzip.decompress(body)))
    hdr = json.loads(recs[0].decode())
    frames = {}
    for r in recs[1:]:
        n = (len(r) - 8) // 2
        ints = struct.unpack_from("<%dh" % n, r, 8)
        frames[F.decode_frame_epoch(r)] = [None if i == hdr["sentinel"] else i / hdr["scale"] + hdr["offset"] for i in ints]
    return hdr, frames


class TestCatalog:
    def test_the_wind_arrows_are_a_layer_of_their_own(self):
        kind, label, attribute = app.MODEL_CATALOG["wind"]
        assert (kind, attribute, label) == ("vector", "wind", "Wind Vectors")
        assert "wind-speed" in app.MODEL_CATALOG and "wind-gust" in app.MODEL_CATALOG        # the washes stay

    def test_it_is_configured_as_arrows(self):
        cfg = app._model_config("wind")
        assert (cfg["kind"], cfg["attribute"], cfg["render_type"]) == ("vector", "wind", "arrows")
        assert cfg["color_ramp"] == app._RAMP_BLUES == app._profile("snowfall-amount")["color_ramp"]   # the snowfall total's

    def test_a_render_override_cannot_turn_it_into_a_wash(self):
        assert app._model_config("wind", render="heatmap")["render_type"] == "arrows"
        assert app._model_config("wind", render="isoband")["render_type"] == "arrows"

    def test_other_layers_are_unchanged(self):
        assert app._model_config("temperature")["render_type"] == "heatmap"
        assert app._model_config("wind-speed")["kind"] == "observation"

    def test_the_server_picks_the_vector_ensemble(self):
        assert ensemble_class_for("vector") is NBMVectorEnsemble

    def test_there_is_no_separate_wind_ramp_any_more(self):
        assert not hasattr(app, "_RAMP_WIND")


class TestBundlesAndGraphs:
    URL = "http://h/map/models/wind/?lat=48.1&lon=-116.4&width=200&height=180&dt=1800&pins=47.7,-116.7,Home"

    def test_a_watched_wind_url_builds_a_vector_bundle(self):
        p = bundle._params_for_url(self.URL)
        assert (p["model"], p["kind"], p["dt"]) == ("wind", "vector", 1800)

    def test_the_freshness_token_of_the_layer_is_known(self, monkeypatch):
        from weather_radar.lib import nbm
        monkeypatch.setattr(nbm, "latest_cycle", lambda force=False: ("20261111", "12"))
        monkeypatch.setattr(nbm, "_published_hours", lambda d, c: list(range(1, 49)))
        assert bundle._source_token("wind", "vector") == bundle._source_token("wind-u", "observation") is not None

    def test_a_pins_graph_on_the_wind_layer_is_a_graph_of_the_speed(self):
        # (each pin warms the minute series its graph button opens, and the hourly one: both of the wind SPEED)
        targets = pointseries.targets_for_url(self.URL)
        assert targets and {(k, a) for k, a, *_ in targets} == {
            ("observation" + pointseries.MINUTES, "wind-speed"), ("observation", "wind-speed")}


class TestSampleData:
    def test_the_range_is_a_speed_in_mph(self):
        status, _h, body, _m = fx.respond("/api/models/wind/type/range", {**Q, "kind": "vector"})
        rng = json.loads(body)
        assert status == 200 and rng["uom"] == "mph" and rng["min"] == 0.0 and rng["max"] == 30.0

    def test_a_frame_is_the_east_values_then_the_north_values_then_the_gusts_and_their_spread(self):
        _s, _h, body, _m = fx.respond("/api/models/wind/type/series/stream",
                                      {**Q, "kind": "vector", "start": str(START), "end": str(START + 7200)})
        hdr, frames = _decode(body)
        n = len(hdr["coords"]) // 4
        c = hdr["coords"]
        assert hdr["uom"] == "mph" and len(c) == 4 * n and c[:n] == c[n:2 * n] == c[2 * n:3 * n] == c[3 * n:]
        assert sorted(frames) == [START, START + 3600, START + 7200]
        for vals in frames.values():
            assert len(vals) == 4 * n and None not in vals
            speed = [math.hypot(u, v) for u, v in zip(vals[:n], vals[n:2 * n])]
            assert max(speed) <= 30.1 and max(speed) > 5                         # a real wind, within the layer's range
            gust, spread = vals[2 * n:3 * n], vals[3 * n:]
            assert all(g > s for g, s in zip(gust, speed))                       # gusts are stronger than the wind
            assert all(0 < sd < g for sd, g in zip(spread, gust))                # and their spread is a sensible size
            chance = [0.5 * (1 - math.erf((s + 11.5078 - g) / sd / math.sqrt(2))) for s, g, sd in zip(speed, gust, spread)]
            assert min(chance) < 0.25 and max(chance) > 0.6                      # (the sample spans a wide range of odds)

    def test_the_wind_blows_in_a_direction_that_varies(self):
        _s, _h, body, _m = fx.respond("/api/models/wind/type/series/stream",
                                      {**Q, "kind": "vector", "start": str(START + 12 * 3600), "end": str(START + 12 * 3600)})
        hdr, frames = _decode(body)
        vals = next(iter(frames.values()))
        n = len(vals) // 4
        headings = {round(math.degrees(math.atan2(u, v)) / 20) for u, v in zip(vals[:n], vals[n:2 * n]) if math.hypot(u, v) > 3}
        assert len(headings) > 3

    def test_scalar_layers_are_untouched(self):
        _s, _h, body, _m = fx.respond("/api/models/wind-speed/type/series/stream",
                                      {**Q, "kind": "observation", "start": str(START), "end": str(START)})
        hdr, frames = _decode(body)
        assert len(hdr["coords"]) == 400 and len(next(iter(frames.values()))) == 400


class TestPage:
    def test_the_map_page_offers_and_renders_the_wind_layer(self):
        from fixture_harness import map_html
        html = map_html("http://h/map/models/wind/?lat=48.1&lon=-116.4&width=200&height=180&fixture=1")
        assert "Wind Vectors" in html                                   # in the layer dropdown
        assert '"arrows"' in html or "arrows" in html                   # the render type the page switches on
