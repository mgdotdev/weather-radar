"""The wind as vector components: derived from NBM's speed and direction, fit like any scalar, and
served as a two-component `vector` layer through the same ensemble contract."""
import math

import numpy as np
import pytest

from weather_radar.lib import nbm, framing
from weather_radar.lib.models import ensemble_kinds
from weather_radar.lib.models.nbm_model import NBMVectorEnsemble, frame_evaluator

MPH = nbm._MS_TO_MPH(1.0)


class TestComponents:
    @pytest.mark.parametrize("direction, east, north", [
        (0, 0, -1),        # from the north: blows toward the south
        (90, -1, 0),       # from the east: blows west
        (180, 0, 1),       # from the south: blows north
        (270, 1, 0),       # from the west: blows east
        (45, -math.sqrt(0.5), -math.sqrt(0.5)),      # from the northeast: blows southwest
    ])
    def test_the_direction_is_where_the_wind_comes_from(self, direction, east, north):
        u, v = nbm.wind_components(10.0, direction)
        assert (float(u), float(v)) == pytest.approx((10 * east, 10 * north), abs=1e-9)

    def test_the_speed_is_preserved(self):
        rng = np.random.default_rng(1)
        s, d = rng.uniform(0, 40, 500), rng.uniform(0, 360, 500)
        u, v = nbm.wind_components(s, d)
        assert np.hypot(u, v) == pytest.approx(s)

    def test_a_missing_input_makes_both_components_missing(self):
        u, v = nbm.wind_components([5.0, np.nan, 5.0, 9999.0], [90.0, 90.0, np.nan, 90.0])
        assert u[0] != nbm._FILL and (u[1:] == nbm._FILL).all() and (v[1:] == nbm._FILL).all()

    def test_a_calm_wind_is_zero_whatever_the_direction(self):
        u, v = nbm.wind_components(np.zeros(4), [0, 90, 200, 359.9])
        assert np.allclose(u, 0) and np.allclose(v, 0)

    def test_angles_that_wrap_do_not_swing_through_the_opposite_direction(self):
        # 350 -> 10 degrees is a 20 degree change; its components stay close together
        (u1, v1), (u2, v2) = nbm.wind_components(10, 350), nbm.wind_components(10, 10)
        assert math.hypot(float(u1 - u2), float(v1 - v2)) < 4


def _stub(monkeypatch, n=3, hours=8, speed=lambda c, h: 5.0 + c * 0.1, direction=lambda c, h: 200.0 + 10 * h,
          gust=lambda c, h: 9.0 + c * 0.2, spread=lambda c, h: 2.0 + c * 0.1, with_gust=True, with_spread=True):
    from scipy.spatial import cKDTree
    import time
    t0 = int(time.time()) // 3600 * 3600
    cells = [(45.6 + i * 0.1, -118.8 + j * 0.1) for i in range(n) for j in range(n)]
    tree = cKDTree(np.array(cells, dtype=float))
    def grid(fn):
        return {"key": ("20261111", "12", "x"), "tree": tree, "init": t0 - 3600, "retry_at": None,
                "frames": [(t0 + h * 3600, np.array([fn(c, h) for c in range(n * n)], dtype=float)) for h in range(hours)]}
    grids = {"wind-speed": grid(speed), "wind-direction": grid(direction)}
    if with_gust:
        grids["wind-gust"] = grid(gust)
    if with_spread:
        grids["wind-gust-spread"] = grid(spread)
    monkeypatch.setattr(nbm, "_load_grid", lambda attr: grids.get(attr))
    monkeypatch.setattr(nbm, "grid_mtime", lambda attr: 1.0)
    return t0


class _Area:
    def __init__(self, n):
        from weather_radar.lib.area import MapCoordinate
        self.map_coordinates = [MapCoordinate(45.6 + i * 0.1, -118.8 + j * 0.1) for i in range(n) for j in range(n)]
        self.requested_bounds = None


class TestFit:
    def test_each_component_is_a_normal_fitted_element(self, monkeypatch):
        t0 = _stub(monkeypatch, n=3)
        fits = {a: nbm.fit_area(_Area(3), a) for a in ("wind-u", "wind-v")}
        for a, fit in fits.items():
            assert fit is not None and len(fit["points"]) == 9 and fit["units"] == "mph" and fit["nonneg"] is False
        # at a knot the fitted components are the displayed (mph) components of that hour's wind
        h = 3
        u, v = nbm.wind_components(5.0, 200.0 + 10 * h)
        assert float(fits["wind-u"]["splines"][0](t0 + h * 3600)) == pytest.approx(float(u) * MPH, abs=1e-6)
        assert float(fits["wind-v"]["splines"][0](t0 + h * 3600)) == pytest.approx(float(v) * MPH, abs=1e-6)

    def test_below_zero_components_are_kept(self, monkeypatch):
        # a westerly blows toward the east (u > 0), an easterly toward the west (u < 0): both survive the fit
        t0 = _stub(monkeypatch, n=1, direction=lambda c, h: 90.0)
        fit = nbm.fit_area(_Area(1), "wind-u")
        assert float(fit["splines"][0](t0 + 2 * 3600)) < -10

    def test_a_cell_missing_its_direction_is_dropped(self, monkeypatch):
        _stub(monkeypatch, n=2, direction=lambda c, h: 9999.0 if c == 0 else 180.0)
        assert len(nbm.fit_area(_Area(2), "wind-u")["points"]) == 3

    def test_no_direction_grid_means_no_fit(self, monkeypatch):
        _stub(monkeypatch, n=2)
        real = nbm._load_grid
        monkeypatch.setattr(nbm, "_load_grid", lambda attr: None if attr == "wind-direction" else real(attr))
        assert nbm.fit_area(_Area(2), "wind-u") is None

    def test_the_vector_layer_is_supported_through_its_components(self):
        assert nbm.supports("wind") and nbm.supports("wind-u") and nbm.supports("wind-v")
        assert nbm.VECTORS["wind"] == ("wind-u", "wind-v", "wind-gust", "wind-gust-spread")
        assert nbm.ELEMENTS["wind-gust"]["var"] == "GUST" and nbm.ELEMENTS["wind-gust-spread"]["var"] == "GUSTSD"

    def test_the_freshness_checks_follow_the_first_component(self, monkeypatch):
        monkeypatch.setattr(nbm, "latest_cycle", lambda force=False: ("20261111", "12"))
        monkeypatch.setattr(nbm, "_published_hours", lambda d, c: list(range(1, 49)))
        assert nbm.cycle_token("wind") == nbm.cycle_token("wind-u") > 0
        assert nbm.cycle_token("wind") != 0.0


class TestVectorEnsemble:
    def _ens(self, monkeypatch, n=3, **kw):
        t0 = _stub(monkeypatch, n=n, **kw)
        return t0, NBMVectorEnsemble(_Area(n), "wind")

    def test_it_is_the_vector_kind(self):
        assert ensemble_kinds()["vector"] is NBMVectorEnsemble

    def test_a_frame_is_the_east_values_then_the_north_values_then_the_gusts_and_their_spread(self, monkeypatch):
        t0, ens = self._ens(monkeypatch, n=3)
        models = list(ens.iter_points())
        assert ens.point_count == 9 and ens.components == 4 and len(models) == 36
        coords = [(m.model[2].lat, m.model[2].lon) for m in models]
        assert coords[:9] == coords[9:18] == coords[18:27] == coords[27:]   # the lattice, four times, in the same order
        frame = frame_evaluator(models)(t0 + 3 * 3600)
        u, v = nbm.wind_components(5.0, 230.0)
        assert frame[0] == pytest.approx(float(u) * MPH, abs=1e-6) and frame[9] == pytest.approx(float(v) * MPH, abs=1e-6)
        assert frame[18] == pytest.approx(9.0 * MPH, abs=1e-6)          # the gust speed, in mph
        assert frame[27] == pytest.approx(2.0 * MPH, abs=1e-6)          # and its spread, in mph

    @pytest.mark.parametrize("missing", ["with_gust", "with_spread"])
    def test_without_either_gust_field_the_layer_is_just_the_wind(self, monkeypatch, missing):
        _stub(monkeypatch, n=3, **{missing: False})
        ens = NBMVectorEnsemble(_Area(3), "wind")
        assert ens.point_count == 9 and ens.components == 2 and len(list(ens.iter_points())) == 18   # (never a gust-less 3rd block)
        assert ens.value_range(samples=4) is not None

    def test_the_range_is_still_the_wind_not_the_gust(self, monkeypatch):
        _t0, ens = self._ens(monkeypatch, n=2, speed=lambda c, h: 4.0, gust=lambda c, h: 40.0)
        rng = ens.value_range(samples=4)
        assert rng["max"] == pytest.approx(4 * MPH, rel=0.02)

    def test_the_range_is_the_magnitude_of_the_wind(self, monkeypatch):
        t0, ens = self._ens(monkeypatch, n=2, speed=lambda c, h: 4.0 + 2.0 * c)   # 4..10 m/s whatever the direction
        rng = ens.value_range(samples=8)
        assert rng["uom"] == "mph"
        assert rng["min"] == pytest.approx(4 * MPH, rel=0.02) and rng["max"] == pytest.approx(10 * MPH, rel=0.02)
        assert rng["start"] and rng["end"] > rng["start"]

    def test_the_range_does_not_depend_on_the_direction(self, monkeypatch):
        a = self._ens(monkeypatch, n=2, direction=lambda c, h: 10.0)[1].value_range(samples=6)
        b = self._ens(monkeypatch, n=2, direction=lambda c, h: 250.0 + 30 * h)[1].value_range(samples=6)
        assert (a["min"], a["max"]) == pytest.approx((b["min"], b["max"]), rel=1e-3)

    def test_the_frames_survive_the_wire_encoding(self, monkeypatch):
        t0, ens = self._ens(monkeypatch, n=3)
        models = list(ens.iter_points())
        scale, offset = framing.choose_scale("mph")
        payload = framing.encode_frame(t0 + 3 * 3600, frame_evaluator(models)(t0 + 3 * 3600), scale, offset)
        n = (len(payload) - 8) // 2
        assert n == 36
        back = np.frombuffer(payload[8:], dtype="<i2") / scale
        assert back == pytest.approx(frame_evaluator(models)(t0 + 3 * 3600), abs=0.06)       # 0.1 mph resolution

    def test_a_missing_component_grid_gives_nothing(self, monkeypatch):
        _stub(monkeypatch, n=2)
        real = nbm._load_grid
        monkeypatch.setattr(nbm, "_load_grid", lambda attr: None if attr == "wind-direction" else real(attr))
        ens = NBMVectorEnsemble(_Area(2), "wind")
        assert list(ens.iter_points()) == [] and ens.value_range() is None


class TestGustSpreadRecord:
    IDX = [
        "1:0:d=2026120218:GUST:10 m above ground:24 hour fcst:",
        "2:1000:d=2026120218:GUST:10 m above ground:24 hour fcst:ens std dev",
        "3:2500:d=2026120218:WIND:10 m above ground:24 hour fcst:",
    ]

    def test_the_gust_itself_is_the_untagged_record(self):
        assert nbm._find_record_range(self.IDX, "GUST", "10 m above ground") == (0, 999)

    def test_the_spread_is_the_record_tagged_ens_std_dev(self):
        assert nbm._find_record_range(self.IDX, "GUSTSD", "10 m above ground") == (1000, 2499)

    def test_the_spread_has_its_own_cache_file(self):
        assert nbm._record_path("20261202", "18", 24, "GUSTSD") != nbm._record_path("20261202", "18", 24, "GUST")
