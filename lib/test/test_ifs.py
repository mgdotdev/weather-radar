"""ECMWF IFS open data as a forecast source (lib/ifs.py) and the regular lat/lon grid index it needs
(lib/gridindex.RegularLatLonIndex). No network and no GRIB: the cycle probe, the index parsing, the element math
and the area fit are tested against stand-ins."""
import json
from datetime import datetime, timezone

import numpy as np
import pytest

from weather_radar.lib import ifs
from weather_radar.lib.area import MapCoordinate, CoordinateArea
from weather_radar.lib.gridindex import RegularLatLonIndex


# --- The grid index -------------------------------------------------------------------------------------------

# ECMWF's 0.25 degree grid: 1440 x 721, first point 90N 180E, rows running south, columns east (wrapping).
ECMWF = dict(ni=1440, nj=721, di=0.25, dj=0.25, lat1=90.0, lon1=180.0)


class TestRegularLatLonIndex:
    def test_nearest_cell(self):
        ix = RegularLatLonIndex(**ECMWF)
        dist, idx = ix.query([[47.77965, -116.70476], [0.0, 0.0], [-90.0, 179.9]])
        rows, cols = np.divmod(idx, 1440)
        lats, lons = ix.latlon_of(rows, cols)
        assert list(lats) == [47.75, 0.0, -90.0]
        assert list(lons) == [-116.75, 0.0, -180.0]
        assert dist[0] < 0.25 * 111195 and dist[1] == 0

    def test_box_is_the_covering_block(self):
        ix = RegularLatLonIndex(**ECMWF)
        b = ix.box_cells(47.5, 48.0, -117.0, -116.5)
        assert b.shape == (3, 3)
        assert (b.lats.min(), b.lats.max(), b.lons.min(), b.lons.max()) == (47.5, 48.0, -117.0, -116.5)

    def test_box_across_greenwich_is_one_block(self):
        ix = RegularLatLonIndex(**ECMWF)
        b = ix.box_cells(51.0, 52.0, -1.0, 1.0)
        assert b.shape == (5, 9)
        cols = sorted(set(int(c) for c in b.flat % 1440))
        assert cols[0] == 716 and cols[-1] == 724            # (179 E ... 181 E in this grid's column numbers)
        assert b.lons.min() == -1.0 and b.lons.max() == 1.0

    def test_flat_index_matches_values_layout(self):
        ix = RegularLatLonIndex(**ECMWF)
        _, idx = ix.query([[89.75, 180.25]])            # second row, second column
        assert idx[0] == 1440 + 1

    def test_box_off_grid(self):
        ix = RegularLatLonIndex(ni=10, nj=10, di=1, dj=1, lat1=50, lon1=-120, j_positive=False)
        assert ix.box_cells(0, 1, 0, 1) is None


# --- Steps, index, elements -----------------------------------------------------------------------------------

def test_steps():
    assert ifs.steps_for("06")[-1] == 144 and len(ifs.steps_for("06")) == 49
    assert ifs.steps_for("12")[-1] == 360 and ifs.steps_for("12")[49:51] == [150, 156]


def test_parse_index_keeps_surface_records():
    text = "\n".join(json.dumps(r) for r in (
        {"param": "2t", "levtype": "sfc", "_offset": 10, "_length": 5},
        {"param": "t", "levtype": "pl", "levelist": "850", "_offset": 20, "_length": 5},
        {"param": "tp", "levtype": "sfc", "_offset": 30, "_length": 7}))
    assert ifs._parse_index(text + "\nnot json\n") == {"2t": (10, 5), "tp": (30, 7)}


def test_relative_humidity():
    assert ifs._relative_humidity(293.15, 293.15) == pytest.approx(100.0)
    assert ifs._relative_humidity(303.15, 283.15) == pytest.approx(28.9, abs=0.3)


def test_snow_ratio(monkeypatch):
    conv = ifs.ELEMENTS["snowfall-amount"]["convert"]
    assert conv(0.0254) == pytest.approx(10.0)                 # 1 in of water, 10:1
    monkeypatch.setenv(ifs.WR_IFS_SNOW_RATIO, "15")
    assert conv(0.0254) == pytest.approx(15.0)
    for bad in ("0", "-2", "x", "nan"):
        monkeypatch.setenv(ifs.WR_IFS_SNOW_RATIO, bad)
        assert ifs.snow_ratio() == ifs.DEFAULT_SNOW_RATIO


def test_supports():
    for a in ("temperature", "dewpoint", "relative-humidity", "wind-speed", "wind", "sky-cover",
              "quantitative-precipitation", "snowfall-amount"):
        assert ifs.supports(a)
    for a in ("visibility", "apparent-temperature", "wind-gust"):
        assert not ifs.supports(a)


# --- Cycle resolution -------------------------------------------------------------------------------------------

@pytest.fixture
def probe(monkeypatch):
    """latest_cycle against a fake index store: {(day, cc): highest published step}."""
    published = {}
    monkeypatch.setattr(ifs, "_fetch_index",
                        lambda day, cc, step: ({"2t": (0, 1)} if published.get((day, cc), -1) >= step else None))

    class _DT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 17, 7, 30, tzinfo=timezone.utc)
    monkeypatch.setattr(ifs, "datetime", _DT)
    ifs._CYCLE_CACHE.update(resolved=None, at=0.0, ttl=None, failed_at=None)
    ifs._PENDING_SINCE.clear()
    return published


def test_newest_complete_cycle(probe):
    probe[("20261217", "00")] = 360
    probe[("20261216", "18")] = 144
    assert ifs.latest_cycle(force=True) == ("20261217", "00")


def test_an_uploading_cycle_is_passed_over_and_looked_at_again_soon(probe):
    probe[("20261217", "00")] = 360
    probe[("20261217", "06")] = 90                     # uploading
    assert ifs.latest_cycle(force=True) == ("20261217", "00")
    assert ifs._CYCLE_CACHE["ttl"] == ifs._CYCLE_PENDING_RECHECK_SECONDS
    probe[("20261217", "06")] = 144
    assert ifs.latest_cycle(force=True) == ("20261217", "06")


def test_cycle_token_moves_with_the_cycle(probe):
    probe[("20261217", "00")] = 360
    t0 = ifs.cycle_token("temperature")
    probe[("20261217", "06")] = 144
    ifs.latest_cycle(force=True)
    assert ifs.cycle_token("temperature") > t0
    assert ifs.cycle_token("visibility") == 0.0


# --- The area fit -----------------------------------------------------------------------------------------------

def _grid(attribute, frames, init):
    """A parsed grid as _load_grid makes it, on a small regular lat/lon grid around north Idaho."""
    tree = RegularLatLonIndex(ni=20, nj=20, di=0.25, dj=0.25, lat1=50.0, lon1=-119.0)
    return {"key": ("t",), "tree": tree, "frames": frames, "init": init, "retry_at": None}


def test_fit_temperature(monkeypatch):
    init = 1_800_000_000
    frames = [(init + h * 3600, (np.full(400, 273.15 + h),)) for h in (0, 3, 6, 9)]
    monkeypatch.setattr(ifs, "_load_grid", lambda a: _grid(a, frames, init))
    fit = ifs.fit_area(CoordinateArea(MapCoordinate(47.78, -116.70), 30, 30), "temperature")
    assert fit["units"] == "degF" and fit["start"] == init and fit["end"] == init + 9 * 3600
    assert float(fit["splines"][0](init + 3 * 3600)) == pytest.approx(32.0 + 3 * 1.8)
    assert "block" in fit


def test_fit_precipitation_is_the_running_total_from_init(monkeypatch):
    init = 1_800_000_000
    totals = [0.0, 0.001, 0.003, 0.003]                    # m since the start: 1 mm, then 2 mm, then none
    steps = (0, 3, 6, 9)
    raw = [(init + h * 3600, np.full(400, t)) for h, t in zip(steps, totals)]
    frames = [(raw[i][0], (raw[i][1], raw[i - 1][1])) for i in range(1, len(raw))]    # (this step, previous)
    monkeypatch.setattr(ifs, "_load_grid", lambda a: _grid(a, frames, init))
    fit = ifs.fit_area(CoordinateArea(MapCoordinate(47.78, -116.70), 30, 30), "quantitative-precipitation")
    sp = fit["splines"][0]
    assert fit["start"] == init
    assert float(sp(init)) == pytest.approx(0.0)
    assert float(sp(init + 6 * 3600)) == pytest.approx(0.003 * 39.3700787, rel=1e-6)
    assert float(sp(init + 9 * 3600)) == pytest.approx(0.003 * 39.3700787, rel=1e-6)


def test_fit_relative_humidity_combines_two_records(monkeypatch):
    init = 1_800_000_000
    frames = [(init + h * 3600, (np.full(400, 293.15), np.full(400, 293.15))) for h in (0, 3)]
    monkeypatch.setattr(ifs, "_load_grid", lambda a: _grid(a, frames, init))
    fit = ifs.fit_area(CoordinateArea(MapCoordinate(47.78, -116.70), 30, 30), "relative-humidity")
    assert float(fit["splines"][0](init)) == pytest.approx(100.0)


def test_dense_fit_has_more_points(monkeypatch):
    init = 1_800_000_000
    frames = [(init + h * 3600, (np.linspace(270, 280, 400) + h,)) for h in (0, 3, 6, 9)]
    monkeypatch.setattr(ifs, "_load_grid", lambda a: _grid(a, frames, init))
    area = CoordinateArea(MapCoordinate(47.78, -116.70), 60, 60)
    assert len(ifs.fit_area_dense(area, "temperature", upsample=3)["points"]) > len(ifs.fit_area(area, "temperature")["points"])


def test_no_grid_no_fit(monkeypatch):
    monkeypatch.setattr(ifs, "_load_grid", lambda a: None)
    assert ifs.fit_area(CoordinateArea(MapCoordinate(47.78, -116.70), 30, 30), "temperature") is None
    assert ifs.fit_area(CoordinateArea(MapCoordinate(47.78, -116.70), 30, 30), "visibility") is None


# --- Stitching: the newest cycle, carried on by an older one that goes further -----------------------------------

def test_a_short_cycle_is_carried_on_by_the_last_long_one(probe):
    probe[("20261217", "00")] = 360
    probe[("20261217", "06")] = 144
    plan = ifs.forecast_plan()
    assert plan["primary"] == ("20261217", "06") and plan["extension"] == ("20261217", "00")
    # 06Z + 144 h is 00Z + 150 h: the seam's record is 00Z's +150, and 00Z carries on from +156 to +360
    assert plan["base"] == 150 and plan["ext_steps"][0] == 156 and plan["ext_steps"][-1] == 360
    assert plan["seam"] == ifs.cycle_init_epoch("20261217", "06") + 144 * 3600


def test_a_long_cycle_needs_no_extension(probe):
    probe[("20261217", "00")] = 360
    probe[("20261216", "18")] = 144
    plan = ifs.forecast_plan()
    assert plan["primary"] == ("20261217", "00") and plan["extension"] is None and plan["ext_steps"] == []


def test_the_extension_skips_a_long_cycle_that_is_not_all_published(probe):
    probe[("20261217", "06")] = 144
    probe[("20261217", "00")] = 200                 # (still uploading its long steps)
    probe[("20261216", "12")] = 360
    plan = ifs.forecast_plan()
    assert plan["primary"] == ("20261217", "06") and plan["extension"] == ("20261216", "12")
    assert plan["base"] == 162                      # 06Z Dec 17 + 144 h = 12Z Dec 16 + 162 h


def test_the_token_moves_when_the_forecast_is_carried_on(probe, monkeypatch):
    probe[("20261217", "06")] = 144
    probe[("20261217", "00")] = 200
    t_alone = ifs.cycle_token("temperature")
    ifs._EXTENSION.clear()
    probe[("20261217", "00")] = 360
    assert ifs.cycle_token("temperature") > t_alone


def _stitch_world(monkeypatch, base_present=True):
    """A plan of 06Z (steps 0..12 here) carried on by 00Z (from +24), with records made up per cycle:
    temperature = 280 K + hours since 00Z (so both cycles agree on the valid time), and the 00Z running total of
    precipitation 1 mm per 6 h, the 06Z one 2 mm per 6 h."""
    i00 = ifs.cycle_init_epoch("20261217", "00")
    i06 = i00 + 6 * 3600
    plan = {"primary": ("20261217", "06"), "steps": [0, 6, 12], "extension": ("20261217", "00"),
            "ext_steps": [24, 30], "base": 18, "seam": i06 + 12 * 3600, "init": i06}
    monkeypatch.setattr(ifs, "forecast_plan", lambda: plan)
    tree = RegularLatLonIndex(ni=20, nj=20, di=0.25, dj=0.25, lat1=50.0, lon1=-119.0)

    def frames(day, cc, param, steps, tree_in=None):
        init = i00 if cc == "00" else i06
        out = {}
        for st in steps:
            if cc == "00" and st == 18 and not base_present:
                continue
            epoch = init + st * 3600
            if param == "2t":
                v = 280.0 + (epoch - i00) / 3600.0
            else:
                v = (st / 6.0) * (0.001 if cc == "00" else 0.002)
            out[st] = (epoch, np.full(400, v))
        return tree, out, 0
    monkeypatch.setattr(ifs, "_param_frames", frames)
    return i00, i06


def test_stitched_instant_element(monkeypatch):
    i00, i06 = _stitch_world(monkeypatch)
    g = ifs._load_grid("temperature")
    epochs = [e for e, _ in g["frames"]]
    assert epochs == [i06, i06 + 6 * 3600, i06 + 12 * 3600, i00 + 24 * 3600, i00 + 30 * 3600]
    assert g["init"] == i06 and g["cycles"] == (("20261217", "06"), ("20261217", "00"))
    fit = ifs.fit_area(CoordinateArea(MapCoordinate(47.78, -116.70), 30, 30), "temperature")
    assert fit["end"] == i00 + 30 * 3600
    assert float(fit["splines"][0](i00 + 30 * 3600)) == pytest.approx((280.0 + 30 - 273.15) * 1.8 + 32)


def test_stitched_running_total_is_continuous_across_the_seam(monkeypatch):
    i00, i06 = _stitch_world(monkeypatch)
    fit = ifs.fit_area(CoordinateArea(MapCoordinate(47.78, -116.70), 30, 30), "quantitative-precipitation")
    sp = fit["splines"][0]
    mm = lambda e: float(sp(e)) / 39.3700787 * 1000
    assert fit["start"] == i06
    assert mm(i06 + 12 * 3600) == pytest.approx(4.0)            # 06Z: 2 mm per 6 h, to the seam
    # then 00Z's amounts AFTER the seam (+18 h): 1 mm per 6 h, not 00Z's total since its own start
    assert mm(i00 + 24 * 3600) == pytest.approx(5.0)
    assert mm(i00 + 30 * 3600) == pytest.approx(6.0)


def test_without_the_seams_record_a_total_is_not_carried_on(monkeypatch):
    i00, i06 = _stitch_world(monkeypatch, base_present=False)
    assert ifs._load_grid("quantitative-precipitation")["frames"][-1][0] == i06 + 12 * 3600
    assert ifs._load_grid("temperature")["frames"][-1][0] == i00 + 30 * 3600     # (an instant one still is)
