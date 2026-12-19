"""/api/models/now: the location page's "now" from only the forecast records around the present.

The point of it is that it gives the SAME answer as the full outlook (every record of the cycle, fit, blended,
sampled hourly, then interpolated to the moment) while reading a few of them. These tests build one synthetic
forecast (NBM records and a NAQFC GRIB, through fakes of the record fetch/parse and of eccodes), run both
pipelines over it, and compare.
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pytest

from weather_radar.lib import aqi, nbm, outlook
from weather_radar.server import pointnow, pointseries

LAT, LON = 45.031, -116.968
DAY, CC = "20261207", "12"
INIT = int(datetime(2026, 12, 7, 12, tzinfo=timezone.utc).timestamp())
AQI_INIT = int(datetime(2026, 12, 7, 6, tzinfo=timezone.utc).timestamp())
AQI_HOURS = 72
VIS_LAST_HOUR = 78                                # (NBM publishes visibility to f78 only)

# a 6 x 6 patch of cells around the point, ~2.5 km apart
CELLS = np.array([(45.0 + 0.0225 * i, -117.0 + 0.032 * j) for i in range(6) for j in range(6)])


def _rough(seed, n_cells, n, scale):
    """A rough series per cell: a slow swing, a random walk and noise (rougher than real weather)."""
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(0, scale, (n, n_cells)), axis=0)
    swing = scale * 4 * np.sin(np.arange(n) / 9.0)[:, None]
    return walk + swing + rng.normal(0, scale / 2, (n, n_cells))


def _nbm_values():
    """{(var, fhour): cell values} in NBM's native units, for every hour any element is published at."""
    hours = sorted(set(nbm._DEFAULT_HOURS) | {fh for fh, _ in nbm._accum_schedule(nbm._DEFAULT_HOURS)})
    n, k = len(hours), len(CELLS)
    out = {}
    tables = {
        "TMP": 268 + _rough(1, k, n, 0.8), "DPT": 262 + _rough(2, k, n, 0.6), "APTMP": 264 + _rough(3, k, n, 0.9),
        "RH": np.clip(70 + _rough(4, k, n, 3), 0, 100), "TCDC": np.clip(55 + _rough(5, k, n, 8), 0, 100),
        "WIND": np.abs(4 + _rough(6, k, n, 0.7)), "GUST": np.abs(7 + _rough(7, k, n, 0.9)),
        "WDIR": (200 + _rough(8, k, n, 12)) % 360, "VIS": np.clip(12000 + _rough(9, k, n, 900), 50, 16000),
        # per-block amounts: mostly dry, some wet spells (mm, m)
        "APCP": np.clip(_rough(10, k, n, 0.6), 0, None), "ASNOW": np.clip(_rough(11, k, n, 0.004), 0, None),
    }
    for var, tab in tables.items():
        for i, fh in enumerate(hours):
            out[(var, fh)] = tab[i]
    return out


class _FakeFile:
    """A NAQFC "GRIB" file's messages (one byte of the file per message), and which hours were decoded."""

    def __init__(self, messages):
        self.messages = messages
        self.decoded = []


class _FakeEccodes:
    """Just enough of eccodes for the NAQFC reader. A handle is (file, message index), so files read at the same
    time in different threads (pm25 and ozone) never mix."""

    def __init__(self):
        self.files = {}                                    # id(open file object) -> _FakeFile

    def codes_grib_new_from_file(self, f):
        if not f.read(1):
            return None
        return (self.files[id(f)], f.tell() - 1)

    def codes_get(self, gid, key):
        return gid[0].messages[gid[1]][key]

    codes_get_array = codes_get

    def codes_get_values(self, gid):
        gid[0].decoded.append(gid[1])
        return gid[0].messages[gid[1]]["values"]

    def codes_release(self, gid):
        pass


@pytest.fixture
def world(monkeypatch, tmp_path):
    """A synthetic cycle of NBM records and a NAQFC GRIB, served through the real loaders."""
    from scipy.spatial import cKDTree
    values = _nbm_values()
    parsed = {}                                            # var -> parses
    tree = cKDTree(CELLS)

    def resolve(day, cc, fh, var, level, want=None):
        if var == "VIS" and fh > VIS_LAST_HOUR:
            return ("miss", None)
        p = tmp_path / f"{var}.{fh}.grib2"
        p.write_bytes(b"GRIB")
        return ("fresh", str(p))

    def parse(path, want_index=True):
        var, fh = path.rsplit("/", 1)[1].split(".")[:2]
        parsed[var] = parsed.get(var, 0) + 1
        return (tree if want_index else None), INIT + int(fh) * 3600, values[(var, int(fh))]

    monkeypatch.setattr(nbm, "_GRID_CACHE", {})
    monkeypatch.setattr(nbm, "_INDEX_CACHE", {})
    monkeypatch.setattr(nbm, "latest_cycle", lambda force=False: (DAY, CC))
    monkeypatch.setattr(nbm, "_published_hours", lambda day, cc: list(nbm._DEFAULT_HOURS))
    monkeypatch.setattr(nbm, "_resolve_record_spec", resolve)
    monkeypatch.setattr(nbm, "_parse_record", parse)
    monkeypatch.setattr(nbm, "_open_decoded", lambda path: None)
    monkeypatch.setenv("WR_NBM_UPSAMPLE", "1")
    monkeypatch.setenv("WR_AQI_UPSAMPLE", "1")

    # NAQFC: one file per pollutant, an hour per message (ug/m3 and ppb), on a coarser grid
    acells = np.array([(44.9 + 0.045 * i, -117.1 + 0.064 * j) for i in range(6) for j in range(6)])
    fakes, paths = {}, {}
    for name, seed, scale, base in (("pm25", 20, 1.5, 14.0), ("ozone", 21, 2.0, 38.0)):
        conc = np.abs(base + _rough(seed, len(acells), AQI_HOURS, scale))
        msgs = []
        for i in range(AQI_HOURS):
            when = datetime.fromtimestamp(AQI_INIT + (i + 1) * 3600, timezone.utc)
            msgs.append({"validityDate": int(when.strftime("%Y%m%d")), "validityTime": int(when.strftime("%H%M")),
                         "values": conc[i], "latitudes": acells[:, 0], "longitudes": acells[:, 1] + 360})
        p = tmp_path / f"aqm.20261207.t06z.{name}.227.grib2"
        p.write_bytes(b"G" * AQI_HOURS)
        fakes[str(p)], paths[name] = _FakeFile(msgs), str(p)

    ec = _FakeEccodes()
    real_open = open

    def tracking_open(path, *a, **k):
        f = real_open(path, *a, **k)
        if str(path) in fakes:
            ec.files[id(f)] = fakes[str(path)]
        return f

    monkeypatch.setitem(sys.modules, "eccodes", ec)
    monkeypatch.setattr(aqi, "open", tracking_open, raising=False)
    monkeypatch.setattr(aqi, "_GRID_CACHE", {})
    monkeypatch.setattr(aqi, "_TREE_CACHE", {})
    monkeypatch.setattr(aqi, "current_grib", lambda pollutant="pm25": paths.get(pollutant))
    monkeypatch.setattr(aqi, "_prior_frames", lambda pollutant: None)

    class World:
        def full_series(self):
            from weather_radar.server.api import models as api
            return pointseries.outlook_series(LAT, LON, fetch=api._point_series)

        def window_samples(self, now):
            nbm._GRID_CACHE.clear(); aqi._GRID_CACHE.clear(); parsed.clear()
            for f in fakes.values():
                f.decoded.clear()
            return pointnow.now_samples(LAT, LON, now, fetch=lambda kind, attr, la, lo_, lo, hi:
                                        pointnow._windowed(kind, attr, la, lo_, lo, hi))

        def parses(self):
            return dict(parsed)

        def aqi_decoded(self, name):
            return list(fakes[paths[name]].decoded)

    return World()


NOWS = [INIT + 1 * 3600 + 1500,              # an hour into the cycle: the window reaches its start
        INIT + 7 * 3600 + 2222,              # where "now" usually is
        INIT + 30 * 3600 + 59,               # still in the hourly run
        INIT + 61 * 3600 + 1800,             # 3-hourly records, 6-hour rain blocks; past the NAQFC cycle's end
        INIT + VIS_LAST_HOUR * 3600 + 900]   # visibility's last record: it ends here


@pytest.mark.parametrize("now", NOWS)
def test_now_from_the_records_around_it_is_the_outlooks_now(world, now):
    full = world.full_series()
    want = outlook.build(full, LAT, LON, now, "America/Boise")
    samples, present, how = world.window_samples(now)
    got = outlook.build_now(samples, LAT, LON, now, "America/Boise", present=present)
    assert got["now"] == want["now"] and got["air"] == want["air"]
    assert got["meta"]["missing"] == want["meta"]["missing"]
    assert all(h["from"] == "records" for h in how.values()), how
    # and each sample is the outlook's own number there (to well under what is shown)
    lo, hi = outlook.now_hours(now)
    for name, pts in full.items():
        if name.endswith("-curve"):
            continue
        ref = {t: v for t, v in pts if lo <= t <= hi}
        mine = dict(samples.get(name, []))
        assert set(mine) == set(ref), name
        ts = sorted(ref)
        if pointseries.OUTLOOK_SOURCES[name][0] == "accumulation":    # a running total: compare the AMOUNTS
            ref = {b: ref[b] - ref[a] for a, b in zip(ts, ts[1:])}
            mine = {b: mine[b] - mine[a] for a, b in zip(ts, ts[1:])}
        for t in ref:
            assert abs(mine[t] - ref[t]) < 1e-6, (name, t, mine[t], ref[t])


def test_it_reads_a_fraction_of_the_records(world):
    now = NOWS[1]
    world.window_samples(now)
    n = world.parses()
    spline_cap = 2 * pointnow.NOW_SPLINE_MARGIN + 6        # (the hours read, the one before, the margins)
    accum_cap = 2 * pointnow.NOW_ACCUM_MARGIN + 6
    assert n["TMP"] <= spline_cap < len(nbm._DEFAULT_HOURS) / 2
    assert n["APCP"] <= accum_cap and n["ASNOW"] <= accum_cap
    assert len(world.aqi_decoded("pm25")) <= spline_cap < AQI_HOURS


def test_missing_values_near_now_make_it_read_further_and_still_agree(world, monkeypatch):
    """A record's missing cells are left out of that cell's fit, so the window must hold enough USABLE records."""
    now = NOWS[1]
    lo, hi = outlook.now_hours(now)
    real = nbm._parse_record

    def holey(path, want_index=True):
        tree, epoch, vals = real(path, want_index)
        if "/TMP." in path and lo - 30 * 3600 < epoch < hi + 30 * 3600 and epoch not in (lo, hi):
            vals = vals.copy(); vals[:] = nbm._FILL                       # no data at all for a day either side
        return tree, epoch, vals
    monkeypatch.setattr(nbm, "_parse_record", holey)
    full = world.full_series()
    samples, _present, how = world.window_samples(now)
    assert how["temperature"]["records"] > 2 * pointnow.NOW_SPLINE_MARGIN + 6      # (it went further out)
    ref = [(t, v) for t, v in full["temperature"] if lo <= t <= hi]
    assert [t for t, _ in samples["temperature"]] == [t for t, _ in ref]
    assert all(abs(a[1] - b[1]) < 1e-6 for a, b in zip(samples["temperature"], ref))


def test_the_whole_grid_in_memory_is_used_as_is(world):
    now = NOWS[2]
    full = world.full_series()                              # (leaves every grid loaded in this process)
    lo, hi = outlook.now_hours(now)
    samples, _present, how = pointnow.now_samples(LAT, LON, now, fetch=lambda kind, attr, la, lo_, a, b:
                                                  pointnow._windowed(kind, attr, la, lo_, a, b))
    assert all(h["from"] == "grid" for h in how.values()), how
    for name in ("temperature", "wind-u", "snowfall-amount", "pm25"):
        assert samples[name] == [(t, v) for t, v in full[name] if lo <= t <= hi]     # exactly


def test_a_cached_series_is_read_not_recomputed(world, monkeypatch):
    from weather_radar.lib import seriescache
    now = NOWS[1]
    full = world.full_series()
    monkeypatch.setattr(pointseries, "_token", lambda kind, attr, source=None: 1.0)
    monkeypatch.setattr(seriescache, "get", lambda path, token: {"features": [
        {"properties": {"temperature": 55.5, "time": int(t * 1000)}} for t, _ in full["temperature"]]}
        if "temperature" in path else None)
    monkeypatch.setattr(seriescache, "path_for", lambda kind, attr, lat, lon, dt, source=None: f"{kind}/{attr}")
    samples, _p, how = pointnow.now_samples(LAT, LON, now)
    assert how["temperature"] == {"from": "series-cache"} and all(v == 55.5 for _t, v in samples["temperature"])
    assert how["dewpoint"]["from"] == "grid"                 # (the rest: the grids the outlook just loaded)


# --- the outlook side: build_now is build's "now" ------------------------------------------------------------

def _series(start, hours, fn):
    return [(start + i * 3600, fn(i)) for i in range(hours)]


@pytest.mark.parametrize("offset", [-7200, -3601, -1800, 0, 1, 5400, 40 * 3600 + 1234, 47 * 3600, 47 * 3600 + 1800,
                                    48 * 3600 + 10, 49 * 3600])
def test_build_now_matches_build_at_and_beyond_the_ends_of_the_forecast(offset):
    t0 = 1_800_000_000 - 1_800_000_000 % 3600
    full = {"temperature": _series(t0, 48, lambda i: 30 + 0.7 * i), "wind-u": _series(t0, 48, lambda i: 3 - 0.2 * i),
            "wind-v": _series(t0, 48, lambda i: -4.0), "wind-speed": _series(t0, 48, lambda i: 5.0),
            "snowfall-amount": _series(t0 - 3600, 49, lambda i: 0.15 * max(0, i - 3)),
            "quantitative-precipitation": _series(t0 - 3600, 49, lambda i: 0.01 * i),
            "pm25": _series(t0 + 3600, 30, lambda i: 40.0 + i), "visibility": _series(t0, 10, lambda i: 0.5)}
    now = t0 + offset
    want = outlook.build(full, 47.6, -117.4, now, "America/Los_Angeles")
    lo, hi = outlook.now_hours(now)
    cut = {k: [(t, v) for t, v in pts if lo <= t <= hi] for k, pts in full.items()}
    got = outlook.build_now(cut, 47.6, -117.4, now, "America/Los_Angeles", present=set(full))
    assert got["now"] == want["now"] and got["air"] == want["air"] and got["meta"]["missing"] == want["meta"]["missing"]
    if want["daily"] and want["daily"][0]["date"] == got["today"]["date"]:
        assert (got["today"]["sunrise"], got["today"]["sunset"]) == (want["daily"][0]["sunrise"], want["daily"][0]["sunset"])


def test_build_now_with_no_data_is_unavailable():
    got = outlook.build_now({}, 47.6, -117.4, 1_800_000_000, "UTC", present=set())
    assert got["available"] is False and got["now"] is None and got["today"]["date"]


def test_the_sample_data_answer_agrees_with_the_sample_outlook():
    from weather_radar.server import fixtures
    q = {"lat": str(LAT), "lon": str(LON), "tz": "America/Boise"}
    whole = json.loads(fixtures.respond("/api/models/outlook", q)[2])
    now = json.loads(fixtures.respond("/api/models/now", q)[2])
    assert set(now) == {"available", "meta", "now", "air", "today"}
    for k in ("temp", "feels", "wind", "compass", "condition", "pm25"):
        assert now["now"][k] == whole["now"][k], k
    assert now["air"] == whole["air"]
