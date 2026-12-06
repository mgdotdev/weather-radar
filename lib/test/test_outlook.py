"""The location outlook: current conditions, hours, days and notable weather, from point series.

Everything here is pure (series in, dict out), so each rule is checked against a series built to trigger exactly it.
"""
import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from weather_radar.lib import outlook

UTC = timezone.utc
LA = ZoneInfo("America/Los_Angeles")
LAT, LON = 47.6, -122.3
T0 = datetime(2025, 1, 15, 18, 0, tzinfo=UTC).timestamp()        # 10:00 PST on Jan 15
NOW = T0 + 2.5 * 3600                                           # 12:30 PST
HOURS = 240


def hourly(fn, hours=HOURS, start=T0):
    return [(start + h * 3600, fn(h)) for h in range(hours + 1)]


def ramp(*spans):
    """A cumulative total that rises by `rate` per hour over each (first_hour, last_hour, rate) span."""
    def f(h):
        return sum(rate * max(0, min(h, b) - a) for a, b, rate in spans)
    return f


def calm(hours=HOURS, **over):
    """A benign week: mild, dry, light wind from the north, good air. `over` replaces any attribute with a
    function of the hour index (or an explicit list of (time, value) points)."""
    base = {"temperature": lambda h: 50.0, "apparent-temperature": lambda h: 50.0, "dewpoint": lambda h: 40.0,
            "relative-humidity": lambda h: 60.0, "sky-cover": lambda h: 20.0, "wind-speed": lambda h: 5.0,
            "wind-gust": lambda h: 8.0, "wind-u": lambda h: 0.0, "wind-v": lambda h: -5.0,
            "visibility": lambda h: 10.0, "quantitative-precipitation": lambda h: 0.0,
            "snowfall-amount": lambda h: 0.0, "pm25": lambda h: 20.0, "ozone": lambda h: 30.0}
    out = {}
    for k, f in base.items():
        f = over.pop(k.replace("-", "_"), f)
        out[k] = f if isinstance(f, list) else hourly(f, hours)
    assert not over, over
    return out


def run(series, now=NOW, tz="America/Los_Angeles", lat=LAT, lon=LON):
    return outlook.build(series, lat, lon, now, tz)


def kinds(result, kind):
    return [n for n in result["notable"] if n["kind"] == kind]


def local_hour(h):
    return datetime.fromtimestamp(T0 + h * 3600, LA).hour


# --- the small pieces -----------------------------------------------------------------------------------

@pytest.mark.parametrize("x, n", [(-2.5, -3), (-1.5, -2), (-0.5, -1), (-0.4, 0), (0.4, 0), (0.5, 1), (1.5, 2),
                                  (2.5, 3), (47.49, 47), (-12.51, -13)])
def test_whole_numbers_round_halves_away_from_zero(x, n):
    assert outlook.whole(x) == n and isinstance(outlook.whole(x), int)


def test_a_note_rounds_a_half_degree_the_way_the_page_does():
    r = run(calm(apparent_temperature=lambda h: 96.5 if 30 <= h < 36 else 70.0))
    assert kinds(r, "heat")[0]["detail"] == "Feels like up to 97°F"          # (:.0f would say 96)
    r = run(calm(temperature=lambda h: 26.5 if 30 <= h < 36 else 40.0))
    assert kinds(r, "freeze")[0]["detail"] == "Down to 27°F"                  # (:.0f would say 26)


def test_series_interpolates_between_points_and_is_none_outside_them():
    s = outlook.Series([(0, 10.0), (3600, 20.0)])
    assert s.at(1800) == 15.0 and s.at(0) == 10.0 and s.at(3600) == 20.0
    assert s.at(-1) is None and s.at(3601) is None
    assert not outlook.Series([]) and not outlook.Series([(1, float("nan"))])


@pytest.mark.parametrize("east, north, name", [
    (0, -10, "N"), (-10, 0, "E"), (0, 10, "S"), (10, 0, "W"),                  # a wind FROM that bearing blows the other way
    (-7.07, -7.07, "NE"), (7.07, 7.07, "SW"), (3.83, -9.24, "NNW"),
])
def test_the_wind_direction_is_where_it_blows_from(east, north, name):
    assert outlook.compass(outlook.wind_from(east, north)) == name


def test_a_calm_wind_has_no_direction():
    assert outlook.wind_from(0.2, -0.2) is None and outlook.wind_from(None, 3) is None


@pytest.mark.parametrize("value, name", [(0, "Good"), (50, "Good"), (51, "Moderate"), (100, "Moderate"),
                                         (101, "Unhealthy for sensitive groups"), (150, "Unhealthy for sensitive groups"),
                                         (151, "Unhealthy"), (201, "Very unhealthy"), (301, "Hazardous")])
def test_air_quality_categories_follow_the_epa_bands(value, name):
    assert outlook.aqi_category(value) == name


@pytest.mark.parametrize("cover, day, words", [
    (0, True, "Sunny"), (12, True, "Sunny"), (13, True, "Mostly sunny"), (40, True, "Partly cloudy"),
    (70, True, "Mostly cloudy"), (88, True, "Cloudy"), (100, True, "Cloudy"),
    (5, False, "Clear"), (20, False, "Mostly clear"), (50, False, "Partly cloudy"), (99, False, "Cloudy")])
def test_the_sky_is_worded_by_cloud_cover_and_by_day_or_night(cover, day, words):
    assert outlook.sky_label(cover, day)[0] == words


@pytest.mark.parametrize("rain, snow, temp, kind", [
    (0.0, 0.0, 40, None), (0.005, 0.0, 40, None), (0.02, 0.0, 40, "rain"), (0.2, 0.0, 33, "rain"),
    (0.05, 0.0, 30, "mix"), (0.05, 0.3, 30, "snow"), (0.0, 0.3, 30, "snow"), (0.02, 0.05, 20, "mix")])
def test_what_is_falling(rain, snow, temp, kind):
    assert outlook.precip_type(rain, snow, temp) == kind


# --- the whole thing -------------------------------------------------------------------------------------

def test_no_data_at_all_is_an_unavailable_outlook_not_an_error():
    r = run({})
    assert r["available"] is False and r["now"] is None and r["hourly"] == [] and r["daily"] == []
    assert r["notable"] == [] and "temperature" in r["meta"]["missing"]


def test_right_now_is_read_at_now_not_at_the_top_of_the_hour():
    r = run(calm(temperature=lambda h: 30.0 + local_hour(h), sky_cover=lambda h: 5.0))
    assert r["now"]["temp"] == pytest.approx(42.5, abs=0.05)         # 12:30 local: half way from 42 to 43
    assert r["now"]["feels"] == 50.0 and r["now"]["wind"] == 5.0 and r["now"]["compass"] == "N"
    assert r["now"]["time"] == int(NOW) and r["now"]["day"] is True
    assert r["now"]["condition"] == "Sunny" and r["now"]["icon"] == "clear-day"


def test_the_sky_at_night_is_clear_not_sunny():
    night = datetime(2025, 1, 16, 4, 0, tzinfo=UTC).timestamp()         # 20:00 PST
    r = run(calm(sky_cover=lambda h: 5.0), now=night)
    assert r["now"]["day"] is False and r["now"]["condition"] == "Clear"


def test_the_hourly_list_starts_at_the_current_hour_and_runs_to_the_end_of_the_window():
    r = run(calm())
    assert r["hourly"][0]["t"] == T0 + 2 * 3600 and r["hourly"][-1]["t"] == T0 + HOURS * 3600
    assert [h["t"] for h in r["hourly"]] == sorted(h["t"] for h in r["hourly"])
    assert r["window"] == {"start": T0, "end": T0 + HOURS * 3600}
    assert "u" not in r["hourly"][0] and "v" not in r["hourly"][0]


def test_the_gust_is_never_below_the_wind():
    r = run(calm(wind_gust=lambda h: 2.0))
    assert all(h["gust"] >= h["wind"] for h in r["hourly"]) and r["now"]["gust"] == 5.0


def test_a_stale_window_that_does_not_reach_now_has_no_current_conditions():
    r = run(calm(hours=10), now=T0 + 40 * 3600)
    assert r["now"] is None and r["air"] is None


def test_missing_attributes_leave_their_fields_empty_and_break_nothing():
    s = calm()
    for k in ("wind-u", "wind-v", "quantitative-precipitation", "snowfall-amount", "pm25", "ozone", "visibility"):
        del s[k]
    r = run(s)
    assert r["now"]["compass"] is None and r["now"]["vis"] is None and r["air"] is None
    assert r["hourly"][0]["precip"] is None and r["daily"][1]["precip"] is None and r["daily"][1]["from"] is None
    assert "wind-u" in r["meta"]["missing"] and "pm25" in r["meta"]["missing"]


def test_the_wind_direction_comes_from_the_components_not_from_an_averaged_angle():
    # a north wind that wobbles 350..10 degrees: averaging angles gives 180 (south); components give north
    def u(h): return -5.0 * math.sin(math.radians(10 if h % 2 else -10))
    def v(h): return -5.0 * math.cos(math.radians(10))
    r = run(calm(wind_u=u, wind_v=v))
    assert r["now"]["compass"] == "N" and all(h["compass"] == "N" for h in r["hourly"])
    assert r["daily"][2]["compass"] == "N"


# --- precipitation ---------------------------------------------------------------------------------------

def test_hourly_precipitation_is_the_rise_of_the_running_total():
    r = run(calm(quantitative_precipitation=ramp((20, 30, 0.15))))
    by = {h["t"]: h for h in r["hourly"]}
    assert by[T0 + 19 * 3600]["precip"] == 0.0
    assert by[T0 + 20 * 3600]["precip"] == pytest.approx(0.15) and by[T0 + 29 * 3600]["precip"] == pytest.approx(0.15)
    assert by[T0 + 30 * 3600]["precip"] == 0.0
    assert by[T0 + 25 * 3600]["ptype"] == "rain" and by[T0 + 25 * 3600]["condition"] == "Rain"
    assert by[T0 + 25 * 3600]["icon"] == "rain"


def test_a_running_total_that_dips_never_makes_negative_rain():
    r = run(calm(quantitative_precipitation=lambda h: 1.0 if h < 30 else 0.5))
    assert all(h["precip"] >= 0 for h in r["hourly"])


def test_a_day_holds_the_rain_that_fell_in_it_and_is_worded_by_it():
    r = run(calm(quantitative_precipitation=ramp((20, 30, 0.15))))
    by = {d["date"]: d for d in r["daily"]}
    assert by["2025-01-16"]["precip"] == pytest.approx(1.5) and by["2025-01-15"]["precip"] == 0.0
    assert by["2025-01-16"]["condition"] == "Heavy rain" and by["2025-01-16"]["icon"] == "rain"
    assert by["2025-01-17"]["condition"] != "Heavy rain"


def test_rain_that_spans_midnight_is_split_between_the_days_by_when_it_fell():
    # 0.1 in/hr from 20:00 to 04:00 PST (h=10 .. h=18): 4 hours each side of midnight
    r = run(calm(quantitative_precipitation=ramp((10, 18, 0.2))))
    by = {d["date"]: d for d in r["daily"]}
    assert by["2025-01-15"]["precip"] == pytest.approx(0.8) and by["2025-01-16"]["precip"] == pytest.approx(0.8)


def test_rain_below_freezing_with_no_snow_is_called_a_wintry_mix():
    r = run(calm(temperature=lambda h: 29.0, quantitative_precipitation=ramp((20, 26, 0.05))))
    h = next(x for x in r["hourly"] if x["t"] == T0 + 22 * 3600)
    assert h["ptype"] == "mix" and h["condition"] == "Wintry mix"
    assert [n["title"] for n in kinds(r, "mix")] == ["Wintry mix"]
    assert kinds(r, "rain") == []                       # it is not rain: no "Rain" card beside the wintry one


def test_a_snowy_day_is_snow_with_its_total_and_heavy_snow_is_severe():
    r = run(calm(temperature=lambda h: 25.0, quantitative_precipitation=ramp((50, 54, 0.1)),
                 snowfall_amount=ramp((50, 54, 2.0))))
    day = next(d for d in r["daily"] if d["snow"] and d["snow"] > 0)
    assert day["snow"] == pytest.approx(8.0) and day["condition"] == "Heavy snow" and day["icon"] == "snow"
    (n,) = kinds(r, "snow")
    assert (n["title"], n["severity"]) == ("Heavy snow", "severe") and "8.0 in" in n["detail"]
    assert n["start"] == T0 + 50 * 3600 and n["end"] == T0 + 54 * 3600


def test_two_showers_a_few_hours_apart_are_one_storm_but_a_long_dry_spell_makes_two():
    near = run(calm(quantitative_precipitation=ramp((20, 23, 0.3), (26, 29, 0.3))))      # 3 dry hours between
    far = run(calm(quantitative_precipitation=ramp((20, 23, 0.3), (28, 31, 0.3))))       # 5 dry hours between
    assert len(kinds(near, "rain")) == 1 and len(kinds(far, "rain")) == 2
    assert kinds(near, "rain")[0]["start"] == T0 + 20 * 3600 and kinds(near, "rain")[0]["end"] == T0 + 29 * 3600


@pytest.mark.parametrize("rate, hours, title, severity", [
    (0.1, 2, None, None),                  # 0.2 in: a passing shower, not worth a card
    (0.1, 4, "Rain", "info"),              # 0.4 in
    (0.25, 4, "Heavy rain", "notable"),      # 1.0 in
    (0.5, 4, "Very heavy rain", "severe"),   # 2.0 in
])
def test_rain_is_notable_by_how_much_falls(rate, hours, title, severity):
    r = run(calm(quantitative_precipitation=ramp((20, 20 + hours, rate))))
    got = kinds(r, "rain")
    assert [(n["title"], n["severity"]) for n in got] == ([(title, severity)] if title else [])


# --- days ------------------------------------------------------------------------------------------------

def test_days_are_cut_at_local_midnight_with_their_own_high_and_low():
    r = run(calm(temperature=lambda h: 30.0 + local_hour(h)))
    d = next(x for x in r["daily"] if x["date"] == "2025-01-16")
    assert (d["high"], d["low"], d["hours"]) == (53.0, 30.0, 24)
    assert d["high_time"] == datetime(2025, 1, 16, 23, 0, tzinfo=LA).timestamp()
    assert d["low_time"] == datetime(2025, 1, 16, 0, 0, tzinfo=LA).timestamp()
    assert d["start"] == datetime(2025, 1, 16, 0, 0, tzinfo=LA).timestamp()


def test_the_same_hours_are_a_different_day_in_a_different_zone():
    hot = lambda h: 80.0 if datetime.fromtimestamp(T0 + h * 3600, LA).hour == 20 else 40.0       # 20:00 PST = 04:00 UTC next day
    la = run(calm(temperature=hot), tz="America/Los_Angeles")
    utc = run(calm(temperature=hot), tz="UTC")
    assert next(d for d in la["daily"] if d["date"] == "2025-01-16")["high"] == 80.0
    assert utc["meta"]["tz"] == "UTC"
    peak = next(d for d in utc["daily"] if d["date"] == "2025-01-17")
    assert peak["high"] == 80.0 and peak["high_time"] == datetime(2025, 1, 17, 4, 0, tzinfo=UTC).timestamp()


def test_an_unknown_zone_falls_back_to_utc_and_says_so():
    r = run(calm(), tz="Not/AZone")
    assert r["meta"]["tz"] == "UTC" and r["daily"]
    assert run(calm(), tz=None)["meta"]["tz"] == "UTC"


def test_a_day_that_loses_an_hour_to_daylight_saving_has_23_hours():
    start = datetime(2025, 3, 8, 12, 0, tzinfo=UTC).timestamp()
    s = {"temperature": hourly(lambda h: 50.0, 96, start), "sky-cover": hourly(lambda h: 10.0, 96, start)}
    r = outlook.build(s, 40.7, -74.0, start + 3600, "America/New_York")
    by = {d["date"]: d for d in r["daily"]}
    assert by["2025-03-09"]["hours"] == 23 and by["2025-03-10"]["hours"] == 24
    assert by["2025-03-09"]["sunrise"] < by["2025-03-09"]["sunset"]


def test_today_is_partial_at_its_start_and_a_tiny_last_day_is_dropped():
    r = run(calm())
    first, last = r["daily"][0], r["daily"][-1]
    assert first["date"] == "2025-01-15" and first["partial_start"] is True and first["hours"] == 14
    assert last["date"] == "2025-01-25" and last["partial_end"] is True
    short = run(calm(hours=100))                       # ends 14:00 PST Jan 19: that last day has 15 hours: kept
    assert short["daily"][-1]["date"] == "2025-01-19"
    tiny = run(calm(hours=87))                  # ends 01:00 PST Jan 19: 2 hours of that day: dropped
    assert tiny["daily"][-1]["date"] == "2025-01-18"


def test_a_day_has_its_sun_times_wind_and_air():
    r = run(calm(wind_gust=lambda h: 8.0 + (20.0 if h == 40 else 0.0), pm25=lambda h: 20.0 + (h % 24)))
    d = next(x for x in r["daily"] if x["date"] == "2025-01-16")
    assert d["sunrise"] and d["sunset"] and 8 * 3600 < d["sunset"] - d["sunrise"] < 10 * 3600     # a January day at 47.6 N
    assert d["compass"] == "N" and d["wind_max"] == 5.0 and d["rh"] == 60.0 and d["sky"] == 20.0
    assert d["aqi_max"] is not None and d["aqi_max"] >= 30                                          # the worse of PM2.5 and ozone
    assert next(x for x in r["daily"] if x["date"] == "2025-01-17")["gust_max"] == 28.0           # h=40 is Jan 17


def test_the_air_is_the_worse_of_the_two_pollutants_with_its_category():
    r = run(calm(pm25=lambda h: 40.0, ozone=lambda h: 120.0))
    assert r["air"]["aqi"] == 120 and r["air"]["category"] == "Unhealthy for sensitive groups"
    assert r["air"]["pm25"] == {"aqi": 40, "category": "Good"}
    assert r["air"]["ozone"]["category"] == "Unhealthy for sensitive groups"


# --- notable weather -------------------------------------------------------------------------------------

def test_a_calm_mild_week_has_nothing_notable():
    assert run(calm())["notable"] == []


def test_heat_is_hot_then_dangerous_by_how_it_feels():
    hot = run(calm(apparent_temperature=lambda h: 97.0 if 30 <= h < 36 else 70.0))
    (n,) = kinds(hot, "heat")
    assert (n["title"], n["severity"]) == ("Hot", "notable") and "97" in n["detail"]
    assert n["start"] == T0 + 30 * 3600 and n["end"] == T0 + 36 * 3600
    worse = run(calm(apparent_temperature=lambda h: 108.0 if 30 <= h < 36 else 70.0))
    assert [(n["title"], n["severity"]) for n in kinds(worse, "heat")] == [("Dangerous heat", "severe")]


def test_cold_is_by_how_it_feels_not_the_air_temperature():
    r = run(calm(apparent_temperature=lambda h: -25.0 if 30 <= h < 34 else 40.0))
    assert [(n["title"], n["severity"]) for n in kinds(r, "cold")] == [("Dangerous cold", "severe")]
    mild = run(calm(temperature=lambda h: 5.0, apparent_temperature=lambda h: 5.0))
    assert kinds(mild, "cold") == []


def test_freezing_temperatures_are_noted_and_a_hard_freeze_is_notable():
    soft = run(calm(temperature=lambda h: 30.0 if 30 <= h < 36 else 50.0))
    assert [(n["title"], n["severity"]) for n in kinds(soft, "freeze")] == [("Freezing temperatures", "info")]
    hard = run(calm(temperature=lambda h: 25.0 if 30 <= h < 36 else 50.0))
    assert [(n["title"], n["severity"]) for n in kinds(hard, "freeze")] == [("Hard freeze", "notable")]
    assert "25" in kinds(hard, "freeze")[0]["detail"]


def test_wind_is_windy_then_damaging_and_names_where_it_blows_from():
    r = run(calm(wind_speed=lambda h: 30.0 if 30 <= h < 36 else 5.0, wind_gust=lambda h: 45.0 if 30 <= h < 36 else 8.0,
                 wind_u=lambda h: 30.0 if 30 <= h < 36 else 0.0, wind_v=lambda h: 0.0 if 30 <= h < 36 else -5.0))
    (n,) = kinds(r, "wind")
    assert (n["title"], n["severity"]) == ("Windy", "notable")
    assert n["detail"] == "Winds up to 30 mph, gusts to 45 mph, from the W"
    bad = run(calm(wind_gust=lambda h: 65.0 if 30 <= h < 33 else 8.0))
    assert [(n["title"], n["severity"]) for n in kinds(bad, "wind")] == [("Damaging winds", "severe")]
    breezy = run(calm(wind_speed=lambda h: 20.0, wind_gust=lambda h: 32.0))
    assert kinds(breezy, "wind") == []


def test_fog_and_poor_visibility():
    r = run(calm(visibility=lambda h: 0.2 if 30 <= h < 34 else 10.0))
    (n,) = kinds(r, "fog")
    assert (n["title"], n["severity"]) == ("Dense fog", "notable") and "0.20 mi" in n["detail"]
    hour = next(h for h in r["hourly"] if h["t"] == T0 + 31 * 3600)
    assert hour["condition"] == "Dense fog" and hour["icon"] == "fog"
    light = run(calm(visibility=lambda h: 0.7 if 30 <= h < 34 else 10.0))
    assert [(n["title"], n["severity"]) for n in kinds(light, "fog")] == [("Fog", "info")]


def test_bad_air_names_the_pollutant_and_its_category():
    r = run(calm(pm25=lambda h: 160.0 if 30 <= h < 40 else 20.0))
    (n,) = kinds(r, "air")
    assert (n["title"], n["severity"]) == ("Unhealthy air", "severe") and n["detail"] == "Unhealthy (AQI 160, PM2.5)"
    sens = run(calm(ozone=lambda h: 110.0 if 30 <= h < 40 else 30.0))
    (n,) = kinds(sens, "air")
    assert (n["title"], n["severity"]) == ("Poor air quality", "notable") and "ozone" in n["detail"]
    assert kinds(run(calm(pm25=lambda h: 100.0)), "air") == []             # moderate is not notable


def test_muggy_air_by_dewpoint():
    r = run(calm(dewpoint=lambda h: 72.0 if 30 <= h < 40 else 40.0))
    assert [(n["title"], n["severity"]) for n in kinds(r, "humid")] == [("Muggy", "info")]


def test_a_sharp_change_in_the_daily_high_is_noted_with_both_highs():
    r = run(calm(temperature=lambda h: 70.0 if h < 40 else 45.0))
    (n,) = kinds(r, "swing")
    assert n["title"] == "Sharply colder" and n["detail"] == "The high goes from 70°F to 45°F"
    warm = run(calm(temperature=lambda h: 40.0 if h < 40 else 65.0))
    assert [n["title"] for n in kinds(warm, "swing")] == ["Sharply warmer"]
    assert kinds(run(calm(temperature=lambda h: 50.0 + 0.05 * h)), "swing") == []


def test_notable_items_come_soonest_first_and_a_storm_under_way_is_included_but_a_past_one_is_not():
    now = T0 + 32 * 3600                                                   # in the middle of the windy spell
    s = calm(wind_gust=lambda h: 45.0 if 30 <= h < 36 else 8.0,
             apparent_temperature=lambda h: 97.0 if 20 <= h < 26 else (-5.0 if 60 <= h < 64 else 50.0),
             quantitative_precipitation=ramp((100, 106, 0.2)))
    r = run(s, now=now)
    assert [n["kind"] for n in r["notable"]] == ["wind", "cold", "rain"]       # the heat at h=20..26 is over
    assert [n["start"] for n in r["notable"]] == sorted(n["start"] for n in r["notable"])
    assert r["notable"][0]["start"] == T0 + 32 * 3600                      # (the part of it still ahead)


def test_every_notable_item_has_what_the_page_needs():
    r = run(calm(wind_gust=lambda h: 45.0 if 30 <= h < 36 else 8.0))
    for n in r["notable"]:
        assert set(n) == {"kind", "severity", "title", "detail", "start", "end", "peak"}
        assert n["severity"] in ("info", "notable", "severe") and n["end"] > n["start"] and n["detail"]
