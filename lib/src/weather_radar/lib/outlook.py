"""A whole-location outlook from the forecast series at one point.

The server already answers one-attribute-at-a-time series for a point (temperature, wind, precipitation, air
quality, ...). This module pulls them together into what a person wants to know about a place: how it is right
now, the next hours, each day, and the things worth knowing about (a freeze, a windstorm, a snowfall, bad air).
It is pure: series in, a JSON-ready dict out, so every rule here is testable without a grid, a server or a clock.

What this is NOT: NBM publishes numbers, not a worded forecast. There is no precipitation *probability* and no
thunderstorm or weather-type field in the data this app reads. So the conditions here ("Light rain", "Mostly
cloudy") and the notable-weather items are DERIVED from the numbers by the plain rules below, and say what the
numbers say: an amount, a temperature, a wind. They never claim a chance or a thunderstorm.

Series are {attribute: [(unix_seconds, value), ...]}. Units are the ones the rest of the app uses: degF, mph,
inches, miles, percent, AQI.
"""

import bisect
import math
from datetime import datetime, timedelta, timezone

from weather_radar.lib import sun

HOUR = 3600
MIN_DAY_HOURS = 6                 # a trailing day with fewer hours of data than this is dropped, not shown as a day

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

# What the "condition" words and the notable-weather items mean, in one place.
SKY_EDGES = (12.5, 37.5, 62.5, 87.5)       # cloud cover %: clear | mostly clear | partly | mostly cloudy | cloudy
RAIN_LIGHT, RAIN_HEAVY = 0.1, 0.3          # inches in an hour
SNOW_LIGHT, SNOW_HEAVY = 0.5, 1.0          # inches in an hour
MEASURABLE_RAIN, MEASURABLE_SNOW = 0.01, 0.1   # inches in an hour: less than this is not precipitation
DAY_RAIN_LIGHT, DAY_RAIN_HEAVY = 0.25, 1.0     # inches in a day
DAY_SNOW_LIGHT, DAY_SNOW_HEAVY = 1.0, 6.0      # inches in a day
FOG_MILES, DENSE_FOG_MILES = 1.0, 0.25
FREEZING_F, HARD_FREEZE_F = 32.0, 28.0
HEAT_F, DANGEROUS_HEAT_F = 95.0, 105.0         # "feels like"
COLD_F, DANGEROUS_COLD_F = 0.0, -20.0          # "feels like"
WIND_MPH, STRONG_WIND_MPH = 25.0, 40.0         # sustained
GUST_MPH, DAMAGING_GUST_MPH = 40.0, 58.0
MUGGY_DEWPOINT_F = 70.0
SWING_F = 20.0                                 # change in the daily high from one day to the next
EVENT_GAP_HOURS = 3                            # dry hours that still count as the same storm
AQI_CATEGORIES = ((50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                  (200, "Unhealthy"), (300, "Very unhealthy"), (10 ** 9, "Hazardous"))

SEVERITY_ORDER = {"severe": 0, "notable": 1, "info": 2}


# --- small helpers -------------------------------------------------------------------------------------

class Series:
    """A time series with linear interpolation. Non-finite values are dropped."""

    def __init__(self, points):
        pts = []
        for t, v in points or ():
            try:
                t, v = float(t), float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(t) and math.isfinite(v):
                pts.append((t, v))
        pts.sort()
        self.t = [p[0] for p in pts]
        self.v = [p[1] for p in pts]

    def __bool__(self):
        return bool(self.t)

    @property
    def start(self):
        return self.t[0]

    @property
    def end(self):
        return self.t[-1]

    def at(self, when):
        """The value at a time, or None outside the series."""
        if not self.t or when < self.t[0] - 1e-6 or when > self.t[-1] + 1e-6:
            return None
        i = bisect.bisect_right(self.t, when)
        if i <= 0:
            return self.v[0]
        if i >= len(self.t):
            return self.v[-1]
        t0, t1 = self.t[i - 1], self.t[i]
        if t1 <= t0:
            return self.v[i]
        return self.v[i - 1] + (self.v[i] - self.v[i - 1]) * (when - t0) / (t1 - t0)


def compass(degrees):
    """The 16-point compass name for a bearing."""
    return COMPASS[int((degrees % 360.0) / 22.5 + 0.5) % 16]


def wind_from(east, north):
    """Where a wind blows FROM, in degrees (0 = north), from its east and north components; None when calm.
    (A wind from the north blows toward the south: north = -10.)"""
    if east is None or north is None or round(math.hypot(east, north)) == 0:
        return None
    return (math.degrees(math.atan2(east, north)) + 180.0) % 360.0


def aqi_category(value):
    if value is None:
        return None
    for top, name in AQI_CATEGORIES:
        if value <= top:
            return name
    return AQI_CATEGORIES[-1][1]


def resolve_zone(name):
    """(tzinfo, the name actually used). An unknown or missing zone falls back to UTC, and says so."""
    if name:
        try:
            from zoneinfo import ZoneInfo
            return ZoneInfo(name), name
        except Exception:
            pass
    return timezone.utc, "UTC"


def whole(value):
    """A number to the nearest whole one, halves away from zero (-1.5 -> -2, 2.5 -> 3): how the page rounds it
    too, so a card and the day row never disagree by a degree. (Python's round and :.0f round halves to even.)"""
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def _r(value, places=1):
    return None if value is None else round(value, places)


def sky_label(cover, day):
    """(words, icon) for a cloud cover percentage."""
    if cover is None:
        return None, None
    i = bisect.bisect_right(SKY_EDGES, cover)
    if day:
        return (("Sunny", "clear-day"), ("Mostly sunny", "mostly-clear-day"), ("Partly cloudy", "partly-day"),
                ("Mostly cloudy", "mostly-cloudy"), ("Cloudy", "cloudy"))[i]
    return (("Clear", "clear-night"), ("Mostly clear", "mostly-clear-night"), ("Partly cloudy", "partly-night"),
            ("Mostly cloudy", "mostly-cloudy"), ("Cloudy", "cloudy"))[i]


def precip_type(rain, snow, temp):
    """What is falling in an hour: "snow", "rain", "mix" (precipitation at or below freezing with no snowfall
    to show for it: freezing rain, sleet or a trace the snow figure rounds away), or None."""
    snow = snow or 0.0
    rain = rain or 0.0
    if snow >= MEASURABLE_SNOW:
        return "snow"
    if rain >= MEASURABLE_RAIN:
        return "mix" if temp is not None and temp <= FREEZING_F else "rain"
    return None


def _hour_condition(ptype, rain, snow, vis, cover, day):
    """(words, icon) for one hour: precipitation first, then fog, then the sky."""
    if ptype == "snow":
        s = snow or 0.0
        return (("Light snow" if s < SNOW_LIGHT else "Heavy snow" if s >= SNOW_HEAVY else "Snow"), "snow")
    if ptype == "mix":
        return "Wintry mix", "mix"
    if ptype == "rain":
        r = rain or 0.0
        return (("Light rain" if r < RAIN_LIGHT else "Heavy rain" if r >= RAIN_HEAVY else "Rain"), "rain")
    if vis is not None and vis < FOG_MILES:
        return ("Dense fog" if vis < DENSE_FOG_MILES else "Fog"), "fog"
    return sky_label(cover, day)


# --- the build -------------------------------------------------------------------------------------------

def build(series, lat, lon, now, tz=None):
    """The outlook for a point.

    series -- {attribute: [(unix_seconds, value), ...]}; the attributes used are temperature, dewpoint,
              apparent-temperature, relative-humidity, sky-cover, wind-speed, wind-gust, wind-u, wind-v (east and
              north components, mph), visibility, quantitative-precipitation and snowfall-amount (CUMULATIVE
              totals from the start of the window), pm25 and ozone (AQI). Any may be missing.
    now    -- unix seconds
    tz     -- IANA zone name the days are cut in (the viewer's, as the app has no per-location zone)
    """
    zone, zone_name = resolve_zone(tz)
    S = {k: Series(v) for k, v in (series or {}).items()}
    S = {k: s for k, s in S.items() if s}
    wanted = ("temperature", "dewpoint", "apparent-temperature", "relative-humidity", "sky-cover", "wind-speed",
              "wind-gust", "wind-u", "wind-v", "visibility", "quantitative-precipitation", "snowfall-amount",
              "pm25", "ozone")
    meta = {"lat": lat, "lon": lon, "tz": zone_name, "generated": int(now),
            "missing": [k for k in wanted if k not in S]}
    base = S.get("temperature") or next((S[k] for k in wanted if k in S), None)
    if base is None:
        return {"available": False, "meta": meta, "window": None, "now": None, "air": None, "hourly": [],
                "daily": [], "notable": [], "curves": {}, "accum": {}}

    first = int(math.ceil(base.start / HOUR)) * HOUR
    last = int(math.floor(base.end / HOUR)) * HOUR
    hours = [first + i * HOUR for i in range(max(0, (last - first) // HOUR + 1))]

    def val(attr, when):
        s = S.get(attr)
        return None if s is None else s.at(when)

    def amount_in(attr, a, b):
        """Increase of a cumulative total between two times (clipped to the series), never negative."""
        s = S.get(attr)
        if s is None:
            return None
        a, b = max(a, s.start), min(b, s.end)
        if b <= a:
            return 0.0
        return max(0.0, s.at(b) - s.at(a))

    def record(h):
        mid = h + HOUR / 2
        day = sun.is_day(lat, lon, mid)
        temp = val("temperature", h)
        wind = val("wind-speed", h)
        gust = val("wind-gust", h)
        if gust is not None and wind is not None:
            gust = max(gust, wind)
        east, north = val("wind-u", h), val("wind-v", h)
        direction = wind_from(east, north)
        rain = amount_in("quantitative-precipitation", h, h + HOUR)
        snow = amount_in("snowfall-amount", h, h + HOUR)
        vis = val("visibility", h)
        cover = val("sky-cover", h)
        ptype = precip_type(rain, snow, temp)
        words, icon = _hour_condition(ptype, rain, snow, vis, cover, day)
        pm25, ozone = val("pm25", h), val("ozone", h)
        aqis = [x for x in (pm25, ozone) if x is not None]
        return {"t": h, "day": day, "temp": _r(temp), "feels": _r(val("apparent-temperature", h)),
                "dew": _r(val("dewpoint", h)), "rh": _r(val("relative-humidity", h), 0), "sky": _r(cover, 0),
                "wind": _r(wind), "gust": _r(gust), "from": _r(direction, 0),
                "compass": compass(direction) if direction is not None else None,
                "u": east, "v": north, "vis": _r(vis, 1),
                "precip": _r(rain, 3), "snow": _r(snow, 2), "ptype": ptype,
                "pm25": _r(pm25, 0), "ozone": _r(ozone, 0), "aqi": _r(max(aqis), 0) if aqis else None,
                "condition": words, "icon": icon}

    recs = [record(h) for h in hours]
    now_h = int(now // HOUR) * HOUR
    upcoming = [r for r in recs if r["t"] >= now_h]

    out = {"available": True, "meta": meta,
           "window": {"start": first, "end": last},
           "now": _now(S, lat, lon, now, recs, base),
           "air": None,
           "hourly": [{k: v for k, v in r.items() if k not in ("u", "v")} for r in upcoming]}
    out["air"] = _air(out["now"])
    out["daily"] = _daily(recs, S, lat, lon, now, zone)
    out["notable"] = _notable(upcoming, out["daily"], zone)
    out["curves"] = _curves(S, upcoming[0]["t"] if upcoming else first, last)
    out["accum"] = _accum(S, upcoming[0]["t"] if upcoming else first, last)
    return out


def _accum(S, start, end):
    """{"precip": [[t, v], ...], "snow": [...]}: the running totals (inches) at each hour from `start`, zero at
    `start`: the sum of the hourly increases of the cumulative series (the same amounts the hourly records hold). The page totals any stretch a viewer drags across as
    the difference of two points on these (interpolated), so a total over part of an hour is right and
    agrees with the hourly bars. Never decreasing. An attribute with no series is left out."""
    out = {}
    for key, attr in (("precip", "quantitative-precipitation"), ("snow", "snowfall-amount")):
        s = S.get(attr)
        if not s:
            continue
        clip = lambda t: min(max(t, s.start), s.end)
        run, prev, pts = 0.0, s.at(clip(start)), []
        for t in range(int(start), int(end) + 1, HOUR):
            now_v = s.at(clip(t))
            run += max(0.0, now_v - prev)           # hour by hour, as the hourly records do: a reset of the source total
            prev = now_v                           # (a new accumulation period) adds nothing instead of stalling the sum
            pts.append([t, round(run, 3)])
        out[key] = pts
    return out


WANTED = ("temperature", "dewpoint", "apparent-temperature", "relative-humidity", "sky-cover", "wind-speed",
          "wind-gust", "wind-u", "wind-v", "visibility", "quantitative-precipitation", "snowfall-amount",
          "pm25", "ozone")


def now_hours(now):
    """The hourly samples `build_now` reads, as (first, last) epochs: the hour before the one `now` falls in to
    the hour after the next. That covers the two hours bracketing `now` (what its values interpolate between),
    the hour whose amount of rain and snow is the current rate, and the base series' first or last hour when
    `now` is within an hour outside it (build moves `now` to that edge then)."""
    h = int(now // HOUR) * HOUR
    return h - HOUR, h + 2 * HOUR


def build_now(series, lat, lon, now, tz=None, present=None):
    """Just the "now" of build(): {"available", "meta", "now", "air", "today": {date, sunrise, sunset}}, from the
    hourly samples in now_hours(now) alone. Every value is what build() gives from the whole series: `now` reads
    only the two hours around it (and the current hour's amounts), and today's sun is worked out, not read.

    present -- the attributes the WHOLE series has data for (default: those in `series`). build() picks its
               base series (temperature, else the first that has data) from them and says the rest are missing;
               when the base has no sample near `now` here, the forecast doesn't reach the present: now is None,
               as build() says."""
    zone, zone_name = resolve_zone(tz)
    have = {k for k, v in (series or {}).items() if v}
    present = set(have if present is None else present)
    meta = {"lat": lat, "lon": lon, "tz": zone_name, "generated": int(now),
            "missing": [k for k in WANTED if k not in present]}
    base = next((k for k in WANTED if k in present), None)
    d = datetime.fromtimestamp(now, zone).date()
    a = datetime(d.year, d.month, d.day, tzinfo=zone)
    b = datetime.combine(d + timedelta(days=1), datetime.min.time(), tzinfo=zone)
    sunrise, sunset = sun.sun_times(lat, lon, a.timestamp(), b.timestamp())
    today = {"date": d.isoformat(), "sunrise": None if sunrise is None else int(sunrise),
             "sunset": None if sunset is None else int(sunset)}
    if base is None:
        return {"available": False, "meta": meta, "now": None, "air": None, "today": today}
    if base not in have:
        return {"available": True, "meta": meta, "now": None, "air": None, "today": today}
    full = build({k: v for k, v in series.items() if k in present}, lat, lon, now, tz)
    return {"available": True, "meta": meta, "now": full["now"], "air": full["air"], "today": today}


# A chart line's key (as in the hourly records) -> the fine-step series it is drawn from.
CURVES = {"temp": "temperature-curve", "feels": "apparent-temperature-curve", "wind": "wind-speed-curve",
          "gust": "wind-gust-curve", "pm25": "pm25-curve", "ozone": "ozone-curve"}


def _curves(S, start, end):
    """{"temp": [[t, v], ...], "feels", "wind", "gust", "pm25", "ozone"}: the splines at a fine step (the
    "...-curve" series, see CURVES), from `start` to `end`, to 0.01. Only for DRAWING smooth charts; readouts
    use the hourly values. A line with no fine series is left out (the chart then joins its hourly points). The
    gust is held at or above the wind where both are there, as the hourly records hold it."""
    out = {}
    for key, name in CURVES.items():
        s = S.get(name)
        if s:
            out[key] = [[int(t), round(v, 2)] for t, v in zip(s.t, s.v) if start <= t <= end]
    if "gust" in out and "wind" in out:
        wind = {t: v for t, v in out["wind"]}
        out["gust"] = [[t, max(v, wind[t])] if t in wind else [t, v] for t, v in out["gust"]]
    return out


def _now(S, lat, lon, now, recs, base):
    """How it is right now: each value at `now` itself (not the top of the hour)."""
    if now < base.start - HOUR or now > base.end + HOUR:
        return None                                  # the forecast window doesn't cover now (stale data)
    when = min(max(now, base.start), base.end)

    def val(attr):
        s = S.get(attr)
        return None if s is None else s.at(when)

    day = sun.is_day(lat, lon, now)
    h = int(when // HOUR) * HOUR
    here = next((r for r in recs if r["t"] == h), None) or (recs[0] if recs else {})
    wind, gust = val("wind-speed"), val("wind-gust")
    if gust is not None and wind is not None:
        gust = max(gust, wind)
    direction = wind_from(val("wind-u"), val("wind-v"))
    cover = val("sky-cover")
    vis = val("visibility")
    temp = val("temperature")
    ptype, rain, snow = here.get("ptype"), here.get("precip"), here.get("snow")
    words, icon = _hour_condition(ptype, rain, snow, vis, cover, day)
    pm25, ozone = val("pm25"), val("ozone")
    return {"time": int(now), "day": day, "temp": _r(temp), "feels": _r(val("apparent-temperature")),
            "dew": _r(val("dewpoint")), "rh": _r(val("relative-humidity"), 0), "sky": _r(cover, 0),
            "wind": _r(wind), "gust": _r(gust), "from": _r(direction, 0),
            "compass": compass(direction) if direction is not None else None, "vis": _r(vis, 1),
            "precip": rain, "snow": snow, "ptype": ptype,
            "pm25": _r(pm25, 0), "ozone": _r(ozone, 0), "condition": words, "icon": icon}


def _air(now):
    if not now or (now.get("pm25") is None and now.get("ozone") is None):
        return None
    out = {}
    for key in ("pm25", "ozone"):
        v = now.get(key)
        out[key] = None if v is None else {"aqi": v, "category": aqi_category(v)}
    worst = max(v["aqi"] for v in out.values() if v)
    out["aqi"] = worst
    out["category"] = aqi_category(worst)
    return out


def _daily(recs, S, lat, lon, now, zone):
    """One row per local day from today on."""
    by_day = {}
    for r in recs:
        by_day.setdefault(datetime.fromtimestamp(r["t"], zone).date(), []).append(r)
    today = datetime.fromtimestamp(now, zone).date()
    days = [d for d in sorted(by_day) if d >= today]
    if len(days) > 1 and len(by_day[days[-1]]) < MIN_DAY_HOURS:
        days.pop()
    out = []
    for d in days:
        rs = by_day[d]
        a = datetime(d.year, d.month, d.day, tzinfo=zone)
        b = datetime.combine(d + timedelta(days=1), datetime.min.time(), tzinfo=zone)
        a_t, b_t = a.timestamp(), b.timestamp()

        def agg(key, fn):
            xs = [r[key] for r in rs if r[key] is not None]
            return fn(xs) if xs else None

        def when(key, fn):
            xs = [(r[key], r["t"]) for r in rs if r[key] is not None]
            return fn(xs)[1] if xs else None

        def total(attr):
            s = S.get(attr)
            if s is None:
                return None
            lo, hi = max(a_t, s.start), min(b_t, s.end)
            return 0.0 if hi <= lo else max(0.0, s.at(hi) - s.at(lo))

        rain, snow = total("quantitative-precipitation"), total("snowfall-amount")
        east = [r["u"] for r in rs if r["u"] is not None and r["v"] is not None]
        north = [r["v"] for r in rs if r["u"] is not None and r["v"] is not None]
        direction = wind_from(sum(east) / len(east), sum(north) / len(north)) if east else None
        sunrise, sunset = sun.sun_times(lat, lon, a_t, b_t)
        light = [r for r in rs if r["day"] and r["sky"] is not None] or [r for r in rs if r["sky"] is not None]
        cover = sum(r["sky"] for r in light) / len(light) if light else None
        words, icon = _day_condition(rs, rain, snow, cover)
        out.append({
            "date": d.isoformat(), "start": int(a_t), "end": int(b_t), "hours": len(rs),
            "partial_start": rs[0]["t"] - a_t > HOUR, "partial_end": b_t - rs[-1]["t"] > 2 * HOUR,
            "high": agg("temp", max), "low": agg("temp", min),
            "high_time": when("temp", max), "low_time": when("temp", min),
            "feels_high": agg("feels", max), "feels_low": agg("feels", min),
            "precip": _r(rain, 2), "snow": _r(snow, 1),
            "wind_max": agg("wind", max), "gust_max": agg("gust", max),
            "gust_time": when("gust", max),
            "from": _r(direction, 0), "compass": compass(direction) if direction is not None else None,
            "rh": _r(agg("rh", lambda xs: sum(xs) / len(xs)), 0), "sky": _r(cover, 0),
            "vis_min": agg("vis", min), "aqi_max": agg("aqi", max),
            "sunrise": None if sunrise is None else int(sunrise), "sunset": None if sunset is None else int(sunset),
            "condition": words, "icon": icon})
    return out


def _day_condition(rs, rain, snow, cover):
    """The day in a word: what fell if anything measurable did, else the daytime sky."""
    snow_hours = sum(1 for r in rs if r["ptype"] == "snow")
    rain_hours = sum(1 for r in rs if r["ptype"] == "rain")
    mix_hours = sum(1 for r in rs if r["ptype"] == "mix")
    if snow_hours and snow is not None and snow >= MEASURABLE_SNOW:
        if rain_hours >= 2 and snow_hours >= 2:
            return "Rain and snow", "mix"
        return (("Light snow" if snow < DAY_SNOW_LIGHT else "Heavy snow" if snow >= DAY_SNOW_HEAVY else "Snow"),
                "snow")
    if mix_hours >= 2:
        return "Wintry mix", "mix"
    if rain is not None and rain >= MEASURABLE_RAIN * 2 and (rain_hours or mix_hours):
        return (("Light rain" if rain < DAY_RAIN_LIGHT else "Heavy rain" if rain >= DAY_RAIN_HEAVY else "Rain"),
                "rain")
    return sky_label(cover, True)


# --- notable weather -------------------------------------------------------------------------------------

def _runs(recs, test, gap=2):
    """Index ranges (first, last) of recs where `test` holds, bridging gaps of up to `gap` hours."""
    runs = []
    for i, r in enumerate(recs):
        if not test(r):
            continue
        if runs and i - runs[-1][1] <= gap + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return [tuple(x) for x in runs]


def _item(kind, severity, title, detail, recs, i, j, peak=None):
    return {"kind": kind, "severity": severity, "title": title, "detail": detail,
            "start": recs[i]["t"], "end": recs[j]["t"] + HOUR,
            "peak": recs[peak]["t"] if peak is not None else None}


def _argpeak(recs, i, j, key, fn=max):
    best = None
    for k in range(i, j + 1):
        v = recs[k][key]
        if v is not None and (best is None or fn(v, recs[best][key]) == v):
            best = k
    return best


def _notable(recs, daily, zone):
    """Episodes worth knowing about, from the hours ahead, soonest first (most severe first among equals)."""
    if not recs:
        return []
    items = []

    def span(i, j, key, fn=max):
        xs = [recs[k][key] for k in range(i, j + 1) if recs[k][key] is not None]
        return fn(xs) if xs else None

    # heat and cold, by how it feels
    for i, j in _runs(recs, lambda r: r["feels"] is not None and r["feels"] >= HEAT_F):
        top = span(i, j, "feels")
        bad = top >= DANGEROUS_HEAT_F
        items.append(_item("heat", "severe" if bad else "notable", "Dangerous heat" if bad else "Hot",
                           f"Feels like up to {whole(top)}°F", recs, i, j, _argpeak(recs, i, j, "feels")))
    for i, j in _runs(recs, lambda r: r["feels"] is not None and r["feels"] <= COLD_F):
        low = span(i, j, "feels", min)
        bad = low <= DANGEROUS_COLD_F
        items.append(_item("cold", "severe" if bad else "notable", "Dangerous cold" if bad else "Very cold",
                           f"Feels like as low as {whole(low)}°F", recs, i, j, _argpeak(recs, i, j, "feels", min)))
    # freezing temperatures
    for i, j in _runs(recs, lambda r: r["temp"] is not None and r["temp"] <= FREEZING_F, gap=3):
        low = span(i, j, "temp", min)
        hard = low <= HARD_FREEZE_F
        items.append(_item("freeze", "notable" if hard else "info", "Hard freeze" if hard else "Freezing temperatures",
                           f"Down to {whole(low)}°F", recs, i, j, _argpeak(recs, i, j, "temp", min)))
    # wind
    def windy(r):
        return ((r["gust"] is not None and r["gust"] >= GUST_MPH)
                or (r["wind"] is not None and r["wind"] >= WIND_MPH))
    for i, j in _runs(recs, windy):
        gust, wind = span(i, j, "gust"), span(i, j, "wind")
        bad = (gust or 0) >= DAMAGING_GUST_MPH or (wind or 0) >= STRONG_WIND_MPH
        peak = _argpeak(recs, i, j, "gust" if gust is not None else "wind")
        where = recs[peak]["compass"] if peak is not None else None
        bits = []
        if wind is not None:
            bits.append(f"Winds up to {whole(wind)} mph")
        if gust is not None:
            bits.append(f"gusts to {whole(gust)} mph")
        detail = ", ".join(bits) + (f", from the {where}" if where else "")
        items.append(_item("wind", "severe" if bad else "notable", "Damaging winds" if bad else "Windy",
                           detail, recs, i, j, peak))
    # storms of rain and snow: runs of measurable precipitation, wet spells separated by a few dry hours
    for i, j in _runs(recs, lambda r: r["ptype"] is not None, gap=EVENT_GAP_HOURS):
        rain = sum((recs[k]["precip"] or 0.0) for k in range(i, j + 1) if recs[k]["ptype"] == "rain")
        snow = sum((recs[k]["snow"] or 0.0) for k in range(i, j + 1) if recs[k]["ptype"] == "snow")
        mix = sum(1 for k in range(i, j + 1) if recs[k]["ptype"] == "mix")
        if snow >= DAY_SNOW_LIGHT:
            sev = "severe" if snow >= DAY_SNOW_HEAVY else "notable" if snow >= 2.0 else "info"
            items.append(_item("snow", sev, "Heavy snow" if snow >= DAY_SNOW_HEAVY else "Snow",
                               f"About {snow:.1f} in of snow", recs, i, j, _argpeak(recs, i, j, "snow")))
        if mix >= 2:
            items.append(_item("mix", "notable", "Wintry mix",
                               "Precipitation at or below freezing: icy roads and surfaces are possible",
                               recs, i, j, None))
        if rain >= DAY_RAIN_LIGHT:
            sev = "severe" if rain >= 2.0 else "notable" if rain >= DAY_RAIN_HEAVY else "info"
            title = "Very heavy rain" if rain >= 2.0 else "Heavy rain" if rain >= 1.0 else "Rain"
            peak = _argpeak(recs, i, j, "precip")
            top = recs[peak]["precip"] if peak is not None else None
            detail = f"About {rain:.2f} in of rain" + (f", up to {top:.2f} in/hr" if top else "")
            items.append(_item("rain", sev, title, detail, recs, i, j, peak))
    # fog
    for i, j in _runs(recs, lambda r: r["vis"] is not None and r["vis"] < FOG_MILES, gap=1):
        low = span(i, j, "vis", min)
        dense = low < DENSE_FOG_MILES
        items.append(_item("fog", "notable" if dense else "info", "Dense fog" if dense else "Fog",
                           f"Visibility down to {low:.2f} mi" if low < 1 else f"Visibility down to {low:.1f} mi",
                           recs, i, j, _argpeak(recs, i, j, "vis", min)))
    # air quality
    for i, j in _runs(recs, lambda r: r["aqi"] is not None and r["aqi"] > 100):
        top = span(i, j, "aqi")
        sev = "severe" if top > 150 else "notable"
        peak = _argpeak(recs, i, j, "aqi")
        which = "PM2.5" if (recs[peak]["pm25"] or -1) >= (recs[peak]["ozone"] or -1) else "ozone"
        items.append(_item("air", sev, "Unhealthy air" if top > 150 else "Poor air quality",
                           f"{aqi_category(top)} (AQI {whole(top)}, {which})", recs, i, j, peak))
    # muggy
    for i, j in _runs(recs, lambda r: r["dew"] is not None and r["dew"] >= MUGGY_DEWPOINT_F, gap=3):
        top = span(i, j, "dew")
        items.append(_item("humid", "info", "Muggy", f"Dewpoint up to {whole(top)}°F", recs, i, j,
                           _argpeak(recs, i, j, "dew")))
    # a big change in the daily high
    by_start = {r["t"]: k for k, r in enumerate(recs)}
    for prev, cur in zip(daily, daily[1:]):
        if prev["high"] is None or cur["high"] is None or cur["partial_end"]:
            continue
        change = cur["high"] - prev["high"]
        if abs(change) >= SWING_F:
            at = next((r["t"] for r in recs if r["t"] >= cur["start"]), None)
            if at is None:
                continue
            i = by_start[at]
            warmer = change > 0
            items.append(_item("swing", "info", "Sharply warmer" if warmer else "Sharply colder",
                               f"The high goes from {whole(prev['high'])}°F to {whole(cur['high'])}°F",
                               recs, i, min(i + 23, len(recs) - 1), None))
    items.sort(key=lambda it: (it["start"], SEVERITY_ORDER[it["severity"]], it["kind"]))
    return items
