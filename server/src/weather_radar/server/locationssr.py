"""Server-side rendering of the location page's top sections: the hero, "Worth knowing" and "Day by day".

A hot location page is served with these already in its HTML (see locationcache.serve), so a viewer sees them on
the first paint, before any script runs. The page's own script renders the same sections (renderHero,
renderNotable, renderDaily in location.html) for every later refresh, and on a server-rendered first load only
wires up the day rows.

These functions are a PORT of those, producing the same markup: the same elements, attributes in the same order,
the same rounding (JavaScript's toFixed and its Math.round, not Python's round) and the same en-US time formats in
the viewer's zone, as Chromium's Intl writes them. Two renderers can drift,
so lib/test/test_location_ssr.py renders data both ways in a browser and requires identical markup: a change to
one must be made to the other.
"""

import html
import math
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP

ICONS = {"clear-day": "☀️", "mostly-clear-day": "🌤️", "partly-day": "⛅", "mostly-cloudy": "🌥️", "cloudy": "☁️",
         "clear-night": "🌙", "mostly-clear-night": "🌙", "partly-night": "☁️", "rain": "🌧️", "snow": "🌨️",
         "mix": "🌨️", "fog": "🌫️"}
NOTE_ICONS = {"heat": "🥵", "cold": "🥶", "freeze": "❄️", "wind": "💨", "rain": "🌧️", "snow": "🌨️", "mix": "🧊",
              "fog": "🌫️", "air": "😷", "humid": "💧", "swing": "↕️"}
LEVELS = {"severe": "Severe", "notable": "Notable", "info": "Heads-up"}
AQI_COLORS = [(50, "#00e400"), (100, "#ffff00"), (150, "#ff7e00"), (200, "#ff0000"), (300, "#8f3f97"), (1e9, "#7e0023")]
RAMP = [(0, (69, 117, 180)), (0.35, (150, 183, 166)), (0.6, (222, 173, 110)), (1, (222, 119, 86))]
CALM = ("Nothing out of the ordinary in the forecast: no extreme heat or cold, strong wind, heavy rain or snow, fog "
        "or poor air.")
AMPM_SPACE = " "        # (what Chromium's Intl writes before AM/PM; some ICU versions write a narrow no-break space)


# --- JavaScript's numbers ------------------------------------------------------------------------------------

def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def to_fixed(x, places):
    """Number.prototype.toFixed: the exact binary value, halves away from zero."""
    q = Decimal(1).scaleb(-places)
    s = format(Decimal(x).quantize(q, rounding=ROUND_HALF_UP), "f")
    return s


def js_round(x):
    """Math.round: halves up (toward +infinity)."""
    return math.floor(x + 0.5)


def whole(x):
    """The page's whole(): halves away from zero, and never "-0"."""
    r = math.copysign(math.floor(abs(x) + 0.5), x)
    return 0 if r == 0 else int(r)


def num(x, places=0):
    if not _finite(x):
        return "—"
    return to_fixed(x, places) if places else str(whole(x))


def inches(x):
    if x is None:
        return "—"
    return ("0" if x < 0.005 else to_fixed(x, 2) if x < 0.1 else to_fixed(x, 2 if x < 1 else 1)) + " in"


def js_num_str(x):
    """A number as JavaScript writes it in a string (`${x}`): shortest round-trip digits, no ".0"."""
    if isinstance(x, bool) or x is None:
        return str(x).lower()
    if isinstance(x, float) and not math.isfinite(x):
        return "NaN" if x != x else ("Infinity" if x > 0 else "-Infinity")
    if float(x).is_integer() and abs(x) < 1e21:
        return str(int(x))
    s = repr(float(x))
    if "e" in s:
        m, e = s.split("e")
        s = f"{m}e{'+' if int(e) > 0 else '-'}{abs(int(e))}"
    return s


def aqi_color(v):
    return next((c for top, c in AQI_COLORS if v <= top), AQI_COLORS[-1][1])


def aqi_text(v):
    return "#fff" if v > 150 else "#111"


def ramp(t):
    t = max(0.0, min(1.0, t)) if t == t else t
    for (a, ca), (b, cb) in zip(RAMP, RAMP[1:]):
        if t <= b:
            f = (t - a) / ((b - a) or 1)
            return "rgb(%s)" % ",".join(str(js_round(c + (d - c) * f)) for c, d in zip(ca, cb))
    return "rgb(%s)" % ",".join(str(c) for c in RAMP[-1][1])


# --- Intl.DateTimeFormat("en-US", ...) in a zone --------------------------------------------------------------

class Times:
    def __init__(self, zone):
        from weather_radar.lib import outlook
        self.tz, _ = outlook.resolve_zone(zone)

    def _dt(self, epoch):
        return datetime.fromtimestamp(epoch, self.tz)

    def hour(self, epoch):                          # "3 PM"
        d = self._dt(epoch)
        return f"{(d.hour % 12) or 12}{AMPM_SPACE}{'AM' if d.hour < 12 else 'PM'}"

    def clock(self, epoch):                         # "3:05 PM"
        d = self._dt(epoch)
        return f"{(d.hour % 12) or 12}:{d.minute:02d}{AMPM_SPACE}{'AM' if d.hour < 12 else 'PM'}"

    def dow(self, epoch):                           # "Wed"
        return self._dt(epoch).strftime("%a")

    def dow_hour(self, epoch):                      # "Wed 3 PM"
        return f"{self.dow(epoch)} {self.hour(epoch)}"

    def date(self, epoch):                          # "Dec 8"
        d = self._dt(epoch)
        return f"{d.strftime('%b')} {d.day}"


# --- markup, as the page's h() builds it ------------------------------------------------------------------

def h(tag, attrs=None, *kids):
    """An element: attributes in order (None/False left out; "text" is its text, first), then the children (strings
    are text). Like the page's h(), so the browser serializes both the same."""
    out = [f"<{tag}"]
    text = None
    for k, v in (attrs or {}).items():
        if v is None or v is False:
            continue
        if k == "text":
            text = v
        else:
            out.append(f' {k}="{html.escape(str(v), quote=True)}"')
    out.append(">")
    if text is not None:
        out.append(html.escape(str(text), quote=False))
    for kid in kids:
        if kid is None:
            continue
        out.append(kid if isinstance(kid, Markup) else html.escape(str(kid), quote=False))
    out.append(f"</{tag}>")
    return Markup("".join(out))


class Markup(str):
    """Markup already built (not to be escaped again)."""


# --- the sections -----------------------------------------------------------------------------------------

def trim(d, now):
    """The page's trim(): what is already past when it is drawn."""
    hour = math.floor(now / 3600) * 3600
    return {**d, "hourly": [x for x in d.get("hourly") or () if x["t"] >= hour],
            "daily": [x for x in d.get("daily") or () if x["end"] > now],
            "notable": [x for x in d.get("notable") or () if x["end"] > now]}


def when_text(item, now, f):
    if item.get("kind") == "swing":
        return f"{f.dow(item['start'])}, {f.date(item['start'])}"
    a = "Now" if item["start"] <= now else f.dow_hour(item["start"])
    same = f.dow(item["start"]) == f.dow(item["end"] - 1) and f.date(item["start"]) == f.date(item["end"] - 1)
    b = f.hour(item["end"]) if same else f.dow_hour(item["end"])
    return f"{a} – {b}"


def _stat(k, v, s):
    return h("div", {"class": "stat"}, h("div", {"class": "k", "text": k}), v,
             h("div", {"class": "s", "text": s}) if s else None)


def _stats(n, today, air, f):
    val = lambda t: h("div", {"class": "v", "text": t})
    out = []
    wind, gust = n.get("wind"), n.get("gust")
    out.append(_stat("Wind", val("—" if wind is None else f"{num(wind)} mph{(' ' + n['compass']) if n.get('compass') else ''}"),
                     f"Gusts to {num(gust)} mph" if gust is not None and gust > (wind or 0) + 1 else "No gusts to speak of"))
    rh, dew = n.get("rh"), n.get("dew")
    out.append(_stat("Humidity", val("—" if rh is None else f"{num(rh)}%"), "" if dew is None else f"Dew point {num(dew)}°F"))
    sky = n.get("sky")
    out.append(_stat("Cloud cover", val("—" if sky is None else f"{num(sky)}%"), None))
    vis = n.get("vis")
    out.append(_stat("Visibility", val("—" if vis is None else f"{'10+' if vis >= 10 else num(vis, 2 if vis < 1 else 1)} mi"), None))
    snow = n.get("snow")
    out.append(_stat("Precipitation", val(f"{n.get('condition')}" if n.get("ptype") else "None"),
                     f"{inches(n.get('precip'))}/hr{f', {num(snow, 1)} in snow/hr' if snow is not None and snow > 0 else ''}"
                     if n.get("ptype") else ""))
    if air:
        for name, key in (("PM2.5", "pm25"), ("Ozone", "ozone")):
            a = air.get(key)
            if a:
                out.append(_stat(name, h("div", {"class": "v"}, h("span", {"class": "aqi", "text": f"{num(a['aqi'])}",
                                                                          "style": f"background:{aqi_color(a['aqi'])};color:{aqi_text(a['aqi'])}"})),
                                 a.get("category")))
    if today and today.get("sunrise"):
        out.append(_stat("Sunrise", val(f.clock(today["sunrise"])), f"Sunset {f.clock(today['sunset'])}" if today.get("sunset") else ""))
    return out


def render_hero(d, f):
    n = d.get("now")
    today = (d.get("daily") or [None])[0]
    if not n:
        return h("div", {"class": "now"}, h("div", {"class": "cond", "text": "Current conditions aren't available"}),
                 h("div", {"class": "feels", "text": "The forecast data on hand doesn't reach the present moment; it may be updating."}))
    temp, feels = n.get("temp"), n.get("feels")
    sentence = [f"{n.get('condition') or 'Conditions unknown'} now{f', {num(temp)}°F' if temp is not None else ''}"
                f"{f' (feels like {num(feels)}°F)' if feels is not None and abs(feels - (temp or 0)) >= 3 else ''}."]
    if today and today.get("high") is not None:
        cond = today.get("condition")
        sentence.append(f"Today: {cond.lower() + ', ' if cond else ''}high {num(today['high'])}°F, low {num(today.get('low'))}°F.")
    nxt = next((x for x in d.get("notable") or () if x["end"] > n["time"]), None)
    if nxt:
        sentence.append(f"Next: {nxt['title'].lower()}, {when_text(nxt, n['time'], f)}.")
    hilo = f"High {num(today['high'])}°F · Low {num(today.get('low'))}°F" if today and today.get("high") is not None else ""
    return Markup(
        h("div", {"class": "now"},
          h("div", {"class": "row"}, h("div", {"class": "icon", "aria-hidden": "true", "text": ICONS.get(n.get("icon")) or "🌡️"}),
            h("div", {"class": "temp", "id": "temp", "text": num(temp)}, h("small", {"text": "°F"}))),
          h("div", {"class": "cond", "id": "cond", "text": n.get("condition") or "—"}),
          h("div", {"class": "feels", "text": "" if feels is None else f"Feels like {num(feels)}°F"}),
          h("div", {"class": "hilo", "text": hilo}),
          h("div", {"class": "summary", "id": "summary", "text": " ".join(sentence)}))
        + h("div", {"class": "stats"}, *_stats(n, today, d.get("air"), f)))


def render_notable(d, f):
    now = d["now"]["time"] if d.get("now") else d["meta"]["generated"]
    items = d.get("notable") or []
    if not items:
        return h("div", {"class": "card calm", "text": CALM})
    return Markup("".join(
        h("div", {"class": f"card note {n['severity']}", "data-kind": n["kind"]},
          h("div", {"class": "ico", "aria-hidden": "true", "text": NOTE_ICONS.get(n["kind"]) or "ℹ️"}),
          h("div", {"class": "t"}, n["title"], h("span", {"class": "lvl", "text": LEVELS.get(n["severity"])})),
          h("div", {"class": "when", "text": when_text(n, now, f)}),
          h("div", {"class": "d", "text": n["detail"]}))
        for n in items))


def render_daily(d, f):
    days = d.get("daily") or []
    highs = [x["high"] for x in days if x.get("high") is not None]
    lows = [x["low"] for x in days if x.get("low") is not None]
    g_min = min(lows) if lows else math.inf
    g_max = max(highs) if highs else -math.inf
    span = (g_max - g_min) or 1
    out = []
    for i, x in enumerate(days):
        mid = x["start"] + 12 * 3600
        snow, precip = x.get("snow") or 0, x.get("precip") or 0
        liquid = f" · {inches(x.get('precip'))} liquid" if precip > 0.004 else ""
        if snow > 0.05:
            rain = f"{num(x.get('snow'), 1)} in snow{liquid}"
        else:
            rain = f"{inches(x.get('precip'))} rain" if precip > 0.004 else "Dry"
        low, high = x.get("low"), x.get("high")
        lo0, hi0 = low if low is not None else 0, high if high is not None else 0      # (as JavaScript reads null)
        fill_left = 0 if low is None else ((low - g_min) / span) * 100
        fill_width = 0 if low is None else max(((hi0 - low) / span) * 100, 3)
        style = (f"left:{js_num_str(fill_left)}%;width:{js_num_str(fill_width)}%;background:linear-gradient(90deg,"
                 f"{ramp((lo0 - g_min) / span)},{ramp((hi0 - g_min) / span)})")
        partial = i > 0 and (x.get("partial_start") or x.get("partial_end"))
        wind_max, gust_max = x.get("wind_max"), x.get("gust_max")
        wind = "" if wind_max is None else (f"Wind {num(wind_max)} mph{(' ' + x['compass']) if x.get('compass') else ''}"
                                            f"{f', gusts {num(gust_max)}' if gust_max is not None and gust_max > wind_max + 1 else ''}")
        sun = (h("div", {"class": "sun", "text": f"☀ {f.clock(x['sunrise'])} – {f.clock(x['sunset']) if x.get('sunset') else '—'}"})
               if x.get("sunrise") else None)
        panel_id = f"hrs-{x['date']}"
        row = h("div", {"class": f"day{' partial' if partial else ''}", "data-date": x["date"], "role": "button",
                        "tabindex": "0", "aria-expanded": "false", "aria-controls": panel_id},
                h("div", {}, h("div", {"class": "dn", "text": "Today" if i == 0 else f.dow(mid)}),
                  h("div", {"class": "dd", "text": f.date(mid)})),
                h("div", {"class": "cd"}, h("span", {"class": "ic", "aria-hidden": "true", "text": ICONS.get(x.get("icon")) or ""}),
                  h("span", {"text": x.get("condition") or "—"})),
                h("div", {"class": "rng"}, h("span", {"class": "lo", "text": "—" if low is None else f"{num(low)}°"}),
                  h("div", {"class": "track", "aria-hidden": "true"}, h("div", {"class": "fill", "style": style})),
                  h("span", {"class": "hi", "text": "—" if high is None else f"{num(high)}°"})),
                h("div", {"class": "pp", "text": rain}),
                h("div", {"class": "ww"}, wind, sun))
        panel = h("div", {"class": "hours", "id": panel_id}, h("div", {"class": "inner"}))
        out.append(h("div", {"class": "dayItem"}, row, panel))
    return Markup("".join(out))


def air_hidden(d):
    """The air section's `hidden`, as renderAir() sets it."""
    return not (d.get("air") and any(x.get("aqi") is not None for x in d.get("hourly") or ()))


def render(d, zone, now):
    """{"hero", "notable", "daily"} markup and "air_hidden", for outlook data `d` (with its "now" and "air" filled
    in) as the page would draw it at `now` in `zone`."""
    d = trim(d, now)
    f = Times(zone)
    return {"hero": render_hero(d, f), "notable": render_notable(d, f), "daily": render_daily(d, f),
            "air_hidden": air_hidden(d)}
