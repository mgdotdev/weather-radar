"""Where the sun is: whether it is up at a place and time, and when it rises and sets.

The location page needs this to say "Clear" or "Sunny" (the sky is the same; the word depends on whether it
is light), to show sunrise and sunset, and to pick a day or night icon. It is the NOAA general solar position
algorithm (the one behind NOAA's own sunrise calculator), accurate to well under a minute at the latitudes the
forecast covers; nothing is downloaded.
"""

import math

# The sun's centre is this far below the horizon at the moment its upper edge touches it (the sun's radius,
# 16', plus atmospheric refraction, 34'): the conventional definition of sunrise and sunset.
HORIZON_DEG = -0.833


def _centuries(epoch):
    """Julian centuries since J2000 for a Unix time (seconds)."""
    return (epoch / 86400.0 + 2440587.5 - 2451545.0) / 36525.0


def elevation(lat, lon, epoch):
    """The sun's height above the horizon, in degrees (negative: below it), at a Unix time in seconds."""
    t = _centuries(epoch)
    mean_long = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360.0
    mean_anom = 357.52911 + t * (35999.05029 - 0.0001537 * t)
    eccent = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    m = math.radians(mean_anom)
    centre = (math.sin(m) * (1.914602 - t * (0.004817 + 0.000014 * t))
              + math.sin(2 * m) * (0.019993 - 0.000101 * t) + math.sin(3 * m) * 0.000289)
    omega = 125.04 - 1934.136 * t
    apparent_long = mean_long + centre - 0.00569 - 0.00478 * math.sin(math.radians(omega))
    obliq = (23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0
             + 0.00256 * math.cos(math.radians(omega)))
    decl = math.asin(math.sin(math.radians(obliq)) * math.sin(math.radians(apparent_long)))
    y = math.tan(math.radians(obliq) / 2.0) ** 2
    ml = math.radians(mean_long)
    eq_time = 4.0 * math.degrees(                       # minutes the sundial runs ahead of the clock
        y * math.sin(2 * ml) - 2 * eccent * math.sin(m) + 4 * eccent * y * math.sin(m) * math.cos(2 * ml)
        - 0.5 * y * y * math.sin(4 * ml) - 1.25 * eccent * eccent * math.sin(2 * m))
    solar_minutes = ((epoch % 86400.0) / 60.0 + eq_time + 4.0 * lon) % 1440.0
    hour_angle = math.radians(solar_minutes / 4.0 - 180.0)
    la = math.radians(lat)
    cos_zenith = math.sin(la) * math.sin(decl) + math.cos(la) * math.cos(decl) * math.cos(hour_angle)
    return 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos_zenith))))


def is_day(lat, lon, epoch):
    """True while the sun is above the horizon."""
    return elevation(lat, lon, epoch) > HORIZON_DEG


def sun_times(lat, lon, start, end, step=300):
    """(sunrise, sunset) as Unix times, for the first of each between `start` and `end`; either is None when
    the sun doesn't cross the horizon that way in the span (the polar day and the polar night, or a span that
    begins after sunrise)."""
    rise = sets = None
    prev_t = start
    prev_up = elevation(lat, lon, start) > HORIZON_DEG
    t = start
    while t < end and (rise is None or sets is None):
        t = min(t + step, end)
        up = elevation(lat, lon, t) > HORIZON_DEG
        if up != prev_up:
            lo, hi = prev_t, t                           # the crossing is in here: narrow it to a second
            while hi - lo > 1.0:
                mid = (lo + hi) / 2.0
                if (elevation(lat, lon, mid) > HORIZON_DEG) == prev_up:
                    lo = mid
                else:
                    hi = mid
            when = (lo + hi) / 2.0
            if up and rise is None:
                rise = when
            elif not up and sets is None:
                sets = when
        prev_t, prev_up = t, up
    return rise, sets
