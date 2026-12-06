"""The sun: elevation, day or night, sunrise and sunset. Checked against published almanac times."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from weather_radar.lib import sun

SEATTLE = (47.6062, -122.3321, "America/Los_Angeles")
SYDNEY = (-33.8688, 151.2093, "Australia/Sydney")
TROMSO = (69.65, 18.96, "Europe/Oslo")
NEW_YORK = (40.7128, -74.0060, "America/New_York")


def _day(place, y, m, d):
    lat, lon, tz = place
    z = ZoneInfo(tz)
    a, b = datetime(y, m, d, tzinfo=z), datetime(y, m, d + 1, tzinfo=z)
    rise, sets = sun.sun_times(lat, lon, a.timestamp(), b.timestamp())
    local = lambda t: None if t is None else datetime.fromtimestamp(t, z)
    return local(rise), local(sets)


def _minutes(when):
    return when.hour * 60 + when.minute + when.second / 60


@pytest.mark.parametrize("place, date, rise, sets", [
    (SEATTLE, (2024, 6, 20), (5, 11), (21, 10)),        # the summer solstice
    (SEATTLE, (2024, 12, 21), (7, 55), (16, 19)),       # the winter solstice
    (SYDNEY, (2024, 12, 21), (5, 41), (20, 5)),         # the southern hemisphere, a different time zone
    (NEW_YORK, (2024, 3, 20), (6, 58), (19, 7)),        # the equinox (a 12 h 9 min day)
])
def test_sunrise_and_sunset_match_the_almanac_to_three_minutes(place, date, rise, sets):
    got_rise, got_sets = _day(place, *date)
    assert abs(_minutes(got_rise) - (rise[0] * 60 + rise[1])) <= 3, got_rise
    assert abs(_minutes(got_sets) - (sets[0] * 60 + sets[1])) <= 3, got_sets


def test_the_sun_does_not_set_in_the_midnight_sun_or_rise_in_the_polar_night():
    assert _day(TROMSO, 2024, 6, 21) == (None, None)
    assert _day(TROMSO, 2024, 12, 21) == (None, None)
    assert sun.is_day(TROMSO[0], TROMSO[1], datetime(2024, 6, 21, 0, 0, tzinfo=ZoneInfo("Europe/Oslo")).timestamp())
    assert not sun.is_day(TROMSO[0], TROMSO[1], datetime(2024, 12, 21, 12, 0, tzinfo=ZoneInfo("Europe/Oslo")).timestamp())


def test_it_is_day_between_sunrise_and_sunset_and_night_either_side():
    z = ZoneInfo(SEATTLE[2])
    at = lambda h, m=0: datetime(2024, 6, 20, h, m, tzinfo=z).timestamp()
    is_day = lambda t: sun.is_day(SEATTLE[0], SEATTLE[1], t)
    assert not is_day(at(5, 0)) and is_day(at(5, 20))        # sunrise is 5:11
    assert is_day(at(21, 0)) and not is_day(at(21, 20))      # sunset is 21:10
    assert is_day(at(13)) and not is_day(at(2)) and not is_day(at(23, 30))


def test_the_sun_is_highest_at_solar_noon_and_lower_in_winter():
    z = ZoneInfo(SEATTLE[2])
    noon = lambda y, m, d: max(sun.elevation(SEATTLE[0], SEATTLE[1], datetime(y, m, d, h, mi, tzinfo=z).timestamp())
                               for h in range(11, 15) for mi in range(0, 60, 10))
    summer, winter = noon(2024, 6, 20), noon(2024, 12, 21)
    assert summer == pytest.approx(66.0, abs=0.7)             # 90 - 47.6 + 23.44
    assert winter == pytest.approx(19.0, abs=0.7)             # 90 - 47.6 - 23.44
    assert sun.elevation(0.0, 0.0, datetime(2024, 3, 20, 12, 0, tzinfo=ZoneInfo("UTC")).timestamp()) > 85


def test_a_span_that_starts_after_sunrise_has_only_the_sunset_in_it():
    z = ZoneInfo(SEATTLE[2])
    noon = datetime(2024, 6, 20, 12, 0, tzinfo=z).timestamp()
    rise, sets = sun.sun_times(SEATTLE[0], SEATTLE[1], noon, noon + 12 * 3600)
    assert rise is None and sets is not None
