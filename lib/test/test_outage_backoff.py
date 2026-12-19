"""While NOAA can't be reached, the cycle lookups back off and the cycle in use stays in use.

Without this, every caller (each request, the builder, the location "now" loop asking 12 sources' data versions
every 30 s) started its own round of probes, each retried, and the cycle already in use was dropped: the data
version fell to 0 and the caches stopped recognizing their own data."""
import threading
import time

import pytest

from weather_radar.lib import aqi, nbm


@pytest.fixture
def down(monkeypatch):
    """NBM's bucket unreachable; counts the probes."""
    probes = []

    def unreachable(day, cc):
        probes.append((day, cc))
        return False
    monkeypatch.setattr(nbm, "_CYCLE_CACHE", {"resolved": None, "at": 0.0, "ttl": None, "failed_at": None})
    monkeypatch.setattr(nbm, "_cycle_available", unreachable)
    return probes


def test_the_cycle_in_use_is_kept_and_not_looked_up_again_for_a_while(down, monkeypatch):
    nbm._CYCLE_CACHE.update(resolved=("20261208", "06"), at=time.time() - 10_000)      # (due for a recheck)
    assert nbm.latest_cycle() == ("20261208", "06")
    n = len(down)
    assert n > 0
    for _ in range(50):
        assert nbm.latest_cycle() == ("20261208", "06")
    assert len(down) == n                                                               # no more probes
    nbm._CYCLE_CACHE["failed_at"] -= nbm._FAIL_RECHECK_SECONDS + 1                     # a minute on: one more try
    nbm.latest_cycle()
    assert len(down) == 2 * n


def test_with_no_cycle_yet_it_is_none_without_a_probe_per_call(down):
    assert nbm.latest_cycle() is None
    n = len(down)
    assert all(nbm.latest_cycle() is None for _ in range(20)) and len(down) == n


def test_once_reachable_again_it_moves_on(down, monkeypatch):
    nbm._CYCLE_CACHE.update(resolved=("20261208", "06"), at=time.time() - 10_000)
    nbm.latest_cycle()
    nbm._CYCLE_CACHE["failed_at"] -= nbm._FAIL_RECHECK_SECONDS + 1
    monkeypatch.setattr(nbm, "_cycle_available", lambda day, cc: True)
    monkeypatch.setattr(nbm, "_published_hours", lambda day, cc, fresh=False: list(nbm._DEFAULT_HOURS))
    monkeypatch.setattr(nbm, "_HOURS_CACHE", {})
    got = nbm.latest_cycle()
    assert got != ("20261208", "06") and nbm._CYCLE_CACHE["failed_at"] is None


def test_callers_arriving_during_a_lookup_keep_the_cycle_in_use(monkeypatch):
    monkeypatch.setattr(nbm, "_CYCLE_CACHE", {"resolved": ("20261208", "06"), "at": 0.0, "ttl": None, "failed_at": None})
    started, release, probes = threading.Event(), threading.Event(), []

    def slow(day, cc):
        probes.append(1)
        started.set()
        release.wait(5)
        return False
    monkeypatch.setattr(nbm, "_cycle_available", slow)
    t = threading.Thread(target=nbm.latest_cycle)
    t.start()
    assert started.wait(5)
    n = len(probes)
    assert [nbm.latest_cycle() for _ in range(10)] == [("20261208", "06")] * 10        # (no waiting, no probing)
    assert len(probes) == n
    release.set()
    t.join(5)


def test_a_failed_bucket_listing_is_not_retried_on_every_call(monkeypatch):
    calls = []
    monkeypatch.setattr(nbm, "_HOURS_CACHE", {("20261208", "06"): (0.0, [1, 2, 3])})
    monkeypatch.setattr(nbm, "_HOURS_FAILED", {})
    monkeypatch.setattr(nbm, "_list_published_hours", lambda day, cc: calls.append(1) or None)
    assert all(nbm._published_hours("20261208", "06") == [1, 2, 3] for _ in range(20))
    assert len(calls) == 1


def test_naqfc_cycle_probes_back_off_too(monkeypatch):
    calls = []
    monkeypatch.setattr(aqi, "_PROBE_FAILED", {"at": None})
    monkeypatch.setattr(aqi, "_probe_latest_cycle", lambda: calls.append(1) or None)
    assert all(aqi._latest_cycle() is None for _ in range(20)) and len(calls) == 1
    aqi._PROBE_FAILED["at"] -= aqi._FAIL_RECHECK_SECONDS + 1
    monkeypatch.setattr(aqi, "_probe_latest_cycle", lambda: calls.append(1) or ("20261208", "06"))
    assert aqi._latest_cycle() == ("20261208", "06") and aqi._PROBE_FAILED["at"] is None


def test_an_unreachable_bucket_stops_the_probe_at_once(monkeypatch):
    """Every hour is a run now: probing each of them (two days' worth) after the bucket has already failed would
    take minutes of retries. The first unreachable answer ends the lookup, and the cycle in use stays."""
    monkeypatch.setattr(nbm, "_CYCLE_CACHE", {"resolved": ("20261208", "06"), "at": 0.0, "ttl": None, "failed_at": None})
    calls = []
    monkeypatch.setattr(nbm, "_cycle_available", lambda day, cc: calls.append((day, cc)) or None)
    assert nbm.latest_cycle() == ("20261208", "06")
    assert len(calls) == 1


def test_the_real_check_tells_unreachable_from_missing(monkeypatch):
    monkeypatch.setattr(nbm, "_http_fetch", lambda url, rng=None, timeout=60: ("error", None))
    assert nbm._cycle_available("20261208", "06") is None
    monkeypatch.setattr(nbm, "_http_fetch", lambda url, rng=None, timeout=60: ("missing", None))
    assert nbm._cycle_available("20261208", "06") is False
    monkeypatch.setattr(nbm, "_http_fetch", lambda url, rng=None, timeout=60: ("ok", b"1:0:"))
    assert nbm._cycle_available("20261208", "06") is True
