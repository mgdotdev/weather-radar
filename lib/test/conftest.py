"""Shared pytest fixtures."""
import os
import sys

import pytest

# The browser tests import their helpers (fixture_harness, each other) as siblings.
# Make that work whatever directory pytest is started from, not just lib/test.
sys.path.insert(0, os.path.dirname(__file__))


@pytest.fixture(autouse=True)
def _clear_aqi_fit_memo():
    """aqi.fit_area / fit_area_dense memoize by (cycle, area); tests build many
    fake grids, so start each one with an empty memo."""
    from weather_radar.lib import aqi
    aqi._FIT_CACHE.clear()
    aqi._FIT_KEY_LOCKS.clear()
    yield


@pytest.fixture(autouse=True)
def _no_ecmwf_network(monkeypatch):
    """Tests never reach ECMWF: the IFS source's downloads answer "unreachable" unless a test stubs them, and its
    cycle and record caches start empty."""
    from weather_radar.lib import ifs
    monkeypatch.setattr(ifs, "_http_fetch", lambda url, rng=None, timeout=60: ("error", None))
    ifs._CYCLE_CACHE.update(resolved=None, at=0.0, ttl=None, failed_at=None)
    ifs._INDEX_CACHE.clear()
    ifs._GRID_CACHE.clear()
    ifs._PARAM_CACHE.clear()
    ifs._EXTENSION.clear()
    yield


@pytest.fixture(autouse=True)
def _own_settings_file(tmp_path, monkeypatch):
    """Each test starts with no saved app settings (lib/settings.py), in a file of its own."""
    from weather_radar.lib import settings
    monkeypatch.setattr(settings, "PATH", str(tmp_path / "weather-radar-settings.json"))
    settings._cache.update(key=None, values={})
    yield


@pytest.fixture(autouse=True)
def _no_internet(monkeypatch):
    """Tests never reach the internet (NOAA's buckets, ECMWF, Nominatim): a connection anywhere but this machine
    fails at once, as an unreachable network does. A test that forgot to stub a fetch otherwise really downloaded
    (e.g. the builder pass checking NBM's data version) and hung whenever the bucket was slow. Connections to this
    machine (the cache writer a test starts, a local test server) are untouched."""
    import socket
    real = socket.socket.connect

    def connect(self, address):
        host = address[0] if isinstance(address, tuple) else None
        if host is not None and host not in ("127.0.0.1", "::1", "localhost") and not str(host).startswith("127."):
            raise OSError(101, "network access is disabled in tests: %s" % (host,))
        return real(self, address)
    monkeypatch.setattr(socket.socket, "connect", connect)
    yield


@pytest.fixture(autouse=True)
def _fresh_nbm_plan_caches():
    """NBM's per-run lookups (accumulation tilings, extensions, same-hour references) start empty in each test."""
    from weather_radar.lib import nbm
    for name in ("_ACCUM_PLANS", "_ACCUM_FAILED", "_EXTENSION", "_SAME_HOUR"):
        getattr(nbm, name).clear()
    yield
