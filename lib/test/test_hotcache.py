"""Tests for the hot-cache watch list (lib/hotcache.py).

The list is the set of app URLs the background builder keeps built. These exercise
the in-process list directly (normalization, validation, persistence), plus one
real manager/client round trip so the process boundary the server uses is covered.
"""

import json
import os
import socket
import threading

import pytest

from weather_radar.lib import hotcache

MAP = "http://x/map/models/temperature/?lat=48.1&lon=-116.2&width=449.6&height=397.1&dt=300"
GRAPH = "http://x/graph/?models=%7B%7D&lat=47.7&lon=-116.7"


@pytest.fixture
def wl(monkeypatch, tmp_path):
    monkeypatch.setattr(hotcache, "WATCHLIST_PATH", str(tmp_path / "watch.json"))
    return hotcache.WatchList()


def _urls(wl):
    return json.loads(wl.list_watched())["urls"]


class TestNormalize:
    def test_token_is_stripped_and_everything_else_kept_in_order(self):
        out = hotcache.normalize_watch_url(MAP + "&token=SECRET&pins=1%2C2")
        assert "SECRET" not in out and "token" not in out
        assert out.endswith("&pins=1%2C2") and out.index("lat=") < out.index("pins=")

    def test_urls_differing_only_by_token_are_the_same_url(self):
        a = hotcache.normalize_watch_url(MAP + "&token=aaa")
        b = hotcache.normalize_watch_url(MAP + "&token=bbb")
        assert a == b == hotcache.normalize_watch_url(MAP)

    def test_blank_values_and_fragments_survive(self):
        out = hotcache.normalize_watch_url(MAP + "&title=&token=t#frag")
        assert "title=" in out and out.endswith("#frag")


class TestWatchList:
    def test_watch_lists_the_url(self, wl):
        assert json.loads(wl.watch(MAP)) == {"ok": True}
        assert _urls(wl) == [hotcache.normalize_watch_url(MAP)]

    def test_watching_twice_keeps_one_entry_even_with_different_tokens(self, wl):
        wl.watch(MAP + "&token=a"); wl.watch(MAP + "&token=b"); wl.watch(MAP)
        assert _urls(wl) == [hotcache.normalize_watch_url(MAP)]

    def test_map_and_graph_urls_are_both_accepted_and_listed_sorted(self, wl):
        wl.watch(MAP); wl.watch(GRAPH)
        assert _urls(wl) == sorted([hotcache.normalize_watch_url(MAP), hotcache.normalize_watch_url(GRAPH)])

    @pytest.mark.parametrize("bad", [
        "http://x/map/models/temperature/?width=1&height=2",        # no lat/lon
        "http://x/map/models/temperature/?lat=48.1",                # no lon
        "http://x/map/models/temperature/?lat=abc&lon=-116",        # not a number
        "http://x/map/models/temperature/?lat=&lon=",               # blank
        "not a url at all",
    ])
    def test_a_url_that_says_nothing_about_where_is_refused_and_not_stored(self, wl, bad):
        res = json.loads(wl.watch(bad))
        assert res["ok"] is False and "lat/lon" in res["error"]
        assert _urls(wl) == []

    def test_unwatch(self, wl):
        wl.watch(MAP); wl.watch(GRAPH)
        assert json.loads(wl.unwatch(MAP + "&token=x")) == {"ok": True}          # a token doesn't make it a different url
        assert _urls(wl) == [hotcache.normalize_watch_url(GRAPH)]
        assert json.loads(wl.unwatch(MAP)) == {"ok": False}                       # already gone
        assert json.loads(wl.unwatch("http://x/never-watched")) == {"ok": False}

    def test_the_listing_has_only_the_urls(self, wl):
        wl.watch(MAP)
        assert set(json.loads(wl.list_watched())) == {"urls"}                     # (no NOAA paths / schedule any more)

    def test_concurrent_watchers_do_not_lose_urls(self, wl):
        urls = [f"http://x/map/models/temperature/?lat={40 + i / 10}&lon=-100" for i in range(40)]
        threads = [threading.Thread(target=wl.watch, args=(u,)) for u in urls]
        [t.start() for t in threads]; [t.join() for t in threads]
        assert len(_urls(wl)) == 40


class TestPersistence:
    def test_the_list_survives_a_restart(self, wl, monkeypatch):
        wl.watch(MAP); wl.watch(GRAPH)
        fresh = hotcache.WatchList()
        assert _urls(fresh) == []
        fresh.load_persisted()
        assert _urls(fresh) == _urls(wl)

    def test_the_file_never_holds_a_token(self, wl):
        wl.watch(MAP + "&token=TOPSECRET")
        text = open(hotcache.WATCHLIST_PATH).read()
        assert "TOPSECRET" not in text and "token" not in text
        assert json.loads(text) == [hotcache.normalize_watch_url(MAP)]

    def test_unwatching_is_persisted_too(self, wl):
        wl.watch(MAP); wl.watch(GRAPH); wl.unwatch(MAP)
        assert json.load(open(hotcache.WATCHLIST_PATH)) == [hotcache.normalize_watch_url(GRAPH)]

    @pytest.mark.parametrize("content", [None, "", "{not json", "42", '{"a": 1}'])
    def test_a_missing_or_corrupt_file_starts_an_empty_list(self, wl, content):
        if content is not None:
            open(hotcache.WATCHLIST_PATH, "w").write(content)
        fresh = hotcache.WatchList()
        fresh.load_persisted()                                                    # must not raise
        assert _urls(fresh) == []

    def test_a_stored_url_that_is_no_longer_valid_is_skipped_not_fatal(self, wl):
        open(hotcache.WATCHLIST_PATH, "w").write(json.dumps([MAP, "http://x/nope", GRAPH]))
        fresh = hotcache.WatchList()
        fresh.load_persisted()
        assert _urls(fresh) == sorted([hotcache.normalize_watch_url(MAP), hotcache.normalize_watch_url(GRAPH)])

    def test_an_unwritable_path_does_not_break_watching(self, monkeypatch, tmp_path):
        monkeypatch.setattr(hotcache, "WATCHLIST_PATH", str(tmp_path / "no" / "such" / "dir" / "w.json"))
        w = hotcache.WatchList()
        assert json.loads(w.watch(MAP))["ok"] is True and len(_urls(w)) == 1


class TestThroughTheCacheWriter:
    """The real thing the server does: the cache-writer process holds the list, workers are clients."""

    @staticmethod
    def _start(monkeypatch):
        import multiprocessing
        from weather_radar.lib import cachewriter as cw
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        monkeypatch.setattr(cw, "CACHE_WRITER_PORT", port)
        monkeypatch.setattr(cw, "_client", None)
        monkeypatch.setattr(cw, "_client_failed", False)
        ready = multiprocessing.Event()
        proc = multiprocessing.Process(target=cw.run_writer, args=(ready,), daemon=True)
        proc.start()
        assert ready.wait(10), "writer never became ready"
        return proc

    @pytest.fixture
    def writer(self, monkeypatch, tmp_path):
        monkeypatch.setattr(hotcache, "WATCHLIST_PATH", str(tmp_path / "w.json"))
        proc = self._start(monkeypatch)
        yield proc
        proc.terminate(); proc.join(5)

    def test_watch_list_unwatch_over_the_writer(self, writer):
        assert hotcache.watch(MAP + "&token=zzz") == {"ok": True}
        assert hotcache.list_watched() == {"urls": [hotcache.normalize_watch_url(MAP)]}
        assert hotcache.watch("http://x/map/models/t/?width=1")["ok"] is False
        assert hotcache.unwatch(MAP) == {"ok": True}
        assert hotcache.list_watched() == {"urls": []}

    def test_the_list_survives_a_restart_of_the_writer(self, monkeypatch, tmp_path):
        monkeypatch.setattr(hotcache, "WATCHLIST_PATH", str(tmp_path / "w.json"))
        first = self._start(monkeypatch)
        try:
            hotcache.watch(MAP); hotcache.watch(GRAPH)
        finally:
            first.terminate(); first.join(5)
        second = self._start(monkeypatch)                                      # a NEW writer process, new port
        try:
            assert hotcache.list_watched() == {"urls": sorted([hotcache.normalize_watch_url(MAP), hotcache.normalize_watch_url(GRAPH)])}
        finally:
            second.terminate(); second.join(5)

    def test_the_writer_alone_owns_the_file(self, writer, tmp_path):
        hotcache.watch(MAP)
        assert json.load(open(tmp_path / "w.json")) == [hotcache.normalize_watch_url(MAP)]

    def test_an_unreachable_writer_is_a_clear_error(self, monkeypatch):
        from weather_radar.lib import cachewriter as cw
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            dead = sock.getsockname()[1]
        monkeypatch.setattr(cw, "CACHE_WRITER_PORT", dead)
        monkeypatch.setattr(cw, "_client", None)
        monkeypatch.setattr(cw, "_client_failed", False)
        with pytest.raises(hotcache.HotCacheUnavailable):
            hotcache.list_watched()
        with pytest.raises(hotcache.HotCacheUnavailable):                      # and it doesn't retry-block each time
            hotcache.watch(MAP)

    def test_there_is_no_separate_hot_cache_process_any_more(self):
        for gone in ("run_watchlist", "SCHED_PORT", "SCHED_HOST", "SCHED_AUTHKEY", "_get_client"):
            assert not hasattr(hotcache, gone), gone
        launcher = os.path.join(os.path.dirname(__file__), "..", "..", "server", "src", "weather_radar", "server", "__main__.py")
        src = open(launcher, encoding="utf-8").read()                   # (read, not imported: it needs uvicorn)
        assert "hotcache" not in src and "_hotcache_proc" not in src
