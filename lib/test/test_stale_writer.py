"""A cache writer left over from older code must be detected and replaced, never trusted.

The launcher reuses a writer that is already listening (so a reload or restart doesn't
fight over the port). A leftover from before an upgrade lacks newer operations; workers
then fail with an opaque RemoteError on every call. These tests run real processes,
including a fake "old" writer that only knows the original operations.
"""
import logging
import multiprocessing
import os
import socket
import time

import pytest

from weather_radar.lib import cachewriter as cw, hotcache

MAP = "http://x/map/models/temperature/?lat=48.1&lon=-116.2&width=80&height=60&dt=3600"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _old_writer(port, ready):
    """What a writer from before the hot cache moved in looked like: no watch/unwatch/
    list_watched and no fingerprint. (Module level, so a forked child can run it.)"""
    from multiprocessing.managers import BaseManager

    class Old(BaseManager):
        pass
    w = cw._Writer()
    for op in ("ensure_binary", "ensure_binary_many", "write_bundle_layer", "write_series_cache"):
        Old.register(op, callable=getattr(w, op))
    server = Old(address=("127.0.0.1", port), authkey=cw.CACHE_WRITER_AUTHKEY).get_server()
    ready.set()
    server.serve_forever()


def _start(target, *args):
    ready = multiprocessing.Event()
    proc = multiprocessing.Process(target=target, args=(*args, ready), daemon=True)
    proc.start()
    assert ready.wait(10), "process never became ready"
    time.sleep(0.2)
    return proc


def _port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.3):
            return True
    except OSError:
        return False


@pytest.fixture
def port(monkeypatch, tmp_path):
    p = _free_port()
    monkeypatch.setattr(cw, "CACHE_WRITER_PORT", p)
    monkeypatch.setattr(cw, "_client", None)
    monkeypatch.setattr(cw, "_client_failed", False)
    monkeypatch.setattr(hotcache, "WATCHLIST_PATH", str(tmp_path / "w.json"))
    return p


def _stop(proc):
    if proc is not None and proc.is_alive():
        proc.terminate()
    if proc is not None:
        proc.join(5)


class TestFingerprint:
    def test_it_is_stable_and_follows_the_source(self, monkeypatch, tmp_path):
        (tmp_path / "a.py").write_text("one")
        (tmp_path / "b.py").write_text("two")
        monkeypatch.setattr(cw, "__file__", str(tmp_path / "cachewriter.py"))
        monkeypatch.setattr(cw, "_FINGERPRINT_FILES", ("a.py", "b.py"))
        first = cw.source_fingerprint()
        assert cw.source_fingerprint() == first
        (tmp_path / "b.py").write_text("three")
        assert cw.source_fingerprint() != first

    def test_the_real_files_are_all_found(self):
        here = os.path.dirname(cw.__file__)
        assert all(os.path.isfile(os.path.join(here, n)) for n in cw._FINGERPRINT_FILES)

    def test_a_running_writer_reports_the_code_it_started_with(self, port):
        proc = _start(cw.run_writer)
        try:
            assert cw.writer_fingerprint() == cw.source_fingerprint()
        finally:
            _stop(proc)


class TestStopWriter:
    def test_asks_a_running_writer_to_exit_and_frees_the_port(self, port):
        proc = _start(cw.run_writer)
        assert _port_open(port)
        cw.stop_writer()
        proc.join(10)
        assert not proc.is_alive() and not _port_open(port)

    def test_stopping_nothing_is_an_error_not_a_hang(self, port):
        with pytest.raises(Exception):
            cw.stop_writer()


class TestAnOldWriter:
    def test_a_missing_operation_is_a_clear_error_not_a_remote_traceback(self, port):
        proc = _start(_old_writer, port)
        try:
            with pytest.raises(cw.WriterOutdated) as e:
                cw.list_watched()
            assert "restart" in str(e.value) and "list_watched" in str(e.value)
            with pytest.raises(cw.WriterOutdated):
                cw.writer_fingerprint()
        finally:
            _stop(proc)

    def test_it_is_a_writer_unavailable_so_existing_fallbacks_apply(self):
        assert issubclass(cw.WriterOutdated, cw.WriterUnavailable)

    def test_the_hot_cache_reports_it_as_unavailable(self, port):
        proc = _start(_old_writer, port)
        try:
            with pytest.raises(hotcache.HotCacheUnavailable) as e:
                hotcache.list_watched()
            assert isinstance(e.value.__cause__, cw.WriterOutdated)       # the reason is kept
            with pytest.raises(hotcache.HotCacheUnavailable):
                hotcache.watch(MAP)
        finally:
            _stop(proc)

    def test_the_operations_it_does_have_still_work(self, port, tmp_path):
        proc = _start(_old_writer, port)
        try:
            # reaches the old writer and gets ITS answer (it refuses a path outside its bundle root)
            assert cw.write_bundle_layer(str(tmp_path / "elsewhere"), b"", 1.0, []) == "error"
        finally:
            _stop(proc)


class TestLauncherReplacesAStaleWriter:
    @pytest.fixture
    def launcher(self, monkeypatch, tmp_path):
        pytest.importorskip("fastapi")
        pytest.importorskip("uvicorn")
        import weather_radar.server.__main__ as launcher
        monkeypatch.setattr(launcher, "_LEADER_LOCK_PATH", str(tmp_path / "leader.lock"))
        monkeypatch.setattr(launcher, "_leader_lock_fd", None)
        monkeypatch.setattr(launcher, "_cache_writer_proc", None)
        yield launcher
        _stop(launcher._cache_writer_proc)

    def test_a_stale_writer_is_stopped_and_a_current_one_started(self, port, launcher):
        stale = _start(_old_writer, port)
        assert launcher._start_background_processes() is True
        stale.join(10)
        assert not stale.is_alive()                                     # the old process is gone
        assert launcher._cache_writer_proc is not None and launcher._cache_writer_proc.is_alive()
        assert cw.writer_fingerprint() == cw.source_fingerprint()       # and the new one runs this code
        assert hotcache.watch(MAP) == {"ok": True}                      # the operation that was failing now works
        assert hotcache.list_watched() == {"urls": [hotcache.normalize_watch_url(MAP)], "all_models": []}

    def test_a_current_writer_is_reused_not_restarted(self, port, launcher):
        current = _start(cw.run_writer)
        try:
            assert launcher._start_background_processes() is True
            assert current.is_alive()                                    # untouched
            assert launcher._cache_writer_proc is None                   # nothing new was spawned
        finally:
            _stop(current)

    def test_with_no_writer_one_is_started(self, port, launcher):
        assert launcher._start_background_processes() is True
        assert launcher._cache_writer_proc.is_alive()
        assert cw.writer_fingerprint() == cw.source_fingerprint()

    def test_a_writer_that_will_not_stop_is_kept_not_fatal(self, port, launcher, monkeypatch):
        stale = _start(_old_writer, port)
        try:
            monkeypatch.setattr(cw, "stop_writer", lambda: (_ for _ in ()).throw(OSError("nope")))
            assert launcher._start_background_processes() is True        # degraded, but the server still starts
            assert stale.is_alive() and launcher._cache_writer_proc is None
        finally:
            _stop(stale)


class TestBuilderOutage:
    def test_one_warning_per_outage_not_a_traceback_every_pass(self, monkeypatch, caplog):
        pytest.importorskip("fastapi")
        import weather_radar.server.bundle as b
        monkeypatch.setattr(b, "_hotcache_down", set())
        state = {"up": False}

        def listing():
            if not state["up"]:
                raise hotcache.HotCacheUnavailable()
            return {"urls": []}
        monkeypatch.setattr(hotcache, "list_watched", listing)
        with caplog.at_level(logging.WARNING, logger=b.logger.name):
            b._build_pass(); b._build_pass(); b._build_pass()
            assert sum("hot cache" in r.getMessage() for r in caplog.records) == 1
            assert not any(r.exc_info for r in caplog.records)           # no traceback spam
            state["up"] = True
            b._build_pass()                                              # recovered
            state["up"] = False
            b._build_pass()                                              # a NEW outage is reported again
            assert sum("hot cache" in r.getMessage() for r in caplog.records) == 2
