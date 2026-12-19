"""End-to-end tests for the single cache-writer process (cachewriter.py).

The writer runs in a real child process (fork) and is exercised through the public
client helpers, verifying:
  * binary (GRIB range) downloads are written atomically, de-duplicated and fanned out;
  * bundle layers and point-series files are stored by the writer, only under their roots;
  * the client reports WriterUnavailable when the writer can't be reached.

A fake `requests` module is installed so no real network calls are made. These run on
Linux (fork start method), which matches the container.
"""

import os
import sys
import json
import time
import types
import socket
import tempfile
import importlib.util
import multiprocessing

import pytest


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def cwbin(monkeypatch):
    """Like `cw`, but with a fake requests whose session supports the BINARY
    fetch path (stream=, headers=, Range, context-manager response with
    iter_content). Records each GET so a test can assert concurrency/headers.
    Yields (module, state) where state['gets'] lists (url, headers)."""
    cache_dir = tempfile.mkdtemp()
    monkeypatch.setenv("CACHE_DIR", cache_dir)
    port = _free_port()
    monkeypatch.setenv("CACHE_WRITER_PORT", str(port))

    fake_requests = types.ModuleType("requests")
    fake_exceptions = types.ModuleType("requests.exceptions")
    class ConnectionError(Exception): ...
    class Timeout(Exception): ...
    fake_exceptions.ConnectionError = ConnectionError
    fake_exceptions.Timeout = Timeout
    fake_requests.exceptions = fake_exceptions

    class FakeBinResp:
        def __init__(self, url, headers):
            # Honor Range by echoing a 206; body is a tiny GRIB-magic payload
            # whose bytes vary by Range so distinct records differ.
            self._rng = (headers or {}).get("Range", "")
            self.status_code = 206 if self._rng else 200
            self.ok = True
            self.headers = {}  # no Expires (NBM-style)
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def iter_content(self, chunk_size=1):
            yield b"GRIB" + self._rng.encode() + b"\x00payload"
    class FakeBinSession:
        def __init__(self): self.headers = {}
        def get(self, url, timeout=None, stream=None, headers=None):
            return FakeBinResp(url, headers)
    fake_requests.session = lambda: FakeBinSession()
    monkeypatch.setitem(sys.modules, "requests", fake_requests)

    here = os.path.dirname(__file__)
    src = os.path.abspath(os.path.join(
        here, "..", "src", "weather_radar", "lib", "cachewriter.py"))
    spec = importlib.util.spec_from_file_location("cachewriter_bin_under_test", src)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "cachewriter_bin_under_test", mod)
    spec.loader.exec_module(mod)

    ready = multiprocessing.Event()
    proc = multiprocessing.Process(target=mod.run_writer, args=(ready,), daemon=True)
    proc.start()
    assert ready.wait(timeout=10), "writer process never became ready"
    try:
        yield mod
    finally:
        proc.terminate()
        proc.join(timeout=5)


class TestEnsureBinary:
    def test_single_range_fetch_writes_grib(self, cwbin):
        d = os.environ["CACHE_DIR"]
        path = os.path.join(d, "rec.f001.grib2")
        ok = cwbin.ensure_binary(
            "https://example/blend.grib2", path, force=True,
            rng="0-99", headers={"User-Agent": "x"}, stamp_expires=False)
        assert ok is True
        assert os.path.isfile(path)
        with open(path, "rb") as f:
            assert f.read(4) == b"GRIB"

    def test_many_fetches_all_records(self, cwbin):
        d = os.environ["CACHE_DIR"]
        specs = [{
            "url": "https://example/blend.grib2",
            "path": os.path.join(d, f"rec.f{i:03d}.grib2"),
            "force": True, "rng": f"{i*10}-{i*10+9}",
            "headers": {"User-Agent": "x"}, "stamp_expires": False,
        } for i in range(1, 8)]
        oks = cwbin.ensure_binary_many(specs)
        assert oks == [True] * len(specs)
        for s in specs:
            assert os.path.isfile(s["path"])
            with open(s["path"], "rb") as f:
                head = f.read()
            assert head.startswith(b"GRIB")
            # Each record's body encodes its Range, so distinct ranges -> distinct files.
            assert s["rng"].encode() in head

    def test_no_leftover_tmp(self, cwbin):
        d = os.environ["CACHE_DIR"]
        cwbin.ensure_binary_many([{
            "url": "https://example/blend.grib2",
            "path": os.path.join(d, f"r{i}.grib2"),
            "force": True, "rng": f"{i}-{i+5}", "stamp_expires": False,
        } for i in range(4)])
        leftover = []
        for root, _dirs, files in os.walk(d):
            leftover += [f for f in files if f.endswith(".tmp")]
        assert leftover == []


# --- bundle layers + series files, through the REAL package module -------------------------

@pytest.fixture
def writer(monkeypatch, tmp_path):
    """A real writer process (the package's own cachewriter) with the bundle and series
    roots pointed at a temp dir. Yields (cachewriter module, tmp_path)."""
    from weather_radar.lib import cachewriter as cw, bundlestore, seriescache
    monkeypatch.setattr(cw, "CACHE_WRITER_PORT", _free_port())
    monkeypatch.setattr(cw, "_client", None)
    monkeypatch.setattr(cw, "_client_failed", False)
    monkeypatch.setattr(bundlestore, "BUNDLE_ROOT", str(tmp_path / "bundles"))
    monkeypatch.setattr(seriescache, "SERIES_ROOT", str(tmp_path / "series"))
    ready = multiprocessing.Event()
    proc = multiprocessing.Process(target=cw.run_writer, args=(ready,), daemon=True)
    proc.start()
    assert ready.wait(timeout=10), "writer process never became ready"
    try:
        yield cw, tmp_path
    finally:
        proc.terminate()
        proc.join(timeout=5)


def _layer(token=700.0, epochs=(1000, 1060, 1120)):
    from weather_radar.lib import bundlestore, framing
    scale, offset = framing.choose_scale("degF")
    meta = {"uom": "degF", "coords": [[-116.0, 48.0], [-115.9, 48.0]], "enc": "i16", "scale": scale,
            "offset": offset, "sentinel": framing.SENTINEL, "meta": {"source_mtime": token}}
    items = [(e, framing.encode_frame(e, [50.0, 51.0], scale, offset)) for e in epochs]
    return bundlestore.pack_layer(meta, items)          # (bytes, epochs)


class TestWriterStores:
    def test_a_bundle_layer_is_written_by_the_writer(self, writer):
        from weather_radar.lib import bundlestore
        cw, tmp = writer
        d = str(tmp / "bundles" / "abc123")
        data, epochs = _layer()
        assert cw.write_bundle_layer(d, data, 700.0, epochs) == "ok"
        assert [m["meta"]["source_mtime"] for _, _, m in bundlestore.layers(d)] == [700.0]
        assert cw.write_bundle_layer(d, data, 700.0, epochs) == "dup"          # same data again is recognised

    def test_a_bundle_outside_the_bundle_root_is_refused(self, writer):
        cw, tmp = writer
        data, epochs = _layer()
        evil = str(tmp / "elsewhere" / "abc")
        assert cw.write_bundle_layer(evil, data, 700.0, epochs) == "error"
        assert not os.path.exists(evil)

    def test_a_series_file_is_written_by_the_writer_and_read_back(self, writer):
        from weather_radar.lib import seriescache as sc
        cw, tmp = writer
        path = sc.path_for("observation", "temperature", 47.7, -116.7, 450)
        data = {"type": "FeatureCollection", "features": [{"v": 1}]}
        assert cw.write_series_cache(path, sc.pack(data, 100.0), 100.0) == "ok"
        assert sc.read(path)["data"] == data and sc.get(path, 100.0) == data

    def test_a_series_file_outside_the_series_root_is_refused(self, writer):
        from weather_radar.lib import seriescache as sc
        cw, tmp = writer
        evil = str(tmp / "elsewhere" / "s.json")
        assert cw.write_series_cache(evil, sc.pack({"features": []}, 1.0), 1.0) == "error"
        assert not os.path.exists(evil)

    def test_the_removed_json_operations_are_gone(self):
        from weather_radar.lib import cachewriter as cw
        for name in ("ensure", "ensure_stream", "not_fresh", "is_fresh", "NOAA_BASE_URL"):
            assert not hasattr(cw, name), name


class TestWriterUnavailable:
    def test_clients_raise_a_clear_error_when_no_writer_is_listening(self, monkeypatch):
        from weather_radar.lib import cachewriter as cw
        monkeypatch.setattr(cw, "CACHE_WRITER_PORT", _free_port())            # nothing listens here
        monkeypatch.setattr(cw, "_client", None)
        monkeypatch.setattr(cw, "_client_failed", False)
        with pytest.raises(cw.WriterUnavailable):
            cw.ensure_binary("https://example/x", "/tmp/never", force=True)
        with pytest.raises(cw.WriterUnavailable):                              # remembered: no repeated blocking connects
            cw.write_bundle_layer("/tmp/never", b"", 1.0, [])


class TestWriterReconnects:
    """A worker that once couldn't reach the writer (it asked while the writer was still starting, or the writer
    restarted) must reach it again once it's back: a failure is remembered only briefly, and a dead connection is
    replaced. (It used to be remembered for the life of the worker, so that worker's hot-cache page showed an empty
    watch list until a refresh happened to land on another worker.)"""

    def _start(self, cw):
        ready = multiprocessing.Event()
        proc = multiprocessing.Process(target=cw.run_writer, args=(ready,), daemon=True)
        proc.start()
        assert ready.wait(timeout=10), "writer process never became ready"
        return proc

    def _stop(self, proc):
        proc.terminate()
        proc.join(timeout=5)

    @pytest.fixture
    def cw(self, monkeypatch, tmp_path):
        from weather_radar.lib import cachewriter as cw, hotcache
        monkeypatch.setattr(cw, "CACHE_WRITER_PORT", _free_port())
        monkeypatch.setattr(cw, "_client", None)
        monkeypatch.setattr(cw, "_client_failed", False)
        monkeypatch.setattr(cw, "CONNECT_RETRY_SECONDS", 0.2)
        monkeypatch.setattr(hotcache, "WATCHLIST_PATH", str(tmp_path / "watch.json"))
        return cw

    def test_a_writer_that_starts_late_is_reached(self, cw):
        import time
        with pytest.raises(cw.WriterUnavailable):
            cw.list_watched()                                   # (no writer yet)
        with pytest.raises(cw.WriterUnavailable):
            cw.list_watched()                                   # (within the retry window: not tried again)
        proc = self._start(cw)
        try:
            time.sleep(0.3)
            assert cw.list_watched() == {"urls": [], "all_models": []}
        finally:
            self._stop(proc)

    def test_a_restarted_writer_is_reached(self, cw, tmp_path):
        import time
        proc = self._start(cw)
        try:
            assert cw.watch("http://h/map/models/temperature/?lat=47&lon=-116")["ok"] is True
            assert len(cw.list_watched()["urls"]) == 1
        finally:
            self._stop(proc)
        proc = self._start(cw)                                  # (same port; it reloads the persisted list)
        try:
            from weather_radar.lib import hotcache
            assert len(cw.list_watched()["urls"]) == 1          # (the dead connection is replaced)
        finally:
            self._stop(proc)
        with pytest.raises(cw.WriterUnavailable):
            cw.list_watched()                                   # (gone: unavailable, not a stray EOFError)
