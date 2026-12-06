"""Decoded frames and the open-file limit.

Each memory-mapped decoded frame holds a file descriptor while it lives, and a worker maps thousands. Past the
soft limit (1024 by default) every file open in the process fails, which once took the whole server down: GRIB
parses, downloads and the cache-writer connection all failed with "Too many open files". These tests run in a
child process with a deliberately low limit, so the test runner's own limit is left alone.
"""
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("numpy")
resource = pytest.importorskip("resource")


def _run(code, soft=None, hard=None, env=None):
    """Run `code` in a fresh interpreter (optionally under an open-file limit set BEFORE anything is imported)."""
    import os
    pre = ""
    if soft is not None:
        pre = f"import resource; resource.setrlimit(resource.RLIMIT_NOFILE, ({soft}, {hard if hard else soft}))\n"
    src = os.path.join(os.path.dirname(__file__), "..", "src")
    e = {**os.environ, "PYTHONPATH": os.path.abspath(src), **(env or {})}
    r = subprocess.run([sys.executable, "-c", pre + textwrap.dedent(code)], capture_output=True, text=True,
                       timeout=120, env=e)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout.strip().splitlines()


def test_a_mapped_frame_holds_a_descriptor_for_as_long_as_it_lives():
    """(Why the limit matters at all: if this ever stops being true, the rest of this file is moot.)"""
    out = _run("""
        import os, tempfile, numpy as np
        from weather_radar.lib import decoded
        d = tempfile.mkdtemp()
        fds = lambda: len(os.listdir("/proc/self/fd"))
        before = fds()
        frames = []
        for i in range(20):
            p = f"{d}/f{i}.f32"
            open(p, "wb").write(decoded.blob(1000 + i, np.full(decoded.MIN_CELLS, i, np.float32)))
            frames.append(decoded.open_frame(p)[1])
        print(fds() - before)
        del frames
        import gc; gc.collect()
        print(fds() - before)
    """)
    assert out == ["20", "0"]


def test_importing_the_module_raises_the_soft_limit_up_to_the_hard_one():
    out = _run("""
        import resource
        from weather_radar.lib import decoded
        print(resource.getrlimit(resource.RLIMIT_NOFILE)[0], decoded._OPEN_FILE_LIMIT)
    """, soft=256, hard=8000)
    assert out == ["8000 8000"]


def test_it_never_lowers_a_limit_already_higher_and_respects_the_wanted_ceiling():
    out = _run("""
        import resource
        from weather_radar.lib import decoded
        print(resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    """, soft=9000, hard=9000, env={"WR_OPEN_FILES": "2000"})
    assert out == ["9000"]
    out = _run("""
        import resource
        from weather_radar.lib import decoded
        print(resource.getrlimit(resource.RLIMIT_NOFILE)[0])
    """, soft=256, hard=50000, env={"WR_OPEN_FILES": "3000"})
    assert out == ["3000"]


def test_a_low_hard_limit_is_reported():
    lines = _run("""
        import logging, sys
        logging.basicConfig(stream=sys.stdout, level=logging.WARNING, format="%(message)s")
        from weather_radar.lib import decoded
    """, soft=300, hard=300)
    assert any("open-file limit is only 300" in line for line in lines), lines


def test_many_frames_under_a_low_limit_are_read_into_memory_and_the_process_keeps_opening_files():
    """The failure that took the server down, reproduced: 400 frames under a 300-file limit. Mapping them all
    would exhaust the descriptors (and then every open fails); instead the frames past the headroom are read into
    memory, every value is right, and the process can still open files afterwards."""
    out = _run("""
        import os, tempfile, numpy as np
        from weather_radar.lib import decoded
        d = tempfile.mkdtemp()
        frames = []
        for i in range(400):
            p = f"{d}/f{i}.f32"
            with open(p, "wb") as f:
                f.write(decoded.blob(1000 + i, np.full(decoded.MIN_CELLS, i, np.float32)))
            hit = decoded.open_frame(p)
            assert hit is not None, i
            frames.append(hit)
        assert all(e == 1000 + i and a[0] == i and a[-1] == i for i, (e, a) in enumerate(frames))
        mapped = sum(isinstance(a, np.memmap) for _, a in frames)
        with open(os.path.join(d, "still-works"), "w") as f:          # the process can still open files
            f.write("ok")
        print(mapped, len(os.listdir("/proc/self/fd")))
    """, soft=300, hard=300)
    mapped, in_use = (int(x) for x in out[-1].split())
    assert 0 < mapped < 400                     # mapped while there was room, read into memory after
    assert in_use <= 300 * decoded_headroom() + 5


def decoded_headroom():
    from weather_radar.lib import decoded
    return decoded.FD_HEADROOM


def test_keep_returns_the_values_in_memory_without_storing_when_descriptors_are_short(monkeypatch, tmp_path):
    import numpy as np
    from weather_radar.lib import decoded, cachewriter
    monkeypatch.setattr(decoded, "STORE", True)
    monkeypatch.setattr(decoded, "room_to_map", lambda: False)
    asked = []
    monkeypatch.setattr(cachewriter, "write_decoded_grid", lambda *a: asked.append(a) or "ok")
    vals = np.arange(decoded.MIN_CELLS, dtype=np.float64)
    got = decoded.keep(str(tmp_path / "x.f32"), 1000, vals)
    assert not isinstance(got, np.memmap) and got.dtype == np.float32 and got[123] == 123
    assert asked == []                           # (not written either: it would only be read back into memory)
