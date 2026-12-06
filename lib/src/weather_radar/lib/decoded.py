"""Decoded forecast frames, kept in files that every worker memory-maps.

A decoded CONUS NBM frame is 3.7M cells (30 MB as float64) and an NAQFC frame 1.5M (12 MB); a forecast is
72-108 frames per element, the wind layer reads four NBM elements, and NowCast reads two NAQFC cycles. Held in
each worker's memory that is gigabytes per element per worker, and the container was killed for it. Instead each
frame is decoded once and its values are kept as float32 in a small file (the values, and the 9999 fill, are exact
enough); every worker memory-maps those files, so only the pages actually read (an area's few cells) are
resident, shared between workers and reclaimable by the OS. The cache-writer process makes the files (like every
other cache file), or, with no writer to talk to (a script, a test), the caller does.

The format is a 32-byte header (magic, valid-time epoch, cell count, size of the source file or 0) followed by
the raw float32 values. Who may use a file is up to the caller: `open_frame` can require the file to be newer than
its source (NBM re-fetches a record), or to have been made from a source of this size and this valid time (NAQFC
keeps one GRIB per cycle and only touches its mtime to extend freshness).

Callers: lib/nbm.py, lib/aqi.py. The writer's side is cachewriter.write_decoded_grid.
"""
import logging
import os
import struct
import time

logger = logging.getLogger(__name__)

SUFFIX = ".f32"
MAGIC = b"WRG1"
HEADER = 32                      # magic, epoch (int64), cell count (int64), source size (int64), padding
MIN_CELLS = 100_000              # smaller grids (tests, regional fixtures) just stay in memory
STORE = os.environ.get("WR_DECODED_STORE", "1") != "0"        # 0: keep the frames in memory instead (as float32)

# OPEN FILES. Every mapped frame holds a file descriptor for as long as it lives (CPython's mmap keeps its own copy
# of the descriptor; Python 3.13's trackfd=False would drop it, the image runs 3.12). A worker holding the grids it
# serves maps a few thousand frames: about 108 per NBM element (the wind alone is four elements) and 72 per NAQFC
# pollutant and cycle. That is over the usual 1024 soft limit, and past it EVERYTHING that opens a file fails
# (GRIB parses, downloads, the cache-writer connection), which is what took the server down. So: the soft limit is
# raised to the hard one (no privileges needed; docker-compose.yml asks for a high hard limit), and if descriptors
# still run low a frame is read into memory instead of being mapped, so the server gets slower and larger but keeps
# working.
WANT_OPEN_FILES = int(os.environ.get("WR_OPEN_FILES", "65536"))
FD_HEADROOM = 0.8                # map only while fewer than this share of the soft limit is in use


def raise_open_file_limit(want=None):
    """Raise this process's soft open-file limit toward `want` (at most the hard limit). Returns the soft limit
    now in force, or None where it can't be read. Never lowers it."""
    want = WANT_OPEN_FILES if want is None else want
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = want if hard == resource.RLIM_INFINITY else min(want, hard)
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            soft = target
        if soft != resource.RLIM_INFINITY and soft < 4096:
            logger.warning("open-file limit is only %s (hard limit %s): memory-mapped forecast frames need more; "
                           "raise it (docker-compose.yml: ulimits.nofile)", soft, hard)
        return None if soft == resource.RLIM_INFINITY else soft
    except (ImportError, ValueError, OSError):
        return None


def _open_files():
    """How many descriptors this process has open, or None where that can't be told."""
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return None


def room_to_map():
    """True while mapping one more frame leaves the process well inside its open-file limit."""
    try:
        import resource
        soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    except (ImportError, ValueError, OSError):
        return True
    if soft == resource.RLIM_INFINITY:
        return True
    used = _open_files()
    return used is None or used < soft * FD_HEADROOM


_OPEN_FILE_LIMIT = raise_open_file_limit()


_WARN_EVERY = 60.0               # seconds between reports that frames are not being stored
_warned_at = None
_skipped = 0


def _warn_not_stored(dec):
    """Say that frames are not being stored (with the traceback), at most once a minute. A cause that hits every
    frame of a cycle (a cache writer left running from older code, a read-only disk) would otherwise print its
    traceback once per frame: hundreds of times for one problem. Call from inside an `except`."""
    global _warned_at, _skipped
    now = time.monotonic()
    if _warned_at is None or now - _warned_at >= _WARN_EVERY:
        more = f"; {_skipped} more frames since the last report" if _skipped else ""
        logger.warning("decoded frames are not being stored, so they are kept in memory (first: %s%s)", dec, more,
                       exc_info=True)
        _warned_at, _skipped = now, 0
    else:
        _skipped += 1


_low_warned_at = None


def _warn_low_on_files(dec):
    """Say (at most once a minute) that frames are being read into memory for want of file descriptors."""
    global _low_warned_at
    now = time.monotonic()
    if _low_warned_at is None or now - _low_warned_at >= _WARN_EVERY:
        logger.warning("running low on open files (%s in use, limit %s): reading decoded frames into memory "
                       "instead of mapping them (first: %s)", _open_files(), _OPEN_FILE_LIMIT, dec)
        _low_warned_at = now


def blob(epoch, arr, source_size=0):
    """The bytes of a decoded file for the float32 array `arr` valid at `epoch`."""
    return (MAGIC + struct.pack("<qqq", int(epoch), int(arr.size), int(source_size))
            + b"\0" * (HEADER - 28) + arr.tobytes())


def open_frame(dec, newer_than=None, source_size=None, epoch=None):
    """(epoch, read-only float32 memmap) from the decoded file `dec`, or None if there isn't a usable one: it is
    missing or truncated, or it fails a check the caller asked for: it is older than the file `newer_than`
    (that was fetched again since), or it was made from a source of another size, or for another valid time."""
    import numpy as np
    try:
        st = os.stat(dec)
        if newer_than is not None and st.st_mtime < os.stat(newer_than).st_mtime:
            return None
        with open(dec, "rb") as f:
            head = f.read(HEADER)
        if len(head) < HEADER or head[:4] != MAGIC:
            return None
        e, n, size = struct.unpack("<qqq", head[4:28])
        if n <= 0 or st.st_size != HEADER + 4 * n:
            return None
        if source_size is not None and size != source_size:
            return None
        if epoch is not None and e != int(epoch):
            return None
        if not room_to_map():                          # few descriptors left: read it, don't map it
            _warn_low_on_files(dec)
            vals = np.fromfile(dec, dtype=np.float32, count=n, offset=HEADER)
            return (int(e), vals) if vals.size == n else None
        return int(e), np.memmap(dec, dtype=np.float32, mode="r", offset=HEADER, shape=(n,))
    except (OSError, ValueError, struct.error):
        return None


def save(path, data):
    """Write one decoded file atomically (what the writer process does). Returns "ok"."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return "ok"


def keep(dec, epoch, vals, source_size=0, newer_than=None):
    """The frame's values as a memory-mapped float32 array backed by the decoded file `dec` (made by the
    writer process); the plain float32 array if that can't be done or the store is switched off. Small or
    non-flat grids are returned untouched."""
    import numpy as np
    from . import cachewriter
    flat = np.asarray(vals)
    if flat.ndim != 1 or flat.size < MIN_CELLS:
        return vals
    arr = flat.astype(np.float32, copy=False)
    if not STORE:
        return arr
    if not room_to_map():                              # (it would come back read into memory anyway)
        _warn_low_on_files(dec)
        return arr
    try:
        data = blob(epoch, arr, source_size)
        try:
            status = cachewriter.write_decoded_grid(dec, data)
        except cachewriter.WriterUnavailable:
            status = _save_here(dec, data)                   # no server (a script, a test): write it here
        if status == "ok":
            hit = open_frame(dec, newer_than=newer_than, source_size=source_size or None, epoch=epoch)
            if hit is not None and hit[1].size == arr.size:
                return hit[1]
    except Exception:
        _warn_not_stored(dec)
    return arr


def _save_here(dec, data):
    """The in-process write, under the same rules as the writer's (see cachewriter.store_decoded)."""
    from . import cachewriter
    return cachewriter.store_decoded(dec, data)
