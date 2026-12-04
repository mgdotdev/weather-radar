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

logger = logging.getLogger(__name__)

SUFFIX = ".f32"
MAGIC = b"WRG1"
HEADER = 32                      # magic, epoch (int64), cell count (int64), source size (int64), padding
MIN_CELLS = 100_000              # smaller grids (tests, regional fixtures) just stay in memory
STORE = os.environ.get("WR_DECODED_STORE", "1") != "0"        # 0: keep the frames in memory instead (as float32)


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
        logger.warning("decoded frame not stored for %s; keeping it in memory", dec, exc_info=True)
    return arr


def _save_here(dec, data):
    """The in-process write, under the same rules as the writer's (see cachewriter.store_decoded)."""
    from . import cachewriter
    return cachewriter.store_decoded(dec, data)
