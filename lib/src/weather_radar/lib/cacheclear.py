"""Clearing the COMPUTED caches (the admin page's "Clear cache" button).

What it clears is only what the server can rebuild from data it already has:
  * "locations": the hot location pages (lib/locationstore.py)
  * "series":    the point series behind the graph, forecast and location pages (lib/seriescache.py)
  * "bundles":   the map's precomputed animation frames (lib/bundlestore.py)
The background builder rebuilds the watched ones on its next pass; anything else is rebuilt when next asked for.

What it never touches: the downloaded forecast files and their decoded frames (replacing those means downloading
every forecast again), the hot-cache watch list, access tokens and logs.

Like every write to the caches, this runs in the cache-writer process (cachewriter.clear_caches); a caller only
runs it inline when the writer can't be reached.
"""

import logging
import os
import shutil

logger = logging.getLogger(__name__)

KINDS = ("locations", "series", "bundles")


def _root(kind):
    if kind == "locations":
        from . import locationstore
        return locationstore.LOCATION_ROOT
    if kind == "series":
        from . import seriescache
        return seriescache.SERIES_ROOT
    if kind == "bundles":
        from . import bundlestore
        return bundlestore.BUNDLE_ROOT
    raise ValueError(kind)


def clear(kinds=KINDS):
    """Remove everything inside each kind's directory (the directory itself stays). Returns {kind: entries
    removed}; an unknown kind is refused (ValueError) before anything is removed."""
    kinds = list(kinds)
    for kind in kinds:
        if kind not in KINDS:
            raise ValueError(f"unknown cache: {kind}")
    out = {}
    for kind in kinds:
        root = _root(kind)
        removed = 0
        try:
            names = os.listdir(root)
        except OSError:
            names = []
        for name in names:
            path = os.path.join(root, name)
            try:
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path)
                else:
                    os.unlink(path)
                removed += 1
            except OSError:
                logger.warning("cache clear: could not remove %s", path, exc_info=True)
        out[kind] = removed
    logger.warning("cache cleared: %s", out)
    return out


def clear_through_writer(kinds=KINDS):
    """clear() in the cache-writer process (inline when it can't be reached)."""
    from . import cachewriter
    try:
        return cachewriter.clear_caches(list(kinds))
    except cachewriter.WriterUnavailable:
        return clear(kinds)
