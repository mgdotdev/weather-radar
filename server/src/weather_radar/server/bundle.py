"""Precomputed frame bundles.

A *bundle* holds animation frames that were already computed for one (area,
model), so a request for them is a disk read instead of a spline fit. It is
layered and append-only (see weather_radar.lib.bundlestore): a bundle is a
directory of immutable layer files, each holding only the frames that did not
exist when it was written.

    request 1, dt=30 min  -> layer 1: t=0, 30, 60, ...
    request 2, dt=10 min  -> layer 2: t=10, 20, 40, ...      (only what was missing)
    request 3, dt=5  min  -> layer 3: t=5, 15, 25, 35, ...
    request 4, dt=5  min  -> 0 from layer 1, 5 from layer 3, 10 from layer 2, ...

Identity
--------
``dt`` is NOT part of a bundle's identity. The key is (model, kind, lat, lon,
width, height) — so changing the time step never misses the bundle, it only
means some frames might not be stored yet.

Who writes layers
-----------------
* The background builder builds the FIRST layer for each watched URL, at that
  URL's own dt, and rebuilds it when the source data changes.
* A request that had to compute frames live saves just those frames as a new
  layer, so the next request for them is a read. (Only when at least
  MIN_LAYER_FRAMES were computed, and never beyond MAX_LAYERS layers.)
All writes go through the cache-writer process (cachewriter.write_bundle_layer);
a worker writes inline only if the writer is unreachable.

Freshness
---------
Every layer is stamped with a data-version token (``meta.source_mtime``): the
forecast-cycle id for NBM and AQI. Layers of different tokens are never mixed — the
store replaces an older generation when a newer one is written, and the reader
only serves one generation (see bundlestore.usable_layers).
"""

import os
import json
import hashlib
import logging
import threading
import time
from datetime import datetime
from urllib.parse import urlparse, urlunparse, parse_qs

from weather_radar.lib import framing
from weather_radar.lib import bundlestore

logger = logging.getLogger(__name__)

CACHE_ROOT = os.environ.get("CACHE_DIR", "/tmp")
BUNDLE_DIR = os.path.join(CACHE_ROOT, "weather-radar-bundles")

# Cap frames per layer (mirrors the series endpoint's 5000 guard) so a
# pathological window/dt can't produce an unbounded file.
MAX_FRAMES = 5000


def _bundle_key(model, lat, lon, width, height, kind, source=None):
    """Stable directory name for a bundle. Rounded coords so trivially-different
    centers (float noise) map to one bundle; kind is included since it changes
    the ensemble. dt is deliberately NOT included (see module docstring). `source` (a forecast source name; None
    is the default one) is part of the key for every source but the NBM (whose keys are as they were before
    sources existed), and not for air quality, which is the same under every source."""
    from weather_radar.lib import source as forecast_sources
    src = forecast_sources.get(source)
    sig = f"{model}|{kind}|{round(lat, 6)}|{round(lon, 6)}|{round(width, 1)}|{round(height, 1)}"
    cv = src.content_version(str(model))
    if cv > 1:                                   # (see nbm.CONTENT_VERSIONS; unlisted models keep their keys)
        sig += f"|c{cv}"
    if kind != "aqi" and src.cache_tag:
        sig += f"|s:{src.cache_tag}"
    return hashlib.sha256(sig.encode()).hexdigest()[:16]


def _bundle_dir(model, lat, lon, width, height, kind, source=None):
    """On-disk directory holding the bundle's layer files."""
    return os.path.join(BUNDLE_DIR, _bundle_key(model, lat, lon, width, height, kind, source))


# --- Data-version tokens ----------------------------------------------------

def _source_token(model, kind, source=None):
    """The CURRENT data-version token for (model, kind) in forecast source `source` (None: the default one),
    cheap enough for a request path (no data resolution), or None if it can't be determined. Same
    scale as the token a layer is stamped with, so equality means "built from the
    data we have now"."""
    try:
        if kind == "aqi":
            from weather_radar.lib import aqi
            return aqi.disk_cycle_token(model) or None
        from weather_radar.lib import source as forecast_sources
        return forecast_sources.get(source).cycle_token(model) or None
    except Exception:
        pass
    return None


def _aqi_token_in_use(pollutant):
    """Token of the NAQFC cycle this process just loaded — read right after a
    fit to label the frames that fit produced."""
    try:
        from weather_radar.lib import aqi
        return aqi.cycle_token_in_use(pollutant) or None
    except Exception:
        return None


# --- Encoding + storing a layer ---------------------------------------------

def _store_layer(dirpath, data, token, epochs):
    """Append a layer through the cache-writer (the single writer of cache
    files); fall back to writing inline only when the writer is unreachable.
    Returns the store's status string."""
    try:
        from weather_radar.lib import cachewriter
        return cachewriter.write_bundle_layer(dirpath, data, token, epochs)
    except Exception:
        return bundlestore.save_layer(dirpath, data, token, epochs)


def _meta_object(header, scale, offset):
    meta_obj = dict(header)
    meta_obj.setdefault("type", "range")
    meta_obj["enc"] = framing.ENC_I16
    meta_obj["scale"] = scale
    meta_obj["offset"] = offset
    meta_obj["sentinel"] = framing.SENTINEL
    return meta_obj


def _write_bundle(dirpath, header, frame_iter):
    """Encode `frame_iter` ({"time", "vals"} dicts aligned to header["coords"],
    None for a missing point) into one layer and append it to the bundle at
    `dirpath`. `header` must contain `uom`, `coords` and meta.source_mtime.
    Returns the number of frames in the layer (0 if there were none)."""
    uom = header.get("uom", "")
    scale, offset = framing.choose_scale(uom)
    items = [(int(rec["time"]),
              framing.encode_frame(rec["time"], rec["vals"], scale, offset))
             for rec in frame_iter]
    if not items:
        return 0
    data, epochs = bundlestore.pack_layer(_meta_object(header, scale, offset), items)
    token = (header.get("meta") or {}).get("source_mtime")
    status = _store_layer(dirpath, data, token, epochs)
    if status not in ("ok", "dup"):
        logger.warning("bundle layer not stored (%s): %s", status, dirpath)
    return len(epochs)


def save_request_layer(model, lat, lon, width, height, kind, uom, coords,
                       items, token, rng=None, source=None):
    """Persist frames a request had to compute live as a new layer, in the
    background (the response has already been streamed).

    `items` is [(epoch, payload)] with payload = framing.encode_frame(...) — the
    SAME bytes that were streamed, so a later read returns them unchanged.
    `token` is the data-version of the data they were computed from, read right
    after the fit. Skipped when the token is unknown, when too
    few frames were computed to be worth a file, or on any error."""
    if token is None or len(items) < bundlestore.MIN_LAYER_FRAMES:
        return False
    if _missing_hours(model, kind, source):
        return False
    try:
        scale, offset = framing.choose_scale(uom)
        header = {
            "uom": uom, "coords": coords,
            "meta": {"model": model, "kind": kind, "lat": lat, "lon": lon,
                     "width": width, "height": height,
                     "source_mtime": float(token), "source": "request",
                     "built": datetime.now().isoformat()},
        }
        if rng:
            header["range"] = rng
        data, epochs = bundlestore.pack_layer(_meta_object(header, scale, offset), items)
        dirpath = _bundle_dir(model, lat, lon, width, height, kind, source)
    except Exception:
        logger.warning("could not pack request layer", exc_info=True)
        return False

    def _go():
        try:
            status = _store_layer(dirpath, data, float(token), epochs)
            logger.info("bundle layer from request: %s (%d frames) -> %s",
                        os.path.basename(dirpath), len(epochs), status)
        except Exception:
            logger.warning("bundle layer save failed", exc_info=True)

    threading.Thread(target=_go, name="bundle-layer-save", daemon=True).start()
    return True


# --- Building (background builder) ------------------------------------------

def _missing_hours(model, kind, source=None):
    """True if the NBM data behind (model, kind) was loaded with some forecast hours missing for now (a failed
    download, retried within a minute; see nbm.incomplete). Frames from it are not stored: they would cover a short
    window but carry the current data token, so they'd be served as up to date until the next forecast cycle."""
    if kind == "aqi":
        return False
    try:
        from weather_radar.lib import source as forecast_sources
        if forecast_sources.get(source).incomplete(model):
            logger.warning("not storing frames for %s: its forecast hours aren't all loaded yet (retried soon)", model)
            return True
    except Exception:
        pass
    return False


def _build_bundle_aqi(model, lat, lon, width, height, kind, dt):
    """Produce (header, frame_iterator) for an AQI bundle — the frames come
    from the NAQFC per-point CubicSpline fit (aqi.fit_area_dense), evaluated
    over the whole forecast window every `dt` seconds, IDENTICAL to what
    /aqi/stream emits live. `model` is the pollutant (pm25|ozone)."""
    from weather_radar.lib.area import MapCoordinate, CoordinateArea
    from weather_radar.lib import aqi as aqi_mod

    area = CoordinateArea(MapCoordinate(lat, lon), width, height)
    fit = aqi_mod.fit_area_dense(area, model)
    if fit is None:
        return None
    start, end = fit["start"], fit["end"]
    step = int(dt) if dt and int(dt) > 0 else 3600
    if end <= start:
        return None

    # AQI range is the fixed display scale (mirrors the /aqi/range endpoint).
    rng = {"min": 0, "max": 300, "uom": "AQI",
           "start": datetime.fromtimestamp(start).isoformat(),
           "end": datetime.fromtimestamp(end).isoformat()}
    header = {
        "type": "range", "range": rng,
        # Grid header: fixed coords (once) + uom, so the bundle header is also
        # the stream grid header. Frames are values-only, index-aligned.
        "uom": "AQI",
        "coords": aqi_mod.grid_points(fit),
        "meta": {"model": model, "kind": kind, "lat": lat, "lon": lon,
                 "width": width, "height": height, "dt": step,
                 # Read AFTER the fit: the cycle it actually used.
                 "source_mtime": _aqi_token_in_use(model),
                 "built": datetime.now().isoformat()},
    }

    epochs = list(range(start, end + 1, step))

    def frames():
        for fr in aqi_mod.predict_area(fit, epochs, fixed_grid=True):
            yield {"time": fr["epoch"], "vals": fr["vals"]}

    return header, frames()


def build_bundle(model, lat, lon, width, height, kind, dt=3600, source=None):
    """Compute the animation for a watched URL at its own `dt` across the whole
    forecast window and append it to the bundle as a layer. Returns the bundle
    directory on success, or None.

    Dispatches on `kind`: AQI uses the NAQFC spline path; everything else uses
    the ensemble path. Heavy — run in the background builder, not on a request."""
    dirpath = _bundle_dir(model, lat, lon, width, height, kind, source)

    if kind == "aqi":
        built = _build_bundle_aqi(model, lat, lon, width, height, kind, dt)
        if built is None:
            return None
        header, frames = built
        n = _write_bundle(dirpath, header, frames)
        if n == 0:
            return None
        logger.warning("bundle built (aqi): model=%s %dx%dkm step=%ds -> %d frames",
                       model, int(width), int(height), header["meta"]["dt"], n)
        return dirpath

    # --- NBM ensemble path ---
    # The ensemble exposes value_range plus per-point models with a
    # `(start,end,center,f,units,expiry)` tuple; the points are the area's lattice
    # points, sampled from the grid (iter_points).
    from weather_radar.lib.area import MapCoordinate, CoordinateArea
    from weather_radar.lib.models.utils import BoundsError
    from weather_radar.server.api.models import ensemble_class_for

    coord = MapCoordinate(lat, lon)
    area = CoordinateArea(coord, width, height)
    ensemble_class = ensemble_class_for(kind)
    from weather_radar.lib import source as forecast_sources
    ensemble = ensemble_class(area, model, forecast_sources.get(source))

    # Range (also yields the forecast window that anchors the frame grid).
    rng = ensemble.value_range()
    if not rng or not rng.get("start") or not rng.get("end"):
        return None
    try:
        start = int(datetime.fromisoformat(rng["start"]).timestamp())
        end = int(datetime.fromisoformat(rng["end"]).timestamp())
    except Exception:
        return None
    rng = dict(rng)

    step = int(dt) if dt and int(dt) > 0 else 3600
    if end <= start:
        return None

    models = []
    coords = []
    uom = ""
    # The ensemble fit the whole area already (value_range above); iterate its
    # wrapped lattice-point models directly.
    try:
        point_models = list(ensemble.iter_points())
    except Exception:
        point_models = []
    for m in point_models:
        try:
            _st, _et, center, _f, units, _exp = m.model
        except Exception:
            continue
        models.append(m)
        coords.append([center.lon, center.lat])  # [lon,lat]; see series_stream
        uom = uom or units
    if not models:
        return None

    if _missing_hours(model, kind, source):
        return None                     # (the builder tries again on its next pass, by when they are back)
    # Version token read AFTER the models exist (so it describes the data they
    # were fit from).
    token = _source_token(model, kind, source)
    header = {
        "type": "range",
        "range": rng,
        "uom": uom,
        "coords": coords,
        "meta": {
            "model": model, "kind": kind,
            "lat": lat, "lon": lon, "width": width, "height": height,
            "dt": step,
            "source_mtime": token,
            "built": datetime.now().isoformat(),
        },
    }

    # All points of a frame in one numpy pass (None if these models can't be
    # evaluated that way — they are then evaluated one at a time below).
    from weather_radar.lib.models.nbm_model import frame_evaluator
    evaluate = frame_evaluator(models)

    def frames():
        import numpy as np
        t = start
        n = 0
        while t <= end + 1 and n < MAX_FRAMES:
            if evaluate is not None:
                y = evaluate(t)
                if not np.isnan(y).all():
                    yield {"time": t, "vals": y}
                t += step
                n += 1
                continue
            vals = []
            any_val = False
            for m in models:
                try:
                    y = m.predict_epoch(t)
                except BoundsError:
                    vals.append(None)   # fixed-length: null where out of horizon
                    continue
                except Exception:
                    vals.append(None)
                    continue
                vals.append(y)
                any_val = True
            if any_val:
                yield {"time": t, "vals": vals}
            t += step
            n += 1

    n_frames = _write_bundle(dirpath, header, frames())
    if n_frames == 0:
        return None
    logger.warning(
        "bundle built: model=%s %dx%dkm step=%ds -> %d frames (%d points)",
        model, int(width), int(height), step, n_frames, len(models),
    )
    return dirpath


# --- Reading ----------------------------------------------------------------

def _first_layer_with_range(layer_list):
    for _seq, _path, meta in layer_list:
        if isinstance(meta.get("range"), dict):
            return meta
    return None


def read_bundle_range(model, lat, lon, width, height, kind, source=None):
    """Return the bundle's stored `range` (min/max/uom/start/end/extent)
    if any current layer carries one, else None. Reads only layer headers —
    cheap, no grid load. Used by the prefetch/range endpoints so a
    watched url's color range + forecast window come WITHOUT the usual
    resolve/fetch (the frames then stream from the same bundle)."""
    dirpath = _bundle_dir(model, lat, lon, width, height, kind, source)
    ls = bundlestore.usable_layers(dirpath, _source_token(model, kind, source))
    meta = _first_layer_with_range(ls)
    if meta is None:
        return None
    rng = meta.get("range")
    # Derive the painted-field extent from the stored lattice coords (same 5%
    # pad the client IDW raster uses), so the watched-url fast path sizes the
    # area box correctly from the first render too (the /type/range endpoint
    # adds the same `extent` on the non-bundle path). coords are [lon, lat].
    if isinstance(rng, dict) and rng.get("extent") is None:
        coords = meta.get("coords") or []
        if coords:
            lons = [c[0] for c in coords]
            lats = [c[1] for c in coords]
            min_lon, max_lon = min(lons), max(lons)
            min_lat, max_lat = min(lats), max(lats)
            # Clamp to the requested lattice rectangle (same as _field_extent) so
            # a watched-url bundle's box matches the drawn box. Reconstruct the
            # area from bundle meta.
            try:
                from weather_radar.lib.area import MapCoordinate, CoordinateArea
                m = meta.get("meta") or {}
                _area = CoordinateArea(MapCoordinate(m["lat"], m["lon"]),
                                       m["width"], m["height"])
                rb = _area.bounds
                min_lon = max(min_lon, rb["w"]); max_lon = min(max_lon, rb["e"])
                min_lat = max(min_lat, rb["s"]); max_lat = min(max_lat, rb["n"])
            except Exception:
                pass
            pad_lon = (max_lon - min_lon) * 0.05 or 0.01
            pad_lat = (max_lat - min_lat) * 0.05 or 0.01
            rng = dict(rng)
            rng["extent"] = {
                "w": min_lon - pad_lon, "e": max_lon + pad_lon,
                "s": min_lat - pad_lat, "n": max_lat + pad_lat,
            }
    return rng


# --- Serving stored frames --------------------------------------------------

class BundleFeed:
    """Stored frames for one request, handed out in TIME order so a stream can
    interleave them with frames it computes live: send the stored frame at t=0,
    compute t=15, send the stored frame at t=30, ...

    `held` is the set of requested epochs the bundle's layers can supply (known
    from the layer headers alone, before any frame is read). `upto(limit)`
    yields the records of stored frames with epoch < limit (all of them for
    limit=None); call it with the next live epoch before computing that epoch."""

    def __init__(self, layer_list, held):
        self._layers = layer_list
        self.held = held
        self._it = bundlestore.merged_frames(layer_list, held)
        self._head = next(self._it, None)

    def header_record(self):
        """The stream's binary grid header, from the first layer's header."""
        meta = self._layers[0][2]
        return framing.record(framing.encode_header(
            meta.get("uom", ""), meta.get("coords", []),
            meta.get("scale", 10.0), meta.get("offset", 0.0),
            meta.get("sentinel", framing.SENTINEL)))

    def upto(self, limit=None):
        while self._head is not None and (limit is None or self._head[0] < limit):
            _epoch, payload = self._head
            self._head = next(self._it, None)
            yield framing.record(payload)


def open_bundle_feed(model, lat, lon, width, height, kind, epochs, source=None):
    """A BundleFeed for the requested `epochs`, or None when the bundle can't
    supply any of them (no bundle, stale generation, or no overlap)."""
    wanted = {int(e) for e in epochs}
    if not wanted:
        return None
    dirpath = _bundle_dir(model, lat, lon, width, height, kind, source)
    ls = bundlestore.usable_layers(dirpath, _source_token(model, kind, source))
    if not ls:
        return None
    held = set()
    for eps in bundlestore.plan(ls, wanted).values():
        held |= eps
    return BundleFeed(ls, held) if held else None


# --- URL -> bundle params, and the single-instance background builder --------

# Gate + cadence for the background builder (runs in ONE worker only — the
# leader that spawned the background processes — so bundles are built once and
# shared via disk, not rebuilt per worker).
BUILDER_ENABLED = os.environ.get("WR_BUILD_BUNDLES", "1") != "0"
BUILD_INTERVAL_SEC = float(os.environ.get("WR_BUILD_INTERVAL_SEC", "60"))
BUILD_STARTUP_DELAY_SEC = float(os.environ.get("WR_BUILD_STARTUP_DELAY_SEC", "15"))

_builder_thread = None
_builder_lock = threading.Lock()


def _params_for_url(url):
    """Resolve a watched map URL to bundle params, or None if it isn't a
    bundleable map-model URL. Mirrors the map route: model key -> (kind,
    attribute) via the server catalog; the attribute (not the dropdown
    key) is what the ensemble reads, so bundles key on it consistently with
    the live series endpoint. `dt` is returned for the builder (the step the
    first layer is built at) but is not part of the bundle's identity."""
    from weather_radar.server.app import _profile, DEFAULT_PROFILE

    parsed = urlparse(url)
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 3 or parts[0] != "map" or parts[1] != "models":
        return None
    model_key = parts[2]
    q = parse_qs(parsed.query)

    def _num(name):
        vals = q.get(name)
        if not vals:
            return None
        try:
            return float(vals[0])
        except (TypeError, ValueError):
            return None

    lat, lon = _num("lat"), _num("lon")
    if lat is None or lon is None:
        return None
    width = _num("width") or 1.0
    height = _num("height") or 1.0
    dt = _num("dt")
    dt = int(dt) if dt and dt > 0 else 3600

    profile = _profile(model_key) or {**DEFAULT_PROFILE, "attribute": model_key}
    return {
        "model": profile["attribute"],  # the attribute the ensemble reads
        "kind": profile["kind"],
        "lat": lat, "lon": lon, "width": width, "height": height, "dt": dt,
    }


def _bundle_is_fresh(model, lat, lon, width, height, kind, source=None):
    """Builder-side freshness check: True if the bundle has a layer built from
    the data we have NOW. Cheap (a directory listing + a token read), but it may
    touch the grid, so this is for the BACKGROUND builder only — never a request
    path."""
    dirpath = _bundle_dir(model, lat, lon, width, height, kind, source)
    ls = bundlestore.layers(dirpath)
    if not ls:
        return False
    toks = [t for t in (bundlestore.token_of(m) for _, _, m in ls) if t is not None]
    try:
        if kind == "aqi":
            # Make sure this process has noticed a newly published NAQFC cycle
            # (a no-op on the fast path while the current file is fresh).
            from weather_radar.lib import aqi
            base, _nowcast = aqi._parse_pollutant(model)
            aqi.ensure_grid(base)
        token = _source_token(model, kind, source)
        if token is None:
            return True    # can't tell what's current: keep what we have, don't rebuild in a loop
        return any(abs(t - token) < bundlestore.TOKEN_EPS for t in toks)
    except Exception:
        # Can't evaluate -> treat as fresh so we don't rebuild in a tight loop.
        return True


def build_for_url(url, source=None):
    """Build (and persist) the first layer for one watched URL, in forecast source `source` (None: the active one). Skips the heavy rebuild if the bundle already has a layer from the current data,
    so a steady-state builder pass is cheap. Returns True if a bundle exists (fresh or freshly built) for the URL
    afterward. A layer the source doesn't serve has no bundle (not a failure); an air-quality bundle is the same
    under every source."""
    from weather_radar.lib import source as forecast_sources
    return _build_for_url_in(url, forecast_sources.normalize(source))


def _build_for_url_in(url, source):
    from weather_radar.lib import source as forecast_sources
    p = _params_for_url(url)
    if p is None:
        return False
    src = forecast_sources.get(source)
    if p["kind"] != "aqi" and not src.supports(p["model"]):
        return True
    if _bundle_is_fresh(p["model"], p["lat"], p["lon"], p["width"], p["height"],
                        p["kind"], src.name):
        return True
    b = build_bundle(p["model"], p["lat"], p["lon"], p["width"], p["height"],
                     p["kind"], p["dt"], src.name)
    return b is not None


def _other_model_urls(url):
    """A watched map URL for every OTHER model of the legend's dropdown (same area, same everything else),
    in the dropdown's order, so each can be built too and switching models in the legend is cheap. Models
    that would only share a bundle with one already listed (the same attribute and kind) are skipped.
    A URL that isn't a map-model URL has none."""
    from weather_radar.server.app import MODEL_CATALOG

    own = _params_for_url(url)
    if own is None:
        return []
    parsed = urlparse(url)
    segs = parsed.path.split("/")                     # ["", "map", "models", "<model>", ""]
    try:
        at = segs.index("models") + 1
    except ValueError:
        return []
    seen = {(own["model"], own["kind"])}
    out = []
    for key, (kind, _label, attribute) in MODEL_CATALOG.items():
        if (attribute, kind) in seen:
            continue
        seen.add((attribute, kind))
        out.append(urlunparse(parsed._replace(path="/".join(segs[:at] + [key] + segs[at + 1:]))))
    return out


_hotcache_down = set()          # non-empty while the last pass found the hot cache unavailable


def _keep_hot(url, source=None):
    """Build/refresh one map URL's bundle and warm the point series of its pins (a graph URL: its series; a
    location URL: its page's), in forecast source `source` (None: the active one)."""
    from weather_radar.lib import source as forecast_sources
    source = forecast_sources.normalize(source)
    try:
        build_for_url(url, source)
    except Exception:
        logger.warning("bundle builder: failed for %s (%s)", url, source, exc_info=True)
    # Same pass, same process: the grid the bundle just loaded is reused
    # here, so keeping a map's pins / a watched graph warm adds no parse.
    try:
        from weather_radar.server import pointseries
        pointseries.warm_url(url, sources=[source])
    except Exception:
        logger.warning("series pre-warm failed for %s (%s)", url, source, exc_info=True)


def _build_pass():
    """Build/refresh bundles for every currently-watched URL."""
    from weather_radar.lib import hotcache
    try:
        watched = hotcache.list_watched()
        _hotcache_down.clear()
    except hotcache.HotCacheUnavailable as e:
        if not _hotcache_down:          # say so once per outage, not every minute
            _hotcache_down.add(True)
            logger.warning("bundle builder: the hot cache (cache writer) is unavailable (%s); "
                           "watched bundles will not be refreshed until it is back", e.__cause__ or "no writer")
        return
    except Exception:
        logger.warning("bundle builder: failed to list watched URLs", exc_info=True)
        return
    urls = watched.get("urls", []) if isinstance(watched, dict) else []
    every = set(watched.get("all_models", [])) if isinstance(watched, dict) else set()
    # The whole pass for the source the pages show, then (the admin's "keep all sources hot") again for each other
    # source, so a long first build of another source never holds up what is on screen.
    from weather_radar.lib import source as forecast_sources
    hot = forecast_sources.hot_names()
    for source in hot:
        try:
            _build_pass_for(urls, every, source, hot)
        except Exception:
            logger.warning("bundle builder: the pass for %s failed", source, exc_info=True)
    try:                              # (NBM runs hourly: drop the files of the runs no longer read, shown or not)
        from weather_radar.lib import nbm
        nbm.prune_old_runs()
    except Exception:
        logger.warning("pruning old NBM runs failed", exc_info=True)


def _build_pass_for(urls, every, source, hot):
    """One builder pass in forecast source `source`; `hot` is every source the hot cache keeps (their location
    pages are kept, whichever is being built)."""
    # First what each watched URL shows now, so a long first build of the other models (below) never
    # holds up refreshing the models that are actually open.
    for url in urls:
        _keep_hot(url, source)
    # Then, for the URLs kept hot for every model, every other model of the legend's dropdown, and (once those
    # grids are loaded) the location page of every pin of every watched map, which reads them all.
    for url in urls:
        if url in every:
            for other in _other_model_urls(url):
                _keep_hot(other, source)
        try:
            from weather_radar.server import pointseries
            pointseries.warm_url(url, True, [source])
        except Exception:
            logger.warning("location pre-warm failed for %s", url, exc_info=True)
    # Last, the hot location pages' cached forecasts, from the series just warmed. ("Now" has its own loop, so
    # it never waits for this; see locationcache.)
    try:
        from weather_radar.server import locationcache
        locationcache.refresh_future(locationcache.hot_points(urls), sources=[source], keep=hot)
    except Exception:
        logger.warning("location page refresh failed", exc_info=True)


def _run():
    if BUILD_STARTUP_DELAY_SEC > 0:
        time.sleep(BUILD_STARTUP_DELAY_SEC)
    while True:
        try:
            _build_pass()
        except Exception:
            logger.warning("bundle builder: pass raised; continuing", exc_info=True)
        time.sleep(max(1.0, BUILD_INTERVAL_SEC))


def start_builder():
    """Start the single-instance background bundle builder (idempotent). Call
    ONLY from the leader worker so bundles are built once, not per worker."""
    global _builder_thread
    if not BUILDER_ENABLED:
        logger.warning("bundle builder disabled (WR_BUILD_BUNDLES=0)")
        return
    with _builder_lock:
        if _builder_thread is not None and _builder_thread.is_alive():
            return
        _builder_thread = threading.Thread(target=_run, name="bundle-builder", daemon=True)
        _builder_thread.start()
    try:
        from weather_radar.server import locationcache
        locationcache.start_now_loop()
    except Exception:
        logger.warning("could not start the location now loop", exc_info=True)
    logger.warning("bundle builder started (pid=%s interval=%.0fs)",
                   os.getpid(), BUILD_INTERVAL_SEC)
