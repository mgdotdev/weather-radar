"""Fit an area from a parsed forecast grid: the part of a source that doesn't depend on which model it is.

A source (lib/ifs.py) parses its model's records into a GRID: {"tree": grid index, "frames": [(epoch, values)],
"init": cycle start epoch}. Given that and a way to read the cells it needs from a frame, `fit_from_grid` makes
the same fit lib/nbm.fit_area makes (one temporal spline per native cell, the block of cells covering the area)
and `densify` the same spatial upsample as lib/nbm.fit_area_dense, so every source hands the ensembles one shape:

    {"start", "end", "points": [MapCoordinate], "splines": [...], "units", "nonneg", "knots", ("block")}
"""

import logging

logger = logging.getLogger(__name__)

NO_OVERLAP = object()          # (the area's box is outside the grid: no data there)
DENSE_KNOT_CAP = 200


def area_block(index, area):
    """The block of native cells covering the area's box: a block, NO_OVERLAP, or None when the index can't answer
    a box query (the caller then falls back to the area's own lattice, snapped to the nearest cells)."""
    box_cells = getattr(index, "box_cells", None)
    if box_cells is None:
        return None
    try:
        b = area.requested_bounds
    except AttributeError:
        return None
    try:
        block = box_cells(b["s"], b["n"], b["w"], b["e"])
    except Exception:
        logger.warning("grid box query failed; falling back to the lattice", exc_info=True)
        return None
    return NO_OVERLAP if block is None else block


def fit_from_grid(grid, area, accumulate, cells, convert, units, nonneg, fill=float("nan"), edges=None):
    """Resolve an area's field from `grid` into per-cell splines (epoch -> display value), or None when there is
    nothing to fit. `cells(vals, idx)` returns the values of the cells `idx` from one frame; `convert` maps them
    to display units (or None). For an accumulation the frames hold per-interval AMOUNTS and the running total
    starts at the grid's `init`."""
    import numpy as np
    from .area import MapCoordinate
    from . import interp

    if grid is None or grid.get("tree") is None or not grid.get("frames"):
        return None
    block = area_block(grid["tree"], area)
    if block is NO_OVERLAP:
        return None
    if block is not None:
        idx = block.flat
        pt_lats, pt_lons = block.lats, block.lons
    else:
        coords = list(area.map_coordinates)
        if not coords:
            return None
        pts = np.array([[c.lat, c.lon] for c in coords])
        _, idx = grid["tree"].query(pts, k=1)
        pt_lats, pt_lons = pts[:, 0], pts[:, 1]

    epochs = np.array([e for e, _ in grid["frames"]], dtype=float)
    series = np.vstack([np.asarray(cells(v, idx), dtype=float) for _, v in grid["frames"]])

    if accumulate:
        init = grid.get("init")
        start_epoch = int(init) if init is not None and init < epochs[0] else int(epochs[0]) - 3 * 3600
    else:
        start_epoch = int(epochs[0])

    out_points, out_splines, kept = [], [], []
    for col in range(series.shape[1]):
        sp = interp.fit_column(series[:, col], epochs, start_epoch, convert, accumulate, fill=fill)
        if sp is None:
            continue
        out_points.append(MapCoordinate(lat=float(pt_lats[col]), lon=float(pt_lons[col])))
        out_splines.append(sp)
        kept.append(col)
    if not out_splines:
        return None
    fit = {
        "start": start_epoch, "end": int(epochs[-1]),
        "points": out_points, "splines": out_splines,
        "units": units, "nonneg": nonneg,
        "knots": (np.concatenate(([float(start_epoch)], epochs))
                  if accumulate and start_epoch < epochs[0] else epochs),
    }
    if block is not None:
        fit["block"] = {"block": block, "positions": np.asarray(kept)}
    if edges is not None:
        fit["edges"] = edges
        fit["records"] = None
    return fit


def densify(fit, accumulate, k):
    """The fit upsampled k-fold in space (identity at k <= 1 or when it can't be done): each knot's values are
    cubic-resampled onto the finer lattice and every dense point is fit again over the same knots."""
    import numpy as np
    from scipy.interpolate import CubicSpline, PchipInterpolator
    from .area import MapCoordinate
    from . import interp

    if k <= 1 or fit is None or not fit["points"]:
        return fit
    knots = fit.get("knots")
    if knots is not None and np.asarray(knots).size >= 2:
        epochs = np.unique(np.asarray(knots, dtype=float))
    else:
        span = max(1, int(fit["end"]) - int(fit["start"]))
        epochs = np.linspace(fit["start"], fit["end"], num=min(DENSE_KNOT_CAP, max(2, span // 3600 + 1)),
                             dtype=float)

    def refit(values, ep):
        v = np.asarray(values, dtype=float)
        good = np.isfinite(v)
        if good.sum() < 2:
            return None
        try:
            return PchipInterpolator(ep[good], v[good]) if accumulate else CubicSpline(ep[good], v[good])
        except Exception:
            return None

    blk = fit.get("block")
    if blk is not None:
        block = blk["block"]
        dense = interp.densify_block(block.shape, blk["positions"], epochs, fit["splines"], refit, k, block.latlon)
    else:
        lats = np.array([p.lat for p in fit["points"]], dtype=float)
        lons = np.array([p.lon for p in fit["points"]], dtype=float)
        dense = interp.densify_fit(lats, lons, epochs, fit["splines"], refit, k)
    if dense is None:
        return fit
    d_lats, d_lons, d_splines = dense
    pts, sps = [], []
    for la, lo, sp in zip(d_lats, d_lons, d_splines):
        if sp is not None:
            pts.append(MapCoordinate(lat=float(la), lon=float(lo)))
            sps.append(sp)
    if not sps:
        return fit
    return {"start": fit["start"], "end": fit["end"], "points": pts, "splines": sps,
            "units": fit["units"], "nonneg": fit["nonneg"]}
