"""NBM (National Blend of Models) ensembles — the app's only weather source.

NBM is a national GRIB grid (lib.nbm), so an area is fit ONCE into one spline per
lattice point (the area's `map_coordinates`); each point is wrapped in a
`NBMPointModel`. Every consumer — the series stream, the bundle builder, the
point/graph endpoints — works through the same small contract:

    ensemble[coord]         -> a per-point model `m` where:
                                 m.model -> (start_dt, end_dt, center_coord,
                                             f(secs_since_start)->value,
                                             units, expiry_dt)
                                 m.predict_epoch(epoch) -> value
    ensemble.iter_points()  -> every lattice point's model
    ensemble.value_range(samples)        -> {min, max, uom, start, end}

`frame_evaluator` evaluates ALL of an area's points for one frame in a single
numpy pass (see lib.splinevec).
"""

import logging
from datetime import datetime, timedelta

from .utils import BoundsError
from ..area import MapCoordinate

logger = logging.getLogger(__name__)


class NBMPointModel:
    """Per-point model wrapping one fitted lattice-point spline.

    `f` maps SECONDS-SINCE-START -> display value (t is seconds from the
    window start). The underlying NBM
    spline is keyed on absolute epoch seconds, so we shift by `start_epoch`."""

    def __init__(self, center: MapCoordinate, spline, start_epoch, end_epoch,
                 units, nonneg, attribute, source_mtime):
        self._center = center
        self._spline = spline
        self._start_epoch = start_epoch
        self._end_epoch = end_epoch
        self._units = units
        self._nonneg = nonneg
        self.attribute = attribute
        self._source_mtime = source_mtime
        self._model_cache = None   # memoized `model` tuple (see below)

    @property
    def is_expired(self):
        # Freshness is handled at the ensemble/fit level (grid mtime); an
        # individual wrapped point is never independently refetched, so it is
        # considered current for its lifetime. The ensemble is rebuilt when the
        # underlying grid changes.
        return False

    @property
    def model(self):
        # Build tz-AWARE bounds (local zone), matching the JSON model whose
        # start/end come from ISO-8601 strings with offsets. predict() compares
        # against time.astimezone() (aware), so naive bounds would raise.
        #
        # MEMOIZED: this tuple is invariant for the life of the point (the
        # spline/bounds/units don't change), but it is read once per point PER
        # FRAME in the hot series_stream loop. Rebuilding it there (two
        # astimezone() calls, a datetime.now(), a timedelta, and a fresh
        # closure) every (point × epoch) time dominated large-area sweeps.
        # Compute it once and hand back the cached tuple.
        if self._model_cache is not None:
            return self._model_cache

        start_dt = datetime.fromtimestamp(self._start_epoch).astimezone()
        end_dt = datetime.fromtimestamp(self._end_epoch).astimezone()
        # Far-future expiry: freshness is grid-mtime driven, enforced upstream.
        expiry = datetime.now() + timedelta(days=365)

        start_epoch = self._start_epoch
        spline = self._spline
        nonneg = self._nonneg

        def f(secs_since_start):
            t_epoch = start_epoch + float(secs_since_start)
            y = float(spline(t_epoch))
            if nonneg and y < 0:
                y = 0.0
            return _Scalar(y)

        self._model_cache = (start_dt, end_dt, self._center, f, self._units, expiry)
        return self._model_cache

    def predict_epoch(self, epoch_seconds):
        """Fast per-frame evaluation keyed on an ABSOLUTE epoch (int/float
        seconds). Skips the datetime/timezone churn of `predict(datetime)`:
        the NBM spline is itself keyed on absolute epoch, so bounds are a
        plain numeric compare and the value is a single spline eval + the
        point's non-negative clamp. Raises BoundsError when the epoch is outside
        this point's horizon."""
        if epoch_seconds < self._start_epoch or epoch_seconds > self._end_epoch:
            raise BoundsError
        y = float(self._spline(epoch_seconds))
        if self._nonneg and y < 0:
            y = 0.0
        return y


class _Scalar(float):
    """A float that also answers `.item()` — the JSON model's `f(t)` returns a
    numpy scalar (so callers do `f(t).item()`); mirror that here so our `f`
    is interchangeable."""
    def item(self):
        return float(self)


def frame_evaluator(models):
    """A function `evaluate(epoch) -> float array` giving EVERY point's value for
    one frame at once (NaN = no value there), or None if these models can't be
    evaluated that way (callers then loop `predict_epoch` per point).

    Equivalent to calling each model's `predict_epoch(epoch)` — NaN where it would
    raise BoundsError (or has no spline), the non-negative clamp applied — but a
    single numpy pass instead of one Python call per point, which is the
    difference between ~300 ms and a millisecond or two for a large area.

    The stacked coefficients are built once and kept on the models' first spline,
    so every later request for the same fit reuses them."""
    from ..splinevec import SplineBank, UnsupportedSpline
    import numpy as np
    if not models or not all(type(m) is NBMPointModel for m in models):
        return None
    splines = [m._spline for m in models]
    anchor = next((sp for sp in splines if sp is not None), None)
    if anchor is not None:
        cached = getattr(anchor, "_wr_frame_eval", None)
        if cached is not None and cached[0] == len(models) and cached[1] is splines[-1] \
                and cached[2] is splines[0]:
            return cached[3]
    try:
        bank = SplineBank(splines, compact=True)
    except UnsupportedSpline:
        return None
    n = len(models)
    starts = np.array([m._start_epoch for m in models], dtype=float)
    ends = np.array([m._end_epoch for m in models], dtype=float)
    nonneg = np.array([bool(m._nonneg) for m in models])
    any_nonneg = bool(nonneg.any())
    uniform = bool((starts == starts[0]).all() and (ends == ends[0]).all())
    s0, e0 = float(starts[0]), float(ends[0])

    def evaluate(epoch):
        if uniform:
            if epoch < s0 or epoch > e0:
                return np.full(n, np.nan)          # the whole frame is out of horizon
            y = bank.evaluate(epoch)
        else:
            y = bank.evaluate(epoch)
            y[(epoch < starts) | (epoch > ends)] = np.nan
        if any_nonneg:
            y = np.where(nonneg & (y < 0), 0.0, y)  # NaN < 0 is False: NaN stays NaN
        return y

    if anchor is not None:
        anchor._wr_frame_eval = (n, splines[-1], splines[0], evaluate)
    return evaluate


class NBMObservationEnsemble:
    """Area ensemble backed by NBM GRIB: `ensemble[coord]` -> a per-point model,
    plus iter_points and value_range. The whole area is
    fit ONCE (lazily) into per-lattice-point splines; the ensemble's points are
    the area's lattice points (its map_coordinates)."""

    _accumulate = False

    def __init__(self, area, attribute, source=None):
        from .. import source as sources
        self.area = area
        self.attribute = attribute
        self.source = source if source is not None else sources.get()    # (None: the default source)
        self._fit = None
        self._models = None
        self._fit_done = False

    def _ensure_fit(self):
        if self._fit_done:
            return
        self._fit_done = True
        fit = self.source.fit_area_dense(self.area, self.attribute,
                                         accumulate=self._accumulate)
        self._fit = fit
        self._models = {}
        if fit is None:
            return
        src_mtime = self.source.grid_mtime(self.attribute)
        for center, spline in zip(fit["points"], fit["splines"]):
            m = NBMPointModel(center, spline, fit["start"], fit["end"],
                                fit["units"], fit["nonneg"], self.attribute,
                                src_mtime)
            self._models[(round(center.lat, 6), round(center.lon, 6))] = m

    def iter_points(self):
        self._ensure_fit()
        if not self._models:
            return
        yield from self._models.values()

    def __getitem__(self, coordinate):
        self._ensure_fit()
        if not self._models:
            raise KeyError(coordinate)
        key = (round(coordinate.lat, 6), round(coordinate.lon, 6))
        return self._models[key]

    def value_range(self, samples: int = 24):
        """{min, max, uom, start, end} over the whole forecast window, from
        `samples + 1` evenly spaced instants. Each instant is ONE vectorized pass
        over every point (see frame_evaluator) rather than a Python call per point
        per instant — for a 44,000-point area that is ~90 ms instead of ~9 s, with
        bit-identical results."""
        from datetime import datetime, timezone
        import numpy as np
        self._ensure_fit()
        if not self._fit or not self._models:
            return None
        units = self._fit["units"]
        # UTC-AWARE datetimes from the fit's epoch bounds. Emitting UTC (not a
        # naive server-local stamp) keeps the window start/end unambiguous so
        # the client localizes them to the user's zone (see the graph/map
        # "send UTC, localize in browser" convention). `total` is a duration,
        # so the zone doesn't affect it.
        start = datetime.fromtimestamp(self._fit["start"], tz=timezone.utc)
        end = datetime.fromtimestamp(self._fit["end"], tz=timezone.utc)
        total = (end - start).total_seconds()
        if total <= 0:
            return None
        models = list(self._models.values())
        evaluate = frame_evaluator(models)
        vmin = vmax = None
        for i in range(samples + 1):
            epoch = min(self._fit["start"] + total * i / samples, self._fit["end"])
            if evaluate is not None:
                ys = evaluate(epoch)
                ys = ys[~np.isnan(ys)]
            else:                      # models the evaluator can't take: one at a time
                ys = []
                for m in models:
                    try:
                        ys.append(m.predict_epoch(epoch))
                    except Exception:
                        continue
            if len(ys) == 0:
                continue
            lo, hi = float(min(ys)), float(max(ys))
            vmin = lo if vmin is None or lo < vmin else vmin
            vmax = hi if vmax is None or hi > vmax else vmax
        if vmin is None:
            return None
        return {"min": vmin, "max": vmax, "uom": units,
                "start": start.isoformat(), "end": end.isoformat()}


class NBMVectorEnsemble:
    """A layer whose value at each point is a VECTOR (the wind): its east and north components, plus
    any extra values carried with it (the gust speed), all fit at the same lattice points and served
    through the contract the scalar ensembles use, so the stream, the bundles and the freshness checks
    need nothing new.

    `iter_points()` yields the N east models, then the N north models, then the N models of each extra,
    in the same point order: a frame is k*N values ([u.., v.., gust.., gust spread..] for the wind) and
    the header's coordinates are the lattice listed k times, so a consumer finds k from how often the
    lattice repeats. The extras come all together or not at all (k=2): one missing altogether drops
    them all, so a block's position always means the same thing. `value_range()` is of the vector's
    MAGNITUDE (the wind speed)."""

    def __init__(self, area, attribute, source=None):
        from .. import source as sources
        self.area = area
        self.attribute = attribute
        self.source = source if source is not None else sources.get()
        self._parts = [NBMObservationEnsemble(area, c, self.source)
                       for c in self.source.vectors().get(attribute, ())]
        self._models = None
        self._n = 0

    @staticmethod
    def _key(model):
        c = model.model[2]
        return (round(c.lat, 6), round(c.lon, 6))

    def _ensure(self):
        if self._models is not None:
            return
        self._models = []
        self.components = 0
        required = self.source.vector_required()
        if len(self._parts) < required:
            return
        # Every component by location. The east and north parts must both be there; an extra (the
        # gust) is used only if it has data at all.
        by_part = [{self._key(m): m for m in part.iter_points()} for part in self._parts]
        extras = by_part[required:]
        used = by_part[:required] + (extras if all(extras) else [])
        # A point is kept only if every component used has it.
        keys = [k for k in used[0] if all(k in d for d in used[1:])]
        if not keys:
            return
        self._n = len(keys)
        self.components = len(used)
        self._models = [d[k] for d in used for k in keys]

    @property
    def point_count(self):
        """N: the number of lattice points (a frame holds `components` times as many values)."""
        self._ensure()
        return self._n

    def iter_points(self):
        self._ensure()
        yield from self._models

    def __getitem__(self, coordinate):
        raise KeyError(coordinate)      # a vector has no single-point model

    def value_range(self, samples: int = 24):
        """{min, max, uom, start, end} of the vector's magnitude over the forecast window."""
        from datetime import datetime, timezone
        import numpy as np
        self._ensure()
        fit = self._parts[0]._fit if self._parts else None
        if not fit or not self._models:
            return None
        start = datetime.fromtimestamp(fit["start"], tz=timezone.utc)
        end = datetime.fromtimestamp(fit["end"], tz=timezone.utc)
        total = (end - start).total_seconds()
        if total <= 0:
            return None
        n = self._n
        evaluate = frame_evaluator(self._models)
        vmin = vmax = None
        for i in range(samples + 1):
            epoch = min(fit["start"] + total * i / samples, fit["end"])
            if evaluate is not None:
                y = evaluate(epoch)
            else:
                y = np.array([_try_epoch(m, epoch) for m in self._models], dtype=float)
            speed = np.hypot(y[:n], y[n:2 * n])
            speed = speed[~np.isnan(speed)]
            if speed.size == 0:
                continue
            lo, hi = float(speed.min()), float(speed.max())
            vmin = lo if vmin is None or lo < vmin else vmin
            vmax = hi if vmax is None or hi > vmax else vmax
        if vmin is None:
            return None
        return {"min": vmin, "max": vmax, "uom": fit["units"],
                "start": start.isoformat(), "end": end.isoformat()}


def _try_epoch(model, epoch):
    try:
        return model.predict_epoch(epoch)
    except Exception:
        return float("nan")


class NBMAccumulationEnsemble(NBMObservationEnsemble):
    """NBM accumulation ensemble (ASNOW/APCP). NBM publishes these as
    PER-INTERVAL amounts per forecast hour; this integrates each point's series
    into a cumulative running total from the window start, fit with a monotone
    interpolator (see nbm.fit_area accumulate=True) — a non-decreasing storm
    total, """
    _accumulate = True
