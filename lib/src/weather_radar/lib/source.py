"""Forecast sources: where the weather layers' numbers come from, injected into the pipeline.

A source is an object with one small contract (ForecastSource). The ensembles, the point series, the bundle
builder and the hot cache are handed a source instead of importing a data module, so adding a model means
writing one class and registering it, not touching them. A source says WHAT it can serve (`supports`,
`attributes`, `vectors`), WHEN its data changes (`cycle_token`, `grid_mtime`, `incomplete`) and HOW to turn an
area into fitted splines (`fit_area`, `fit_area_dense`).

Which source the app uses (the ACTIVE source, the same for every page and request): the admin setting
`forecast_source` (/admin/settings, see lib/settings.py), else WR_FORECAST_SOURCE, else the first enabled one (the
NBM). It is never chosen per request: pages and the API have no parameter for it. Which sources exist: those
registered here that WR_FORECAST_SOURCES (comma separated, default all) leaves on. Air quality
(NAQFC) is not a source in this sense: it is its own data path and is the same whichever source is chosen.

`cache_tag` is how a source goes into cache keys (bundles, series, location pages). The NBM's is empty, so
everything cached before sources existed stays valid; any other source's is its name.
"""

import logging
import os

logger = logging.getLogger(__name__)

SOURCE_PARAM = "source"                 # the query parameter, on every page and endpoint that reads a forecast
ENV_DEFAULT = "WR_FORECAST_SOURCE"      # the source used when a request names none
ENV_ENABLED = "WR_FORECAST_SOURCES"     # the sources that exist (default: all registered)
FALLBACK = "nbm"


class UnknownSource(ValueError):
    """A source name nothing is registered under (or one switched off by WR_FORECAST_SOURCES)."""


class ForecastSource:
    """What the pipeline needs from a weather model. Subclasses fill in the data side; the capability side
    (`attributes`, `vectors`) is plain data."""

    name = ""                  # the value of the `source` query parameter
    label = ""                 # shown in the page's selector
    cache_tag = ""             # part of every cache key made from this source ("" for the NBM; see module doc)
    description = ""

    def attributes(self):
        """The set of attribute names (kebab-case, as in the catalog) this source can serve, vector layers
        included."""
        raise NotImplementedError

    def vectors(self):
        """{vector layer: (its component attributes...)}; the first two are the east and north parts."""
        return {}

    def vector_required(self):
        """How many leading components of a vector layer are needed (the rest come all together or not at all)."""
        return 2

    def supports(self, attribute):
        return attribute in self.attributes()

    def content_version(self, attribute):
        """Bumped for an attribute when what it holds changes for a reason other than new data."""
        return 1

    # --- freshness -------------------------------------------------------------------------------------
    def cycle_token(self, attribute):
        """Monotonic data version of `attribute` (0.0 if unknown): changes when new data lands."""
        raise NotImplementedError

    def grid_mtime(self, attribute):
        raise NotImplementedError

    def incomplete(self, attribute):
        """True if a grid behind `attribute` is loaded with hours missing for a passing reason."""
        return False

    def prefetch(self, attribute):
        """Download and parse what `attribute` needs, so the next request finds it ready."""
        raise NotImplementedError

    # --- fitting ---------------------------------------------------------------------------------------
    def fit_area(self, area, attribute, accumulate=False, window=None):
        raise NotImplementedError

    def fit_area_dense(self, area, attribute, accumulate=False, upsample=None):
        raise NotImplementedError

    def upsample(self):
        """The spatial densifying factor in force (1 = none)."""
        return 1

    def info(self):
        """What a page needs to know about this source (the selector and the catalog filter)."""
        return {"name": self.name, "label": self.label, "description": self.description,
                "attributes": sorted(self.attributes()), "vectors": {k: list(v) for k, v in self.vectors().items()}}


class NBMSource(ForecastSource):
    """NOAA's National Blend of Models (lib/nbm.py). Every call goes through the module at call time, so the
    module stays the one place NBM behavior lives (and tests that replace its functions still take effect)."""

    name = "nbm"
    label = "NBM (NOAA)"
    cache_tag = ""
    description = "NOAA National Blend of Models, 2.5 km, CONUS"

    @staticmethod
    def _m():
        from . import nbm
        return nbm

    def attributes(self):
        nbm = self._m()
        return frozenset(a for a in nbm.ELEMENTS if not nbm.ELEMENTS[a].get("internal")) | frozenset(nbm.VECTORS)

    def vectors(self):
        return dict(self._m().VECTORS)

    def vector_required(self):
        return self._m().VECTOR_REQUIRED

    def supports(self, attribute):
        return self._m().supports(attribute)

    def content_version(self, attribute):
        return self._m().content_version(attribute)

    def cycle_token(self, attribute):
        return self._m().cycle_token(attribute)

    def grid_mtime(self, attribute):
        return self._m().grid_mtime(attribute)

    def incomplete(self, attribute):
        return self._m().incomplete(attribute)

    def prefetch(self, attribute):
        nbm = self._m()
        for element in nbm.VECTORS.get(attribute, (attribute,)):     # (a vector layer is its components)
            nbm._grid_for(element)

    def fit_area(self, area, attribute, accumulate=False, window=None):
        nbm = self._m()
        if window is None:
            return nbm.fit_area(area, attribute, accumulate=accumulate)
        return nbm.fit_area(area, attribute, accumulate=accumulate, window=window)

    def fit_area_dense(self, area, attribute, accumulate=False, upsample=None):
        return self._m().fit_area_dense(area, attribute, accumulate=accumulate, upsample=upsample)

    def upsample(self):
        from . import interp
        return interp.upsample_env(self._m().WR_NBM_UPSAMPLE)


class IFSSource(ForecastSource):
    """ECMWF's IFS open data (lib/ifs.py)."""

    name = "ifs"
    label = "ECMWF IFS"
    cache_tag = "ifs"
    description = "ECMWF IFS (the European model), 0.25 degree global, CC-BY-4.0"

    @staticmethod
    def _m():
        from . import ifs
        return ifs

    def attributes(self):
        ifs = self._m()
        return frozenset(ifs.ELEMENTS) | frozenset(ifs.VECTORS)

    def vectors(self):
        return dict(self._m().VECTORS)

    def vector_required(self):
        return self._m().VECTOR_REQUIRED

    def cycle_token(self, attribute):
        return self._m().cycle_token(attribute)

    def grid_mtime(self, attribute):
        return self._m().grid_mtime(attribute)

    def incomplete(self, attribute):
        return self._m().incomplete(attribute)

    def prefetch(self, attribute):
        return self._m().prefetch(attribute)

    def fit_area(self, area, attribute, accumulate=False, window=None):
        return self._m().fit_area(area, attribute, accumulate=accumulate, window=window)

    def fit_area_dense(self, area, attribute, accumulate=False, upsample=None):
        return self._m().fit_area_dense(area, attribute, accumulate=accumulate, upsample=upsample)

    def upsample(self):
        from . import interp
        ifs = self._m()
        return interp.upsample_env(ifs.WR_IFS_UPSAMPLE, ifs.DEFAULT_UPSAMPLE)


# --- Registry -------------------------------------------------------------------------------------------

_REGISTRY = {}


def register(source):
    """Add a source (an instance) under its name. Returns it."""
    if not source.name:
        raise ValueError("a source needs a name")
    _REGISTRY[source.name] = source
    return source


def _enabled_names():
    raw = os.environ.get(ENV_ENABLED, "").strip()
    if not raw:
        return list(_REGISTRY)
    names = [n for n in (p.strip().lower() for p in raw.split(",")) if n in _REGISTRY]
    return names or [FALLBACK]


def names():
    """The enabled sources' names, in registration order."""
    return _enabled_names()


def all_sources():
    return [_REGISTRY[n] for n in _enabled_names()]


SETTING = "forecast_source"


def env_default_name():
    """The source used until an admin chooses one: WR_FORECAST_SOURCE if it names an enabled source, else the first
    enabled one (the NBM unless it is switched off). A bad value is logged once and ignored."""
    enabled = _enabled_names()
    want = os.environ.get(ENV_DEFAULT, "").strip().lower()
    if want in enabled:
        return want
    if want and want not in _warned:
        _warned.add(want)
        logger.warning("%s=%r is not an enabled source (%s); using %s", ENV_DEFAULT, want,
                       ", ".join(enabled), enabled[0])
    return enabled[0]


_warned = set()


def default_name():
    """The ACTIVE source: the admin's choice (the `forecast_source` setting) when it names an enabled source, else
    env_default_name(). Read on every call (a cheap stat of the settings file), so a change applies at once."""
    try:
        from . import settings
        chosen = str(settings.get(SETTING) or "").strip().lower()
    except Exception:
        logger.warning("could not read the forecast-source setting", exc_info=True)
        chosen = ""
    if chosen and chosen in _enabled_names():
        return chosen
    return env_default_name()


active_name = default_name


SETTING_ALL_HOT = "keep_all_sources_hot"


def keep_all_hot():
    """True if the admin asked the hot cache to keep every enabled source built, not just the active one (the
    `keep_all_sources_hot` setting; default off)."""
    try:
        from . import settings
        return settings.get(SETTING_ALL_HOT) is True
    except Exception:
        logger.warning("could not read the keep-all-sources-hot setting", exc_info=True)
        return False


def set_keep_all_hot(on):
    """Save the keep-all-sources-hot choice (None: clear it, i.e. off)."""
    from . import settings
    settings.update({SETTING_ALL_HOT: None if on is None else bool(on)})
    return keep_all_hot()


def hot_names():
    """The sources the hot cache builds, in the order it builds them: the active one, then (with
    keep_all_hot()) every other enabled source."""
    active = default_name()
    if not keep_all_hot():
        return [active]
    return [active] + [n for n in _enabled_names() if n != active]


def set_active(name):
    """Save the admin's choice of source (None: clear it, so WR_FORECAST_SOURCE applies again). Raises
    UnknownSource for a name that isn't an enabled source. Returns the active source's name."""
    from . import settings
    if name is not None:
        name = str(name).strip().lower()
        if name not in _enabled_names():
            raise UnknownSource(name)
    settings.update({SETTING: name})
    return default_name()


def normalize(name):
    """The canonical name of a source: "" or None is the active one; anything else must be an enabled source (else
    UnknownSource)."""
    n = (name or "").strip().lower() if isinstance(name, str) or name is None else str(name).strip().lower()
    if not n:
        return default_name()
    if n not in _enabled_names():
        raise UnknownSource(n)
    return n


def get(name=None):
    """The source named (None/"" = the active one). Raises UnknownSource."""
    return _REGISTRY[normalize(name)]


def tag_for(name=None):
    """The cache-key tag of a source name ("" for the NBM)."""
    return get(name).cache_tag


register(NBMSource())
register(IFSSource())
