import os
import re
import json
import logging
from urllib.parse import quote

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from jinja2 import Template

from weather_radar.lib import auth as _auth

logger = logging.getLogger(__name__)


def _admin_authed(request):
    """True if the request carries a valid admin session, or (no admin
    password configured) comes from localhost. No bypass once a password is
    set — localhost included."""
    session = request.cookies.get("wr_admin")
    if session and _auth.verify_admin_session(session):
        return True
    if not _auth.admin_password_configured():
        client = request.client.host if request.client else None
        return _auth.is_localhost(client)
    return False


def _admin_login_redirect(request):
    """Redirect an unauthenticated admin page to the login page, returning
    afterward to the admin path."""
    nxt = request.url.path
    if request.url.query:
        nxt += "?" + request.url.query
    return RedirectResponse("/login?next=" + quote(nxt, safe=""), status_code=302)



HERE = os.path.abspath(os.path.dirname(__file__))
MAP_HTML = os.path.join(HERE, "map.html")
GRAPH_HTML = os.path.join(HERE, "graph.html")
FORECAST_HTML = os.path.join(HERE, "forecast.html")
LOCATION_HTML = os.path.join(HERE, "location.html")
HA_PREVIEW_HTML = os.path.join(HERE, "ha_preview.html")
GRAPH_PREVIEW_HTML = os.path.join(HERE, "graph_preview.html")
# Shared by both preview pages (frame sizing, outputs, follow sync, paste-a-URL).
PREVIEW_CORE_JS = os.path.join(HERE, "preview_core.js")
CHART_JS = os.path.join(HERE, "chart.js")          # the charts the location and graph pages share (inlined)


def chart_js():
    with open(CHART_JS, encoding="utf-8") as f:
        return f.read()
PREVIEW_CORE_CSS = os.path.join(HERE, "preview_core.css")
PREVIEW_MAIN_HTML = os.path.join(HERE, "preview_main.html")
ADMIN_HTML = os.path.join(HERE, "admin.html")
ADMIN_INDEX_HTML = os.path.join(HERE, "admin_index.html")
TOKENS_HTML = os.path.join(HERE, "tokens.html")
SETTINGS_HTML = os.path.join(HERE, "settings.html")
NOT_AUTHORIZED_HTML = os.path.join(HERE, "not_authorized.html")
LOGIN_HTML = os.path.join(HERE, "login.html")

router = APIRouter()


def script_json(value):
    """A value as a JavaScript literal that is safe to put inside a <script> element: JSON with the characters
    that could end the element or the string (</script>, <!--, line separators) written as \\u escapes. Anything
    a request supplies (a place name, a model key) must go into a page this way, never raw."""
    return (json.dumps(value).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))

# ---------------------------------------------------------------------------
# Model registry
#
# The map can render any numeric NBM layer as a heatmap wash. Two pieces drive
# this:
#   MODEL_CATALOG  - every supported layer: dropdown key -> (kind, label,
#                    attribute). `kind` selects the ensemble ("observation" for
#                    instantaneous/per-interval values, "accumulation" for
#                    cumulative storm totals). `attribute` is the NBM attribute
#                    to read, usually equal to the key but distinct where one
#                    attribute is offered under several keys (the precip/snow
#                    totals also appear as per-interval rates).
#                    Non-numeric layers ("weather", "hazards") are intentionally
#                    excluded since they can't be drawn as a field.
#   _CUSTOM_STYLE  - optional per-model styling (color_ramp, seed contour_step)
#                    for the headline models; anything not listed falls back to
#                    a neutral sequential ramp.
#
# Units are NOT specified here: they flow through from the data (NOAA's `uom`,
# e.g. degF after the temperature wrapper, inches for accumulation, or the
# native unit otherwise), so the legend/readout always reflect real units.
#
# The contour step auto-scales to each model's value range client-side, so the
# per-model `contour_step` below is only a seed/fallback.
# ---------------------------------------------------------------------------

# Reusable sequential color ramps (opaque; layer applies uniform transparency).
_RAMP_DIVERGING_TEMP = [
    0.0,   "rgb(69, 117, 180)",
    0.125, "rgb(96, 141, 186)",
    0.25,  "rgb(123, 165, 180)",
    0.375, "rgb(150, 183, 166)",
    0.5,   "rgb(180, 196, 150)",
    0.625, "rgb(205, 192, 130)",
    0.75,  "rgb(222, 173, 110)",
    0.875, "rgb(227, 146, 95)",
    1.0,   "rgb(222, 119, 86)",
]
_RAMP_BLUES = [
    0.0, "rgb(158, 202, 225)",
    0.25, "rgb(107, 174, 214)",
    0.5, "rgb(66, 146, 198)",
    0.75, "rgb(33, 113, 181)",
    1.0, "rgb(8, 48, 107)",
]
_RAMP_TEAL = [
    0.0, "rgb(153, 216, 201)",
    0.25, "rgb(102, 194, 164)",
    0.5, "rgb(65, 174, 118)",
    0.75, "rgb(44, 127, 184)",
    1.0, "rgb(8, 64, 129)",
]
# Cloud-shading ramp for sky cover: a near-white haze at low cover deepening
# to a flat overcast grey. Rendered as a heatmap wash (opacity scales with
# cover) so it reads like cloud shadow over the basemap rather than banded
# contour zones.
_RAMP_CLOUD = [
    0.0, "rgb(245, 245, 245)",
    0.5, "rgb(180, 182, 186)",
    1.0, "rgb(110, 112, 118)",
]

# Neutral sequential ramp (light grey -> deep purple) used for any layer
# without a bespoke ramp, so every model still renders legibly.
_RAMP_NEUTRAL = [
    0.0, "rgb(247, 247, 247)",
    0.25, "rgb(204, 204, 220)",
    0.5, "rgb(158, 154, 200)",
    0.75, "rgb(106, 81, 163)",
    1.0, "rgb(63, 0, 125)",
]

# EPA AQI category colors as a SMOOTH gradient over the 0..300 displayed AQI
# range (the /aqi endpoints fix min=0, max=300). Blends continuously through
# the category colors at their threshold positions (t/300) — a heatmap wash,
# not hard category bands.
#   Good            0   green  (0,228,0)
#   Moderate       50   yellow (255,255,0)
#   USG           100   orange (255,126,0)
#   Unhealthy     150   red    (255,0,0)
#   Very Unhealthy 200  purple (143,63,151)
#   (300)               maroon (126,0,35)
_RAMP_AQI = [
    0.0,            "rgb(0, 228, 0)",
    50.0 / 300.0,   "rgb(255, 255, 0)",
    100.0 / 300.0,  "rgb(255, 126, 0)",
    150.0 / 300.0,  "rgb(255, 0, 0)",
    200.0 / 300.0,  "rgb(143, 63, 151)",
    1.0,            "rgb(126, 0, 35)",
]

# (kind, label) for every layer we serve, keyed by the kebab-case name used in
# URLs. Cumulative layers use "accumulation".
#
# Every weather layer here must be one the NBM source can serve (see
# lib/nbm.ELEMENTS; a test enforces it), so nothing in the dropdown is ever empty.
# Chosen because they are continuous scalar fields that render well as a wash.
# Intentionally excluded:
#   * wind direction — 0..360° wraps around, so contouring produces garbage
#     bands across the 359->0 seam.
_ACCUMULATION = "accumulation"
_OBSERVATION = "observation"
_VECTOR = "vector"          # a two-component field (the wind): drawn as moving arrows, not a wash
_AQI = "aqi"  # NAQFC gridded air-quality forecast; a separate data path sampled
              # directly from GRIB2 (see lib/aqi.py + /aqi endpoints).

# Each entry is (kind, label, attribute):
#   kind      - which ensemble fetches the data ("observation" for
#               instantaneous/per-interval values, "accumulation" for a
#               cumulative running total).
#   label     - friendly name shown in the in-legend model selector.
#   attribute - the kebab-case NBM attribute to read. This is USUALLY the same
#               as the catalog key, but is kept separate so a single attribute
#               can be exposed under multiple dropdown keys with different kinds
#               — e.g. the precipitation/snow amounts are offered BOTH as a
#               cumulative "accumulation" total and as a per-interval
#               "observation" rate, both reading the same underlying attribute.
MODEL_CATALOG = {
    # Temperature family
    "temperature": (_OBSERVATION, "Temperature", "temperature"),
    "dewpoint": (_OBSERVATION, "Dewpoint", "dewpoint"),
    "apparent-temperature": (_OBSERVATION, "Apparent Temperature", "apparent-temperature"),
    # Moisture / precipitation (cumulative totals)
    "relative-humidity": (_OBSERVATION, "Relative Humidity", "relative-humidity"),
    "quantitative-precipitation": (_ACCUMULATION, "Precipitation (total)", "quantitative-precipitation"),
    "snowfall-amount": (_ACCUMULATION, "Snowfall (total)", "snowfall-amount"),
    # Moisture / precipitation (per-interval rate) — same attributes as
    # the totals above, but rendered as the raw per-interval amount instead of
    # a running sum.
    "precipitation-rate": (_OBSERVATION, "Precipitation (per interval)", "quantitative-precipitation"),
    "snowfall-rate": (_OBSERVATION, "Snowfall (per interval)", "snowfall-amount"),
    # Wind / sky
    "wind-speed": (_OBSERVATION, "Wind Speed", "wind-speed"),
    "wind-gust": (_OBSERVATION, "Wind Gust", "wind-gust"),
    # The wind's speed AND direction at once, drawn as arrows that travel with it (see map.html).
    # Its attribute is a vector layer: the east and north components, fit together (lib/nbm.VECTORS).
    "wind": (_VECTOR, "Wind Vectors", "wind"),
    "sky-cover": (_OBSERVATION, "Sky Cover", "sky-cover"),
    # Other continuous fields
    "visibility": (_OBSERVATION, "Visibility", "visibility"),
    # Air quality (NAQFC gridded hourly forecast). `attribute` is the pollutant
    # key passed to the /aqi endpoints (pm25 | ozone). kind=_AQI routes the
    # client to the AQI data path instead of the NBM ensemble path.
    "air-quality-pm25": (_AQI, "Air Quality (PM2.5)", "pm25"),
    "air-quality-ozone": (_AQI, "Air Quality (Ozone)", "ozone"),
    # NowCast variants: the EPA-weighted trailing-hour average consumer apps
    # (AirNow, Apple Weather) report, instead of the raw instantaneous hourly
    # value. Same NAQFC field + /aqi endpoints; the "-nowcast" attribute tells
    # the AQI fit to apply the NowCast aggregation (see lib/aqi.fit_area).
    "air-quality-pm25-nowcast": (_AQI, "Air Quality (PM2.5, NowCast)", "pm25-nowcast"),
    "air-quality-ozone-nowcast": (_AQI, "Air Quality (Ozone, NowCast)", "ozone-nowcast"),
}

# Optional bespoke styling per model (seed step + ramp). Anything omitted uses
# the neutral ramp and a generic seed step (auto-scaling handles the rest).
#
# NOTE: isoband (contour) rendering was removed — every model now renders as a
# heatmap wash. The `render` key / _RENDER_* constants are retained only so an
# explicit `?render=` override and the client's render dispatch keep working;
# the profile default is always heatmap (see _profile).
_RENDER_ISOBAND = "isoband"
_RENDER_HEATMAP = "heatmap"
_RENDER_ARROWS = "arrows"
# Per-model heatmap opacity multiplier (applied on top of the value-driven
# alpha, client-side). DENSE/continuous fields (temperature, humidity, sky,
# AQI) cover essentially the WHOLE area, so at full alpha they completely
# occlude the basemap — they read better as a lighter wash you can see the map
# through. SPARSE fields (snow/precip amounts + rates) are mostly empty with
# isolated features, so they stay fully opaque where present. Omitted => 1.0.
_OPACITY_DENSE = 0.6
_CUSTOM_STYLE = {
    "temperature": {"contour_step": 1.0, "color_ramp": _RAMP_DIVERGING_TEMP, "opacity": _OPACITY_DENSE},
    "apparent-temperature": {"contour_step": 1.0, "color_ramp": _RAMP_DIVERGING_TEMP, "opacity": _OPACITY_DENSE},
    "dewpoint": {"contour_step": 1.0, "color_ramp": _RAMP_DIVERGING_TEMP, "opacity": _OPACITY_DENSE},
    "snowfall-amount": {"contour_step": 2.0, "color_ramp": _RAMP_BLUES},
    "quantitative-precipitation": {"contour_step": 0.5, "color_ramp": _RAMP_TEAL},
    # Per-interval rate variants reuse their total counterpart's ramp but
    # render as an intensity heatmap (radar-style wash) instead of isobands. A
    # smaller seed step suits the per-interval amounts (a single interval is
    # only a fraction of the storm total); auto-scaling refines it anyway.
    "precipitation-rate": {"contour_step": 0.1, "color_ramp": _RAMP_TEAL, "render": _RENDER_HEATMAP},
    "snowfall-rate": {"contour_step": 0.5, "color_ramp": _RAMP_BLUES, "render": _RENDER_HEATMAP},
    # Sky cover (0-100% cloud): a grey heatmap wash whose opacity scales with
    # cover reads like cloud shadow over the basemap, rather than contour bands
    # that imply hard cloud edges. Seed step of 10% ~= one okta; auto-scaling
    # refines it.
    "sky-cover": {"contour_step": 10.0, "color_ramp": _RAMP_CLOUD, "render": _RENDER_HEATMAP, "opacity": _OPACITY_DENSE},
    # Wind: arrows coloured by speed (mph) on the snowfall total's blues; the seed step only matters
    # to the legend's rounding.
    "wind": {"contour_step": 5.0, "color_ramp": _RAMP_BLUES, "render": _RENDER_ARROWS},
    # Air quality: the stepwise EPA AQI category ramp as a heatmap wash (smooth
    # field, category-colored). Rendered as heatmap because the IDW field reads
    # like Apple-style AQI shading; the stepwise ramp keeps the category colors
    # crisp. contour_step is unused for heatmaps (kept as a seed). Dense field
    # (covers the whole area), so dimmed so the basemap shows through.
    "air-quality-pm25": {"contour_step": 25.0, "color_ramp": _RAMP_AQI, "render": _RENDER_HEATMAP, "opacity": _OPACITY_DENSE},
    "air-quality-ozone": {"contour_step": 25.0, "color_ramp": _RAMP_AQI, "render": _RENDER_HEATMAP, "opacity": _OPACITY_DENSE},
    "air-quality-pm25-nowcast": {"contour_step": 25.0, "color_ramp": _RAMP_AQI, "render": _RENDER_HEATMAP, "opacity": _OPACITY_DENSE},
    "air-quality-ozone-nowcast": {"contour_step": 25.0, "color_ramp": _RAMP_AQI, "render": _RENDER_HEATMAP, "opacity": _OPACITY_DENSE},
}

_DEFAULT_STYLE = {"contour_step": 1.0, "color_ramp": _RAMP_NEUTRAL}


def _profile(model):
    """Assemble a full profile (kind, label, attribute, contour_step,
    color_ramp) for a model name, or None if it isn't a known contourable
    layer. `attribute` is the kebab-case NOAA attribute to read, which may
    differ from the dropdown key (see MODEL_CATALOG)."""
    entry = MODEL_CATALOG.get(model)
    if entry is None:
        return None
    kind, label, attribute = entry
    style = _CUSTOM_STYLE.get(model, _DEFAULT_STYLE)
    # All models render as a heatmap wash (isobands were dropped). The `render`
    # query param can still override per-request, but the profile default — and
    # any per-model style `render` — is heatmap.
    return {
        "kind": kind,
        "label": label,
        "attribute": attribute,
        "render": _RENDER_HEATMAP,
        **style,
    }


# Fallback profile for an unknown attribute: render as an observation with the
# neutral ramp so the map still shows something sensible. `attribute` is filled
# in by the caller (it defaults to the requested model name).
DEFAULT_PROFILE = {"kind": _OBSERVATION, "label": "Value", "render": _RENDER_HEATMAP, **_DEFAULT_STYLE}


# --- The forecast source (weather model) on the pages ---------------------------------------------------------
# One source is active for the whole app (an admin setting, /admin/settings; see weather_radar.lib.source). Pages
# never choose it: the map's layer dropdown just lists what the active source serves.

def _source_info(source=None):
    """{name, label} of a forecast source (None: the active one), for a page's attribution."""
    from weather_radar.lib import source as forecast_sources
    src = forecast_sources.get(source)
    return {"name": src.name, "label": src.label}


def catalog_keys_for(source=None):
    """The dropdown keys (MODEL_CATALOG, in its order) `source` (None: the active one) can serve. Air quality is its
    own data path and is offered under every source."""
    from weather_radar.lib import source as forecast_sources
    src = forecast_sources.get(source)
    return [key for key, (kind, _label, attr) in MODEL_CATALOG.items() if kind == _AQI or src.supports(attr)]



@router.get("/", response_class=HTMLResponse)
def root(request: Request):
    """Bare root -> the default map view so there's always a usable landing
    page (the user can then recenter / capture an area to create their view).
    Preserves the query string (e.g. ?token=…) so access survives the hop."""
    qs = ("?" + request.url.query) if request.url.query else ""
    return RedirectResponse("/map/models/temperature/" + qs, status_code=302)


# Sensible defaults so a param-less /map/models/{model}/ URL doesn't 422 —
# the user lands on the map and can recenter/capture to build their view.
# Default view: North Idaho (the panhandle, ~Coeur d'Alene/Sandpoint).
_DEFAULT_LAT = 48.123221
_DEFAULT_LON = -116.630892
_DEFAULT_WIDTH = 293.80
_DEFAULT_HEIGHT = 128.76
_DEFAULT_DT = 3600


@router.get("/map/models/{model}/", response_class=HTMLResponse)
def map(model: str, width: float = _DEFAULT_WIDTH, height: float = _DEFAULT_HEIGHT,
        lat: float = _DEFAULT_LAT, lon: float = _DEFAULT_LON, dt: int = _DEFAULT_DT,
        kind: str = None, step: float = None, speed: float = 1.0, render: str = None,
        request: Request = None):
    # The layer dropdown offers only what the active forecast source serves, and a layer it doesn't serve sends
    # the page to one it does.
    keys = catalog_keys_for()
    # A token pinned to a hot-cache URL (see weather_radar.server.scope) gets the map locked: the page
    # can't pan, zoom, pick another area or change the pins (the server refuses their data anyway).
    from weather_radar.server import scope
    locked = request is not None and scope.request_is_pinned(request)
    if model in MODEL_CATALOG and model not in keys and keys and not locked and request is not None:
        url = request.url
        return RedirectResponse(str(url.replace(path="/map/models/%s/" % quote(keys[0], safe=""))), status_code=302)
    # Model names are kebab-case end-to-end (URL, GeoJSON property key, API
    # params), so nothing here needs to convert.
    cfg = _model_config(model, kind=kind, step=step, render=render)
    # Playback speed multiplier: higher = faster animation (shorter interval
    # between frames). Clamped to a sensible range. Max matches the client's
    # speed ladder (SPEED_STEPS tops out at 50x) so a persisted ?speed= value
    # survives a refresh instead of being capped back down.
    speed = max(0.1, min(float(speed), 50.0))
    # Options for the in-legend model selector: every supported NOAA layer and
    # its friendly label. (Kind is derived per-model, so it isn't separately
    # user-selectable.)
    shown = keys + ([model] if model in MODEL_CATALOG and model not in keys else [])   # (a pinned map's own layer)
    model_options = [
        {"value": key, "label": MODEL_CATALOG[key][1]} for key in shown
    ]
    with open(MAP_HTML) as f:
        template = Template(f.read())
    html = template.render({
        "starting_longitude": lon,
        "starting_latitude": lat,
        "weather_model": f"\"{cfg['attribute']}\"",
        "width": width,
        "height": height,
        "dt": dt,
        "kind": cfg["kind"],
        "contour_step": cfg["contour_step"],
        "auto_step": "true" if cfg["auto_step"] else "false",
        "playback_speed": speed,
        "contour_color_ramp": json.dumps(cfg["color_ramp"]),
        "heatmap_opacity": cfg["heatmap_opacity"],
        "model_options": json.dumps(model_options),
        "current_model": model,
        "render_type": cfg["render_type"],
        "pinned_token": "true" if locked else "false",
    })
    return html


def _model_config(model, kind=None, step=None, render=None):
    """Compute the per-model rendering config shared by the map template and
    the JSON `config` endpoint. Returns a plain dict of the model-specific
    values the client needs to render a model (attribute, kind, styling), so a
    client can SWITCH models without a full page reload by fetching this.

    `kind`/`step`/`render` optionally override the model's profile defaults
    (same semantics as the `map` query params)."""
    profile = _profile(model) or {**DEFAULT_PROFILE, "attribute": model}
    # The data kind (which ensemble fetches the attribute) comes from the
    # profile; an explicit `kind` override may still win.
    resolved_kind = kind or profile["kind"]
    # The NOAA attribute to actually read (may differ from the URL key for the
    # per-interval rate variants); all API calls use this attribute.
    attribute = profile["attribute"]
    # Overlay type: heatmap for every model now (isobands dropped), but an
    # explicit `render` override is still honored/validated.
    render_type = render or profile["render"]
    if render_type not in (_RENDER_ISOBAND, _RENDER_HEATMAP, _RENDER_ARROWS):
        render_type = _RENDER_ISOBAND
    if resolved_kind == _VECTOR:
        render_type = _RENDER_ARROWS     # a vector field has no wash to fall back to
    # Contour interval seed. When the user hasn't specified `step`, the client
    # auto-scales it to the data's global range (auto_step=True).
    auto_step = step is None
    resolved_step = profile["contour_step"] if step is None else step
    resolved_step = max(0.1, min(float(resolved_step), 100.0))
    # Human-readable label (matches the selector option label).
    label = profile.get("label", "Value")
    return {
        "model": model,
        "attribute": attribute,
        "kind": resolved_kind,
        "label": label,
        "render_type": render_type,
        "contour_step": resolved_step,
        "auto_step": auto_step,
        "color_ramp": profile["color_ramp"],
        "heatmap_opacity": profile.get("opacity", 1.0),
    }


@router.get("/map/models/{model}/config")
def map_model_config(model: str, kind: str = None, step: float = None,
                     render: str = None):
    """Per-model rendering config as JSON, so the client can switch models
    live (no full page reload). Mirrors the model-specific values baked into
    the map template by the `map` route — attribute, kind, label, render type,
    contour step/auto-step, color ramp, and heatmap opacity."""
    return _model_config(model, kind=kind, step=step, render=render)


@router.get("/admin", response_class=HTMLResponse)
def admin(request: Request):
    """Admin index — GATED by the admin session (redirects to /login when not
    authenticated; no localhost bypass once a password is set). Links to the
    admin sub-pages (hot-cache, access tokens)."""
    if not _admin_authed(request):
        return _admin_login_redirect(request)
    with open(ADMIN_INDEX_HTML) as f:
        return HTMLResponse(f.read())


@router.get("/admin/hotcache", response_class=HTMLResponse)
def admin_hotcache(request: Request):
    """Serve the hot-cache admin page — GATED by the admin session. Its API
    calls (/api/admin/*) are independently authorized too."""
    if not _admin_authed(request):
        return _admin_login_redirect(request)
    with open(ADMIN_HTML) as f:
        return HTMLResponse(f.read())


@router.get("/admin/settings", response_class=HTMLResponse)
def admin_settings(request: Request):
    """Serve the app-settings page (the forecast source, ...) — GATED by the admin session. Its API calls
    (/api/admin/settings) are independently authorized too."""
    if not _admin_authed(request):
        return _admin_login_redirect(request)
    with open(SETTINGS_HTML) as f:
        return HTMLResponse(f.read())


@router.get("/admin/tokens", response_class=HTMLResponse)
def admin_tokens(request: Request):
    """Serve the access-token management page — GATED by the admin session
    (redirects to /login when not authenticated). Its API calls (/api/auth/*)
    are independently authorized too."""
    if not _admin_authed(request):
        return _admin_login_redirect(request)
    with open(TOKENS_HTML) as f:
        return HTMLResponse(f.read())


@router.get("/not-authorized", response_class=HTMLResponse)
def not_authorized():
    """Friendly 'Not Authorized' page. The access-control middleware redirects
    unauthenticated PAGE navigations here (API calls get a JSON 401 instead).
    Served open (exempt from token auth) so it can actually display."""
    with open(NOT_AUTHORIZED_HTML) as f:
        return HTMLResponse(f.read(), status_code=401)


@router.get("/login", response_class=HTMLResponse)
def login_page():
    """Login page. Unauthorized page navigations redirect here (with ?next=).
    The user authenticates with the admin password OR by pasting an existing
    token; the page then redirects back to `next` with the token appended.
    Served open (exempt from token auth)."""
    with open(LOGIN_HTML) as f:
        return f.read()


# Time steps the map's step buttons cycle through (map.html DT_PRESETS), with labels.
_DT_PRESETS = [(300, "5 min"), (600, "10 min"), (900, "15 min"), (1800, "30 min"),
               (3600, "1 hour"), (7200, "2 hours"), (10800, "3 hours"),
               (21600, "6 hours"), (43200, "12 hours"), (86400, "1 day")]


def _render_preview(page_path, boot):
    """Render one of the preview pages: its own template plus the shared engine,
    stylesheet and frame/output markup (injected as text, so they are not
    re-parsed as templates)."""
    parts = {}
    for name, path in (("core_js", PREVIEW_CORE_JS), ("core_css", PREVIEW_CORE_CSS),
                       ("main_html", PREVIEW_MAIN_HTML)):
        with open(path, encoding="utf-8") as f:
            parts[name] = f.read()
    with open(page_path, encoding="utf-8") as f:
        template = Template(f.read())
    # "</" is escaped so a label can never close the inline <script>.
    parts["boot_json"] = json.dumps(boot).replace("</", "<\\/")
    return template.render(parts)


@router.get("/ha-preview/", response_class=HTMLResponse)
def ha_preview():
    """Interactive preview of the MAP as it would look inside a Home Assistant
    iframe card: one control per URL parameter (layer, area, time step, pins,
    legend/pin size, locks, …), a frame of exactly the chosen card/device size,
    and the resulting URL + a ready-to-paste Home Assistant card. While "follow"
    is on, changes made inside the preview (pins, zoom, legend position, …) flow
    back into the controls. Token-gated like every other page; the preview is
    same-origin so it can read the map's live URL."""
    boot = {
        "models": [{"value": key, "label": label}
                   for key, (_kind, label, _attr) in MODEL_CATALOG.items()],
        "defaultModel": "temperature",
        "defaults": {"lat": _DEFAULT_LAT, "lon": _DEFAULT_LON, "width": _DEFAULT_WIDTH,
                     "height": _DEFAULT_HEIGHT, "dt": _DEFAULT_DT},
        "dts": [{"value": v, "label": label} for v, label in _DT_PRESETS],
    }
    return _render_preview(HA_PREVIEW_HTML, boot)


# The graph route's own default time step (see graph() below) and the steps offered.
_GRAPH_DEFAULT_DT = 450
_GRAPH_DT_PRESETS = [(60, "1 min"), (300, "5 min"), (450, "7.5 min (default)"), (600, "10 min"),
                     (900, "15 min"), (1800, "30 min"), (3600, "1 hour"), (10800, "3 hours")]


@router.get("/graph-preview/", response_class=HTMLResponse)
def graph_preview():
    """Interactive preview of the forecast GRAPH page as it would look inside a
    Home Assistant iframe card — the same idea as /ha-preview/, for /graph/: a
    control per parameter (the curves, the point, the time step, the compact
    Home Assistant layout, dark mode and the editable title), a frame of exactly
    the chosen card size, and the resulting URL + card. With "follow" on, moving
    or editing the title inside the preview flows back into the controls."""
    catalog, seen = [], set()
    for _key, (kind, label, attr) in MODEL_CATALOG.items():
        value = f"{kind}|{attr}"
        if value not in seen:
            seen.add(value)
            catalog.append({"value": value, "label": label, "kind": kind, "attribute": attr})
    boot = {
        "catalog": catalog,
        "defaultCurve": {"kind": "observation", "attribute": "temperature"},
        "defaults": {"lat": _DEFAULT_LAT, "lon": _DEFAULT_LON, "dt": _GRAPH_DEFAULT_DT},
        "dts": [{"value": v, "label": label} for v, label in _GRAPH_DT_PRESETS],
    }
    return _render_preview(GRAPH_PREVIEW_HTML, boot)


_GRAPH_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_GRAPH_MAX_SERIES = 32


def graph_models(raw):
    """The graph's `models` parameter, checked: a JSON object of {kind: [attribute, ...]} whose names are plain
    identifiers. Returns the dict, or raises ValueError saying what is wrong. (It used to go into the page's
    script as it came, so a crafted URL could run script in the page.)"""
    try:
        models = json.loads(raw)
    except (TypeError, ValueError):
        raise ValueError("models must be JSON, e.g. {\"observation\": [\"temperature\"]}")
    if not isinstance(models, dict):
        raise ValueError("models must be a JSON object of {kind: [attribute, ...]}")
    count = 0
    for kind, attrs in models.items():
        if not _GRAPH_NAME.fullmatch(kind):
            raise ValueError(f"not a model kind: {kind[:64]!r}")
        if not isinstance(attrs, list) or not all(isinstance(a, str) and _GRAPH_NAME.fullmatch(a) for a in attrs):
            raise ValueError(f"the attributes of {kind!r} must be a list of names")
        count += len(attrs)
    if count > _GRAPH_MAX_SERIES:
        raise ValueError(f"at most {_GRAPH_MAX_SERIES} series")
    return models


@router.get("/graph/", response_class=HTMLResponse)
def graph(models: str, lat: float, lon: float, dark_mode: bool = True, dt: int = 450, ha: bool = False):
    try:
        checked = graph_models(models)
    except ValueError as e:
        from html import escape
        return HTMLResponse(status_code=400, content=(
            "<!DOCTYPE html><meta charset='utf-8'><title>Bad graph URL</title>"
            f"<p style='font-family:sans-serif'>This graph URL can't be shown: {escape(str(e))}.</p>"))
    with open(GRAPH_HTML) as f:
        template = Template(f.read())
    html = template.render({
        "starting_longitude": lon,
        "starting_latitude": lat,
        "weather_models": script_json(checked),
        "dark": "true" if dark_mode else "false",
        "is_ha": "true" if ha else "false",
        "chart_js": chart_js(),
    })
    return html


@router.get("/forecast/", response_class=HTMLResponse)
def forecast(model: str, lat: float, lon: float, days: int = 0, name: str = None):
    """A daily forecast view for one model at a point: every day the forecast covers (as far as the graph and
    the map go), or the first `days` of them.

    The page fetches the model's hourly series (/api/models/{kind}/params/
    {attribute}) and aggregates it into per-day summaries client-side. `model`
    is the dropdown key; its profile supplies the kind/attribute/label/ramp.
    `name` is an optional location label (e.g. a pin name) for the header."""
    profile = _profile(model) or {**DEFAULT_PROFILE, "attribute": model}
    kind = profile["kind"]
    attribute = profile["attribute"]
    if kind == _VECTOR:                       # a wind layer's forecast is of the wind SPEED
        kind, attribute = _OBSERVATION, "wind-speed"
    with open(FORECAST_HTML) as f:
        template = Template(f.read())
    html = template.render({
        "starting_latitude": lat,
        "starting_longitude": lon,
        "kind": script_json(kind),
        "attribute": script_json(attribute),
        "model_key": model,
        "label": script_json(profile.get("label", model)),
        "color_ramp": json.dumps(profile["color_ramp"]),
        "days": max(0, int(days)),                     # 0: all of them
        "location_name": script_json(name or ""),
    })
    return html


TZ_COOKIE = "wr_tz"           # the viewer's time zone, remembered by the location page (see locationcache)


def location_page(lat, lon, name_js, tz_js, theme_js, embedded_js="null", name=None, ssr=None, source=None):
    """The location page's HTML with each value given as a JavaScript literal (see script_json): the place's
    name, the tz= override, the theme, and the forecast embedded in it (or null: the page fetches it).

    `name` (text) titles the page. `ssr`: markup already rendered for the page's top (see locationssr), as
    {"hero", "notable", "daily", "air_hidden" (the attribute text), "title_text", "head_title"}: what the hot pages'
    builder leaves as slots for each request to fill. Without it the page renders them itself. `source`: the
    forecast source its numbers come from (None: the active one), named in the page's footnote."""
    from html import escape
    from weather_radar.server.locationssr import to_fixed
    titled = name or ""
    with open(LOCATION_HTML) as f:
        template = Template(f.read())
    return template.render({
        "starting_latitude": float(lat),
        "starting_longitude": float(lon),
        "location_name": name_js,
        "time_zone": tz_js,
        "theme": theme_js,
        "embedded": embedded_js,
        "preloaded": embedded_js != "null",       # (the forecast is in the page: no "Gathering ..." while it draws)
        "chart_js": chart_js(),
        "ssr": "true" if ssr else "false",        # (the JavaScript literal; ssr_on: the template's own test)
        "ssr_on": bool(ssr),
        "ssr_hero": ssr["hero"] if ssr else "",
        "ssr_notable": ssr["notable"] if ssr else "",
        "ssr_daily": ssr["daily"] if ssr else "",
        "air_hidden": ssr["air_hidden"] if ssr else " hidden",
        "title_text": ssr["title_text"] if ssr else escape(titled or "Location overview"),
        "head_title": ssr["head_title"] if ssr else escape((titled + " — " if titled else "") + "Location overview"),
        "subtitle": f"{to_fixed(float(lat), 4)}, {to_fixed(float(lon), 4)}",
        "current_source": script_json(_source_info(source)),
    })


@router.get("/location/", response_class=HTMLResponse)
def location(lat: float, lon: float, name: str = None, tz: str = None, theme: str = "auto", request: Request = None):
    """Everything about one place on a single page: the weather now, the next two days hour by hour, each day of
    the forecast, the weather worth knowing about, and the air. The page asks /api/models/outlook for it, in
    the viewer's time zone (`tz` overrides the browser's), and draws it. `name` titles it (a pin's name);
    `theme` is light, dark or auto (follow the device).

    A HOT point (a watched location, or a watched map's pin) is served from its cached page instead, with the
    forecast already in it and "now" filled in (see weather_radar.server.locationcache), for the viewer's zone:
    `tz`, else the one the page remembered in a cookie. Sample-data requests (fixture=1) never are."""
    theme = theme if theme in ("light", "dark") else "auto"
    from weather_radar.lib import source as forecast_sources
    source = forecast_sources.active_name()
    fixture = request is not None and request.query_params.get("fixture") == "1"
    from urllib.parse import unquote
    zone = tz or (unquote(request.cookies.get(TZ_COOKIE) or "") or None if request is not None else None)
    from weather_radar.server import scope
    if scope.cache_only(request) and not fixture:
        # A pinned token: the cached page only (in the viewer's zone if kept, else the server's), never the
        # uncached page (which computes its forecast) and never a new zone noted (which queues a build).
        from weather_radar.server import locationcache
        html = locationcache.serve_cached_only(lat, lon, zone, name, tz, theme, source=source)
        if html is not None:
            return html
        return HTMLResponse(status_code=503, headers={"Retry-After": "60"}, content=(
            "<!DOCTYPE html><meta charset='utf-8'><title>Not ready yet</title>"
            "<p style='font-family:sans-serif'>This location's page hasn't been built yet. "
            "Try again in a few minutes.</p>"))
    if zone and not fixture:
        from weather_radar.server import locationcache
        try:
            html = locationcache.serve(lat, lon, zone, name, tz, theme, source=source)
            if html is not None:
                return html
            locationcache.note_zone(lat, lon, zone, source)
        except Exception:
            logger.warning("cached location page failed for %s,%s; serving it uncached", lat, lon, exc_info=True)
    return location_page(lat, lon, script_json(name or ""), script_json(tz or ""), script_json(theme), name=name,
                         source=source)

