# Weather Radar

This repo is an attempt to build a self-hosted weather forcasting api and map
app.

NOAA forecasting models are free to the public. In an attempt to democratize
the public's access to that data, *their* data, this repository serves NOAA's
National Blend of Models (NBM) forecast grids and the NAQFC air-quality forecast
from a local api and map, with the caching and interpolation methods needed to
use that data across time and space (any time step, any area). ECMWF's IFS (the
"European model") open data can be used instead (an admin setting).

Layers: temperature, dewpoint, apparent temperature, relative humidity, wind
speed and gust, wind as moving arrows (speed and direction), sky cover,
visibility, precipitation and snowfall (as totals or per interval), and air
quality (PM2.5 and ozone, raw or NowCast).

## Running with Docker Compose

The repo ships a `docker-compose.yml` and `.env.example`. The image self-starts
the server (uvicorn `--factory`, `WR_WORKERS` workers) and listens on port 8000.
All state — the downloaded GRIB data and caches, the server log, and the
minted access tokens — lives under `/data`, so mount a persistent volume there
to keep tokens and the warm cache across restarts.

### 1. Configure

```bash
cp .env.example .env
```

Fill in `.env`:

- `WR_CONTACT_EMAIL` — your email. NOAA asks that the User-Agent identify your
  app and include a contact; it's sent as `weather-radar (your@email)`.
- `WR_ADMIN_PASSWORD_HASH` and `WR_ADMIN_SECRET` — see below.

### 2. Generate admin credentials

The app is always access-token gated, and the first token can only be minted
from the password-protected `/admin` page. Generate a password hash and a
stable session secret:

```bash
./run.sh hash_password                                      # -> WR_ADMIN_PASSWORD_HASH=scrypt$...
python -c "import secrets; print(secrets.token_hex(32))"    # -> WR_ADMIN_SECRET
```

### 3. Start

```bash
docker compose up -d
```

Then open `/admin`, sign in with your admin password, and mint an access token.

### Notes

- **Persistence:** back `/data` with a host path or named volume. The image
  runs as the unprivileged `weather-radar` user (UID 1000), so a bind-mounted
  host path must be writable by UID 1000.
- **Access control:** `/health` is unauthenticated (for liveness checks);
  everything under `/api/` and the map UI require the access token, supplied as
  `?token=...` or the `X-Access-Token` header.
- **Hot cache:** `/admin/hotcache` (admin login) lists the map, graph and location URLs the server keeps built in
  the background, so opening them finds everything computed. A map URL keeps one model's forecast bundle
  and its pins' graphs warm. Tick **Every model** on a map URL (when adding it, or on its row later) to
  build a bundle, and warm the pins' graphs, for every model in the legend's dropdown too (17 at the
  moment), so switching models there is instant. That is one bundle per model for that area: more build time
  (the first pass, and each new forecast cycle, builds them after refreshing the models in use) and disk, so
  turn it on for the areas you really use. A bundle is keyed by the area (`lat`, `lon`, `width`, `height`),
  so open the map with the same area. The page's **Clear cache** button empties everything computed (the
  cached location pages, the point series and the map bundles) after a confirmation; the watched URLs
  are rebuilt on the builder's next pass (a minute or so, longer just after a restart) and anything else the
  next time it's opened. The downloaded forecasts, the watch list and the access tokens are not touched.
- **Pinned tokens:** on `/admin/hotcache`, a row's **Pin token** button makes an access token tied to that one
  watched URL (a map, a location or a graph) and gives the link with `&token=...` added. The token opens that URL
  and what its page asks for, and nothing else: no other area or point, no search, no `/api/models/point`, no adding
  to the hot cache. A map is locked to its area (lat, lon, width, height), so "Center map here", "Capture area" and
  "Draw observed area" are refused. The map page locks itself to match: panning and zooming are off, the
  right-click menu's items are greyed out, pins can't be added, moved or removed, and the model dropdown and
  time-step buttons are disabled. A pinned token never makes the server compute: it is answered only from what the
  hot cache has already built (the map's bundle, the cached point series, the cached location pages and their
  "now"), and anything else gets a 503 `not_computed`, so a page opened before the builder's first pass shows as
  not ready rather than starting a build.
- **Rate-limiting pinned tokens at a reverse proxy:** a pinned token always starts with `p_` (a full token never
  does), and it is accepted only as the `?token=` query parameter (not the `X-Access-Token` header or the
  `wr_token` cookie, which is never set for one), so a proxy sees every pinned request's token in the URL. With
  Caddy built with [caddy-ratelimit](https://github.com/mholt/caddy-ratelimit)
  (`xcaddy build --with github.com/mholt/caddy-ratelimit`):

  ```caddyfile
  {
  	order rate_limit before reverse_proxy
  }

  weather.example.com {
  	rate_limit {
  		zone pinned_token {              # one bucket per pinned token
  			match {
  				vars_regexp {query.token} ^p_
  			}
  			key    {query.token}
  			events 120
  			window 1m
  		}
  		zone admin_login {               # password guessing, per client
  			match {
  				path /api/auth/login /api/auth/login-token
  			}
  			key    {remote_host}
  			events 5
  			window 1m
  		}
  	}
  	reverse_proxy localhost:8000
  }
  ```

  One map view is about 5-20 requests (the page, its config, the range, the frame streams, a pin's pages), and the
  location page refreshes itself, so leave headroom. Pinned tokens made before this change don't have the prefix:
  make new ones. Only its own model works, or every
  model of the legend's dropdown if the URL is kept hot for **Every model**. Each pin of a map also opens its
  location, forecast and graph pages. The token stops working if the URL is removed from the list, and is
  revoked like any other under `/admin/tokens` (which shows its scope).
- **Memory and disk:** a decoded NBM forecast frame is ~30 MB and a forecast has 108 of them per
  element (the wind layer reads four), so holding them in every worker's memory needs ~13 GB *per
  worker* for wind alone; a NAQFC (air quality) frame is ~12 MB, 72 per cycle per pollutant, ~0.9 GB
  each way (about twice that with the prior cycle NowCast reads). Instead each frame is decoded once,
  and its values are kept as float32 in a `.f32` file beside the GRIB that every worker
  memory-maps: a worker holds only the pages of the cells it reads (about 0.1-0.2 GB per worker, plus
  shared, reclaimable file cache), and the next worker or restart doesn't decode again. That costs
  disk: ~1.6 GB per NBM element for each run kept (~6.5 GB for the four wind elements; the newest run, the
  one before it and the one carrying it on past its end are kept, older ones deleted; NBM publishes a new run
  every hour and the app uses each one) and ~0.4 GB
  per NAQFC cycle and pollutant (the current cycle and the prior one are both kept). Decoded files of
  an older cycle are deleted as the new cycle's are written. Set `WR_DECODED_STORE=0` to skip the files
  and keep frames in memory instead (half the old size, still large).
- **NBM runs:** NOAA publishes an NBM run every hour (each about 45-70 minutes after its time, reaching about as
  far as the 00/06/12/18 UTC run before it), and the app uses each one as soon as its upload is finished. The
  forecast is the newest run for as far as each element goes, then the newest older run that reaches further
  (usually an hour or so more); accumulations stay continuous across the join. A new run every hour also means the
  hot cache rebuilds every hour.
- **Forecast sources:** one forecast source (weather model) is active for the whole app: every page and
  `/api/models/...` endpoint uses it, and none takes a parameter for it. An admin picks it at `/admin/settings`
  (saved in `weather-radar-settings.json` beside the token store, and in force in every worker at once); until
  then it is `WR_FORECAST_SOURCE` (default `nbm`). The map's layer dropdown lists only the layers the active
  source has, and the location page's footnote names it. ECMWF's IFS open data ([data.ecmwf.int](https://data.ecmwf.int/forecasts), CC BY 4.0) is a
  global 0.25° grid every 3 h to 144 h, then every 6 h to 360 h for the 00/12 UTC cycles. When the newest cycle is
  a short one (06/18 UTC), the forecast is that cycle for as far as it goes and the newest complete 00/12 UTC cycle
  after it (to +360 h), so every hour comes from the latest data there is for it; precipitation and snow totals
  stay continuous across the seam. It serves
  temperature, dewpoint, relative humidity (from the two), wind speed and vectors, sky cover, precipitation and
  snowfall. It has no visibility, apparent temperature or gusts. Its snowfall is water equivalent, shown as depth
  at `WR_IFS_SNOW_RATIO` (default 10:1). Air quality is NAQFC under either source. The hot cache builds the active
  source only; after a switch it builds the watched URLs for the new one on its next pass (the first time, after
  downloading that source's forecast), so pages are slower until then. Tick **Keep all sources hot** on
  `/admin/settings` to have it keep every enabled source built (the shown one first in each pass), so a switch is
  instant, at about twice the build work and disk. `WR_FORECAST_SOURCES=nbm` removes the IFS
  from the choices. An IFS record is
  ~4.3 MB on disk with its decoded `.f32` (global grid), and the source reads seven of them (`2t`, `2d`, `10u`,
  `10v`, `tcc`, `tp`, `sf`) at about 85 steps (a 00/12 UTC cycle, or a 06/18 UTC one carried on by the one
  before): about 2.6 GB under `CACHE_DIR/weather-radar-ifs`, older cycles' files deleted as the new ones are
  written.
- **Reverse proxy:** the app speaks plain HTTP on 8000 with no TLS of its own.
  Put it behind a reverse proxy to terminate HTTPS. No WebSocket support is
  needed (streams use chunked HTTP responses).

### Building and publishing the image

`docker compose up` builds the image locally (from
`.docker/Dockerfile.weather-radar`) when it isn't already present, so a plain
checkout runs with no extra steps.

To publish a pre-built image to a registry — e.g. for a host that installs from
a registry tag rather than building — build and push the `image:` tag:

```bash
docker compose build
docker push ghcr.io/mgdotdev/weather-radar:latest
```

Change the `image:` field in `docker-compose.yml` to your own registry/tag
first if you're not pushing to the default.

## Embedding in Home Assistant

Set the map up in the web UI, then give Home Assistant the page URL (with an
access token appended: mint one on the admin tokens page — use a separate,
labelled token for the dashboard so you can revoke it on its own).

To see how it will fit **before** touching your dashboard, open
`/ha-preview/` on your server (it needs the same access token as every page):
your real app in an iframe of exactly the size you pick (Home Assistant's default
card height is half its width; sections cards are 320–500 px wide; a panel fills
the page), with a control for every URL parameter, a pin editor, "paste an
existing URL", and the URL plus a ready-to-paste card snippet. With **follow**
on, anything you change inside the preview (pins, zoom, legend position) flows
back into the controls.

`/graph-preview/` does the same for the forecast **graph** page: add or change
curves, set the point, switch the compact Home Assistant layout
(`ha=true`) and dark mode, and set the title — click, drag or resize the title
inside the preview and the controls follow. The two previews link to each other.

Both previews render from built-in **sample data** by default ("Sample data" in
the top bar; the frame's requests carry `fixture=1`), so the page loads in about
a second without the forecast pipeline. Untick it to see your real data. Purely
visual settings (pin and legend size, lock, cursor box, area box, floating scrub
bar, credits) and the view (center and zoom) are applied inside the map in place,
without reloading at all. The
copied URL and card never include `fixture`. Sample data still requires an
access token, and `WR_PREVIEW_FIXTURES=0` turns it off.

The legend and pin boxes are sized for a full browser window (the legend is
360 px wide). In a small card, add `legendSize=0.5&pinSize=0.5&locked=1` to the
URL (the preview has a checkbox for it) so they take a fraction of the card.

Add `floatScrubber=1` to move the play button, scrub bar and time label out of the
legend into a bar floating at the bottom-center of the map (also a Settings
checkbox, and a control on `/ha-preview/`). Place the legend away from the bottom
edge so the two don't overlap.

`mapLat` / `mapLon` set where the map is **looking** (the view center). They are
separate from `lat` / `lon`, the center of the data area, which only changes when
you capture or recenter the area — so panning never changes which data is
requested. The two params follow the map as you drag (written while you move and
once more when it settles), are removed while the view is on the area's center,
survive a reload and a model switch, and invalid values are ignored. On
`/ha-preview/` they have their own fields: typing a center moves the map in
place, and panning inside the preview fills them in.

**Location overview** (`/location/?lat=…&lon=…`, a pin box's 🌤️ button, or right-click the map > "Location overview"; optional
`name=` titles it, `tz=` sets the time zone the days are cut in (default: your browser's, remembered in a cookie), `theme=light|dark`
(default follows the device)) pulls everything about one spot onto one page: the weather now, the next 48 hours
hour by hour, charts of temperature, precipitation, wind and air quality, a card per day (high and low, rain
and snow, wind, sunrise and sunset), and a "worth knowing" list. Each item in that list is worked out from the
forecast numbers by plain rules (feels-like of 95°F or more or 0°F or less, freezing, gusts of 40 mph or more,
a storm's total rain or snow, visibility under a mile, AQI over 100, a 20°F change in the daily high), so it
says what the numbers say; NBM here has no chance-of-precipitation or thunderstorm data, so none is claimed.
It isn't an official forecast. The data is `/api/models/outlook?lat=…&lon=…&tz=…`. Watching
`/location/?lat=…&lon=…` (add it on the admin hot-cache page) keeps all 20 series the page reads computed as each
forecast cycle lands, and keeps the page itself built: the forecast is embedded in server-rendered HTML for each
time zone viewers use (the server's own, a `tz=` in a watched URL, and each zone a viewer's browser reports, up to
8 per place), so it opens at once, and the "now" part is refreshed every 30 s on its own. Every pin of every
watched map is kept this way too (a map kept hot for **every model** has those grids loaded already; for a map
watched for its own layer the other models are read for them). `WR_LOCATION_DEFAULT_TZ` sets the server's zone
(else `TZ`, else the system's, else UTC; a container has no zone set, so it is UTC). The charts show the readout of the
minute under the pointer or finger; on a touch screen, slide to read it, let go and tap again (within about
half a second) to start a span, then slide to size it (a tap in it zooms, a double tap zooms out); with a mouse, drag.
Sample data (`fixture=1`) is never cached. The old daily
cards page is still served at `/forecast/?model=…&lat=…&lon=…`, but nothing links to it.

A pin box's graph (📈) and location (🌤️) buttons open those pages in a window over
the map instead of leaving it, so a dashboard card keeps its place: close it with ✕,
Escape or a click outside. The window's "New tab" link opens the page the old way, and
the right-click menu's "See graph" / "Location overview" still open a new tab. The forecast shows a day
per card for the whole forecast (NBM's eleven days; add `days=N` to its URL for fewer). Settings >
"Show pin coordinates" (`pinCoords=0` to hide) drops the latitude/longitude line from every pin box.

Settings for the graphs the map opens go in the map URL under a `graph.` prefix, and
reach every graph (a pin's 📈 window and the right-click "See graph") as that graph's own
parameter: `graph.titleSize=30&graph.titleX=120&graph.titleY=60` sizes and places the
graph's title, `graph.dark_mode=false` gives a light graph, `graph.ha=true` the compact
layout. (A graph plots a point for every minute, so there is no time step; a `dt` is ignored.) The hot cache keeps
those minute series warm for a pin's graph.
A pin's name is the title of its graph and wins over `graph.title`, which names the
graphs that have no pin. `models`, `lat`, `lon`, `token` and `fixture` are the map's to
set and are ignored under the prefix; empty values are skipped. The prefix survives
switching layers, and `/ha-preview/` keeps these parameters as they are. Dragging or
resizing the title inside a graph records `graph.titleX`, `graph.titleY` and
`graph.titleSize` in the map's URL for you (the title's text is not a shared setting).

**Wind Vectors** shows the wind's speed and direction at once: arrows that travel
across the map with the wind, coloured by speed on the snowfall total's blues (the legend,
in mph), outlined in black, and pointing the way it blows. An arrow is only as strong as its wind: in still air
it is all but invisible, and it reaches full strength a quarter of the way up the scale. The arrows move at the wind's real ground speed in the *timeline's* time:
the animation runs `dt` forecast seconds per tick, so with the default 1 hour per second a
10 mph wind carries an arrow about 16 km every second, a 20 mph wind twice as fast, and
the arrows speed up and slow down with the playback speed and the time step. (In true
real time they would be invisible: a regional view takes a day to cross.) Between two
frames the field is blended in time, so the arrows turn smoothly with the forecast. Each
arrow is drawn along its path of travel: its body is traced back from its tip through the
wind it is moving in, so it bends where the wind curves, and its head points the way the
wind blows at the tip. Each arrow fades in over the first arrow-length it travels on screen
and out over the last, so faster arrows appear and disappear faster and every arrow is
fully drawn by the time it has moved one body-length; a fade never takes less than 0.3 s
(no popping) or more than 1.8 s (so slow or frozen arrows still come and go). The arrows are never
more opaque than 70%, however strong the wind. One that
reaches the edge of the data carries on past it in a straight line, with the last wind it
had (there is no data beyond to steer it), fading out over that same distance. While the animation is paused they keep drifting
through the frozen frame; add `windPause=freeze` to the URL to stop them (a
reduced-motion preference does too). The Settings tab lists the settings for every layer
first ("All layers": speed, time step, pin and legend size, the toggles), then the current
layer's own under its name, if it has any. For Wind Vectors that is "Arrow length" and
"Arrow head": multipliers from 0.25× to 3×, saved in the URL as `windLength` and
`windHead`. The length starts at 1× and the head at 0.5×.

"Show gusts" (`windGusts=1`; off by default) lets some arrows be gust arrows: coloured by
their speed on the wind's own scale, so darker than the wind around them (the legend stays the
wind's, so a gust faster than its top takes the top colour), travelling the way the wind blows
at the gust speed (NBM's 10 m `GUST`;
NBM gives gusts no direction of their own, so they take the wind's). Which arrows, and how
many, comes from the data: each new arrow becomes a gust arrow with the chance, where it
starts, that the air there is in a real gust — that the gust reaches the sustained wind
plus 10 knots (the National Weather Service's definition of a gust) — by NBM's forecast of
the gust and its ensemble spread (the `GUST` record marked "ens std dev"), taken as a normal
distribution. On a calm day almost no arrows are gust arrows; where it is gusty, most are.
They fade in and out like the wind arrows, including when the setting is switched. On this
layer pins and the cursor box read `Wind: 5mph NNE` and `Gusts: 10mph (40%)`: the direction is
where the wind blows from, on the 16-point compass (none for a calm wind), and the percentage is
that same chance of a real gust at the spot. With "Show gusts" on, a pin's graph plots the gusts
beside the wind speed.

"Arrow speed" is a multiplier on how far the arrows travel, saved as `windSpeed`. At `1×`
(the default) an arrow covers exactly the ground its air does in the forecast time shown: in
a 3 mph wind it moves 3 miles while the timeline advances an hour, whatever the time step
or playback speed. `2×` is twice that, `0.5×` half; −/+ step along 0.01, 0.02, 0.05 … 50,
100, and Shift steps by a factor of 10. The forecast frames always blend at the
animation's pace; only the arrows' distance changes. A pin on this layer reads
the speed, and its graph and forecast are of the wind speed. Direction comes from NBM's
wind direction and speed, combined into east and north components (an angle can't be
interpolated across the 359°→0° wrap; the components can).

The map's credit button (the basemap's required © OpenStreetMap / CARTO notice) is
hidden by default and the distance scale sits in the top-right corner. Tick
"Show map credits" in Settings, or add `attribution=1`, to show the button.
Untick "Show scale bar" in Settings, or add `scaleBar=0`, to hide the distance scale.

## Configuration

Key environment variables (see `.env.example` for the full list):

| Variable | Purpose |
| --- | --- |
| `WR_CONTACT_EMAIL` | Contact email sent in the NOAA / Nominatim User-Agent. |
| `WR_ADMIN_PASSWORD_HASH` | scrypt hash gating the `/admin` token-management page. |
| `WR_ADMIN_SECRET` | Stable key signing admin sessions (survives restarts). |
| `WR_WORKERS` | uvicorn worker count. |
| `NBM_CYCLE_RECHECK_SECONDS` | How often a new NBM run is looked for (default `300`). NOAA publishes a run every hour, ~45-70 min after its time. |
| `NBM_CYCLE_PENDING_RECHECK_SECONDS` / `NBM_CYCLE_SETTLE_SECONDS` | A new NBM run is only used once NOAA has finished uploading it (as many hours, as far out, as the same hour's run a day earlier: runs of one hour share a schedule); until then it is looked at every 60 s, and used anyway after 1800 s. |
| `NBM_PRUNE_GRACE_SECONDS` | The files (GRIB and decoded) of NBM runs no longer read are deleted, except runs started within this long before the newest, which a worker may still be on (default `3600`: the run before the newest). |
| `WR_OPEN_FILES` | Soft open-file limit each process raises itself to, up to the hard limit (default `65536`). Every memory-mapped decoded frame holds a file descriptor, and a worker maps thousands; past the limit every file open fails. If descriptors still run low, frames are read into memory instead of mapped (logged once a minute). `docker-compose.yml` sets `ulimits.nofile` to match. |
| `WR_LOCATION_DEFAULT_TZ` | IANA time zone (e.g. `America/Los_Angeles`) the hot location pages are built for before any viewer asks. Default: the server's own zone (`TZ`, `/etc/localtime`), else UTC. |
| `WR_FORECAST_SOURCE` | Forecast source the app uses until an admin chooses one at `/admin/settings` (the saved choice wins): `nbm` (default) or `ifs`. |
| `WR_FORECAST_SOURCES` | Comma-separated sources `/admin/settings` offers (default every one). |
| `WR_IFS_SNOW_RATIO` | IFS publishes snowfall as water equivalent; its snowfall layers show depth at this snow-to-water ratio (default `10`). |
| `WR_IFS_UPSAMPLE` | Spatial densifying factor for the 0.25° IFS grid (default `4`). |
| `WR_DECODED_STORE` | `0` keeps decoded forecast frames (NBM and NAQFC) in each worker's memory (as float32) instead of the shared memory-mapped files below. |
| `CACHE_DIR` / `WR_AUTH_DIR` / `LOG_DIR` | State locations (default `/data`). |

