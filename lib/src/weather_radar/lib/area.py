import math

# Spacing (km) between sample points. NBM's native grid is ~2.5 km, so sampling
# finer than this only produces redundant points.
SAMPLE_STEP_KM = 2.5

# Fixed global sampling lattice step, in degrees, derived from SAMPLE_STEP_KM
# using the latitude-independent km->deg factor. A constant degree step keeps the
# sample lattice globally aligned, so overlapping areas (at any center/size/zoom)
# sample exactly the same points.
LATTICE_STEP_DEG = SAMPLE_STEP_KM / 110.574


class Coordinate:
    def __init__(self, x, y):
        self.x = round(x, 7)
        self.y = round(y, 7)

    def __str__(self):
        return f'{self.y},{self.x}'

    def __repr__(self):
        return f'"{str(self)}"'


class MapCoordinate(Coordinate):
    def __init__(self, lat, lon):
        super().__init__(x=lon, y=lat)

    @property
    def lat(self):
        return self.y

    @property
    def lon(self):
        return self.x


class CoordinateArea:
    """A rectangle on the map (center + width/height in km) and the lattice of
    sample points that covers it."""

    def __init__(self, center: MapCoordinate, width: float, height: float):
        self.center = center
        self.width = max(width, SAMPLE_STEP_KM)
        self.height = max(height, SAMPLE_STEP_KM)

    @property
    def index_bounds(self):
        """Inclusive integer lattice-index rectangle (i0, i1, j0, j1) covering
        this area, on the global lattice where coord = (i*step, j*step). i is
        the latitude index, j the longitude index. Used by map_coordinates and the bounds.

        `width` is the LONGITUDE extent and `height` the LATITUDE extent (the
        [lon,lat] convention the client uses when it sizes a drawn/viewport
        box), so width converts via the longitude factor (cos-corrected) and
        height via the latitude factor."""
        dlon = dkm_to_dlon(self.width, self.center.lat)   # width  -> lon degrees
        dlat = dkm_to_dlat(self.height)                   # height -> lat degrees
        lon0 = self.center.lon - dlon / 2
        lat0 = self.center.lat - dlat / 2
        step = LATTICE_STEP_DEG
        i0 = math.floor(lat0 / step)
        i1 = math.ceil((lat0 + dlat) / step)
        j0 = math.floor(lon0 / step)
        j1 = math.ceil((lon0 + dlon) / step)
        return i0, i1, j0, j1

    @property
    def bounds(self):
        """The REQUESTED geographic rectangle (w/e/s/n lon/lat) for this area —
        the lattice extent from index_bounds. This is what the user asked for
        (a drawn box / viewport), Used to clamp the rendered field + area-outline box to the requested shape."""
        i0, i1, j0, j1 = self.index_bounds
        step = LATTICE_STEP_DEG
        return {
            "s": i0 * step, "n": i1 * step,
            "w": j0 * step, "e": j1 * step,
        }

    @property
    def requested_bounds(self):
        """The EXACT drawn/viewport rectangle (w/e/s/n lon/lat): center ± half
        the width/height spans, with NO snapping to the sampling lattice.

        Unlike `bounds`, this does not round outward to lattice lines. Use it
        to size the user-facing area-outline box so it matches what the user
        actually drew — `bounds`/`index_bounds` legitimately round OUTWARD (via
        floor/ceil) so the sample set fully covers the box, but that outward
        snap (up to one ~2.5 km lattice step per side) would otherwise inflate
        the displayed box beyond the drawn rectangle.

        `width` is the LONGITUDE extent and `height` the LATITUDE extent (the
        [lon,lat] convention the client uses when sizing a box), matching the
        axis assignment in `index_bounds`."""
        dlon = dkm_to_dlon(self.width, self.center.lat)   # width  -> lon degrees
        dlat = dkm_to_dlat(self.height)                   # height -> lat degrees
        return {
            "s": self.center.lat - dlat / 2,
            "n": self.center.lat + dlat / 2,
            "w": self.center.lon - dlon / 2,
            "e": self.center.lon + dlon / 2,
        }

    @property
    def map_coordinates(self):
        # Generate coordinates as (integer lattice index * step) rather than by
        # repeatedly adding `step`. Integer indexing avoids floating-point
        # accumulation drift, so a given lattice cell has the EXACT same
        # coordinate value for every area that includes it — regardless of
        # center, size, or zoom. That exact-equality keeps overlapping areas
        # sampling identical points.
        i0, i1, j0, j1 = self.index_bounds
        step = LATTICE_STEP_DEG
        return (
            MapCoordinate(lat=i * step, lon=j * step)
            for i in range(i0, i1 + 1)
            for j in range(j0, j1 + 1)
        )


def dkm_to_dlat(km):
    return km / 110.574


def dkm_to_dlon(km, lat):
    return km / (111.320 * math.cos(math.radians(lat)))
