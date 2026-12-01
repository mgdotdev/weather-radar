"""An independent, scalar reference implementation of the EPA NowCast.

Production computes NowCast for a whole (hours, points) matrix at once
(aqi._nowcast_matrix). This is the plain one-series version — written the way the
EPA describes it — which the tests compare the vectorized code against.
"""
from weather_radar.lib import aqi


def nowcast_concentration(recent):
    """`recent` = concentrations ordered MOST-RECENT first (len up to
    aqi.NOWCAST_HOURS). None = missing hour. Returns the NowCast concentration, or
    None if it can't be computed per the EPA data-sufficiency rule."""
    vals = list(recent)[:aqi.NOWCAST_HOURS]
    # Data sufficiency: need >=2 of the 3 most recent hours.
    recent3 = [v for v in vals[:3] if v is not None and 0 <= v < 9999]
    if len(recent3) < 2:
        return None
    present = [v for v in vals if v is not None and 0 <= v < 9999]
    if len(present) < 2:
        return None
    cmax = max(present)
    cmin = min(present)
    if cmax <= 0:
        return 0.0
    w = 1.0 - (cmax - cmin) / cmax
    if w < 0.5:
        w = 0.5
    num = 0.0
    den = 0.0
    for i, v in enumerate(vals):
        if v is None or v < 0 or v >= 9999:
            continue
        wi = w ** i
        num += wi * v
        den += wi
    if den <= 0:
        return None
    return num / den
