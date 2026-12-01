"""Weather-layer ensembles.

NBM (the National Blend of Models GRIB grid, see lib.nbm) is the app's only
weather source for the animated layers; air quality is a separate NAQFC path
(lib.aqi) handled by its own endpoints.
"""


def ensemble_kinds():
    """Map public `kind` -> ensemble class: "observation" (instantaneous or
    per-interval values) and "accumulation" (a cumulative running total)."""
    from .nbm_model import NBMObservationEnsemble, NBMAccumulationEnsemble
    return {
        "observation": NBMObservationEnsemble,
        "accumulation": NBMAccumulationEnsemble,
    }
