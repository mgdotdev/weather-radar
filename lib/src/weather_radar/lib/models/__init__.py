"""Weather-layer ensembles.

NBM (the National Blend of Models GRIB grid, see lib.nbm) is the app's only
weather source for the animated layers; air quality is a separate NAQFC path
(lib.aqi) handled by its own endpoints.
"""


def ensemble_kinds():
    """Map public `kind` -> ensemble class: "observation" (instantaneous or
    per-interval values), "accumulation" (a cumulative running total) and
    "vector" (a two-component field, the wind)."""
    from .nbm_model import NBMObservationEnsemble, NBMAccumulationEnsemble, NBMVectorEnsemble
    return {
        "observation": NBMObservationEnsemble,
        "accumulation": NBMAccumulationEnsemble,
        "vector": NBMVectorEnsemble,
    }
