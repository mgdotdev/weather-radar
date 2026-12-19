"""Weather-layer ensembles.

The ensembles are handed a forecast source (lib.source: the NBM, or ECMWF's IFS)
and fit whatever it serves; they hold nothing model-specific. Air quality is a
separate NAQFC path (lib.aqi) handled by its own endpoints.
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
