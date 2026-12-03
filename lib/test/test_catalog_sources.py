"""Every layer the app offers must be one NBM can actually serve.

NBM is the only weather source, so a layer it can't serve is a dropdown entry that
always draws an empty map. These tests pin that the catalog, its styling, the
single-point summary, the sample data and the forecast page never mention one.
"""
import re
import pathlib

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jinja2")

from weather_radar.lib import nbm                       # noqa: E402
import weather_radar.server.app as app                  # noqa: E402
from weather_radar.server import fixtures               # noqa: E402
import weather_radar.server.api.models as models_api    # noqa: E402

APP_DIR = pathlib.Path(app.__file__).parent
WEATHER = {key: spec for key, spec in app.MODEL_CATALOG.items() if spec[0] != app._AQI}


def test_the_catalog_is_not_empty_and_has_the_headline_layers():
    assert {"temperature", "snowfall-amount", "quantitative-precipitation", "wind-speed", "sky-cover"} <= set(WEATHER)


@pytest.mark.parametrize("key", sorted(WEATHER))
def test_every_weather_layer_is_served_by_nbm(key):
    kind, label, attribute = WEATHER[key]
    assert nbm.supports(attribute), f"{key!r} reads {attribute!r}, which NBM has no element for"
    if kind == app._VECTOR:                       # a vector layer is its components: each must be a servable element
        assert all(nbm.ELEMENTS[c]["accum"] is False for c in nbm.VECTORS[attribute])
        return
    assert nbm.ELEMENTS[attribute]["accum"] == (kind == app._ACCUMULATION) or kind == app._OBSERVATION


def test_the_layers_removed_for_having_no_source_stay_removed():
    gone = {"max-temperature", "min-temperature", "heat-index", "wind-chill", "probability-of-precipitation",
            "ice-accumulation", "ice-accumulation-rate", "pressure"}
    assert not (gone & set(app.MODEL_CATALOG))
    assert not (gone & set(app._CUSTOM_STYLE))


def test_every_style_entry_belongs_to_a_catalog_layer():
    unknown = set(app._CUSTOM_STYLE) - set(app.MODEL_CATALOG) - {"air-quality-pm25", "air-quality-ozone"}
    assert not unknown, f"styles for layers that aren't offered: {sorted(unknown)}"


def test_the_point_summary_only_offers_servable_attributes():
    for key, (kind, attribute) in models_api._POINT_ATTRIBUTES.items():
        assert nbm.supports(attribute), key
        assert kind in ("observation", "accumulation")


def test_sample_data_only_describes_servable_attributes():
    for attribute in fixtures._SPECS:
        assert attribute in ("pm25", "ozone") or nbm.supports(attribute), attribute


def test_the_forecast_page_only_names_servable_attributes():
    html = (APP_DIR / "forecast.html").read_text()
    for name in ("ACCUM_ATTRS", "TEMP_ATTRS"):
        body = re.search(rf"const {name} = new Set\(\[(.*?)\]\)", html, re.S).group(1)
        for attribute in re.findall(r'"([a-z-]+)"', body):
            assert nbm.supports(attribute), f"{name} mentions {attribute!r}"
