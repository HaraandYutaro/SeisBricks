import math

import pytest
from pydantic import ValidationError

from src.seisbricks.core.model.geometry import SensorGeometry

VALID_JSON = {
    "_schema_version": "sensor_geometry/1.0",
    "obs_id": "1021",
    "coordinate_system": {
        "horizontal": "x",
        "vertical": "elevation",
        "datum": None,
        "unit": "m",
    },
    "channels": {
        "count": 3,
        "index_base": 1,
        "axis": "y",
        "x": [0.0, 0.15, 0.30],
        "z": [25.2, 25.2557, 25.3137],
        "s": [0.0, 0.15, 0.30],
        "labels": None,
    },
    "source": {"x": 8.925, "z": None, "s": None},
    "spacing": {"sensor1_x": 0.0, "interval": 0.15},
    "provenance": {
        "origin": "json",
        "is_fallback": False,
        "path": "sample_data/sg2/GEO_1021.json",
    },
}


def test_json_round_trip():
    geom = SensorGeometry.model_validate(VALID_JSON)
    dumped = geom.model_dump(mode="json", by_alias=True)
    assert dumped == VALID_JSON
    reparsed = SensorGeometry.model_validate(dumped)
    assert reparsed == geom


def test_defaults_when_optional_fields_omitted():
    minimal = {
        "coordinate_system": {"horizontal": "s"},
        "channels": {"count": 2, "axis": "x", "x": [0.0, 1.0]},
        "provenance": {"origin": "fallback_default", "is_fallback": True},
    }
    geom = SensorGeometry.model_validate(minimal)
    assert geom.schema_version == "sensor_geometry/1.0"
    assert geom.channels.z is None
    assert geom.channels.s is None
    assert geom.source.x is None
    assert geom.coordinate_system.vertical == "elevation"


def test_count_mismatch_rejected():
    bad = {
        **VALID_JSON,
        "channels": {**VALID_JSON["channels"], "count": 5},
    }
    with pytest.raises(ValidationError):
        SensorGeometry.model_validate(bad)


def test_z_length_mismatch_rejected():
    bad = {
        **VALID_JSON,
        "channels": {**VALID_JSON["channels"], "z": [1.0, 2.0]},
    }
    with pytest.raises(ValidationError):
        SensorGeometry.model_validate(bad)


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_non_finite_values_rejected(bad_value):
    bad = {
        **VALID_JSON,
        "channels": {
            **VALID_JSON["channels"],
            "x": [0.0, bad_value, 0.30],
        },
    }
    with pytest.raises(ValidationError):
        SensorGeometry.model_validate(bad)


def test_count_must_be_at_least_one():
    bad = {
        **VALID_JSON,
        "channels": {**VALID_JSON["channels"], "count": 0, "x": []},
    }
    with pytest.raises(ValidationError):
        SensorGeometry.model_validate(bad)


def test_x_may_be_non_monotonic():
    reversed_json = {
        **VALID_JSON,
        "channels": {**VALID_JSON["channels"], "x": [0.30, 0.15, 0.0]},
    }
    geom = SensorGeometry.model_validate(reversed_json)
    assert geom.channels.x == [0.30, 0.15, 0.0]
