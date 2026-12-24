"""SensorGeometry: typed view of specs/ui/sensor_geometry_schema.md §2.

This module owns the type definition, validation, and JSON round-trip of
``SensorGeometry`` only. Constructing one from existing sources (JSON sidecar
schema "1.0" / npz attributes) is the responsibility of ``adapters/``
(prompt2) and is intentionally not implemented here. ``DerivedGeometry``
(schema §3, ``GroundModel.geometry``) is implemented in prompt2 alongside
``GroundModel``.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "sensor_geometry/1.0"


def _all_finite(values: list[float] | None) -> list[float] | None:
    if values is None:
        return None
    for v in values:
        if not math.isfinite(v):
            raise ValueError("values must be finite (NaN/inf are not allowed)")
    return values


class CoordinateSystem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    horizontal: Literal["x", "s"]
    vertical: Literal["elevation", "depth"] = "elevation"
    datum: float | None = None
    unit: Literal["m"] = "m"

    @model_validator(mode="after")
    def _check_datum_finite(self) -> "CoordinateSystem":
        if self.datum is not None and not math.isfinite(self.datum):
            raise ValueError("coordinate_system.datum must be finite")
        return self


class Channels(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int = Field(ge=1)
    index_base: Literal[1, 0] = 1
    axis: Literal["x", "y", "z"]
    x: list[float]
    z: list[float] | None = None
    s: list[float] | None = None
    labels: list[str] | None = None

    @model_validator(mode="after")
    def _check_lengths_and_finiteness(self) -> "Channels":
        if len(self.x) != self.count:
            raise ValueError(
                f"channels.x length ({len(self.x)}) must equal "
                f"channels.count ({self.count})"
            )
        _all_finite(self.x)
        for name in ("z", "s"):
            values = getattr(self, name)
            if values is not None:
                if len(values) != self.count:
                    raise ValueError(
                        f"channels.{name} length ({len(values)}) must equal "
                        f"channels.count ({self.count})"
                    )
                _all_finite(values)
        if self.labels is not None and len(self.labels) != self.count:
            raise ValueError(
                f"channels.labels length ({len(self.labels)}) must equal "
                f"channels.count ({self.count})"
            )
        return self


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x: float | None = None
    z: float | None = None
    s: float | None = None

    @model_validator(mode="after")
    def _check_finite(self) -> "Source":
        for name in ("x", "z", "s"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"source.{name} must be finite")
        return self


class Spacing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sensor1_x: float | None = None
    interval: float | None = None

    @model_validator(mode="after")
    def _check_finite(self) -> "Spacing":
        for name in ("sensor1_x", "interval"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"spacing.{name} must be finite")
        return self


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    origin: Literal["json", "excel", "npz", "fallback_default", "manual"]
    is_fallback: bool
    path: str | None = None


class SensorGeometry(BaseModel):
    """Pydantic model of ``sensor_geometry/1.0`` (schema doc §2).

    ``_schema_version`` is exposed under its JSON key via an alias since
    pydantic treats leading-underscore attribute names as private. Construct
    either via the alias (``SensorGeometry.model_validate(json_dict)``) or by
    field name (``SensorGeometry(schema_version=..., ...)``); serialize with
    ``model_dump(mode="json", by_alias=True)`` to get the ``_schema_version``
    key back.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: Literal["sensor_geometry/1.0"] = Field(
        default=SCHEMA_VERSION, alias="_schema_version"
    )
    obs_id: str | None = None
    coordinate_system: CoordinateSystem
    channels: Channels
    source: Source = Field(default_factory=Source)
    spacing: Spacing = Field(default_factory=Spacing)
    provenance: Provenance

    def canonical_json(self) -> str:
        """Deterministic JSON used for fingerprinting (prompt2)."""
        return self.model_dump_json(by_alias=True)
