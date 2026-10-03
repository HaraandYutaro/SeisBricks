"""Build SensorGeometry from existing sources (prompt2.md タスク7).

See docs/ui/sensor_geometry_schema.md §2「既存ソースからの構築規則」for the
two supported paths — JSON sidecar schema ``"1.0"``
(``src/converter/json_sidecar.py``) and npz / ``SingleProcesser``
attributes. When neither source has the data, both functions return
``None`` (§2 "どちらも無い" branch) rather than raising, since the UI must
still function on Data-index-only data (schema §2, §5).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.seisbricks.core.model.geometry import (
    Channels,
    CoordinateSystem,
    Provenance,
    SensorGeometry,
    Source,
    Spacing,
)

_VALID_ORIGINS = ("json", "excel", "npz", "fallback_default", "manual")


def _infer_channel_axis(count: int, x: Any, y: Any, z: Any) -> str:
    """Which waveform axis the position arrays line up 1:1 with (schema §2
    ``channels.axis``: "位置配列が1:1対応する波形軸")."""
    for axis_name, arr in (("y", y), ("x", x), ("z", z)):
        if isinstance(arr, np.ndarray) and arr.ndim >= 1 and arr.shape[0] == count:
            return axis_name
    return "y"


def from_single_processer(sp: Any) -> SensorGeometry | None:
    """npz / ``SingleProcesser`` attributes -> ``SensorGeometry`` (schema §2
    "npzから": ``x_distance`` があれば水平系 ``"x"``、無ければ ``distance``
    を使い ``"s"``。``z_distance`` が無ければ平坦面)."""
    x_distance = getattr(sp, "x_distance", None)
    distance = getattr(sp, "distance", None)

    if x_distance is not None:
        horizontal = "x"
        x_values = np.asarray(x_distance, dtype=float)
    elif distance is not None:
        horizontal = "s"
        x_values = np.asarray(distance, dtype=float)
    else:
        return None

    count = int(x_values.shape[0])
    if count == 0:
        return None

    z_distance = getattr(sp, "z_distance", None)
    z_values = (
        np.asarray(z_distance, dtype=float).tolist() if z_distance is not None else None
    )

    source_x = getattr(sp, "source_x", None)
    source_x_value = float(source_x) if source_x is not None else None

    origin = getattr(sp, "metadata_source", None)
    if origin not in _VALID_ORIGINS:
        origin = "npz"

    axis = _infer_channel_axis(
        count, getattr(sp, "x", None), getattr(sp, "y", None), getattr(sp, "z", None)
    )

    return SensorGeometry(
        obs_id=None,
        coordinate_system=CoordinateSystem(
            horizontal=horizontal, vertical="elevation", datum=None, unit="m"
        ),
        channels=Channels(
            count=count,
            index_base=1,
            axis=axis,
            x=x_values.tolist(),
            z=z_values,
            s=None,
            labels=None,
        ),
        source=Source(x=source_x_value, z=None, s=None),
        spacing=Spacing(
            sensor1_x=_optional_float(getattr(sp, "sensor1_x", None)),
            interval=_optional_float(getattr(sp, "interval", None)),
        ),
        provenance=Provenance(
            origin=origin,
            is_fallback=bool(getattr(sp, "metadata_is_fallback", False)),
            path=None,
        ),
    )


def from_json_sidecar_metadata(
    metadata: Any, *, path: str | None = None
) -> SensorGeometry | None:
    """``NormalizedMetadata`` (``src/converter/json_sidecar.py`` schema
    ``"1.0"``) -> ``SensorGeometry`` (schema §2 "sidecarから").

    ``metadata.{x,z}_distance`` and the optional ``distance`` are indexed in
    **total-channel** space (``num_sensor * n_components``) and must be
    sliced down to the primary axis first, exactly like
    ``src/io/dataset_loader.py::_metadata_to_dict`` does for the npz path —
    reusing its ``_parse_chs_range`` so the two paths can't drift apart on
    range-string syntax.
    """
    from src.io.dataset_loader import _parse_chs_range

    x_full = np.asarray(metadata.x_distance, dtype=float)
    z_full = np.asarray(metadata.z_distance, dtype=float)
    dist_full = (
        np.asarray(metadata.distance, dtype=float)
        if metadata.distance is not None
        else None
    )
    total_channels = int(z_full.shape[0]) if z_full.shape[0] > 0 else int(
        metadata.num_sensor
    )

    yi = _parse_chs_range(metadata.y_chs_range, total_channels)
    xi = _parse_chs_range(metadata.x_chs_range, total_channels)
    zi = _parse_chs_range(metadata.z_chs_range, total_channels)

    if yi is not None:
        axis, primary_idx = "y", yi
    elif xi is not None:
        axis, primary_idx = "x", xi
    elif zi is not None:
        axis, primary_idx = "z", zi
    else:
        axis, primary_idx = "y", None

    def to_primary_axis(arr: np.ndarray) -> np.ndarray:
        if primary_idx is None or arr.shape[0] == 0:
            return arr
        return arr[list(primary_idx)]

    x_values = to_primary_axis(x_full)
    count = int(x_values.shape[0])
    if count == 0:
        return None

    z_values = to_primary_axis(z_full)
    s_values = to_primary_axis(dist_full) if dist_full is not None else None

    return SensorGeometry(
        obs_id=str(metadata.obs_id) if metadata.obs_id is not None else None,
        coordinate_system=CoordinateSystem(
            horizontal="x", vertical="elevation", datum=None, unit="m"
        ),
        channels=Channels(
            count=count,
            index_base=1,
            axis=axis,
            x=x_values.tolist(),
            z=z_values.tolist() if z_values is not None else None,
            s=s_values.tolist() if s_values is not None else None,
            labels=None,
        ),
        source=Source(x=float(metadata.source_x), z=None, s=None),
        spacing=Spacing(
            sensor1_x=_optional_float(metadata.sensor1_x),
            interval=_optional_float(metadata.interval),
        ),
        provenance=Provenance(origin="json", is_fallback=False, path=path),
    )


def _optional_float(value: Any) -> float | None:
    return float(value) if value is not None else None
