"""``GroundModel.geometry`` auto-generation for group analyses
(prompt6.md タスク8, specs/ui/sensor_geometry_schema.md §3/§4).

Schema §4 is explicit that the derived geometry must come from the
**chain-output** ``SensorGeometry``, not from the raw ``ShotDataRef``:
``TraceEditor.remove`` deletes channels together with their
``distance``/``x_distance``/``z_distance``, so a group whose lanes have a
"Remove ch" block upstream has fewer sensors than its files claim. Every
function here therefore takes ``ShotInput``s (which carry the geometry the
executor computed at the chain tip) and never re-reads a file.

The generation rule itself already lives in
``core/ground_model.py::DerivedGeometry.from_sensor_geometries`` — schema
§3, written to match ``_build_common_geometry`` without ``core/`` importing
``mixins/``. This module's job is only to (a) collect the geometries, (b)
work out the ``dz`` the tomography grid actually used so the two agree, and
(c) wrap the averaged array as a ``GroundModel`` (p.69's unified output).

``dz`` is the subtle part. ``_build_common_geometry`` derives it from the
*vertical* extent the per-shot tomography grids spanned
(``z_top - z_bottom`` over ``nz-1``), whereas ``from_sensor_geometries``
defaults it to ``dx``. When the tomography result is available its own grid
states the value; :func:`derived_geometry_for` passes it through so the two
routes land on the same ``z_range``.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from src.seisbricks.core.ground_model import DerivedGeometry, GroundModel
from src.seisbricks.core.model.geometry import SensorGeometry
from src.seisbricks.core.ops.group_registry import ShotInput


def collect_geometries(shots: Iterable[ShotInput]) -> list[SensorGeometry]:
    """Chain-output geometries, skipping shots that have none (§2 の
    "どちらも無い" 分岐)."""
    return [shot.geometry for shot in shots if shot.geometry is not None]


def derived_geometry_for(
    shots: Sequence[ShotInput],
    *,
    nx: int,
    nz: int,
    dx: float | None = None,
    dz: float | None = None,
) -> DerivedGeometry | None:
    """Schema §3 の ``DerivedGeometry``, or ``None`` when no shot has a
    geometry at all (the caller then raises a Caution rather than
    inventing coordinates)."""
    geometries = collect_geometries(shots)
    if not geometries:
        return None
    return DerivedGeometry.from_sensor_geometries(
        geometries, nx=nx, nz=nz, dx=dx, dz=dz
    )


def _grid_dz(result: Any) -> float | None:
    """``dz`` the group tomography's common grid actually used."""
    grid = (result or {}).get("grid") if isinstance(result, dict) else None
    if not isinstance(grid, dict):
        return None
    dz = grid.get("dz")
    try:
        dz = float(dz)
    except (TypeError, ValueError):
        return None
    return dz if np.isfinite(dz) and dz > 0.0 else None


def _fallback_geometry(nx: int, nz: int) -> DerivedGeometry:
    """A unit grid for the "no geometry anywhere" case (p.72 fallback).

    Deliberately a *stated* fallback rather than a guess dressed up as
    data: ``x_range``/``z_range`` are index-space, the surface is flat, and
    the caller has already raised the Caution that says so.
    """
    return DerivedGeometry(
        x_range=(0.0, float(max(nx - 1, 1))),
        z_range=(-float(max(nz - 1, 1)), 0.0),
        nx=nx,
        nz=nz,
        dx=1.0,
        dz=1.0,
        z_positive_down=False,
        datum=0.0,
        surface_z=tuple([0.0] * nx),
        source_positions=(),
        lane_ranges=(),
    )


def ground_model_from_tomography(
    result: Any,
    *,
    shots: Sequence[ShotInput],
    nx: int,
    nz: int,
    input_axis: str,
    fallbacks: dict[str, str] | None = None,
    name: str = "s wave velocity",
    unit: str = "ms^-1",
) -> GroundModel:
    """Wrap a group tomography result as p.69's unified output shape.

    ``preprocess`` records what the lanes went through, taken from the
    representative shot's ``analysis_{axis}`` string — the same field
    ``app/waveform_frame.py`` puts in a plot title — so the saved model
    says how its input was processed without a second bookkeeping path.
    """
    array = np.asarray((result or {}).get("velocity_model"), dtype=float)
    if array.ndim != 2:
        raise ValueError(
            "traveltime_tomography が (nz, nx) の velocity_model を返しません "
            f"(shape={array.shape})"
        )

    geometry = derived_geometry_for(
        shots, nx=array.shape[1], nz=array.shape[0], dz=_grid_dz(result)
    )
    if geometry is None:
        # 幾何が 1 列も無い: Caution は上流で出ているので、ここでは宣言的な
        # 退避グリッドを付けて解析を継続する (p.72: kill しない)。
        geometry = _fallback_geometry(array.shape[1], array.shape[0])

    return GroundModel(
        array=array,
        name=name,
        unit=unit,
        geometry=geometry,
        input_axis=input_axis,
        preprocess=_preprocess_label(shots, input_axis),
    )


def _preprocess_label(shots: Sequence[ShotInput], axis: str) -> str:
    for shot in shots:
        label = getattr(shot.data, f"analysis_{axis}", None)
        if label:
            return str(label)
    return ""
