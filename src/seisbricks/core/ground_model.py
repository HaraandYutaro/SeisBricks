"""GroundModel / DerivedGeometry (prompt2.md タスク5).

``DerivedGeometry`` is ``specs/ui/sensor_geometry_schema.md`` §3: a *saved
derived value*, generated once from one or more chain-output-side
``SensorGeometry`` (§4 — never from the raw ``ShotDataRef`` side, because
ops like ``TraceEditor.remove`` change the geometry mid-chain) plus the grid
granularity an analysis op declares. It is not itself an input.

``GroundModel`` is the array + that derived geometry + enough bookkeeping
(``input_axis``, ``preprocess``) to round-trip through both an npz file and
the FWI side's ``VelocityModel2D`` without inventing a third
coordinate convention (schema §3 "変換規約").
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import numpy as np

from src.io.params import interp_extrap, interp_extrap_array

from src.seisbricks.core.model.geometry import SensorGeometry

Range = tuple[float, float]
Point = tuple[float, float]


@dataclass(frozen=True)
class DerivedGeometry:
    """specs/ui/sensor_geometry_schema.md §3."""

    x_range: Range
    z_range: Range
    nx: int
    nz: int
    dx: float
    dz: float
    z_positive_down: bool
    datum: float
    surface_z: tuple[float, ...]
    source_positions: tuple[Point, ...]
    lane_ranges: tuple[Range, ...]

    def __post_init__(self) -> None:
        if self.nx < 1 or self.nz < 1:
            raise ValueError(f"nx, nz must be >= 1 (got nx={self.nx}, nz={self.nz})")
        if len(self.surface_z) != self.nx:
            raise ValueError(
                f"surface_z length ({len(self.surface_z)}) must equal nx ({self.nx})"
            )

    @classmethod
    def from_sensor_geometries(
        cls,
        geometries: list[SensorGeometry],
        *,
        nx: int,
        nz: int,
        dx: float | None = None,
        dz: float | None = None,
    ) -> "DerivedGeometry":
        """Schema §3 「生成規則」, replicating
        ``src/mixins/group/traveltime_tomography.py::_build_common_geometry``'s
        approach (union horizontal extent, datum-referenced vertical extent,
        x-pooled surface interpolation) without depending on it directly —
        core/ does not import mixins/.
        """
        if not geometries:
            raise ValueError("from_sensor_geometries requires at least one geometry")
        if nx < 1 or nz < 1:
            raise ValueError(f"nx, nz must be >= 1 (got nx={nx}, nz={nz})")

        lane_ranges: list[Range] = []
        lane_datums: list[float] = []
        all_x: list[float] = []
        all_z: list[float] = []
        source_positions: list[Point] = []
        x_min = float("inf")
        x_max = float("-inf")

        for geometry in geometries:
            xs = geometry.channels.x
            zs = geometry.channels.z if geometry.channels.z is not None else [0.0] * len(xs)
            lane_ranges.append((min(xs), max(xs)))
            lane_datums.append(max(zs))
            all_x.extend(xs)
            all_z.extend(zs)

            lo, hi = min(xs), max(xs)
            if geometry.source.x is not None:
                lo = min(lo, geometry.source.x)
                hi = max(hi, geometry.source.x)
            x_min = min(x_min, lo)
            x_max = max(x_max, hi)

        if dx is None:
            dx = (x_max - x_min) / max(nx - 1, 1)
        if dz is None:
            dz = dx

        depth_extent = (nz - 1) * dz
        z_top = max(lane_datums)
        z_bottom = min(d - depth_extent for d in lane_datums)
        if not np.isfinite(dz) or dz <= 0.0:
            dz = 1.0
            depth_extent = (nz - 1) * dz
            z_bottom = min(d - depth_extent for d in lane_datums)

        x_range = (x_min, x_max)
        x_centers = np.linspace(x_min, x_max, nx)

        xs_arr = np.round(np.asarray(all_x, dtype=float), 6)
        zs_arr = np.asarray(all_z, dtype=float)
        xs_unique = np.unique(xs_arr)
        zs_unique = np.array(
            [zs_arr[np.isclose(xs_arr, xu, atol=1e-6)].mean() for xu in xs_unique]
        )
        # K7-a: 規則 5 の両端はクランプではなく端区間の勾配で外挿する
        # (00_vocabulary.md §3.2 / sensor_geometry_schema.md §3)。
        surface_z = interp_extrap_array(x_centers, xs_unique, zs_unique)

        for geometry in geometries:
            if geometry.source.x is None:
                continue
            source_z = geometry.source.z
            if source_z is None:
                # 規則 6: surface_z と同じ補間曲線上の値を採る。
                source_z = interp_extrap(
                    geometry.source.x, xs_unique, zs_unique
                )
            source_positions.append((geometry.source.x, source_z))

        return cls(
            x_range=x_range,
            z_range=(z_bottom, z_top),
            nx=nx,
            nz=nz,
            dx=float(dx),
            dz=float(dz),
            z_positive_down=False,
            datum=z_top,
            surface_z=tuple(float(v) for v in surface_z),
            source_positions=tuple(source_positions),
            lane_ranges=tuple(lane_ranges),
        )


_SAVEABLE_STR_FIELDS = ("name", "unit", "input_axis", "preprocess")


@dataclass
class GroundModel:
    """core/model/model_class.svg「GroundModel (p.69)」."""

    array: np.ndarray
    name: str
    unit: str
    geometry: DerivedGeometry
    input_axis: str
    preprocess: str

    def __post_init__(self) -> None:
        if self.array.ndim != 2:
            raise ValueError(f"array must be 2D (got ndim={self.array.ndim})")
        if self.array.shape != (self.geometry.nz, self.geometry.nx):
            raise ValueError(
                f"array.shape {self.array.shape} must equal "
                f"(geometry.nz, geometry.nx) = "
                f"({self.geometry.nz}, {self.geometry.nx})"
            )

    # ------------------------------------------------------------------
    # npz round trip (schema §6: flatten DerivedGeometry, no allow_pickle)
    # ------------------------------------------------------------------
    def _to_npz_dict(self) -> dict[str, np.ndarray]:
        g = self.geometry
        return {
            "array": self.array,
            "name": np.asarray(self.name),
            "unit": np.asarray(self.unit),
            "input_axis": np.asarray(self.input_axis),
            "preprocess": np.asarray(self.preprocess),
            "geometry_x_range": np.asarray(g.x_range, dtype=float),
            "geometry_z_range": np.asarray(g.z_range, dtype=float),
            "geometry_nx": np.asarray(g.nx),
            "geometry_nz": np.asarray(g.nz),
            "geometry_dx": np.asarray(g.dx, dtype=float),
            "geometry_dz": np.asarray(g.dz, dtype=float),
            "geometry_z_positive_down": np.asarray(g.z_positive_down),
            "geometry_datum": np.asarray(g.datum, dtype=float),
            "geometry_surface_z": np.asarray(g.surface_z, dtype=float),
            "geometry_source_positions": np.asarray(
                g.source_positions, dtype=float
            ).reshape(-1, 2),
            "geometry_lane_ranges": np.asarray(g.lane_ranges, dtype=float).reshape(
                -1, 2
            ),
        }

    def save_npz(self, dir: str, savename: str) -> str:
        """Atomic save, mirroring ``TraceEditor.save``'s tmp-file +
        ``os.replace`` pattern (prompt2.md タスク5)."""
        if not os.path.exists(dir):
            os.makedirs(dir)
        filepath = os.path.join(dir, savename + ".npz")
        payload = self._to_npz_dict()
        fd, tmppath = tempfile.mkstemp(suffix=".npz", dir=dir)
        os.close(fd)
        try:
            np.savez_compressed(tmppath, **payload)
            os.replace(tmppath, filepath)
        except BaseException:
            if os.path.exists(tmppath):
                os.remove(tmppath)
            raise
        return filepath

    @classmethod
    def load_npz(cls, filepath: str) -> "GroundModel":
        with np.load(filepath, allow_pickle=False) as f:
            geometry = DerivedGeometry(
                x_range=tuple(f["geometry_x_range"].tolist()),
                z_range=tuple(f["geometry_z_range"].tolist()),
                nx=int(f["geometry_nx"]),
                nz=int(f["geometry_nz"]),
                dx=float(f["geometry_dx"]),
                dz=float(f["geometry_dz"]),
                z_positive_down=bool(f["geometry_z_positive_down"]),
                datum=float(f["geometry_datum"]),
                surface_z=tuple(f["geometry_surface_z"].tolist()),
                source_positions=tuple(
                    (float(x), float(z)) for x, z in f["geometry_source_positions"]
                ),
                lane_ranges=tuple(
                    (float(lo), float(hi)) for lo, hi in f["geometry_lane_ranges"]
                ),
            )
            return cls(
                array=f["array"],
                name=str(f["name"]),
                unit=str(f["unit"]),
                geometry=geometry,
                input_axis=str(f["input_axis"]),
                preprocess=str(f["preprocess"]),
            )
