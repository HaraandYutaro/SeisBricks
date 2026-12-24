"""build_geometry_frame: 単ショット波形ポップアップの「ジオメトリ」図のための
描画データ ``GeometryFrame`` を組み立てる純関数 (prompt51 タスク1)。

表示範囲 2 つはユーザ指定である (2026-10-18): 横軸はセンサーと震源の両方で
決め、縦軸はセンサー標高だけで決める。この非対称を「改善」しない。

欠けた ``x_distance`` / ``z_distance`` の既定値規則は
:func:`src.io.params.resolve_line_geometry` に委ね、ここでは決め直さない
(``00_vocabulary.md`` §1.2 / §3 が正本)。Qt は import しない
(app 層はヘッドレス、``ui`` 側が ``GeometryFrame`` を描画に使う)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.io.params import (
    InconsistentGeometryError,
    MissingParameterError,
    interp_extrap_array,
    is_provided,
    resolve_line_geometry,
)

__all__ = [
    "X_MARGIN",
    "Z_MARGIN_BELOW",
    "Z_MARGIN_ABOVE",
    "NO_ELEVATION_NOTE",
    "NO_HORIZONTAL_NOTE_FLAT",
    "NO_HORIZONTAL_NOTE_ARC",
    "GeometryFrame",
    "build_geometry_frame",
]

X_MARGIN = 1.0  # 横軸 = [min(distance_x, 震源) - 1.0, max(distance_x, 震源) + 1.0] (ユーザ指定)
Z_MARGIN_BELOW = 3.0  # 縦軸下端 = 最小 distance_z - 3.0 (ユーザ指定)
Z_MARGIN_ABOVE = 1.0  # 縦軸上端 = 最大 distance_z + 1.0 (ユーザ指定)

NO_ELEVATION_NOTE = "標高 (z_distance) が無いため、平坦面 (標高 0 m) として表示しています。"
NO_HORIZONTAL_NOTE_FLAT = (
    "水平位置 (x_distance) が無いため、distance (測線沿いの距離) を水平位置として表示しています。"
)
NO_HORIZONTAL_NOTE_ARC = (
    "水平位置 (x_distance) が無いため、distance と標高差から水平位置を概算しています。"
)


@dataclass(frozen=True)
class GeometryFrame:
    sensor_x: np.ndarray  # 1 次元。LineGeometry.receiver_x (並びはそのまま)
    sensor_z: np.ndarray  # 1 次元。LineGeometry.receiver_z (z_distance 無しなら全 0)
    source_x: float
    source_z: float
    surface_x: np.ndarray  # 地表面補間線の x (昇順)
    surface_z: np.ndarray  # 地表面補間線の標高
    x_range: tuple[float, float]  # 横軸の表示範囲 (左, 右) = (小, 大)
    z_range: tuple[float, float]  # 縦軸の表示範囲 (下, 上)
    z_floor: float  # 地中の塗りの下端 (z_range[0] より十分深い)
    has_horizontal: bool  # x_distance が与えられていたか
    has_elevation: bool  # z_distance が与えられていたか
    notes: tuple[str, ...]  # 図の下に出す注記 (無ければ空タプル)


def build_geometry_frame(data: object | None) -> GeometryFrame | None:
    if data is None:
        return None
    try:
        line = resolve_line_geometry(data)
    except (MissingParameterError, InconsistentGeometryError):
        return None

    sensor_x = np.asarray(line.receiver_x, dtype=float)
    sensor_z = np.asarray(line.receiver_z, dtype=float)
    if sensor_x.size == 0:
        return None
    source_x = float(line.source_x)
    source_z = float(line.source_z)

    has_horizontal = is_provided(data, "x_distance")
    has_elevation = is_provided(data, "z_distance") and (
        np.asarray(data.z_distance).ravel().size == sensor_x.size
    )

    x_range = (
        min(sensor_x.min(), source_x) - X_MARGIN,
        max(sensor_x.max(), source_x) + X_MARGIN,
    )
    z_range = (
        sensor_z.min() - Z_MARGIN_BELOW,
        sensor_z.max() + Z_MARGIN_ABOVE,
    )

    xs_u, inverse = np.unique(np.round(sensor_x, 6), return_inverse=True)
    zs_u = np.array(
        [sensor_z[inverse == i].mean() for i in range(xs_u.size)], dtype=float
    )
    surface_x = np.concatenate(([x_range[0]], xs_u, [x_range[1]]))
    surface_z = interp_extrap_array(surface_x, xs_u, zs_u)

    z_floor = z_range[0] - 10.0 * max(
        x_range[1] - x_range[0], z_range[1] - z_range[0], 1.0
    )

    notes: list[str] = []
    if not has_horizontal:
        notes.append(NO_HORIZONTAL_NOTE_ARC if has_elevation else NO_HORIZONTAL_NOTE_FLAT)
    if not has_elevation:
        notes.append(NO_ELEVATION_NOTE)

    return GeometryFrame(
        sensor_x=sensor_x,
        sensor_z=sensor_z,
        source_x=source_x,
        source_z=source_z,
        surface_x=surface_x,
        surface_z=surface_z,
        x_range=x_range,
        z_range=z_range,
        z_floor=z_floor,
        has_horizontal=has_horizontal,
        has_elevation=has_elevation,
        notes=tuple(notes),
    )
