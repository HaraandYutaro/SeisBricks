"""Build SensorGeometry from existing sources (prompt2.md タスク7).

See specs/ui/sensor_geometry_schema.md §2「既存ソースからの構築規則」for the
two supported paths — JSON sidecar schema ``"1.0"``
(``src/converter/json_sidecar.py``) and npz / ``SingleProcesser``
attributes. When neither source has the data, both functions return
``None`` (§2 "どちらも無い" branch) rather than raising, since the UI must
still function on Data-index-only data (schema §2, §5).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.io.params import (
    InconsistentGeometryError,
    derive_x_distance_from_arc,
    interp_extrap,
    is_provided,
)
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
        # B3 (00_vocabulary.md §7): 以前は ``source_x`` だけを読み、``s``
        # も ``z`` も常に ``None`` だった。``horizontal == "s"`` のとき
        # 下流 (``group_controller._pick_geometry``) が ``source.x`` へ
        # フォールバックするので、**水平座標値を弧長系として使っていた**。
        source=Source(
            x=_provided_float(sp, "source_x"),
            z=_provided_float(sp, "source_z"),
            s=_provided_float(sp, "source"),
        ),
        spacing=Spacing(
            # ``sensor1_x`` は ``sensor1`` へ改名された (§1.3 / K6)。
            # フィールド名は ``SensorGeometry`` の型定義のまま (T8/T10 の
            # 射程外) で、**値の取得元だけ**を正規名へ移す。
            sensor1_x=_provided_float(sp, "sensor1", "sensor1_x"),
            interval=_provided_float(sp, "interval"),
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

    # The per-channel arrays are optional since sidecar schema "1.1".
    x_full = np.asarray(metadata.x_distance or (), dtype=float)
    z_full = np.asarray(metadata.z_distance or (), dtype=float)
    dist_full = (
        np.asarray(metadata.distance, dtype=float)
        if metadata.distance is not None
        else None
    )
    total_channels = metadata.total_channels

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

    z_values = to_primary_axis(z_full) if z_full.size else None
    s_values = to_primary_axis(dist_full) if dist_full is not None else None

    x_values = to_primary_axis(x_full)
    if x_values.size:
        horizontal = "x"
        # Behavior kept as before the T8 rename: the datasheet's source
        # position (now ``metadata.source``) goes into ``Source.x``.
        source = Source(x=float(metadata.source), z=None, s=None)
    else:
        # No x_distance (the 2026-10-18 template never has one): describe the
        # line in arc length, like the npz path does (``horizontal="s"``).
        # The horizontal coordinates are *not* derived here — SensorGeometry
        # holds no derived values; ``line_coordinates`` derives them on read.
        if s_values is None and metadata.sensor1 is not None and metadata.interval is not None:
            n = len(primary_idx) if primary_idx is not None else int(metadata.num_sensor)
            s_values = float(metadata.sensor1) + np.arange(n) * float(metadata.interval)
        if s_values is None or not s_values.size:
            return None
        horizontal = "s"
        x_values = s_values
        source = Source(
            x=_optional_float(metadata.source_x),
            z=_optional_float(metadata.source_z),
            s=float(metadata.source),
        )
    count = int(x_values.shape[0])

    return SensorGeometry(
        obs_id=str(metadata.obs_id) if metadata.obs_id is not None else None,
        coordinate_system=CoordinateSystem(
            horizontal=horizontal, vertical="elevation", datum=None, unit="m"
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
        source=source,
        spacing=Spacing(
            sensor1_x=_optional_float(metadata.sensor1),
            interval=_optional_float(metadata.interval),
        ),
        provenance=Provenance(origin="json", is_fallback=False, path=path),
    )


def _optional_float(value: Any) -> float | None:
    return float(value) if value is not None else None


def _provided_float(sp: Any, *names: str) -> float | None:
    """``names`` のうち**実際に与えられている**最初の値を float で返す。

    **``src/io/params.py`` の ``resolve_*`` を呼んではならない。** resolver は
    既定値を計算して返すので、ここで呼ぶと「与えられていない」情報が
    :class:`SensorGeometry` に焼き付く。``SensorGeometry`` はプロジェクト
    JSON にそのまま埋め込まれ **fingerprint にも入る**
    (``specs/ui/sensor_geometry_schema.md`` §6) ため、派生値を入れると
    幾何編集の検知が狂う。``is_provided`` は npz 由来の
    ``array(None, dtype=object)`` も未設定と判定する唯一の口である。

    複数名を渡せるのはレガシー名のためで、``sensor1`` → ``sensor1_x`` の
    ように「正規名 → レガシー名」の順に並べる。
    """
    for name in names:
        if is_provided(sp, name):
            return float(np.asarray(getattr(sp, name), dtype=float).ravel()[0])
    return None


def line_coordinates(geometry: SensorGeometry) -> dict[str, Any]:
    """``SensorGeometry`` から、受振器と震源を **1 つの座標系で** 取り出す。

    単体 / 群トモグラフィの格子と同じ規則 (``src.io.params.resolve_line_geometry``。
    2026-10-18 ユーザ決定):

    - ``horizontal == "x"``: そのまま水平系。震源は ``source.x``、無ければ
      ``source.s`` を ``channels.s -> channels.x`` 曲線上で水平へ写す。
    - ``horizontal == "s"`` で ``channels.z`` があれば、弧長と標高差から水平座標を
      概算して水平系にそろえる (``SensorGeometry`` には派生値を入れない決まり
      なので、概算はここで読むたびに行う)。震源は ``source.x`` があればそれ、
      無ければ ``source.s`` を弧長 -> 水平曲線上で写す。
    - ``channels.z`` も無ければ弧長系のまま (平坦測線)。

    Returns
    -------
    dict
        ``x`` (ndarray) / ``z`` (ndarray) / ``source`` (float | None)。
    """
    channels = geometry.channels
    x = np.asarray(channels.x, dtype=float)
    has_z = channels.z is not None and len(channels.z) == x.size
    z = np.asarray(channels.z, dtype=float) if has_z else np.zeros_like(x)
    src = geometry.source

    def _arc_to(curve_s: np.ndarray, curve_x: np.ndarray, s_value: float) -> float:
        if curve_s.size < 2:
            return float(s_value)
        return interp_extrap(float(s_value), curve_s, curve_x)

    if geometry.coordinate_system.horizontal == "x":
        source = src.x
        if source is None and src.s is not None:
            if channels.s is not None and len(channels.s) == x.size:
                source = _arc_to(np.asarray(channels.s, dtype=float), x, src.s)
            else:
                source = src.s
        return {"x": x, "z": z, "source": _optional_float(source)}

    if has_z:
        try:
            x_h = derive_x_distance_from_arc(x, z)
        except InconsistentGeometryError:
            x_h = None
        if x_h is not None:
            source = src.x
            if source is None and src.s is not None:
                source = _arc_to(x, x_h, src.s)
            return {"x": x_h, "z": z, "source": _optional_float(source)}

    source = src.s if src.s is not None else src.x
    return {"x": x, "z": z, "source": _optional_float(source)}
