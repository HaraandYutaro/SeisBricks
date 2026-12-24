"""WaveformFrame: the GUI-independent, plot-ready view of one chain output.

``app/`` must not import PySide6 (architecture_layers.svg), and
``app/window_registry.py`` hands waveform payloads to window *handles*
through a Protocol — so the payload type has to live down here rather than
in ``ui/output/``.

Axis resolution deliberately reproduces the existing conventions rather than
inventing new ones (prompt3.md タスク4):

* ``fs`` / ``dt`` / ``interval`` / ``source`` / ``distance`` come from the
  same ``getattr`` defaults as
  ``src/plotting/wrapper.py::PlotterWrapperMixin._resolve_metadata``.
* the time slice + ``t_sec`` are ``wrapper.py::seismogram``'s.
* ``spacing_array`` (per-trace horizontal position) follows
  ``src/plotting/backends/matplotlib_backend.py::_seismogram_impl``: the
  ``distance`` array when its length matches the trace count, otherwise
  ``interval * arange(n_traces)``.
* the title is ``wrapper.py::_build_title``'s ``f"{name} [{AXIS}] {analysis}"``.

The one thing this adds on top is ``horizontal``: whether ``spacing_array``
is a horizontal coordinate (``"x"``), an along-line arc length (``"s"``), or
a bare channel index (``"index"``). ``specs/ui/sensor_geometry_schema.md`` §1
forbids mixing ``x`` and ``s`` silently, so the axis label must say which
one is on screen; ``SensorGeometry.coordinate_system.horizontal`` decides it
when a geometry is available, and schema §2's npz rule
(``x_distance`` -> ``"x"``, else ``distance`` -> ``"s"``) decides it when
one is not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from src.seisbricks.core.model.geometry import SensorGeometry

Horizontal = Literal["x", "s", "index", "offset"]

_LABELS: dict[Horizontal, str] = {
    "x": "水平距離 x [m]",
    "s": "測線沿い距離 s [m]",
    "index": "チャンネル位置 [m](座標系不明)",
    # prompt18 確認事項(5): CMP ギャザーの横軸は測線上の位置ではなく
    # **ショット-受振器間のオフセット**。既存 3 種のどれでもないので、
    # 自由文字列で上書きできるようにするのではなく種類を 1 つ足す
    # (specs/ui/sensor_geometry_schema.md §1「座標系を黙って混ぜない」)。
    "offset": "オフセット [m]",
}


@dataclass(frozen=True)
class WaveformFrame:
    """One immutable snapshot of a lane's chain output, ready to draw."""

    values: np.ndarray
    """(n_traces, n_samples), already time-sliced."""

    t_sec: np.ndarray
    """(n_samples,) absolute time of each column, in seconds."""

    spacing_array: np.ndarray
    """(n_traces,) horizontal position of each trace."""

    interval: float
    source: float | None
    """Source position on the same arc-length axis as ``spacing_array``."""

    horizontal: Horizontal
    title: str
    name: str
    axis: str
    analysis: str
    unit: str | None = None
    y_label_override: str | None = None
    """縦軸ラベルの差し替え。``None`` なら従来どおり ``"時間 [s]"``。

    NMO 補正後ギャザー (plan38) のように、縦軸が**補正後の時刻**である
    フレームだけがここを埋める。描画側 (``WiggleView.set_frame`` /
    ``ImageFrameView`` / ``MplHost`` / ``PlotDefaults``) は既に
    ``frame.y_label`` から引いているので、ここ 1 か所で 4 経路に効く。
    """

    @property
    def n_traces(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_samples(self) -> int:
        return int(self.values.shape[1])

    @property
    def x_label(self) -> str:
        return _LABELS[self.horizontal]

    @property
    def y_label(self) -> str:
        return self.y_label_override or "時間 [s]"


def resolve_horizontal(data: Any, geometry: SensorGeometry | None) -> Horizontal:
    """Which coordinate system ``spacing_array`` is expressed in."""
    if geometry is not None:
        return geometry.coordinate_system.horizontal
    if getattr(data, "x_distance", None) is not None:
        return "x"
    if getattr(data, "distance", None) is not None:
        return "s"
    return "index"


def build_waveform_frame(
    data: Any,
    *,
    axis: str = "y",
    geometry: SensorGeometry | None = None,
    t: tuple[float, float] | None = None,
) -> WaveformFrame:
    """Normalize a chain output (``SingleProcesser``-shaped) into a frame."""
    values = np.asarray(getattr(data, axis))
    if values.ndim != 2:
        raise ValueError(
            f"axis {axis!r} of {type(data).__name__} is not a 2-D "
            f"(n_traces, n_samples) array (got shape {values.shape})"
        )

    # _resolve_metadata (wrapper.py:1123) — same getattr defaults.
    fs = float(getattr(data, "fs", 1.0))
    dt = 1.0 / fs
    interval = float(getattr(data, "interval", 1.0))
    source = getattr(data, "source", None)
    distance = getattr(data, "distance", None)

    n_samples = values.shape[1]
    if t is None:
        step_from, step_to = 0, n_samples
    else:
        step_from = int(max(0, t[0]) * fs)
        step_to = int(min(n_samples, t[1] * fs))
    sliced = values[:, step_from:step_to]
    t_sec = np.arange(step_from, step_to) * dt

    n_traces = sliced.shape[0]
    spacing_array = _resolve_spacing_array(distance, n_traces, interval)

    name = str(getattr(data, "name", ""))
    analysis = str(getattr(data, f"analysis_{axis}", ""))
    return WaveformFrame(
        values=sliced,
        t_sec=t_sec,
        spacing_array=spacing_array,
        interval=interval,
        source=float(source) if source is not None else None,
        horizontal=resolve_horizontal(data, geometry),
        # _build_title (wrapper.py:1131) with agc=False.
        title=f"{name} [{axis.upper()}] {analysis}",
        name=name,
        axis=axis,
        analysis=analysis,
        unit=getattr(data, "unit", None),
    )


def _resolve_spacing_array(distance: Any, n_traces: int, interval: float) -> np.ndarray:
    """_seismogram_impl's "距離配列の確定" branch, without the print()."""
    if distance is None:
        return interval * np.arange(n_traces, dtype=float)
    array = np.asarray(distance, dtype=float)
    if array.ndim != 1 or array.shape[0] != n_traces:
        return interval * np.arange(n_traces, dtype=float)
    return array
