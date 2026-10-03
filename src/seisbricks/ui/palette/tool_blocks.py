"""Constants shared by ``ToolPalette`` (T3) and ``GridStackView`` (T4).

Split into its own module because T4's drop side needs the same
``op_id -> color`` mapping and the same MIME contract without importing the
whole palette widget tree (plan33 §4.5.3). Kept to ``QColor`` as its only Qt
dependency for the same reason.
"""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtGui import QColor

TOOL_MIME = "application/x-seismo-op-id"
"""plan33 §4.5.3. Payload is the op_id's UTF-8 bytes."""

TOOL_ORDER: tuple[str, ...] = (
    "core_bridge.remove_channels",
    "core_bridge.timepick",
    "core_bridge.mute_initial",
    "core_bridge.mute_subsequent",
    "core_bridge.mute_near_offset",
    "core_bridge.highpass",
    "core_bridge.lowpass",
    "core_bridge.bandpass",
    "core_bridge.gain_agc",
    "core_bridge.trace_amp_regularize",
    "core_bridge.wiener_deconv",
    "core_bridge.deconvolution_pred",
    "core_bridge.fk_filter",
)
"""plan33 §3.2 の表の表示順 (PDF p.4)."""

TOOL_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        "core_bridge.remove_channels",
        "core_bridge.timepick",
        "core_bridge.mute_initial",
        "core_bridge.mute_subsequent",
        "core_bridge.mute_near_offset",
    ),
    ("core_bridge.highpass", "core_bridge.lowpass", "core_bridge.bandpass"),
    ("core_bridge.gain_agc", "core_bridge.trace_amp_regularize"),
    (
        "core_bridge.wiener_deconv",
        "core_bridge.deconvolution_pred",
        "core_bridge.fk_filter",
    ),
)
"""区切りの空きを入れる単位 (PDF p.4 の 4 群)."""

TOOL_COLORS: dict[str, str] = {
    "core_bridge.remove_channels": "#3f3f3f",
    "core_bridge.timepick": "#3f3f3f",
    "core_bridge.mute_initial": "#8a8a8a",
    "core_bridge.mute_subsequent": "#979797",
    "core_bridge.mute_near_offset": "#a5a5a5",
    "core_bridge.highpass": "#d94fbf",
    "core_bridge.lowpass": "#b3339b",
    "core_bridge.bandpass": "#7b2fa8",
    "core_bridge.gain_agc": "#f07d20",
    "core_bridge.trace_amp_regularize": "#f5c518",
    "core_bridge.wiener_deconv": "#0f7fc4",
    "core_bridge.deconvolution_pred": "#25a0c8",
    "core_bridge.fk_filter": "#4cc3e8",
}
"""plan33 §3.2 の RGB 表そのまま。値は PDF 画像からの読み取り(§13 (9))。"""

DEFAULT_TOOL_COLOR = "#6b7280"
"""表に無い op (`core_bridge.sort_distance` / `synthetic.*`) の色。"""


def tool_color(op_id: str) -> QColor:
    return QColor(TOOL_COLORS.get(op_id, DEFAULT_TOOL_COLOR))


def ordered_op_ids(available: Iterable[str]) -> list[str]:
    """``TOOL_ORDER`` にあるものをその順で、残りは呼び手の渡した順のまま末尾へ。

    呼び手(``ToolPalette.set_registry``)は ``display_name`` 順で ``available``
    を渡すので、表に無い op はここでは並べ替えず ``display_name`` 順のまま
    末尾に続く(plan33 §13 (7))。
    """
    available = list(available)
    known = [op_id for op_id in TOOL_ORDER if op_id in available]
    known_set = set(known)
    rest = [op_id for op_id in available if op_id not in known_set]
    return known + rest
