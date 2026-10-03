"""Constants shared by ``GroupToolPalette`` (T1) and ``GridStackView`` (T2).

This constant table is decided by ``plan45.md`` §3.5, not by a PDF mockup —
no PDF covers the ``Group tools`` section (plan45 §0.0), and its values are
still pending user confirmation (``plan45.md`` §13 Q1). Split into its own
module, mirroring ``tool_blocks.py``, so T2's drop side (``GridStackView``)
can pull ``GROUP_TOOL_MIME`` and the color table without importing the
palette widget tree. Kept to ``QColor`` as its only Qt dependency for the
same reason.
"""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtGui import QColor

GROUP_TOOL_MIME = "application/x-seismo-group-op-id"
"""plan45 §3.5 / D2. Payload is the op_id's UTF-8 bytes. Kept distinct from
``TOOL_MIME`` so ``GridStackView``'s drag handlers stay mutually exclusive on
a single ``hasFormat`` check instead of validating ``op_id`` after the fact."""

GROUP_TOOL_ORDER: tuple[str, ...] = (
    # 1. gather の整形
    "group.cmp_gathering",
    "group.cmp_cc",
    # 2. 表面波
    "group.dispersion_curve",
    "group.surface_wave_inversion",
    # 3. 初動走時
    "group.traveltime_tomography",
    # 4. 反射法
    "group.nmo_correction",
    "group.fk_migration",
    "group.kirchhoff_migration",
    # 5. その他
    "group.geomet_align_stack",
    "group.backscatter_distribution",
)
"""plan45.md §3.5 の表示順."""

GROUP_TOOL_GROUPS: tuple[tuple[str, ...], ...] = (
    ("group.cmp_gathering", "group.cmp_cc"),
    ("group.dispersion_curve", "group.surface_wave_inversion"),
    ("group.traveltime_tomography",),
    ("group.nmo_correction", "group.fk_migration", "group.kirchhoff_migration"),
    ("group.geomet_align_stack", "group.backscatter_distribution"),
)
"""区切りの空きを入れる単位 (plan45.md §3.5 の 5 群)."""

GROUP_TOOL_COLORS: dict[str, str] = {
    "group.cmp_gathering": "#2f855a",
    "group.cmp_cc": "#38a169",
    "group.dispersion_curve": "#2c7a7b",
    "group.surface_wave_inversion": "#319795",
    "group.traveltime_tomography": "#2b6cb0",
    "group.nmo_correction": "#4c51bf",
    "group.fk_migration": "#5a67d8",
    "group.kirchhoff_migration": "#7f9cf5",
    "group.geomet_align_stack": "#718096",
    "group.backscatter_distribution": "#a0aec0",
}
"""plan45.md §3.5 の RGB 表そのまま(PDF ではなく本書が固定した値。§13 Q1 で確認待ち)。"""

DEFAULT_GROUP_TOOL_COLOR = "#6b7280"
"""表に無い op (`group.synthetic_*`) の色。"""


def group_tool_color(op_id: str) -> QColor:
    return QColor(GROUP_TOOL_COLORS.get(op_id, DEFAULT_GROUP_TOOL_COLOR))


def ordered_group_op_ids(available: Iterable[str]) -> list[str]:
    """``GROUP_TOOL_ORDER`` にあるものをその順で、残りは呼び手の渡した順のまま末尾へ。

    呼び手(``GroupToolPalette._rebuild_blocks``)は ``display_name`` 順で
    ``available`` を渡すので、表に無い op はここでは並べ替えず
    ``display_name`` 順のまま末尾に続く(``tool_blocks.ordered_op_ids`` と
    同じ規約)。
    """
    available = list(available)
    known = [op_id for op_id in GROUP_TOOL_ORDER if op_id in available]
    known_set = set(known)
    rest = [op_id for op_id in available if op_id not in known_set]
    return known + rest
