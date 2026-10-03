"""Block context menu: 部分削除 / 全削除 (prompt4.md タスク4, R8).

``Seismo_UI.pdf`` p.29-32 is the sequence this implements: select part of a
Block's span, right-click, and choose between

``Delete in this data``  drop the op from **the selected data columns only**
                         — the remainder splits into display-order
                         contiguous Blocks (INV-5), so a hole punched in the
                         middle of a 3-column ``Gain`` leaves two boxes and
                         a hole punched at either end leaves one (端は連結
                         維持).
``Delete in all data``   drop the whole Block from every column it covers.

Labels keep the PDF's English wording alongside the Japanese, the way
``ParamDock`` keeps ``Go`` / ``change`` / ``Exit``: the English half is what
the mock a user has in front of them says, the Japanese half is the
前提コンテキスト's UI 表示言語. Tests reference the module constants rather
than the literals so the wording can move without breaking them.
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtWidgets import QMenu, QWidget

from src.seisbricks.core.model.ids import LaneId

DELETE_IN_THIS_DATA = "この列から削除 (Delete in this data)"
DELETE_IN_ALL_DATA = "全列から削除 (Delete in all data)"


def build_block_menu(
    parent: QWidget | None,
    *,
    selected_lanes: Sequence[LaneId],
    span_size: int,
) -> tuple[QMenu, object, object]:
    """The two-item menu for a Block, plus its two actions.

    ``Delete in this data`` is disabled with nothing selected — with no
    columns chosen it would either mean "delete nothing" or silently become
    ``Delete in all data``, and quietly widening a destructive edit is the
    one behaviour this menu exists to prevent.
    """
    menu = QMenu(parent)
    this_data = menu.addAction(DELETE_IN_THIS_DATA)
    all_data = menu.addAction(DELETE_IN_ALL_DATA)

    count = len(selected_lanes)
    this_data.setEnabled(count > 0)
    if count:
        this_data.setStatusTip(f"選択中の {count} 列からこのブロックを外します。")
    all_data.setStatusTip(f"{span_size} 列すべてからこのブロックを削除します。")
    return menu, this_data, all_data
