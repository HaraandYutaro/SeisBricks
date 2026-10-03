"""Analysis block context menu: ブロックを消去 (``UImodify_v9.pdf`` p.1).

Same shape as ``stage_menu.py`` / ``lane_menu.py``: a module-level label
constant (tests reference the constant, not the literal), and a ``build_*``
that constructs but does not show the menu.

The one action is undoable (``GroupController.remove_analysis()`` applies a
``RemoveAnalysisBlock`` Command), so this menu asks no confirmation — the
same treatment every other 削除 command in this grid gets.
"""

from __future__ import annotations

from PySide6.QtWidgets import QMenu, QWidget

DELETE_ANALYSIS_BLOCK = "ブロックを消去 (delete block)"


def build_analysis_menu(
    parent: QWidget | None, *, analysis_name: str
) -> tuple[QMenu, object]:
    """The analysis block menu (v9 p.1), plus its one action."""
    menu = QMenu(parent)
    delete_action = menu.addAction(DELETE_ANALYSIS_BLOCK)
    delete_action.setStatusTip(f"{analysis_name} をキャンバスから消去します。")
    return menu, delete_action
