"""Lane (data column) context menu: 削除 / グループ化.

``UImodify_v1.pdf`` p.2 gave this menu its first item (``削除 (remove)``,
prompt7.md タスク3); ``UImodify_v2.pdf`` p.4 adds the second — the two-line
popup a region selection opens, ``削除(delete)`` above
``[グループプロセッサー化]``. Grouping used to be reachable only through
``Ctrl+G``, i.e. only by someone who already knew it existed; p.4 is what
makes it a *visible* command (prompt11.md 目的).

The label is ``グループ化 (group)`` rather than the mock's
``グループプロセッサー化``: the left palette's section is ``Group tools``,
the model class is ``GroupLane`` and the existing status message already
says 「グループ化するにはデータ列を…」, so that is the word this GUI uses —
and it takes the 和文 + 括弧内に英語 shape ``削除 (remove)`` established.

Same shape as ``block_menu.py`` regardless: module-level constants for the
labels (tests reference the constants, not the literals) and a ``build_*``
function that constructs but does not show the menu.
"""

from __future__ import annotations

from PySide6.QtWidgets import QMenu, QWidget

REMOVE_LANE = "削除 (remove)"
MAKE_GROUP = "グループ化 (group)"

NEEDS_TWO_LANES = "グループ化するにはデータ列を 2 つ以上選択してください。"
"""Why ``グループ化`` is greyed out. The same sentence ``MainWindow.make_group``
puts in the status bar when ``Ctrl+G`` is pressed with too small a selection —
one gesture must not explain itself differently from the other."""


def build_lane_menu(
    parent: QWidget | None,
    *,
    lane_name: str,
    index: int,
    total: int,
    selected_lane_count: int = 0,
    remove_count: int = 1,
) -> tuple[QMenu, object, object]:
    """The data column menu (p.4), plus its two actions.

    ``setStatusTip`` echoes the column's ``名前 [i/n]`` label so the status
    bar confirms which column is about to go before the click lands. When
    ``削除`` acts on a multi-column selection (``remove_count`` > 1) the tip
    says how many columns go instead.

    ``グループ化`` is disabled below two selected columns rather than hidden:
    a hidden command teaches nothing, and the status tip is where the user
    finds out that the fix is to select more columns
    (the same treatment ``block_menu.py`` gives ``Delete in this data``).
    """
    menu = QMenu(parent)
    remove_action = menu.addAction(REMOVE_LANE)
    remove_action.setStatusTip(
        f"選択中の {remove_count} 列をパレットから削除します。"
        if remove_count > 1
        else f"{lane_name} [{index}/{total}] をパレットから削除します。"
    )

    group_action = menu.addAction(MAKE_GROUP)
    enough = selected_lane_count >= 2
    group_action.setEnabled(enough)
    group_action.setStatusTip(
        f"選択中の {selected_lane_count} 列を 1 つのグループにまとめます。"
        if enough
        else NEEDS_TWO_LANES
    )
    return menu, remove_action, group_action
