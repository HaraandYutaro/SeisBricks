"""Row (processing row) context menu: 行を削除.

``UImodify_v3.pdf`` p.1 only asks for a way to *create* an empty row —
the ``[+]`` in the gutter and the clickable gap between rows. Being able to
make something you cannot unmake is a trap, though: without this menu the
only way back is ``Ctrl+Z``, which stops being available as soon as another
edit lands on top. So the gutter's ``row N`` label gets the mirror command
(prompt13.md 仕様の確認事項(3)、ユーザ確認済み).

**Empty rows only.** Deleting a row that carries blocks is R8's job
(``Delete in this data`` / ``Delete in all data``), and that path has to
split spans per INV-5 — implementing "delete the row and everything on it"
here would be a second, subtly different answer to the same question.

Same shape as ``lane_menu.py`` / ``block_menu.py``: module-level label
constants (tests reference the constants, not the literals), a ``build_*``
that constructs but does not show the menu, and the 和文 + 括弧内に英語
format established by ``削除 (remove)``.
"""

from __future__ import annotations

from PySide6.QtWidgets import QMenu, QWidget

REMOVE_ROW = "行を削除 (remove row)"

ROW_NOT_EMPTY = "この行にはブロックがあります。ブロック側の 削除 を使ってください。"
"""Why ``行を削除`` is greyed out. Points at the command that *does* apply,
the way ``lane_menu.NEEDS_TWO_LANES`` points at the fix for its own
disabled entry."""


def build_row_menu(
    parent: QWidget | None,
    *,
    row_index: int,
    is_empty: bool,
) -> tuple[QMenu, object]:
    """The row menu (prompt13 タスク4), plus its one action.

    Disabled rather than hidden when the row has blocks: a hidden command
    teaches nothing, and the status tip is where the user finds out which
    command to reach for instead.
    """
    menu = QMenu(parent)
    remove_action = menu.addAction(REMOVE_ROW)
    remove_action.setEnabled(is_empty)
    remove_action.setStatusTip(
        f"空の row {row_index} を削除します。"
        if is_empty
        else ROW_NOT_EMPTY
    )
    return menu, remove_action
