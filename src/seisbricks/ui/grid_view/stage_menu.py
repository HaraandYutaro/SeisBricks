"""Stage (解析ブロックの内部行) context menu: 結果を表示.

``UImodify_v4.pdf`` p.1 は「この欄をクリックすると、cmp 重合した結果の
波形が表示される」と書き、矢印は展開した解析ブロックの **Stage 行**を
指している。実際の開く操作は**ダブルクリック**にした (シングルクリックは
R14 —— 各列の波形ウィンドウにピックを重ねる —— が既に乗っており、
``BlockItem`` / ``LaneHeaderItem`` も「開く」はダブルクリックだから;
prompt18 確認事項(2)、ユーザ確認済み)。ダブルクリックは見つけにくい
操作なので、同じ命令をこのメニューにも置く。

Same shape as ``lane_menu.py`` / ``row_menu.py``: module-level label
constants (tests reference the constants, not the literals), a ``build_*``
that constructs but does not show the menu, and the 和文 + 括弧内に英語
format established by ``削除 (remove)``.

``結果を表示`` は**常に押せる**。「まだ Run していない」「その解析結果は
プレビュー非対応」を判定できるのは結果を持つ Controller だけで、View は
それを知らない —— 押した結果としてステータスバーに理由が出る
(``MainWindow._on_stage_activated``)。
"""

from __future__ import annotations

from PySide6.QtWidgets import QMenu, QWidget

PREVIEW_STAGE = "結果を表示 (preview)"


def build_stage_menu(
    parent: QWidget | None, *, stage_name: str
) -> tuple[QMenu, object]:
    """The stage row menu (prompt18 タスク5), plus its one action."""
    menu = QMenu(parent)
    preview_action = menu.addAction(PREVIEW_STAGE)
    preview_action.setStatusTip(
        f"{stage_name} の結果をポップアップで表示します"
        "(ダブルクリックでも開きます)。"
    )
    return menu, preview_action
