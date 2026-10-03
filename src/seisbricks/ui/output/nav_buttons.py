"""``◁`` / ``▷``: プロットの左右端に浮かせる 1 手送りボタン
(prompt18 タスク4 から prompt23b タスク2 が切り出したもの)。

``UImodify_v4.pdf`` p.2 と ``UImodify_v5.pdf`` p.5 は同じ形の送りボタンを
描いている —— 波形の gather を送る窓 (:class:`~src.seisbricks.ui.output.
gather_window.GatherPreviewWindow`) と、分散イメージを送る窓
(:class:`~src.seisbricks.ui.output.dispersion_window.
DispersionPickingWindow`) である。**見た目が同じでなければならない**以上、
寸法と字の大きさを 2 か所に置くわけにはいかない (prompt23b 確認事項(1):
共通化する)。

レイアウトに入れずプロットの**上に浮かせる**のが要点で、行として挟むと
プロットがその分痩せる。したがって :func:`arrow_button` が作るボタンの親は
プロットではなく**窓そのもの**で、位置は :func:`place_arrow_buttons` が
``resizeEvent`` / ``showEvent`` のたびに置き直す。
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, QSize
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QToolButton, QWidget

PREV_LABEL = "◁"
NEXT_LABEL = "▷"
BUTTON_WIDTH = 34
BUTTON_HEIGHT = 46
BUTTON_MARGIN = 8

FONT_SCALE = 1.6
"""中抜き三角を「大きめ」に見せるための倍率 (v4 p.2 の見た目)。"""


def arrow_button(parent: QWidget, text: str, tip: str) -> QToolButton:
    """プロットに重ねる中抜き三角を 1 つ作る。

    ``parent`` は**窓**である (プロットではない) —— 浮かせるため。
    """
    button = QToolButton(parent)
    button.setText(text)
    button.setToolTip(tip)
    button.setAutoRaise(True)
    button.setFixedSize(BUTTON_WIDTH, BUTTON_HEIGHT)
    font = QFont(button.font())
    font.setPointSizeF(max(font.pointSizeF(), 11.0) * FONT_SCALE)
    button.setFont(font)
    button.raise_()
    return button


def place_arrow_buttons(
    prev_button: QToolButton,
    next_button: QToolButton,
    *,
    origin: QPoint,
    size: QSize,
) -> None:
    """``prev`` / ``next`` をプロット矩形の左右端・上下方向の中央へ。

    ``origin`` / ``size`` はプロット領域を**窓の座標系で**表したもの
    (``widget.mapTo(window, QPoint(0, 0))`` と ``widget.size()``)。
    """
    top = origin.y() + (size.height() - BUTTON_HEIGHT) // 2
    prev_button.move(origin.x() + BUTTON_MARGIN, top)
    next_button.move(
        origin.x() + size.width() - BUTTON_WIDTH - BUTTON_MARGIN, top
    )
    prev_button.raise_()
    next_button.raise_()
