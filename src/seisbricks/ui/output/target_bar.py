"""TargetBar: ``UImodify_v4.pdf`` p.2 のターゲット送りスクロールバー
(prompt18 タスク3)。

見た目は横に長い角丸トラックの上を丸いハンドルが動くだけのものだが、
p.2 が要求しているのは**二重表現**である:

* **位置は値** —— ハンドルは target の**物理位置 [m]** に置く。両端の
  ラベルが ``[m]``、中央下の軸名が ``Distance[m]`` である以上、
  間隔が不均一な target 列を等間隔に並べてはいけない;
* **表示は index** —— ハンドルの上のラベルは ``CMP target (40/81)``、
  **1 始まり**の ``{index}/{total}``。

幾何は :func:`value_to_x` / :func:`x_to_value` / :func:`nearest_index` /
:func:`step_index` に**純関数として**切り出してある。``ui/grid_view/
layout.py`` と同じ流儀で、QApplication 無しに端の丸めやスナップ先を
テストできるようにするため。

配色は増やさない —— トラックは ``group_items`` のグループ枠の色、
ハンドルは Stage 行の 1 色目をそのまま借りる。

``axis_name`` / 空の ``unit_label`` (prompt39_3)
-------------------------------------------------
送る対象が距離とは限らない —— ``BackscatterWindow`` は **npz を 1 枚ずつ**
送るので、中央下は ``Distance[m]`` ではなく ``データ index`` になる。
既定値 (``axis_name="Distance"`` / ``unit_label="m"``) では出力文字列が
1 文字も変わらないので、``GatherPreviewWindow`` の見た目は不変である。
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from src.seisbricks.app.gather_frames import format_target
from src.seisbricks.ui.grid_view.group_items import (
    _FRAME_BORDER,
    _FRAME_FILL,
    _STAGE_COLORS,
)

__all__ = [
    "TargetBar",
    "format_target",
    "nearest_index",
    "step_index",
    "value_to_x",
    "x_to_value",
]

TRACK_FILL = _FRAME_FILL
TRACK_BORDER = _FRAME_BORDER
HANDLE_FILL = _STAGE_COLORS[0]
HANDLE_BORDER = _STAGE_COLORS[0].darker(130)
TEXT_COLOR = QColor(38, 30, 52)

SIDE_MARGIN = 46.0
"""トラックの左右に取る余白。ハンドルが端にいてもラベルが窓の外に
出ないだけの幅 (``Cmp target (40/81)`` の半分より広く取る)。"""

LABEL_HEIGHT = 17.0
TRACK_HEIGHT = 10.0
HANDLE_RADIUS = 7.0
END_LABEL_HEIGHT = 16.0
MIN_HEIGHT = LABEL_HEIGHT + 2 * HANDLE_RADIUS + 6.0 + END_LABEL_HEIGHT


# ------------------------------------------------------------- 純関数
def value_to_x(
    value: float, vmin: float, vmax: float, left: float, width: float
) -> float:
    """値 [m] -> トラック上の x。``vmin == vmax`` のときは中央。"""
    span = float(vmax) - float(vmin)
    if span == 0.0:
        return float(left) + float(width) / 2.0
    return float(left) + (float(value) - float(vmin)) / span * float(width)


def x_to_value(x: float, vmin: float, vmax: float, left: float, width: float) -> float:
    """x -> 値 [m]。:func:`value_to_x` の逆写像 (幅 0 なら ``vmin``)。"""
    if float(width) == 0.0:
        return float(vmin)
    span = float(vmax) - float(vmin)
    if span == 0.0:
        return float(vmin)
    return float(vmin) + (float(x) - float(left)) / float(width) * span


def nearest_index(value: float, targets: Sequence[float]) -> int:
    """``targets`` (昇順) の中で ``value`` に最も近いものの index。

    等間隔を仮定しない —— 現場の CMP は端で間隔が詰む。
    """
    array = np.asarray(targets, dtype=float)
    if array.size == 0:
        return 0
    return int(np.argmin(np.abs(array - float(value))))


def step_index(index: int, delta: int, count: int) -> int:
    """``index + delta``、両端でクランプ (``◁`` / ``▷`` の 1 手)。"""
    if count <= 0:
        return 0
    return max(0, min(int(index) + int(delta), int(count) - 1))


# ------------------------------------------------------------- ウィジェット
class TargetBar(QWidget):
    """target を左から右に並べたスクロールバー (v4 p.2)。"""

    indexChanged = Signal(int)
    """確定 —— クリック / ドラッグでその target に切り替える。"""

    indexPreviewed = Signal(int)
    """ホバー —— **ラベルだけ**が動く。表示中のデータは変えない。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        unit_label: str = "m",
        axis_name: str = "Distance",
    ) -> None:
        super().__init__(parent)
        self._targets = np.zeros(0, dtype=float)
        self._index = 0
        self._hover_index: int | None = None
        self._hover_x: float | None = None
        self._dragging = False
        self._label_for: Callable[[int], str] | None = None
        self.unit_label = unit_label
        self.axis_name = axis_name
        self.setMouseTracking(True)
        self.setMinimumHeight(int(MIN_HEIGHT))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    # -- 状態 ------------------------------------------------------------
    def set_series(
        self,
        targets: Sequence[float],
        *,
        label_for: Callable[[int], str] | None = None,
        unit_label: str | None = None,
    ) -> None:
        self._targets = np.asarray(targets, dtype=float)
        self._label_for = label_for
        if unit_label is not None:
            self.unit_label = unit_label
        self._index = min(self._index, max(0, self.count - 1))
        self._hover_index = None
        self._hover_x = None
        self.update()

    def set_index(self, index: int) -> None:
        """表示中 index を差し替える (信号は出さない —— 窓からの反映用)。"""
        self._index = step_index(index, 0, self.count)
        self.update()

    def set_hover(self, index: int | None) -> None:
        self._hover_index = None if index is None else step_index(index, 0, self.count)
        if index is None:
            self._hover_x = None
        self.update()

    @property
    def count(self) -> int:
        return int(self._targets.size)

    @property
    def index(self) -> int:
        return self._index

    @property
    def hover_index(self) -> int | None:
        return self._hover_index

    @property
    def targets(self) -> np.ndarray:
        return self._targets

    # -- 幾何 ------------------------------------------------------------
    def track_left(self) -> float:
        return SIDE_MARGIN

    def track_width(self) -> float:
        return max(1.0, float(self.width()) - 2 * SIDE_MARGIN)

    def track_center_y(self) -> float:
        return LABEL_HEIGHT + HANDLE_RADIUS + 2.0

    def x_for_index(self, index: int) -> float:
        if self.count == 0:
            return self.track_left()
        return value_to_x(
            float(self._targets[step_index(index, 0, self.count)]),
            float(self._targets[0]),
            float(self._targets[-1]),
            self.track_left(),
            self.track_width(),
        )

    def handle_x(self) -> float:
        """ハンドルの中心 x —— **表示中 target の値の位置**。"""
        return self.x_for_index(self._index)

    def index_at_x(self, x: float) -> int:
        if self.count == 0:
            return 0
        value = x_to_value(
            float(x),
            float(self._targets[0]),
            float(self._targets[-1]),
            self.track_left(),
            self.track_width(),
        )
        return nearest_index(value, self._targets)

    # -- 入力 ------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton or self.count == 0:
            super().mousePressEvent(event)
            return
        self._dragging = True
        self._commit(self.index_at_x(event.position().x()))
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.count == 0:
            super().mouseMoveEvent(event)
            return
        x = event.position().x()
        index = self.index_at_x(x)
        if self._dragging:
            self._commit(index)
        else:
            # ホバー: ラベルだけが動く。表示中 index は触らない。
            self._hover_x = x
            if index != self._hover_index:
                self._hover_index = index
                self.indexPreviewed.emit(index)
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._dragging = False
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.set_hover(None)
        super().leaveEvent(event)

    def _commit(self, index: int) -> None:
        self._hover_index = None
        self._hover_x = None
        if index == self._index:
            self.update()
            return
        self._index = index
        self.update()
        self.indexChanged.emit(index)

    # -- 描画 ------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        left, width = self.track_left(), self.track_width()
        center_y = self.track_center_y()

        track = QRectF(left, center_y - TRACK_HEIGHT / 2, width, TRACK_HEIGHT)
        painter.setPen(QPen(TRACK_BORDER))
        painter.setBrush(QBrush(TRACK_FILL))
        painter.drawRoundedRect(track, TRACK_HEIGHT / 2, TRACK_HEIGHT / 2)

        if self.count == 0:
            painter.end()
            return

        handle_x = self.handle_x()
        painter.setPen(QPen(HANDLE_BORDER))
        painter.setBrush(QBrush(HANDLE_FILL))
        painter.drawEllipse(QPointF(handle_x, center_y), HANDLE_RADIUS, HANDLE_RADIUS)

        painter.setPen(QPen(TEXT_COLOR))
        self._draw_index_label(painter, handle_x)
        self._draw_end_labels(painter, left, width, center_y)
        painter.end()

    def _draw_index_label(self, painter: QPainter, handle_x: float) -> None:
        """ハンドル (ホバー中はカーソル) の真上に ``CMP target (i/n)``。"""
        index = self._hover_index if self._hover_index is not None else self._index
        anchor = self._hover_x if self._hover_x is not None else handle_x
        text = self._text_for(index)
        font = QFont(painter.font())
        font.setBold(True)
        painter.setFont(font)
        half = 90.0
        # 端でラベルが窓の外に出ないよう、ウィンドウ幅の中に押し戻す。
        x = min(max(anchor - half, 0.0), max(0.0, float(self.width()) - 2 * half))
        painter.drawText(
            QRectF(x, 0.0, 2 * half, LABEL_HEIGHT),
            int(Qt.AlignmentFlag.AlignCenter),
            text,
        )

    def _draw_end_labels(
        self, painter: QPainter, left: float, width: float, center_y: float
    ) -> None:
        """左端下に最小 target、右端下に最大 target、中央下に軸名。"""
        font = QFont(painter.font())
        font.setBold(False)
        painter.setFont(font)
        top = center_y + HANDLE_RADIUS + 2.0
        painter.drawText(
            QRectF(0.0, top, left + 40.0, END_LABEL_HEIGHT),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            self.min_label(),
        )
        painter.drawText(
            QRectF(
                float(self.width()) - left - 40.0, top, left + 40.0, END_LABEL_HEIGHT
            ),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            self.max_label(),
        )
        painter.drawText(
            QRectF(left, top, width, END_LABEL_HEIGHT),
            int(Qt.AlignmentFlag.AlignCenter),
            self.axis_label(),
        )

    # -- ラベル文字列 (テストが読む) --------------------------------------
    def min_label(self) -> str:
        text = format_target(self._targets[0])
        return f"{text} [{self.unit_label}]" if self.unit_label else text

    def max_label(self) -> str:
        text = format_target(self._targets[-1])
        return f"{text} [{self.unit_label}]" if self.unit_label else text

    def axis_label(self) -> str:
        if not self.unit_label:
            return self.axis_name
        return f"{self.axis_name}[{self.unit_label}]"

    def index_label(self) -> str:
        index = self._hover_index if self._hover_index is not None else self._index
        return self._text_for(index)

    def _text_for(self, index: int) -> str:
        if self._label_for is not None:
            return self._label_for(index)
        return f"({index + 1}/{self.count})"
