"""GuideBar: 画面下部に常駐する吹き出しのガイド (plan56 §5.5)。"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

GUIDE_FILL = QColor(219, 232, 250)
GUIDE_EDGE = QColor(47, 85, 151)
TAIL_LENGTH = 12
TAIL_HALF_WIDTH = 10
CORNER = 10


class GuideBubble(QWidget):
    """しっぽが付いた吹き出し。

    しっぽは上辺の ``tail_x`` に上向きで出る。``tail_x`` が ``None`` なら、
    左辺の中央に左向きで出る (左パレットの部品を指すとき)。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tail_x: int | None = None
        row = QHBoxLayout(self)
        row.setContentsMargins(TAIL_LENGTH + 14, TAIL_LENGTH + 8, 12, 8)
        row.setSpacing(12)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        self.title_label = QLabel(self)
        font = self.title_label.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.25)
        self.title_label.setFont(font)
        self.body_label = QLabel(self)
        self.body_label.setWordWrap(True)
        # 文が 1 行でも 2 行でも帯の高さを変えない (グリッドが上下に動かないように)
        self.body_label.setMinimumHeight(2 * self.body_label.fontMetrics().lineSpacing())
        self.body_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        texts.addWidget(self.title_label)
        texts.addWidget(self.body_label)
        row.addLayout(texts, 1)
        self.locate_button = QPushButton("場所を表示", self)
        self.hide_button = QPushButton("ガイドを隠す", self)
        for button in (self.locate_button, self.hide_button):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(button)

    def set_tail_x(self, x: int) -> None:
        if x < 0:
            self.tail_x = None
        else:
            low = TAIL_LENGTH + CORNER + TAIL_HALF_WIDTH + 2
            self.tail_x = max(low, min(int(x), max(low, self.width() - low)))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        body = QPainterPath()
        body.addRoundedRect(
            QRectF(TAIL_LENGTH, TAIL_LENGTH,
                   self.width() - TAIL_LENGTH - 1, self.height() - TAIL_LENGTH - 1),
            CORNER, CORNER,
        )
        tail = QPainterPath()
        base = TAIL_LENGTH + 1
        if self.tail_x is None:
            y = (TAIL_LENGTH + self.height()) / 2
            points = [(base, y - TAIL_HALF_WIDTH), (1, y), (base, y + TAIL_HALF_WIDTH)]
        else:
            x = self.tail_x
            points = [(x - TAIL_HALF_WIDTH, base), (x, 1), (x + TAIL_HALF_WIDTH, base)]
        tail.addPolygon(QPolygonF([QPointF(px, py) for px, py in points]))
        tail.closeSubpath()
        painter.setPen(QPen(GUIDE_EDGE, 2))
        painter.setBrush(GUIDE_FILL)
        painter.drawPath(body.united(tail))
        painter.end()


class GuideBar(QWidget):
    """吹き出しと、隠したときの「ガイドを表示」ボタン。どちらか一方だけが見える。"""

    locateRequested = Signal()
    collapsedChanged = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self.bubble = GuideBubble(self)
        self.show_button = QPushButton("ガイドを表示", self)
        self.show_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        root.addWidget(self.bubble)
        root.addWidget(self.show_button, 0, Qt.AlignmentFlag.AlignRight)
        self._collapsed = False
        self.show_button.hide()
        self.bubble.locate_button.clicked.connect(lambda: self.locateRequested.emit())
        self.bubble.hide_button.clicked.connect(lambda: self._user_set(True))
        self.show_button.clicked.connect(lambda: self._user_set(False))

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        self.bubble.setVisible(not self._collapsed)
        self.show_button.setVisible(self._collapsed)

    def _user_set(self, collapsed: bool) -> None:
        self.set_collapsed(collapsed)
        self.collapsedChanged.emit(collapsed)

    def set_step(self, title: str, body: str, *, can_locate: bool) -> None:
        self.bubble.title_label.setText(title)
        self.bubble.body_label.setText(body)
        self.bubble.locate_button.setVisible(can_locate)

    def point_at(self, widget: QWidget) -> None:
        """しっぽを ``widget`` へ向ける (左にあれば左向き、上にあれば中央の真下)。"""
        center = widget.mapToGlobal(QPoint(widget.width() // 2, 0))
        self.bubble.set_tail_x(self.bubble.mapFromGlobal(center).x())


class TargetHighlight(QObject):
    """押す場所を太い枠で囲む。枠はマウスを通すので、下のボタンはそのまま押せる。"""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.target: QWidget | None = None
        self._frame: QFrame | None = None

    def set_target(self, target: QWidget | None) -> None:
        if target is self.target:
            return
        if self.target is not None:
            self.target.removeEventFilter(self)
        if self._frame is not None:
            self._frame.hide()
            self._frame.deleteLater()
            self._frame = None
        self.target = target
        if target is None:
            return
        frame = QFrame(target)
        frame.setObjectName("guideHighlight")
        frame.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        frame.setStyleSheet(
            "QFrame#guideHighlight { border: 3px solid #2f5597;"
            " border-radius: 4px; background: transparent; }"
        )
        frame.setGeometry(target.rect())
        frame.show()
        frame.raise_()
        self._frame = frame
        target.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if (
            watched is self.target
            and self._frame is not None
            and event.type() == QEvent.Type.Resize
        ):
            self._frame.setGeometry(self.target.rect())
        return False
