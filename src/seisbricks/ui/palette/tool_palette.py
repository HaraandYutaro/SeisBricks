"""ToolPalette: the ``Tools`` section (prompt3.md タスク5, prompt33_3 p.4).

Lists the single-shot processing ops from the ``OpRegistry`` as a block
palette (PDF v12 p.4): colored, ordered blocks instead of a plain list.
Selecting one (click, threshold未満) makes ``ParamDock`` generate that op's
form; pressing and dragging past the threshold starts a ``QDrag`` so T4's
drop side can place the op directly on the grid. Either way this stays a
dumb announcer — building the form / placing the block is the controller's
(or T4's) job.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QMimeData, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QDrag, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.seisbricks.core.ops.registry import OpRegistry, ProcessingOp
from src.seisbricks.ui.grid_view.gestures import DRAG_THRESHOLD_PX
from src.seisbricks.ui.palette.tool_blocks import (
    TOOL_GROUPS,
    TOOL_MIME,
    ordered_op_ids,
    tool_color,
)

_BLOCK_MIN_HEIGHT = 24
_GROUP_GAP = 10


class ToolBlockButton(QWidget):
    """One PDF-style block: colored background, white text, drag source."""

    clicked = Signal(str)
    dragStarted = Signal(str)
    dragEnded = Signal(str)

    def __init__(
        self, op_id: str, display_name: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.op_id = op_id
        self.display_name = display_name
        self._color = tool_color(op_id)
        self._selected = False
        self._dragging = False
        self._press_pos: QPoint | None = None
        self._drag_started = False
        self.setMinimumHeight(_BLOCK_MIN_HEIGHT)
        self.setToolTip(op_id)

    def sizeHint(self) -> QSize:
        return QSize(self.width(), _BLOCK_MIN_HEIGHT)

    def set_selected(self, selected: bool) -> None:
        self._selected = bool(selected)
        self.update()

    def set_dragging(self, dragging: bool) -> None:
        self._dragging = bool(dragging)
        self.update()

    def _build_mime_data(self) -> QMimeData:
        """MIME を組み立てるだけの部分 (plan33 §4.5.3)。テストが直接検証する。"""
        mime = QMimeData()
        mime.setData(TOOL_MIME, QByteArray(self.op_id.encode("utf-8")))
        return mime

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self._color)
        if self._dragging:
            color = color.darker(130)
        painter.setBrush(color)
        if self._selected:
            pen = painter.pen()
            pen.setColor(QColor("#ffffff"))
            pen.setWidth(2)
            painter.setPen(pen)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
        rect = self.rect().adjusted(1, 1, -1, -1)
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.display_name)
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position().toPoint()
            self._drag_started = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._press_pos is not None and not self._drag_started:
            travelled = (event.position().toPoint() - self._press_pos).manhattanLength()
            if travelled >= DRAG_THRESHOLD_PX:
                self._drag_started = True
                self.set_dragging(True)
                self.dragStarted.emit(self.op_id)
                drag = QDrag(self)
                drag.setMimeData(self._build_mime_data())
                drag.setPixmap(self.grab())
                drag.exec(Qt.DropAction.CopyAction)
                self.set_dragging(False)
                self.dragEnded.emit(self.op_id)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._drag_started:
            self.clicked.emit(self.op_id)
        self._press_pos = None
        self._drag_started = False
        super().mouseReleaseEvent(event)


class ToolPalette(QWidget):
    """A block palette of ops (click to select, drag to place)."""

    toolSelected = Signal(str)

    def __init__(
        self, parent: QWidget | None = None, *, registry: OpRegistry | None = None
    ) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(8, 4, 8, 6)
        self._layout.setSpacing(4)
        self._layout.addStretch(1)
        self._registry: OpRegistry | None = None
        self._blocks: list[ToolBlockButton] = []
        self._selected_op_id: str | None = None
        if registry is not None:
            self.set_registry(registry)

    def set_registry(self, registry: OpRegistry) -> None:
        self._registry = registry
        for block in self._blocks:
            block.setParent(None)
            block.deleteLater()
        self._blocks = []
        # remove the trailing stretch so we can rebuild it after the blocks
        self._layout.takeAt(self._layout.count() - 1)

        display_ordered = [
            op.op_id
            for op in sorted(registry, key=lambda o: o.display_name)
            if not getattr(op, "palette_hidden", False)
        ]
        op_ids = ordered_op_ids(display_ordered)
        group_boundaries = {group[-1] for group in TOOL_GROUPS if group}

        for op_id in op_ids:
            op = registry.get(op_id)
            block = ToolBlockButton(op.op_id, op.display_name, self)
            block.clicked.connect(self._on_block_clicked)
            self._layout.addWidget(block)
            self._blocks.append(block)
            if op_id in group_boundaries:
                self._layout.addSpacing(_GROUP_GAP)

        self._layout.addStretch(1)
        self._selected_op_id = None

    @property
    def registry(self) -> OpRegistry | None:
        return self._registry

    def op_ids(self) -> list[str]:
        return [block.op_id for block in self._blocks]

    def selected_op_id(self) -> str | None:
        return self._selected_op_id

    def selected_op(self) -> ProcessingOp | None:
        op_id = self.selected_op_id()
        if op_id is None or self._registry is None:
            return None
        return self._registry.get(op_id)

    def select_op(self, op_id: str) -> bool:
        for block in self._blocks:
            if block.op_id == op_id:
                self._set_selected(op_id)
                self.toolSelected.emit(op_id)
                return True
        return False

    def clear_selection(self) -> None:
        self._set_selected(None)

    def _set_selected(self, op_id: str | None) -> None:
        self._selected_op_id = op_id
        for block in self._blocks:
            block.set_selected(block.op_id == op_id)

    def _on_block_clicked(self, op_id: str) -> None:
        self._set_selected(op_id)
        self.toolSelected.emit(op_id)
