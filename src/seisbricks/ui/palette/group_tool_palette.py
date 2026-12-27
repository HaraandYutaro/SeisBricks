"""GroupToolPalette: the ``Group tools`` section (prompt6.md タスク3, p.50).

A separate list from ``ToolPalette``. The mock has both sections visible at
once (p.46 onwards shows "tools" and "Group tools" stacked), and mixing
them into one list would let a single-shot filter be applied to a group —
or a tomography to a bare column — with nothing but a naming convention to
stop it.

The whole section is **disabled until a GroupLane is selected**
(prompt6.md タスク3: "GroupLane 選択時に有効化"). p.50's caption is
「マルチショットの解析ツールが新しく追加される」: these tools appear once
there is a group, and pressing one with a plain column selected would have
no meaning.

plan45 (prompt45_1): the section is now a block palette, matching
``ToolPalette`` (``GroupToolBlockButton`` subclasses ``ToolBlockButton``,
plan45 §4.7 D1) instead of a ``QListWidget``, so a block can also be
dragged (payload ``GROUP_TOOL_MIME``) onto a group's drop zones (T2).
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, QMimeData, Signal
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.core.ops.group_registry import GroupOp, GroupOpRegistry
from src.seisbricks.ui.palette.group_tool_blocks import (
    GROUP_TOOL_GROUPS,
    GROUP_TOOL_MIME,
    group_tool_color,
    ordered_group_op_ids,
)
from src.seisbricks.ui.palette.tool_palette import ToolBlockButton

_HINT_NO_GROUP = "グループ列を選択すると使用できます"
_HINT_READY = "Group tool を選び「解析を追加」で配置します"
_HINT_NO_GROUPS_YET = (
    "先にデータ列を 2 つ以上選び、一番上の「グループ化 (group)」を押してください"
)

_GROUP_GAP = 10


class GroupToolBlockButton(ToolBlockButton):
    """``Tools`` のブロックと同じ挙動で、色と MIME だけが Group tools のもの。

    ``ToolBlockButton.paintEvent`` は ``self._color`` を読み、
    ``mouseMoveEvent`` は ``self._build_mime_data()`` を多態で呼ぶ
    (``tool_palette.py:78, 105``)ので、この 2 点の override だけで色と
    積荷が完全に切り替わる。``tool_palette.py`` は 1 行も変えない
    (plan45.md §4.7 D1)。

    このクラスは ``ToolBlockButton`` を継承するため、将来
    ``tool_palette.py`` の drag/paint 挙動を変えると連動しうる
    (plan45.md §12 R7)。
    """

    def __init__(
        self, op_id: str, display_name: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(op_id, display_name, parent)
        self._color = group_tool_color(op_id)

    def _build_mime_data(self) -> QMimeData:
        mime = QMimeData()
        mime.setData(GROUP_TOOL_MIME, QByteArray(self.op_id.encode("utf-8")))
        return mime


class GroupToolPalette(QWidget):
    """A block palette of multi-shot analyses, gated on a group selection."""

    groupToolSelected = Signal(str)
    addAnalysisRequested = Signal(str)
    """op_id — 「解析を追加」 (p.51: グループにトモグラフィを置く)."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        registry: GroupOpRegistry | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 6)
        layout.setSpacing(4)

        self.blocks = QWidget(self)
        self._blocks_layout = QVBoxLayout(self.blocks)
        self._blocks_layout.setContentsMargins(0, 0, 0, 0)
        self._blocks_layout.setSpacing(4)
        self._blocks_layout.addStretch(1)
        layout.addWidget(self.blocks)

        self.add_button = QPushButton("解析を追加", self)
        self.add_button.clicked.connect(self._on_add)
        layout.addWidget(self.add_button)

        self.hint_label = QLabel(self)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #5a6472;")
        layout.addWidget(self.hint_label)

        self._registry: GroupOpRegistry | None = None
        self._button_widgets: list[GroupToolBlockButton] = []
        self._selected_op_id: str | None = None
        self._group_selected = False
        self._has_groups = False
        if registry is not None:
            self.set_registry(registry)
        self._update_enabled()

    # -- registry -------------------------------------------------------
    def set_registry(self, registry: GroupOpRegistry) -> None:
        self._registry = registry
        for block in self._button_widgets:
            block.setParent(None)
            block.deleteLater()
        self._button_widgets = []
        # remove the trailing stretch so we can rebuild it after the blocks
        self._blocks_layout.takeAt(self._blocks_layout.count() - 1)

        display_ordered = [
            op.op_id for op in sorted(registry, key=lambda o: o.display_name)
        ]
        op_ids = ordered_group_op_ids(display_ordered)
        group_boundaries = {group[-1] for group in GROUP_TOOL_GROUPS if group}

        for op_id in op_ids:
            op = registry.get(op_id)
            block = GroupToolBlockButton(op.op_id, op.display_name, self.blocks)
            block.setToolTip(self._tooltip(op))
            block.clicked.connect(self._on_block_clicked)
            self._blocks_layout.addWidget(block)
            self._button_widgets.append(block)
            if op_id in group_boundaries:
                self._blocks_layout.addSpacing(_GROUP_GAP)

        self._blocks_layout.addStretch(1)
        self._selected_op_id = None

    @staticmethod
    def _tooltip(op: GroupOp) -> str:
        """Show what the tool consumes and produces — the typed connection
        rules (p.70-72) are invisible otherwise."""
        ports = ", ".join(
            f"{name}: {'/'.join(port.accepts)}"
            for name, port in sorted(op.input_ports.items())
        )
        return f"{op.op_id}\n入力 — {ports}\n出力 — {op.output_type}"

    @property
    def registry(self) -> GroupOpRegistry | None:
        return self._registry

    def op_ids(self) -> list[str]:
        return [block.op_id for block in self._button_widgets]

    # -- gating ---------------------------------------------------------
    def set_group_selected(self, selected: bool) -> None:
        self._group_selected = bool(selected)
        self._update_enabled()

    def set_has_groups(self, has_groups: bool) -> None:
        self._has_groups = bool(has_groups)
        self._update_enabled()

    @property
    def is_enabled_for_group(self) -> bool:
        return self._group_selected

    def _update_enabled(self) -> None:
        self.blocks.setEnabled(self._group_selected)
        self.add_button.setEnabled(
            self._group_selected and self.selected_op_id() is not None
        )
        if self._group_selected:
            hint = _HINT_READY
        elif not self._has_groups:
            hint = _HINT_NO_GROUPS_YET
        else:
            hint = _HINT_NO_GROUP
        self.hint_label.setText(hint)

    # -- selection ------------------------------------------------------
    def selected_op_id(self) -> str | None:
        return self._selected_op_id

    def selected_op(self) -> GroupOp | None:
        op_id = self.selected_op_id()
        if op_id is None or self._registry is None:
            return None
        return self._registry.get(op_id)

    def select_op(self, op_id: str) -> bool:
        for block in self._button_widgets:
            if block.op_id == op_id:
                self._set_selected(op_id)
                self.groupToolSelected.emit(op_id)
                return True
        return False

    def clear_selection(self) -> None:
        self._set_selected(None)

    def _set_selected(self, op_id: str | None) -> None:
        self._selected_op_id = op_id
        for block in self._button_widgets:
            block.set_selected(block.op_id == op_id)
        self._update_enabled()

    def _on_block_clicked(self, op_id: str) -> None:
        self._set_selected(op_id)
        self.groupToolSelected.emit(op_id)

    def _on_add(self) -> None:
        op_id = self.selected_op_id()
        if op_id is not None and self._group_selected:
            self.addAnalysisRequested.emit(op_id)
