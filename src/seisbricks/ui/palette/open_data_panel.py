"""OpenInputDataPanel: the ``Open/input data`` section (prompt3.md タスク5).

Turns a file choice into a request; the controller builds the
``ShotDataRef`` and adds the lanes, numbering them in the order they were
chosen (prompt3.md タスク5: "複数選択に対応し、追加順に Data index を採番する").

The panel never opens a dialog on its own in tests — ``request_files`` is
what the button calls, and tests emit ``filesChosen`` directly, so no modal
QFileDialog ever has to be driven offscreen.
"""

from __future__ import annotations

import os

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.app.guide_steps import group_button_hint
from src.seisbricks.ui.grid_view.lane_menu import MAKE_GROUP

DATA_FILTER = "Shot data (*.npz *.sg2 *.seg2 *.DAT *.dat);;すべてのファイル (*)"


class OpenInputDataPanel(QWidget):
    """Buttons that add data columns."""

    filesChosen = Signal(list)
    datasheetRequested = Signal()
    groupRequested = Signal()

    def __init__(self, parent: QWidget | None = None, *, start_dir: str = "") -> None:
        super().__init__(parent)
        self.start_dir = start_dir

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 6)
        layout.setSpacing(4)

        self.open_button = QPushButton("データを開く (open)", self)
        self.open_button.clicked.connect(self.request_files)
        font = self.open_button.font()
        font.setBold(True)
        self.open_button.setFont(font)
        self.open_button.setMinimumHeight(32)
        layout.addWidget(self.open_button)

        self.datasheet_button = QPushButton("データシートの選択", self)
        self.datasheet_button.setMaximumHeight(24)
        self.datasheet_button.clicked.connect(self.datasheetRequested)
        layout.addWidget(self.datasheet_button)

        self.datasheet_label = QLabel(self)
        layout.addWidget(self.datasheet_label)
        self.set_datasheet_path(None)

        self.status_label = QLabel("データ列: 0", self)
        layout.addWidget(self.status_label)

        self.group_button = QPushButton(MAKE_GROUP, self)
        self.group_button.setFont(font)
        self.group_button.setMinimumHeight(32)
        self.group_button.clicked.connect(lambda: self.groupRequested.emit())
        layout.addWidget(self.group_button)

        self.group_hint_label = QLabel(self)
        self.group_hint_label.setWordWrap(True)
        self.group_hint_label.setStyleSheet("color: #5a6472;")
        layout.addWidget(self.group_hint_label)
        self.set_group_state(
            *group_button_hint(n_lanes=0, n_selected=0, n_selected_in_group=0)
        )

    def request_files(self) -> list[str]:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "ショットデータを選択", self.start_dir, DATA_FILTER
        )
        if paths:
            self.filesChosen.emit(list(paths))
        return list(paths)

    def set_lane_count(self, count: int) -> None:
        self.status_label.setText(f"データ列: {count}")

    def set_group_state(self, enabled: bool, hint: str) -> None:
        self.group_button.setEnabled(enabled)
        self.group_hint_label.setText(hint)

    def set_datasheet_path(self, path: str | None) -> None:
        self.datasheet_path = path or None
        if not self.datasheet_path:
            self.datasheet_label.setText("データシート: 未設定")
            self.datasheet_label.setToolTip("")
        else:
            self.datasheet_label.setText(
                f"データシート: {os.path.basename(self.datasheet_path)}"
            )
            self.datasheet_label.setToolTip(self.datasheet_path)
