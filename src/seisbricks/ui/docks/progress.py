"""ProgressDock: progress bar + Cancel button (prompt5.md タスク6).

A thin, engine-agnostic status widget: it knows nothing about
``SubprocessRunner`` or ``ThreadPoolScheduler``, only how to show a fraction
and a stage label and how to ask to be cancelled. ``MainWindow`` wires it to
``StudioController.subprocess_runner``'s signals (heavy/subprocess jobs are
the ones with a real, user-meaningful progress stream —
``core/engine/subprocess_runner.py``'s JSON-lines parsing).

Hidden while idle so it doesn't occupy status-bar space when nothing is
running.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget

from src.seisbricks.app.tqdm_format import format_clock as _clock  # noqa: F401
from src.seisbricks.app.tqdm_format import _rate  # noqa: F401
from src.seisbricks.app.tqdm_format import format_tqdm_line  # noqa: F401

_PROGRESS_SCALE = 1000


class ProgressDock(QWidget):
    """A progress bar with a stage label and a Cancel button."""

    cancelRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(6)

        self.stage_label = QLabel("", self)
        self.bar = QProgressBar(self)
        self.bar.setRange(0, _PROGRESS_SCALE)
        self.bar.setFixedWidth(160)
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.clicked.connect(self.cancelRequested)

        layout.addWidget(self.stage_label)
        layout.addWidget(self.bar)
        layout.addWidget(self.cancel_button)

        self.set_idle()

    def set_progress(self, fraction: float, stage: str = "") -> None:
        self.setVisible(True)
        clamped = max(0.0, min(1.0, fraction))
        self.bar.setValue(round(clamped * _PROGRESS_SCALE))
        self.stage_label.setText(stage)
        self.cancel_button.setEnabled(True)

    @property
    def fraction(self) -> float:
        return self.bar.value() / _PROGRESS_SCALE

    def set_idle(self) -> None:
        self.bar.setValue(0)
        self.stage_label.setText("")
        self.cancel_button.setEnabled(False)
        self.setVisible(False)
