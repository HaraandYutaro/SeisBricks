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


_BAR_WIDTH = 24
_BAR_FULL = "█"
_BAR_EMPTY = "░"


def _clock(seconds: float) -> str:
    """tqdm の ``{elapsed}`` と同じ字面 (``MM:SS`` / 1 時間以上で ``H:MM:SS``)。"""
    if not (seconds == seconds) or seconds < 0.0 or seconds == float("inf"):
        return "??:??"
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _rate(done: int, elapsed_s: float) -> str:
    """tqdm の ``{rate_fmt}``。1 件 1 秒以上なら ``s/it``、未満なら ``it/s``。"""
    if done <= 0 or elapsed_s <= 0.0:
        return "?it/s"
    per_item = elapsed_s / done
    if per_item >= 1.0:
        return f"{per_item:.2f}s/it"
    return f"{1.0 / per_item:.2f}it/s"


def format_tqdm_line(
    done: int,
    total: int,
    *,
    desc: str = "",
    elapsed_s: float = 0.0,
    postfix: str = "",
    width: int = _BAR_WIDTH,
) -> str:
    """1 行の tqdm 風進捗文字列 (plan41.md §5、R3/R4)。

    ``total <= 0`` のときは tqdm の「総数不明」形に落ちる。
    """
    head = f"{desc}: " if desc else ""
    tail = f" {postfix}" if postfix else ""
    if total <= 0:
        return f"{head}{done}it [{_clock(elapsed_s)}, {_rate(done, elapsed_s)}]{tail}"
    done = max(0, min(int(done), int(total)))
    ratio = done / total
    filled = int(round(width * ratio))
    bar = _BAR_FULL * filled + _BAR_EMPTY * (width - filled)
    remaining = (elapsed_s / done) * (total - done) if done > 0 else float("inf")
    return (
        f"{head}{ratio * 100:3.0f}%|{bar}| {done}/{total} "
        f"[{_clock(elapsed_s)}<{_clock(remaining)}, {_rate(done, elapsed_s)}]{tail}"
    )
