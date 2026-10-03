"""CautionBanner: the non-fatal warning strip (prompt6.md タスク6, p.72).

``Seismo_UI.pdf`` p.72 draws a "Caution !:" box over the grid saying what
was wrong and what the analysis will do instead — and, crucially, the
analysis keeps running behind it. So this is a **banner, not a dialog**:
a modal message box would block the GUI until dismissed, which is the
"kill" behaviour the mock rules out, and would also stop the user from
looking at the very connection being complained about.

It shows every caution of the current run at once (a block can have two bad
ports) and hides itself when a run comes back clean, so a stale warning
from a connection the user has since fixed never lingers.
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

_STYLE = """
QFrame#cautionBanner {
    background: #fff4e0;
    border: 2px solid #e08a1e;
    border-radius: 6px;
}
QLabel#cautionTitle { color: #a2560c; font-weight: bold; }
QLabel#cautionBody  { color: #4a3a20; }
"""


class CautionBanner(QFrame):
    """A dismissable list of :class:`~core.ops.ports.Caution` messages."""

    dismissed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("cautionBanner")
        self.setStyleSheet(_STYLE)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 6, 10, 8)
        root.setSpacing(2)

        header = QHBoxLayout()
        self.title_label = QLabel("Caution !:", self)
        self.title_label.setObjectName("cautionTitle")
        header.addWidget(self.title_label)
        header.addStretch(1)
        self.close_button = QPushButton("×", self)
        self.close_button.setFlat(True)
        self.close_button.setFixedWidth(24)
        self.close_button.clicked.connect(self.dismiss)
        header.addWidget(self.close_button)
        root.addLayout(header)

        self.body_label = QLabel("", self)
        self.body_label.setObjectName("cautionBody")
        self.body_label.setWordWrap(True)
        root.addWidget(self.body_label)

        self._messages: list[str] = []
        self.setVisible(False)

    @property
    def messages(self) -> list[str]:
        return list(self._messages)

    @property
    def is_showing(self) -> bool:
        return bool(self._messages)

    def show_cautions(self, messages: Sequence[str]) -> None:
        """Replace what is shown. An empty list hides the banner.

        Replace rather than append: the banner reflects the *latest* run,
        and a caution the user has already fixed must not stay on screen.
        """
        self._messages = [str(message) for message in messages if str(message)]
        if not self._messages:
            self.clear()
            return
        self.body_label.setText("\n".join(f"・{m}" for m in self._messages))
        self.setVisible(True)

    def clear(self) -> None:
        self._messages = []
        self.body_label.setText("")
        self.setVisible(False)

    def dismiss(self) -> None:
        self.clear()
        self.dismissed.emit()
