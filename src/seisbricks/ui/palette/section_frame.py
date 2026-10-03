"""SectionFrame: a left-palette section with a top-right minimize button.

prompt10.md (v2 p.1): ``Tools`` / ``Group tools`` / ``Parameter settings``
each get a minimize button (``_``) in the section header, so the section's
body can be collapsed and the vertical space it frees up given to the other
sections. This is distinct from ``form_generator.py::CollapsibleSection``,
which is the *inside* of a parameter form ("Advanced settings") and puts its
toggle in the body rather than the section header — that class is not reused
here, only its "swap body.setVisible()" shape.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

MINIMIZE_GLYPH = "＿"
"""Shown while expanded (press to collapse)."""

RESTORE_GLYPH = "□"
"""Shown while collapsed (press to expand)."""


class SectionFrame(QGroupBox):
    """A titled section: header row (+ optional minimize button) + body."""

    toggled = Signal(bool)  # True = expanded

    MINIMIZE_GLYPH = MINIMIZE_GLYPH
    RESTORE_GLYPH = RESTORE_GLYPH

    def __init__(
        self,
        title: str,
        body: QWidget,
        parent: QWidget | None = None,
        *,
        minimizable: bool = True,
    ) -> None:
        super().__init__(title, parent)
        self.setObjectName(f"section:{title}")
        self._body = body
        self._expanded = True
        self._toggled_by_user = False
        self._expanded_size_policy = body.sizePolicy()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        self._minimize_button: QToolButton | None = None
        if minimizable:
            header = QHBoxLayout()
            header.addStretch(1)
            self._minimize_button = QToolButton(self)
            self._minimize_button.setObjectName(f"minimize:{title}")
            self._minimize_button.setText(MINIMIZE_GLYPH)
            self._minimize_button.setToolTip("最小化")
            self._minimize_button.setAutoRaise(True)
            self._minimize_button.clicked.connect(self._on_button_clicked)
            header.addWidget(self._minimize_button)
            outer.addLayout(header)

        outer.addWidget(body)

    # -- state -----------------------------------------------------------
    @property
    def is_expanded(self) -> bool:
        return self._expanded

    @property
    def was_toggled_by_user(self) -> bool:
        return self._toggled_by_user

    def set_expanded(self, expanded: bool, *, by_user: bool = False) -> None:
        if by_user:
            self._toggled_by_user = True
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self._body.setVisible(expanded)
        if self._minimize_button is not None:
            self._minimize_button.setText(
                MINIMIZE_GLYPH if expanded else RESTORE_GLYPH
            )
            self._minimize_button.setToolTip("最小化" if expanded else "元に戻す")
        if expanded:
            self.setSizePolicy(self._expanded_size_policy)
        else:
            policy = self.sizePolicy()
            policy.setVerticalPolicy(QSizePolicy.Policy.Fixed)
            self.setSizePolicy(policy)
        self.toggled.emit(expanded)

    def _on_button_clicked(self) -> None:
        self.set_expanded(not self._expanded, by_user=True)
