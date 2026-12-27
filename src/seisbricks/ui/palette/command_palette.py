"""CommandPalette: the whole left column (prompt3.md タスク1/タスク5).

Section order follows ``ui_compsition.pdf`` page 1, measured from the PDF's
own coordinates — top to bottom: **Open/input data** (box y 347.5-395.2),
**Tools** (y 298.9-341.4), **Parameter settings** (label y 272 over a panel
y 5-262.9).

That is *not* the order prompt3.md's prose lists ("Parameter settings /
Open/input data / Tools"). prompt3.md 参照する図 settles the conflict: "レイ
アウトが本ファイルの記述と食い違う場合は PDF を優先し、その旨を報告する
こと" — so the PDF's order is what is built here.

The column itself scrolls (PDF's left-hand "Scroll bar"), and Parameter
settings takes the stretch because it is the tall one that grows with the
selected tool's field count.
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.ui.docks.caution_banner import CautionBanner
from src.seisbricks.ui.palette.group_tool_palette import GroupToolPalette
from src.seisbricks.ui.palette.open_data_panel import OpenInputDataPanel
from src.seisbricks.ui.palette.param_dock import ParamDock
from src.seisbricks.ui.palette.section_frame import SectionFrame
from src.seisbricks.ui.palette.tool_palette import ToolPalette

PALETTE_WIDTH_RATIO = 0.34
"""PDF 1 枚目の左パレット幅の比率 (960pt 中 4.2-329.1 ≒ 33.8%).

Taken as a *ratio* rather than a pixel count: the PDF is a 960pt slide, not
a 960px window, and the generated parameter form needs the proportional
width at any window size or its rows clip.
"""

PALETTE_MIN_WIDTH = 300
"""Below this the Go / change / Exit / cancel row starts to clip."""


_EXPANDED_STRETCH = {
    "Tools": 1,
    "Group tools": 1,
    "Parameter settings": 3,
}


class CommandPalette(QScrollArea):
    """The scrollable left command column."""

    def __init__(self, parent: QWidget | None = None, *, start_dir: str = "") -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        container = QWidget(self)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        self.open_data_panel = OpenInputDataPanel(container, start_dir=start_dir)
        self.tool_palette = ToolPalette(container)
        self.group_tool_palette = GroupToolPalette(container)
        self.param_dock = ParamDock(container)
        # p.72 の Caution。パレット最上段に出す — 解析ブロックのすぐ隣ではなく
        # ここなのは、Caution が「今の接続」ではなく「今の実行」に属するため。
        self.caution_banner = CautionBanner(container)

        # v2 p.1: "Open/input data" is not one of the three sections that get
        # a minimize button.
        self.open_data_section = SectionFrame(
            "Open/input data", self.open_data_panel, container, minimizable=False
        )
        self.tools_section = SectionFrame("Tools", self.tool_palette, container)
        # p.46/50: "Group tools" は "tools" の直下に増える
        self.group_tools_section = SectionFrame(
            "Group tools", self.group_tool_palette, container
        )
        self.param_section = SectionFrame(
            "Parameter settings", self.param_dock, container
        )

        layout.addWidget(self.caution_banner)
        layout.addWidget(self.open_data_section)
        layout.addWidget(self.tools_section)
        layout.addWidget(self.group_tools_section)
        layout.addWidget(self.param_section)
        layout.addStretch(1)

        self._layout = layout
        self._sections = {
            "Tools": self.tools_section,
            "Group tools": self.group_tools_section,
            "Parameter settings": self.param_section,
        }
        for section in self._sections.values():
            section.toggled.connect(self._restretch)
        self._restretch()

        self.setWidget(container)

    def section_titles(self) -> list[str]:
        """Section titles top-to-bottom (asserted against the PDF in tests)."""
        return [
            self.open_data_section.title(),
            self.tools_section.title(),
            self.group_tools_section.title(),
            self.param_section.title(),
        ]

    def reveal(self, widget: QWidget) -> None:
        """``widget`` が一番上に来るまで左パレットをスクロールする。

        区画を開いた直後は配置がまだ古いので、次のイベントループで位置を読む。
        """

        def scroll() -> None:
            top = widget.mapTo(self.widget(), QPoint(0, 0)).y()
            self.verticalScrollBar().setValue(max(0, top - 8))

        QTimer.singleShot(0, self, scroll)

    # -- collapse/expand (prompt10.md タスク2) ---------------------------
    def set_section_expanded(
        self, name: str, expanded: bool, *, by_user: bool = False
    ) -> None:
        self._sections[name].set_expanded(expanded, by_user=by_user)

    def is_section_expanded(self, name: str) -> bool:
        return self._sections[name].is_expanded

    def _restretch(self) -> None:
        """Re-derive every managed section's stretch from its own state.

        Done as one pass over all sections rather than touching a single
        stretch on toggle, so a stray section can't be left out (prompt10.md
        「実装は `_restretch()` を 1 本用意し」).
        """
        for title, section in self._sections.items():
            index = self._layout.indexOf(section)
            stretch = _EXPANDED_STRETCH[title] if section.is_expanded else 0
            self._layout.setStretch(index, stretch)
