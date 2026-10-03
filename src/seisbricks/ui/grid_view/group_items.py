"""QGraphicsItems for groups and group analyses (prompt6.md タスク2/3/4).

Five drawable kinds the mock adds on top of ``items.py``:

``GroupLaneItem``       p.47's orange "Group1" bar — one folded column
``GroupFrameItem``      p.49's inset panel the expanded child grid sits in
``AnalysisBlockItem``   p.51-55's purple-outlined box with its own ``Run``
``StageItem``           p.55's inner rows (First arrival Picking / … )
``AnalysisPreviewItem`` v5 p.2's result preview, under the analysis block
``EmptyAnalysisSlotItem`` 解析0個のグループの output 直下に出す点線のドロップ置き場(plan49)

``AnalysisBlockItem`` carries a real, clickable ``Run`` region rather than
a separate widget because the button belongs *to the block* (p.51-52) and
has to move, resize and disappear with it. It reports presses through the
same ``on_click`` callable the rest of ``items.py`` uses; hit-testing
happens in :meth:`AnalysisBlockItem.run_rect`, which the view checks before
treating a press as a selection.
"""

from __future__ import annotations

from typing import Callable, Sequence

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsRectItem,
    QStyleOptionGraphicsItem,
    QWidget,
)

from src.seisbricks.app.output_preview import PreviewState
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.ui.grid_view.items import CORNER_RADIUS, GridItem
from src.seisbricks.ui.grid_view.layout import Rect

# p.47 のグループバー(オレンジ)、p.55 の解析ブロック枠(紫)、
# ステージ 3 色(濃紺 / 紫 / 緑)は、いずれもモックの配色をそのまま採る。
_GROUP_FILL = QColor(232, 119, 34)
_GROUP_FILL_SELECTED = QColor(245, 148, 70)
_GROUP_FILL_EXPANDED = QColor(214, 104, 24)
_GROUP_BORDER = QColor(196, 74, 14)
_GROUP_TEXT = QColor(255, 255, 255)

_FRAME_FILL = QColor(250, 250, 251)
_FRAME_BORDER = QColor(168, 176, 190)

_ANALYSIS_BORDER = QColor(126, 60, 176)
_ANALYSIS_FILL = QColor(250, 246, 253)
_ANALYSIS_FILL_SELECTED = QColor(240, 229, 250)
_ANALYSIS_TITLE = QColor(38, 30, 52)

_RUN_FILL = QColor(214, 34, 34)
_RUN_FILL_BUSY = QColor(150, 150, 155)
_RUN_TEXT = QColor(255, 255, 255)

_STAGE_COLORS = (
    QColor(31, 92, 122),
    QColor(126, 60, 176),
    QColor(31, 156, 85),
)
_STAGE_TEXT = QColor(255, 255, 255)
_STAGE_SELECTED_BORDER = QColor(252, 200, 60)

# prompt21 (v5 p.2): 解析ブロックの直下のプレビュー枠。解析ブロックの枠より
# 一段薄い罫にする —— 主役は中の絵で、枠は「ここまでが 1 つの結果」という
# 境目を言えれば足りる。
_PREVIEW_BORDER = QColor(196, 186, 210)
_PREVIEW_FILL = QColor(255, 255, 255)

PREVIEW_STALE_OPACITY = 0.45
"""``OutputPreviewItem.STALE_OPACITY`` / ``WiggleView`` と同じ薄め方。"""

RUN_COMPLETED_OPACITY = 0.45
"""v10 p.1:「[解析完了状態] -> ボタンを半透明に」。

``PREVIEW_STALE_OPACITY`` と同じ値にしてある —— 「もう手を入れる必要が無い /
いまの絵は当てにならない」を同じ薄さで見せるのが既存の約束である。
"""

ClickHandler = Callable[["QGraphicsItem", object], None]


class GroupLaneItem(GridItem):
    """One folded column (p.47 の "Group1" バー).

    ``member_count`` is shown as ``[n]`` because the fold hides the very
    thing the Data index row was communicating — how many shots are in
    play — and the group header is the only place left to say it.
    """

    def __init__(
        self,
        rect: Rect,
        *,
        lane_id: LaneId,
        name: str,
        member_count: int,
        expanded: bool,
    ) -> None:
        super().__init__(rect)
        self.lane_id = lane_id
        self.name = name
        self.member_count = member_count
        self.expanded = expanded
        self.setToolTip(f"{name} — {member_count} 列 (ダブルクリックで展開/折り畳み)")
        self.setZValue(2)

    @property
    def label(self) -> str:
        marker = "▾" if self.expanded else "▸"
        return f"{marker} {self.name} [{self.member_count}]"

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        if self._selected:
            fill = _GROUP_FILL_SELECTED
        elif self.expanded:
            fill = _GROUP_FILL_EXPANDED
        else:
            fill = _GROUP_FILL
        self._draw_box(painter, fill, _GROUP_BORDER)
        font = QFont(painter.font())
        font.setBold(True)
        font.setPointSizeF(max(font.pointSizeF(), 11.0))
        painter.setFont(font)
        painter.setPen(QPen(_GROUP_TEXT))
        painter.drawText(
            self.rect().adjusted(10, 0, -10, 0),
            int(Qt.AlignmentFlag.AlignCenter),
            self.label,
        )


class GroupFrameItem(QGraphicsRectItem):
    """The recessed panel an expanded group's child grid is drawn in (p.49)."""

    def __init__(self, rect: Rect, *, name: str) -> None:
        super().__init__(QRectF(*rect))
        self.name = name
        self.setZValue(-8)
        pen = QPen(_FRAME_BORDER)
        pen.setWidthF(1.2)
        self.setPen(pen)
        self.setBrush(QBrush(_FRAME_FILL))

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        super().paint(painter, option, widget)
        painter.setPen(QPen(_FRAME_BORDER))
        painter.drawText(
            self.rect().adjusted(8, 4, -8, 0),
            int(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft),
            self.name,
        )


class AnalysisBlockItem(GridItem):
    """One Group tool on the grid, with its manual ``Run`` (p.51-55).

    ``Run`` is deliberately part of this item: prompt6.md's 前提コンテキスト
    makes manual Run the *defining* difference between a Group tool and a
    single-shot block, so the button has to be visibly attached to the
    block rather than living in a palette where it could be pressed with
    nothing selected.
    """

    RUN_WIDTH = 64.0
    RUN_HEIGHT = 22.0
    TITLE_HEIGHT = 26.0

    def __init__(
        self,
        rect: Rect,
        *,
        block_id: BlockId,
        title: str,
        subtitle: str = "",
        expanded: bool = False,
        running: bool = False,
        has_caution: bool = False,
        stale: bool = False,
        completed: bool = False,
    ) -> None:
        super().__init__(rect)
        self.block_id = block_id
        self.title = title
        self.subtitle = subtitle
        self.expanded = expanded
        self.running = running
        self.has_caution = has_caution
        self.stale = stale
        """グループの中身が変わって結果が古い (prompt12 層2)。

        自動では走らせない (prompt6 の確定方針) ので、古いことは**見えて
        いなければならない**。配色は増やさず ``Run`` の busy 色を借りる。
        """
        self.completed = bool(completed)
        """v10 p.1: ``[解析完了状態]`` か (``GroupController.analysis_completed``)。

        真のとき ``Run`` ボタンを半透明で描く (``_draw_run``)。実行中は
        完了ではないので、``running`` が優先される。
        """
        self.on_run: Callable[[BlockId], None] | None = None
        self.setZValue(3)
        self.setToolTip(f"{title} {subtitle}".strip())

    STALE_WIDTH = 68.0

    def stale_rect(self) -> QRectF:
        """「要再実行」バッジ —— ``Run`` の左隣に置く。"""
        run = self.run_rect()
        return QRectF(
            run.left() - self.STALE_WIDTH - 6.0,
            run.top(),
            self.STALE_WIDTH,
            self.RUN_HEIGHT,
        )

    def run_rect(self) -> QRectF:
        """The ``Run`` button, scene coordinates (p.55 の右上の赤いボタン)."""
        rect = self.rect()
        return QRectF(
            rect.right() - self.RUN_WIDTH - 8.0,
            rect.top() + 4.0,
            self.RUN_WIDTH,
            self.RUN_HEIGHT,
        )

    def title_rect(self) -> QRectF:
        rect = self.rect()
        return QRectF(rect.x(), rect.y(), rect.width(), self.TITLE_HEIGHT)

    def body_rect(self) -> QRectF:
        """Where the expanded stage list goes."""
        rect = self.rect()
        return QRectF(
            rect.x() + 8.0,
            rect.y() + self.TITLE_HEIGHT,
            rect.width() - 16.0,
            max(rect.height() - self.TITLE_HEIGHT - 6.0, 0.0),
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.on_run is not None and self.run_rect().contains(event.scenePos()):
            self.on_run(self.block_id)
            event.accept()
            return
        super().mousePressEvent(event)

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(_ANALYSIS_BORDER)
        pen.setWidthF(2.4 if self._selected else 1.6)
        painter.setPen(pen)
        painter.setBrush(
            QBrush(_ANALYSIS_FILL_SELECTED if self._selected else _ANALYSIS_FILL)
        )
        painter.drawRoundedRect(self.rect(), CORNER_RADIUS + 2, CORNER_RADIUS + 2)

        font = QFont(painter.font())
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QPen(_ANALYSIS_TITLE))
        title = f"⚠ {self.title}" if self.has_caution else self.title
        reserved = self.RUN_WIDTH + 16 + (self.STALE_WIDTH + 6 if self.stale else 0)
        painter.drawText(
            self.title_rect().adjusted(12, 0, -reserved, 0),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            title,
        )
        if self.stale:
            self._draw_stale(painter)
        self._draw_run(painter)

    def _draw_stale(self, painter: QPainter) -> None:
        """新しい配色は増やさない —— ``Run`` の busy 色をそのまま借りる。"""
        painter.save()
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        painter.setBrush(QBrush(_RUN_FILL_BUSY))
        painter.drawRoundedRect(self.stale_rect(), 4.0, 4.0)
        painter.setPen(QPen(_RUN_TEXT))
        font = QFont(painter.font())
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            self.stale_rect(), int(Qt.AlignmentFlag.AlignCenter), "要再実行"
        )
        painter.restore()

    def _draw_run(self, painter: QPainter) -> None:
        run = self.run_rect()
        painter.save()
        if self.completed and not self.running:
            # v10 p.1:「[解析完了状態] -> ボタンを半透明に」。
            # 実行中は完了ではないので、半透明にしない。
            painter.setOpacity(RUN_COMPLETED_OPACITY)
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        painter.setBrush(QBrush(_RUN_FILL_BUSY if self.running else _RUN_FILL))
        painter.drawRoundedRect(run, 4.0, 4.0)
        painter.setPen(QPen(_RUN_TEXT))
        font = QFont(painter.font())
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            run,
            int(Qt.AlignmentFlag.AlignCenter),
            "実行中…" if self.running else "Run",
        )
        painter.restore()


class StageItem(GridItem):
    """One step inside an expanded AnalysisBlock (p.55/57).

    Selecting one is what triggers R14 — the picks appear in each lane's
    ``WaveformWindow`` — so it reports clicks like any other grid item and
    the controller decides what that means.
    """

    def __init__(
        self,
        rect: Rect,
        *,
        block_id: BlockId,
        stage_id: str,
        title: str,
        color_index: int = 0,
        override_lanes: Sequence[LaneId] = (),
    ) -> None:
        super().__init__(rect)
        self.block_id = block_id
        self.stage_id = stage_id
        self.title = title
        self.color_index = color_index
        self.override_lanes = list(override_lanes)
        self.setZValue(4)
        tip = title
        if self.override_lanes:
            tip = f"{title} — 手動ピック {len(self.override_lanes)} 列"
        self.setToolTip(tip)

    @property
    def label(self) -> str:
        if self.override_lanes:
            return f"{self.title}  (手動 {len(self.override_lanes)} 列)"
        return self.title

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fill = _STAGE_COLORS[self.color_index % len(_STAGE_COLORS)]
        pen = QPen(_STAGE_SELECTED_BORDER if self._selected else fill.darker(120))
        pen.setWidthF(2.4 if self._selected else 1.0)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill))
        painter.drawRoundedRect(self.rect(), 4.0, 4.0)
        painter.setPen(QPen(_STAGE_TEXT))
        painter.drawText(
            self.rect().adjusted(10, 0, -10, 0),
            int(Qt.AlignmentFlag.AlignCenter),
            self.label,
        )


class AnalysisPreviewItem(GridItem):
    """解析ブロックの直下に出る結果プレビュー (prompt21, ``UImodify_v5.pdf`` p.2).

    「二次元 Vs 解析が終了次第、二次元断面のプレビューを output 欄に表示する」
    —— その席。``OutputPreviewItem`` (データ列 1 本のサムネイル) とは別の
    もので、あちらは *列* の、こちらは *解析* の結果を映す。

    **プレビューであって操作 UI ではない** (v5 p.2 にはボタンが 1 つも
    描かれていない)。シングルクリックは親の解析ブロックを選び、ダブル
    クリックで拡大窓が開くだけで、この枠自身は何も持たない。

    ``AnalysisBlockItem`` と違って ``block_id`` 以外の状態を持たないのは、
    絵が :class:`~src.seisbricks.app.section_frame.SectionFrame` 側に
    全部あるため —— 「断面」を知っているのはこの枠ではない。
    """

    STALE_WIDTH = 68.0
    STALE_HEIGHT = 20.0

    def __init__(self, rect: Rect, *, block_id: BlockId, title: str = "") -> None:
        super().__init__(rect)
        self.block_id = block_id
        self.title = title
        self.state: PreviewState = "loading"
        self.pixmap: QPixmap | None = None
        self.note: str = ""
        self.setZValue(3)
        self._tooltip_detail = ""
        self._apply_tooltip()

    # -- state ---------------------------------------------------------
    def set_preview(
        self,
        state: PreviewState,
        pixmap: QPixmap | None,
        *,
        detail: str = "",
        note: str = "",
    ) -> None:
        """絵と状態を差し替える。**シーンは組み直さない**。

        ``None`` の pixmap が既にある絵を消すことはない —— stale-while-
        revalidate (prompt5 の確定挙動: 「失敗が、まだ最良の答えである波形を
        消してはならない」)。断面でも同じで、グループの中を編集したくらいで
        前回の Vs 断面が画面から消えてよい理由はない。

        ``note`` は v9 p.4 の「ピッキングが編集されました。Runして結果を
        更新してください。」—— 空文字なら描かない。
        """
        if pixmap is not None:
            self.pixmap = pixmap
        if detail:
            self._tooltip_detail = detail
        self.note = note
        if self.pixmap is None:
            state = "loading"
        self.state = state
        self._apply_tooltip()
        self.update()

    @property
    def has_pixmap(self) -> bool:
        return self.pixmap is not None

    def _apply_tooltip(self) -> None:
        head = self.title or "解析結果"
        if self.state == "loading":
            self.setToolTip(f"{head} — 計算中…")
            return
        detail = f"\n{self._tooltip_detail}" if self._tooltip_detail else ""
        note = f"\n{self.note}" if self.note else ""
        if self.state == "stale":
            self.setToolTip(
                f"{head} — 要再実行 (前回の結果を表示しています){detail}{note}"
            )
        else:
            self.setToolTip(f"{head} — ダブルクリックで拡大します{detail}{note}")

    def stale_rect(self) -> QRectF:
        """「要再実行」バッジ —— 枠の右上。``AnalysisBlockItem`` の
        ``Run`` の左隣に置いたバッジと、同じ字面・同じ色で揃える。"""
        rect = self.rect()
        return QRectF(
            rect.right() - self.STALE_WIDTH - 6.0,
            rect.top() + 6.0,
            self.STALE_WIDTH,
            self.STALE_HEIGHT,
        )

    # -- drawing -------------------------------------------------------
    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        painter.save()
        pen = QPen(_PREVIEW_BORDER)
        pen.setWidthF(1.0)
        painter.setPen(pen)
        painter.setBrush(QBrush(_PREVIEW_FILL))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.restore()

        if self.pixmap is not None:
            painter.save()
            if self.state == "stale":
                painter.setOpacity(PREVIEW_STALE_OPACITY)
            inner = rect.adjusted(1.0, 1.0, -1.0, -1.0)
            painter.drawPixmap(inner, self.pixmap, QRectF(self.pixmap.rect()))
            painter.restore()

        if self.state == "stale":
            self._draw_stale(painter)
        if self.note:
            self._draw_note(painter)

    def _draw_note(self, painter: QPainter) -> None:
        """v9 p.4: 枠内の下端に半透明の帯を敷いてコメントを 1 行描く。

        既存の ``_PREVIEW_FILL`` 系の色を流用する (新しい色定数を増やさ
        ない)。行高は変えない —— グリッドのレイアウトを揺らさない
        (plan29 §13 (8))。
        """
        rect = self.rect()
        band_height = 18.0
        band = QRectF(
            rect.left() + 1.0,
            rect.bottom() - band_height - 1.0,
            rect.width() - 2.0,
            band_height,
        )
        painter.save()
        fill = QColor(_PREVIEW_BORDER)
        fill.setAlphaF(0.85)
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        painter.setBrush(QBrush(fill))
        painter.drawRect(band)
        painter.setPen(QPen(_RUN_TEXT))
        font = QFont(painter.font())
        font.setPointSizeF(max(font.pointSizeF() - 1.0, 6.0))
        painter.setFont(font)
        metrics = QFontMetrics(font)
        elided = metrics.elidedText(
            self.note, Qt.TextElideMode.ElideRight, int(band.width() - 6.0)
        )
        painter.drawText(band, int(Qt.AlignmentFlag.AlignCenter), elided)
        painter.restore()

    def _draw_stale(self, painter: QPainter) -> None:
        """``AnalysisBlockItem._draw_stale`` と同じ見せ方 (配色を増やさない)。"""
        painter.save()
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        painter.setBrush(QBrush(_RUN_FILL_BUSY))
        painter.drawRoundedRect(self.stale_rect(), 4.0, 4.0)
        painter.setPen(QPen(_RUN_TEXT))
        font = QFont(painter.font())
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(
            self.stale_rect(), int(Qt.AlignmentFlag.AlignCenter), "要再実行"
        )
        painter.restore()


EMPTY_ANALYSIS_SLOT_TEXT = "Group tools をここへドラッグ"


class EmptyAnalysisSlotItem(QGraphicsRectItem):
    """解析0個のグループの output 直下に出す点線のドロップ置き場(plan49)。"""

    def __init__(self, rect: Rect, *, group_lane_id: LaneId) -> None:
        super().__init__(QRectF(*rect))
        self.group_lane_id = LaneId(str(group_lane_id))
        self.setZValue(-8)
        pen = QPen(_FRAME_BORDER)
        pen.setWidthF(1.2)
        pen.setStyle(Qt.PenStyle.DashLine)
        self.setPen(pen)
        self.setBrush(QBrush(Qt.BrushStyle.NoBrush))

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        super().paint(painter, option, widget)
        painter.setPen(QPen(_FRAME_BORDER))
        painter.drawText(
            self.rect(), int(Qt.AlignmentFlag.AlignCenter), EMPTY_ANALYSIS_SLOT_TEXT
        )
