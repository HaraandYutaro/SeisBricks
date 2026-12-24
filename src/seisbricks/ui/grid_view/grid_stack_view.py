"""GridStackView: the scrollable block grid (prompt3.md タスク1/タスク2).

A ``QGraphicsView`` over a scene rebuilt from the ``Document``. The View
never edits the model — clicks only move *selection*; every mutation goes
back through a Command issued by :mod:`ui.controller`
(prompt3.md 前提コンテキスト).

Rebuild is wholesale rather than incremental. The MVP's grids are tens of
items, the model has no per-item change events to drive a diff, and a full
rebuild cannot drift out of sync with the model — the trade is worth making
until a grid gets big enough to notice.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFont,
    QFontMetricsF,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPixmap,
    QTransform,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QMenu,
    QWidget,
)

from src.seisbricks.app.commands import GridPath
from src.seisbricks.app.document import Document
from src.seisbricks.app.line_frame import LineFrame
from src.seisbricks.app.section_frame import SectionFrame
from src.seisbricks.app.output_preview import (
    OutputPreviewSource,
    AnalysisPreviewSource,
    ThumbnailCache,
    revision_of,
)
from src.seisbricks.core.model.grid import Block, Grid
from src.seisbricks.core.model.group import GroupLane
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.ops.group_registry import GroupOpRegistry
from src.seisbricks.core.ops.registry import OpRegistry
from src.seisbricks.ui.grid_view.analysis_menu import build_analysis_menu
from src.seisbricks.ui.grid_view.block_menu import build_block_menu
from src.seisbricks.ui.grid_view.gestures import (
    BlockMoveGesture,
    GroupDropZone,
    GroupToolDropTarget,
    LaneDragGesture,
    RubberBandGesture,
    SpanResizeGesture,
    ToolDropTarget,
    group_drop_ghost_rect,
    resolve_group_tool_drop,
    resolve_tool_drop,
)
from src.seisbricks.ui.grid_view.lane_menu import build_lane_menu
from src.seisbricks.ui.grid_view.row_menu import build_row_menu
from src.seisbricks.ui.grid_view.stage_menu import build_stage_menu
from src.seisbricks.ui.palette.group_tool_blocks import (
    GROUP_TOOL_MIME,
    group_tool_color,
)
from src.seisbricks.ui.palette.tool_blocks import TOOL_MIME, tool_color
from src.seisbricks.ui.palette.zoom_palette import ZoomPalette
from src.seisbricks.ui.grid_view.group_items import (
    AnalysisBlockItem,
    AnalysisPreviewItem,
    EmptyAnalysisSlotItem,
    GroupFrameItem,
    GroupLaneItem,
    StageItem,
)
from src.seisbricks.ui.grid_view.items import (
    BlockItem,
    EmptyCellItem,
    GridItem,
    LaneDropIndicator,
    LaneHeaderItem,
    LaneIndexItem,
    RowGapItem,
    RowGuide,
    RowInsertButton,
    RubberBandItem,
    SpanPreviewItem,
    ToolDropGhostItem,
)
from src.seisbricks.ui.grid_view.layout import (
    GridMetrics,
    Rect,
    slot_spans,
    total_slots,
)
from src.seisbricks.ui.grid_view.output_items import (
    OutputCaptionItem,
    OutputPreviewItem,
    OutputRuleItem,
    render_line_thumbnail,
    render_section_thumbnail,
    render_thumbnail,
)

_CAPTION_COLOR = QColor(96, 104, 118)


def _section_range_text(frame: SectionFrame) -> str:
    """``Vs 120–480 m/s`` —— プレビューのツールチップに出す値の範囲。

    ``value_label`` (``"Vs [m/s]"``) から単位を切り出して組み直すのは、
    この文字列も prompt23 の分散イメージ (``"エネルギー"``) で使い回す
    ため。ここに「Vs」と書いてしまうと、2 つ目の絵で嘘になる。
    """
    label = frame.value_label
    name, _, unit = label.partition("[")
    unit = unit.rstrip("]").strip()
    low, high = frame.levels
    body = f"{name.strip()} {low:.0f}–{high:.0f}".strip()
    return f"{body} {unit}".strip()


def _line_range_text(frame: LineFrame) -> str:
    """``amp ratio 0.12–0.85 (distance 0–46 m)`` —— 折れ線プレビューのツールチップ。"""
    y_low, y_high = frame.y_range
    x_low, x_high = frame.x_range
    return (
        f"{frame.y_label} {y_low:.3g}–{y_high:.3g} "
        f"({frame.x_label} {x_low:g}–{x_high:g})"
    ).strip()


@dataclass(frozen=True)
class GridBand:
    """One drawn Grid's vertical extent and the columns it holds.

    Recorded per ``_build_grid`` call so a rubber band can answer "which
    grid was this drawn in?". The parent grid and an expanded child grid
    occupy the *same* x range — ``metrics.lane_x(0)`` is the first slot of
    whichever grid is being drawn — so band selection needs the y extent to
    tell "column 1 of the root" from "column 1 inside Group1". That is not
    the same as hit-testing cells by y: within the chosen grid the band still
    ignores y entirely (prompt11.md タスク2 「y は見ない」), which is what
    makes v2 p.3's header-to-row rectangle select *columns*.
    """

    top: float
    bottom: float
    depth: int
    lane_slots: tuple[tuple[LaneId, int], ...]
    """``(lane id, first slot)`` per **data** column — group bars are not in
    here, so a band can never select one (prompt19: was ``lane_columns``,
    holding a position in ``Grid.columns()``; x now comes from the slot)."""


@dataclass(frozen=True)
class SpanResizeReport:
    """What one finished span-resize drag did — for the status bar.

    Separate from ``ExtendSpanIntent`` on purpose: the intent is what the
    *Command* needs ("also cover these lanes"), and neither the edge the
    pointer came from nor the obstacle it stopped at means anything there.
    Both mean something to the person who just dragged, though
    (``UImodify_v3.pdf`` p.2), so they travel this way instead.
    """

    direction: int
    """``+1`` right-edge drag, ``-1`` left-edge drag."""

    n_lanes: int
    """How many columns the drag added."""

    stopped_by: str | None = None
    """``"block"`` / ``"group"`` / ``"edge"`` when the sweep was clamped
    short of where the pointer went; ``None`` when it reached it."""

    stop_index: int | None = None
    """1-based 「n 列目」 the sweep stopped at, when ``stopped_by`` is set."""


@dataclass(frozen=True)
class GridScope:
    """Which Grid a column/row/block belongs to, and how it is numbered.

    The View's seam for 「どの Grid を編集するのか」 (prompt13.md タスク0).
    Before this, three helpers answered overlapping pieces of that question
    from different starting points — ``_lane_order()`` (root plain lanes),
    ``_all_lane_order()`` (every lane at every depth) and ``_row_position()``
    (root rows) — and every new gesture had to pick one and be right. They
    are now all derived from this, which is what let prompt12 open the child
    grids up by rewriting the lookups rather than every caller.

    ``path`` is the ``GridPath`` (``app/commands.py``) of ``grid``, which is
    what a Command needs to edit it. prompt13-16 の間は UI が ``()`` しか
    渡さず、描画だけが再帰している (子 Grid に隙間や ``[+]`` は出るのに
    押せない) 状態だった —— 編集を運ぶ Signal が ``Signal(int)`` で
    「どの Grid か」を言えなかったため。prompt12 がその Signal に
    ``GridPath`` を載せ、いまはどの深さの Grid でも編集が届く。
    """

    grid: Grid
    path: GridPath
    depth: int
    lane_order: tuple[LaneId, ...]
    """This grid's plain data columns, display order (no GroupLane bars)."""

    column_order: tuple[LaneId, ...]
    """Every column of this grid, GroupLane bars included — drawn order."""

    slot_spans: tuple[tuple[LaneId, int, int], ...]
    """``(column id, first_slot, n_slots)`` per column (prompt19, v4 p.3).

    The View-side half of the slot rule: geometry is measured in slots, the
    model still speaks in columns, and this is the one table that relates
    them. Every 「この x はどの列か」 goes through :meth:`column_at_slot`,
    and every 「この列はどこに描かれるか」 through :meth:`slot_of`, so a
    ``GroupLane`` being 5 slots wide is stated once instead of in each
    gesture.
    """

    @property
    def total_slots(self) -> int:
        """This grid's width in slots (``len(columns)`` before groups)."""
        return sum(n_slots for _id, _first, n_slots in self.slot_spans)

    def slot_of(self, column_id: LaneId) -> int | None:
        """First slot of ``column_id``, or ``None`` if it is not here."""
        target = LaneId(str(column_id))
        for cid, first, _n in self.slot_spans:
            if cid == target:
                return first
        return None

    def column_at_slot(self, slot: int) -> LaneId | None:
        """The column covering ``slot`` — a group answers for all of its.

        ``None`` past the end of the grid.
        """
        for cid, first, n_slots in self.slot_spans:
            if first <= slot < first + n_slots:
                return cid
        return None

    def lane_at_slot(self, slot: int) -> LaneId | None:
        """Like :meth:`column_at_slot`, but ``None`` on a ``GroupLane``.

        The one place 「``GroupLane`` の上ではブロックを作れない / 落とせな
        い」 is enforced for pointer input: a group's slots resolve to no
        data column, so nothing that needs one can happen there.
        """
        column_id = self.column_at_slot(slot)
        return column_id if column_id in self.lane_order else None

    def lane_order_slots(self) -> tuple[tuple[LaneId, int], ...]:
        """``(lane id, slot)`` for the data columns, display order."""
        return tuple(
            (cid, first)
            for cid, first, _n in self.slot_spans
            if cid in self.lane_order
        )

    def slot_columns(self) -> tuple[LaneId, ...]:
        """Slot-indexed owner ids: ``slot_columns()[slot]`` owns that slot.

        What the gestures take as their ``lane_order``. They already index
        it by the number ``int(offset // lane_pitch)`` produces, and that
        number is a slot — so handing them a slot-indexed list is what keeps
        them 「純粋な状態機械」 with no idea that groups exist. A group's own
        id fills its slots; ``allowed_cells`` and ``limit_column`` (both the
        View's) keep those slots out of every result.
        """
        columns: list[LaneId] = []
        for cid, _first, n_slots in self.slot_spans:
            columns.extend([cid] * n_slots)
        return tuple(columns)

    def row_position(self, row_index: int) -> int | None:
        """Display rank of ``row_index`` in this grid (rows may be sparse)."""
        rows = sorted(self.grid.rows, key=lambda row: row.index)
        for position, row in enumerate(rows):
            if row.index == row_index:
                return position
        return None


class GridScene(QGraphicsScene):
    """Scene holding the header/block/row items for one Document."""

    def __init__(self, metrics: GridMetrics, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.metrics = metrics
        self.lane_headers: list[LaneHeaderItem] = []
        self.block_items: list[BlockItem] = []
        self.row_guides: list[RowGuide] = []
        # prompt13: 行の隙間 (挿入の当たり判定) と、ガターの [+]
        self.row_gaps: list[RowGapItem] = []
        self.row_plus_buttons: list[RowInsertButton] = []
        # prompt14: ブロックの載っていないセル (設置先の当たり判定)
        self.empty_cells: list[EmptyCellItem] = []
        self.span_preview: SpanPreviewItem | None = None
        self.drop_indicator: LaneDropIndicator | None = None
        self.rubber_band: RubberBandItem | None = None
        self.tool_drop_ghost: ToolDropGhostItem | None = None
        self.grid_bands: list[GridBand] = []
        # prompt6: グループ/解析ブロック/ステージ
        self.group_items: list[GroupLaneItem] = []
        self.analysis_items: list[AnalysisBlockItem] = []
        self.stage_items: list[StageItem] = []
        # prompt8: output 行 (p.3)
        self.output_items: list[OutputPreviewItem] = []
        self.output_rules: list[OutputRuleItem] = []
        self.output_captions: list[OutputCaptionItem] = []
        # prompt21: 解析ブロックの直下の結果プレビュー (v5 p.2)
        self.analysis_previews: list[AnalysisPreviewItem] = []
        # plan49: 解析 0 個のグループの output 直下のドロップ置き場
        self.analysis_placeholders: list[EmptyAnalysisSlotItem] = []


class GridStackView(QGraphicsView):
    """Scrollable grid of data columns × processing rows."""

    laneSelectionChanged = Signal(list)
    blockSelectionChanged = Signal(object)
    laneActivated = Signal(str)
    """Double-clicked a data column — the controller opens its waveform."""

    blockActivated = Signal(str)

    cellSelectionChanged = Signal(object, list)
    """(block_id, lane_ids) — the *part* of a span that is selected (R8)."""

    targetSelectionChanged = Signal(object, list)
    """(row_index, lane_ids) — 設置先に選ばれた**空セル** (prompt14, v3 p.1 ②).

    ``(None, [])`` when the target is dropped. A different axis from
    ``cellSelectionChanged``, which is about the cells *inside an existing
    block*: this one says 「まだ何も無いここに置け」 and is what makes
    ``設置`` able to name a row instead of letting R6 pick one.
    """

    extendSpanRequested = Signal(str, list)
    """(block_id, lane_ids) — a finished right-edge drag (R5)."""

    fillSpanRequested = Signal(str, list)
    """(block_id, lane_ids) — 端グリップのダブルクリック (plan43 FL1/FL2)。

    ``extendSpanRequested`` と別にするのは受け手の意味が違うため ——
    こちらは**同じ行の別ブロックを上書きしてよい**。``extend_span`` は
    衝突を拒否するのが仕様なので、同じ signal には載せられない。
    """

    moveBlockRequested = Signal(str, int, list)
    toolDropped = Signal(str, str, int, int, object)
    """Tools パレットからのドロップ確定 (op_id, kind, row_position, slot, path)。
    ``path`` は ``GridPath``(root は ``()``)—— 展開したグループの子 Grid へも
    落とせる (plan42 §4.8 D3)。有効領域外では出ない (要件 P6 / GD5)。"""
    groupToolDropped = Signal(str, str, int)
    """Group tools パレットからのドロップ確定 (op_id, group_lane_id, index)。
    ``index`` は ``GroupLane.analyses`` への挿入位置(0 <= index <= len)。
    グループのバーに落ちた場合は ``len(analyses)``(= 末尾追加)。
    有効領域外では出ない (plan45 §10 T2-10)。"""
    """(block_id, row_index, lane_ids) — a finished inner drag (v3 p.3).

    ``row_index`` is a ``Row.index``, not the display rank the gesture works
    in: what leaves the view is an instruction to a Command, and
    ``MoveBlock`` addresses rows the way the model does. The rank -> index
    translation happens once, in ``finish_block_move``.

    ``lane_ids`` is the block's **whole new span** in display order, so the
    controller never has to reconstruct what the move dropped."""

    reorderLanesRequested = Signal(object)
    """{lane_id: order} — a finished header drag (R10)."""

    deleteInThisDataRequested = Signal(str, list)
    """(block_id, lane_ids) — 「Delete in this data」(R8, 分割あり)."""

    deleteInAllDataRequested = Signal(str)
    """block_id — 「Delete in all data」(R8, span 全体)."""

    laneRemoveRequested = Signal(list)
    """[lane_id, ...] — 列の 削除 (remove) (prompt7.md タスク3/4).

    A list rather than a single ``str`` even though the context menu only
    ever removes one column at a time: `Delete`/`Backspace` on a multi-lane
    selection must produce *one* Command (``CompositeCommand``, タスク4) so
    it undoes in a single ``Ctrl+Z``, and routing both gestures through the
    same signal shape is what keeps their result identical (prompt7.md
    「別経路の別実装にしない」)."""

    # -- prompt6 -------------------------------------------------------
    makeGroupRequested = Signal(list)
    """lane_ids — R11 グループ化コマンド (p.45)."""

    toggleExpandRequested = Signal(str, bool)
    """(target_id, is_analysis) — アコーディオン開閉 (p.48/54)."""

    groupSelectionChanged = Signal(object)
    """group lane id (or None) — Group tools パレットの有効化条件."""

    analysisSelectionChanged = Signal(object)
    """analysis block id (or None) — Parameter settings が解析を出す入口."""

    stageSelectionChanged = Signal(object, object)
    """(analysis block id, stage id) — R14 のオーバーレイ表示/解除."""

    runAnalysisRequested = Signal(str)
    """analysis block id — ブロック上の Run ボタン (p.52, 手動 Run)."""

    analysisRemoveRequested = Signal(str)
    """解析ブロックを消去してほしい (v9 p.1)。View は Document を書かない。"""

    # -- prompt18 (UImodify_v4.pdf p.1-2) -------------------------------
    stageActivated = Signal(str, str)
    """(block_id, stage_id) — Stage 行のダブルクリック / 右クリック
    ``結果を表示`` (v4 p.1)。

    ``stageSelectionChanged`` (シングルクリック) とは**別の口**である。
    選択は R14 —— 各列の波形ウィンドウにピックを重ねる —— を動かす経路で、
    こちらは中間生成データのプレビューを開く経路。選択のたびにモードレス窓が
    出ると、パラメータを見るだけでも窓が増える (prompt18 確認事項(2))。

    **開くだけ**で、解析は走らせない。結果が無ければ受け手が理由を言う
    (prompt6 の確定方針: Group tools は ``Run`` を押したときだけ走る)。
    """

    # -- prompt13 (UImodify_v3.pdf p.1 ①) -------------------------------
    rowInsertRequested = Signal(int, list)
    """表示ランク ``position`` の直前に、``path`` の Grid へ空 row を作れ。

    ガターの ``[+]`` と、row と row の間の隙間のクリックの**両方**がここに
    来る —— PDF は同じ結果を 2 つの入口で求めており、別経路の別実装にすると
    片方だけ直る事故が起きる (prompt7 の 削除 と同じ理由)。

    第 2 引数は ``GridPath`` を ``list[str]`` にしたもの (root は ``[]``)。
    prompt13 はここが ``Signal(int)`` だったため「どの Grid か」を言えず、
    子 Grid の隙間を**描くが押せない**状態にしていた。prompt12 でその口が
    開く —— 「row 1 の隙間」は親と子で別物である。
    """

    rowRemoveRequested = Signal(int, list)
    """``path`` の Grid の ``Row.index`` (表示ランクではない) の空 row を消せ。

    こちらが index なのは、出所がガターの ``row N`` ラベルの右クリック
    ——ラベルが表示しているのはまさに ``Row.index`` だから。挿入が「隙間」
    という*位置*を指すのに対し、削除は既にある行という*もの*を指す。
    ``Row.index`` は Grid ごとに独立に採番されるので、``path`` が要る。
    """

    # -- prompt8 -------------------------------------------------------
    outputPreviewActivated = Signal(str)
    """lane_id — output 行のサムネイルがクリックされた (p.3).

    Single click, unlike the header's double-click: the thumbnail is not a
    selection target, so there is no click-to-select gesture for a
    double-click to sit on top of."""

    # -- prompt21 (v5 p.2) ---------------------------------------------
    analysisPreviewActivated = Signal(str)
    """block_id — 解析結果のプレビューが**ダブルクリック**された (v5 p.2).

    シングルではないのは、``OutputPreviewItem`` と違ってこの枠が
    **選択の対象になる**ため —— シングルクリックは親の解析ブロックを選ぶ
    (既存の選択挙動に揃える)。同じ場所の絵が片方はシングル、片方はダブル
    なのは、片方に選択という先客がいるからである (確認事項(3))。
    """

    # -- prompt33_2 (UImodify_v12.pdf p.1, T2) --------------------------
    ZOOM_MIN = 0.5
    ZOOM_MAX = 2.0

    EDGE_SCROLL_MARGIN = 32.0
    """Viewport px from the left/right edge that starts an auto-scroll (prompt37)."""
    EDGE_SCROLL_INTERVAL_MS = 16
    EDGE_SCROLL_MIN_STEP = 6.0
    EDGE_SCROLL_MAX_STEP = 40.0
    ZOOM_STEP = 0.01

    # -- prompt35_1 --------------------------------------------------
    STAGE_SELECTION_DELAY_MS: int | None = None
    """Stage 行のクリックから ``stageSelectionChanged`` までの待ち [ms]。

    ``None`` = ``QApplication.doubleClickInterval()``。ダブルクリックだと
    分かるまで R14 のオーバーレイ(= 全列の波形ウィンドウを開く副作用)を
    待たせるための猶予である。テストからインスタンス属性で短縮してよい。
    """

    zoomChanged = Signal(float)
    """The view's zoom factor changed (for the zoom buttons' own display,
    if they ever grow one). Not persisted (plan33 §6.1)."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        metrics: GridMetrics | None = None,
    ) -> None:
        super().__init__(parent)
        self.metrics = metrics or GridMetrics()
        self._scene = GridScene(self.metrics, self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setBackgroundBrush(QColor(252, 252, 253))
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        # 既定では scene が viewport より小さいと中央寄せになる。PDF は
        # グリッドがペインの左上から始まるので固定する。
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        # PDF 1 枚目の "Scroll bar": 縦横ともスクロール可能。
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        # prompt7.md タスク4: Delete/Backspace はグリッドにフォーカスがある
        # ときだけ効く (Parameter settings のテキスト欄編集中は無反応にする)。
        # クリックで確実にフォーカスが移るよう Strong にする。
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # prompt33_4 (v12 p.4-6, T4): Tools パレットからの D&D 受け入れ。
        # 内部ドラッグ (BlockMoveGesture 等) とは MIME 型で棲み分ける
        # (plan33 §12 R7)。
        self.setAcceptDrops(True)
        self._drop_op_id: str | None = None
        self._group_drop_op_id: str | None = None
        self._group_drop_zones: list[GroupDropZone] = []

        # prompt33_2 (v12 p.1, T2): ズームはビュー変換のみで実装する
        # (plan33 §4.4.2)。ビュー内部の一時状態で、保存しない (§6.1)。
        self._zoom = 1.0
        self.grabGesture(Qt.GestureType.PinchGesture)
        # 親はビュー本体 (self)。viewport() の子にすると QAbstractScrollArea
        # の QWidget::scroll() でグリッド内容と一緒に動いてしまう
        # (plan36 §5.2)。前面固定・スクロール非追従にするには self の子で
        # あることが必須。
        self.zoom_palette = ZoomPalette(
            self, zoom_min=self.ZOOM_MIN, zoom_max=self.ZOOM_MAX
        )
        self.zoom_palette.zoomInRequested.connect(self.zoom_in)
        self.zoom_palette.zoomOutRequested.connect(self.zoom_out)
        self.zoom_palette.zoomRequested.connect(self.set_zoom)
        self.zoomChanged.connect(self.zoom_palette.set_zoom_display)
        self.zoom_palette.set_zoom_display(self._zoom)

        self.op_registry: OpRegistry | None = None
        """Optional: supplies ``display_name`` for block boxes. Without it a
        block shows its raw ``op_id``, which keeps the view usable (and
        testable) with no registry wired up."""

        self.group_op_registry: GroupOpRegistry | None = None
        """Same, for AnalysisBlock titles (prompt6)."""

        self._document: Document | None = None
        self._selected_lane_ids: list[LaneId] = []
        self._selected_block_id: BlockId | None = None
        self._selected_cell_lanes: list[LaneId] = []
        self._cell_anchor: LaneId | None = None
        # prompt14: 設置先 (空セル) の選択。列選択・ブロック選択とは別の軸で、
        # 「どの Grid の、どの row の、どの列に置くか」を 1 つだけ持つ。
        self._target_path: GridPath | None = None
        self._target_row: int | None = None
        self._target_lanes: list[LaneId] = []
        self._target_anchor: LaneId | None = None
        self._pending_target: tuple[EmptyCellItem, object] | None = None
        """押下された空セルと、そのときの修飾キー。

        押した瞬間には「クリック(=選択)」か「ドラッグ(=ラバーバンド)」か
        決まらないので、閾値の判定が終わる ``finish_rubber_band()`` まで
        持ち越す (確認事項(4))。"""
        self._anchor_column: int | None = None
        self._selected_group_id: LaneId | None = None
        self._selected_analysis_id: BlockId | None = None
        self._selected_stage_id: str | None = None
        self._pending_stage_selection: tuple[BlockId, str] | None = None
        self._stage_selection_timer = QTimer(self)      # 親を付ける (plan35 §12 R4)
        self._stage_selection_timer.setSingleShot(True)
        self._stage_selection_timer.timeout.connect(self._flush_stage_selection)
        self._running_analysis_ids: set[BlockId] = set()
        self._stale_analysis_ids: set[BlockId] = set()
        """結果が child の現状より古い解析 (prompt12 層2)。``running`` と
        同じく rebuild を跨いで残す —— 編集のたびに再描画が走るため。"""

        self._block_move = BlockMoveGesture(self.metrics)
        self._pending_block_click: tuple[BlockItem, float, object] | None = None
        """押下された ``BlockItem`` と、そのときの scene x・修飾キー。

        押した瞬間には「クリック(=選択)」か「ドラッグ(=移動)」か決まらない
        ので、閾値の判定が終わる ``finish_block_move()`` まで持ち越す
        (確認事項(4))。空セルの ``_pending_target`` と同じ形。"""

        self._move_ghost_id: BlockId | None = None
        self._grid_offsets: dict[GridPath, float] = {}
        """``_build_grid`` が描いた各 Grid の scene y 原点 (prompt12)。"""

        self._anchor_path: GridPath = ()
        """``_anchor_column`` がどの Grid の列順で数えた位置か (prompt12)。"""
        """移動中にゴースト表示している block id (v3 p.3 の「元の箱」)。"""

        self._resize = SpanResizeGesture(self.metrics)
        self._resize_stop_reason: str | None = None
        """Why ``_resize``'s ``limit_column`` is where it is (see
        ``_span_resize_limit``) — only meaningful while a drag is in flight."""

        self._edge_scroll_timer = QTimer(self)   # 親を付ける (plan37 §12 R4)
        self._edge_scroll_timer.setInterval(self.EDGE_SCROLL_INTERVAL_MS)
        self._edge_scroll_timer.timeout.connect(self._on_edge_scroll_tick)
        self._edge_scroll_pos: QPoint | None = None
        """Viewport point the resize drag is parked at, while the edge scroll runs.

        **Viewport**, not scene: the whole point of the tick is that the same
        screen point means a different column once the view has scrolled, so the
        scene x has to be re-derived every tick (plan37 §6.2)."""
        self._edge_scroll_step = 0.0
        """px per tick, signed. ``0.0`` = not scrolling."""

        self._last_resize: SpanResizeReport | None = None
        self._last_fill: SpanResizeReport | None = None
        self._lane_drag = LaneDragGesture(self.metrics)
        self._band = RubberBandGesture()
        self._band_additive = False
        """``Ctrl``/``Shift`` held when the band started: add to the existing
        selection instead of replacing it (prompt11.md タスク2)."""

        self._analysis_min_widths: dict[tuple[str, bool, bool], float] = {}
        """Measured 「文字が十分入る」 width per analysis title (prompt19).

        On the *view*, like ``_thumbnails`` and for the same reason: the
        scene is rebuilt on every Document change, so an item-local cache
        would be thrown away exactly when it is needed. Measuring text is
        the one thing in ``_build_group_body`` that touches font metrics, so
        it happens once per distinct title and never per frame (タスク2).
        """

        self._output_source: OutputPreviewSource | None = None
        self._thumbnails: ThumbnailCache[QPixmap] = ThumbnailCache()
        """Lives on the *view*, not on the items: ``rebuild()`` clears the
        scene and mints new items on every Document change, so an item-local
        cache would be thrown away exactly when it is needed (prompt8.md
        「キャッシュはビュー側に置くこと」)."""

        self._analysis_source: AnalysisPreviewSource | None = None
        self._section_frame_pass: dict[BlockId, SectionFrame | None] | None = None
        """1 回の描画・更新のあいだだけ生きる ``section_frame_for`` の答え。

        キャッシュではなく**同じ 1 パスの中の重複排除**なので、パスを抜けた
        ら捨てる —— 残すと、次の ``Run`` の結果が古い答えに隠される。
        """
        self._section_thumbnails: ThumbnailCache[QPixmap] = ThumbnailCache()
        """断面プレビュー専用の、**別の** LRU (prompt21)。

        ``_thumbnails`` と分けてあるのは容量のため —— 1 つにすると、Run 1 回で
        焼かれた断面が 30 列ぶんの波形サムネイルを押し出し、次のスクロールで
        全部焼き直しになる。鍵の第 1 要素は ``str`` なので ``BlockId`` も
        ``LaneId`` も入るが、入れられることと混ぜてよいことは別である。
        """

    @property
    def grid_scene(self) -> GridScene:
        """The typed scene. ``QGraphicsView.scene()`` returns the same
        object, but only this accessor promises the ``lane_headers`` /
        ``block_items`` bookkeeping is there."""
        return self._scene

    # -- wiring --------------------------------------------------------
    def set_document(self, document: Document) -> None:
        if self._document is not None:
            self._document.remove_listener(self._on_document_changed)
        self._document = document
        document.add_listener(self._on_document_changed)
        self.rebuild()

    @property
    def document(self) -> Document | None:
        return self._document

    def _on_document_changed(self, _document: Document) -> None:
        self.rebuild()

    # -- selection -----------------------------------------------------
    @property
    def selected_lane_ids(self) -> list[LaneId]:
        """Selected lanes, in display order."""
        return list(self._selected_lane_ids)

    @property
    def selected_block_id(self) -> BlockId | None:
        return self._selected_block_id

    @property
    def selected_cell_lanes(self) -> list[LaneId]:
        """The selected *part* of the selected block's span, display order.

        Empty when no block is selected. A plain click on a block selects a
        single cell (the column under the pointer), which is what makes
        「Delete in this data」 mean something different from
        「Delete in all data」 (R8, PDF p.31).
        """
        return list(self._selected_cell_lanes)

    def select_lanes(self, lane_ids: list[LaneId]) -> None:
        """列を選ぶ。選択は**ただ 1 つの Grid の中に閉じる** (prompt12)。

        1 つのブロックは 1 つの Grid に閉じる (INV-7) ので、親の列と子の列を
        同時に選んだ状態からは ``設置`` の行き先が決まらない。またいだ指定が
        来たら**後から選んだ側** (``lane_ids`` の末尾) の Grid に切り替える
        —— 黙って片方を捨てるより、直前の操作を優先するほうが読める。
        """
        wanted = [LaneId(str(lane_id)) for lane_id in lane_ids]
        scope = None
        for lane_id in reversed(wanted):
            scope = self._scope_for(lane_id)
            if scope is not None:
                break
        order = list(scope.lane_order) if scope is not None else self._all_lane_order()
        self._selected_lane_ids = [lid for lid in order if lid in set(wanted)]
        self._selected_block_id = None
        self._set_cell_lanes([])
        # 列選択とセル選択はどちらも「設置先」なので、同時には持たない
        # (持つと ``設置`` の分岐が読めなくなる — prompt14 タスク1)。
        had_target = self._reset_target()
        self._apply_selection()
        self.laneSelectionChanged.emit(self.selected_lane_ids)
        self.blockSelectionChanged.emit(None)
        self.cellSelectionChanged.emit(None, [])
        if had_target:
            self.targetSelectionChanged.emit(None, [])

    def select_block(
        self, block_id: BlockId | None, *, cells: list[LaneId] | None = None
    ) -> None:
        """Select a block, optionally restricted to part of its span.

        ``cells=None`` means the whole span — the sensible default for a
        programmatic selection (and for 調整モード, which is about the block,
        not a column).
        """
        self._selected_block_id = block_id
        if block_id is None:
            self._set_cell_lanes([])
        elif cells is None:
            block = self._find_block(block_id)
            self._set_cell_lanes(list(block.span) if block is not None else [])
        else:
            self._set_cell_lanes(cells)
        had_target = self._reset_target() if block_id is not None else False
        self._apply_selection()
        self.blockSelectionChanged.emit(block_id)
        self.cellSelectionChanged.emit(block_id, self.selected_cell_lanes)
        if had_target:
            self.targetSelectionChanged.emit(None, [])

    def clear_selection(self) -> None:
        self._cancel_stage_selection()
        self._selected_lane_ids = []
        self._selected_block_id = None
        self._set_cell_lanes([])
        self._anchor_column = None
        had_target = self._reset_target()
        had_group = self._selected_group_id is not None
        had_analysis = self._selected_analysis_id is not None
        self._selected_group_id = None
        self._select_analysis_internal(None, None)
        self._apply_selection()
        self.laneSelectionChanged.emit([])
        self.blockSelectionChanged.emit(None)
        self.cellSelectionChanged.emit(None, [])
        if had_target:
            self.targetSelectionChanged.emit(None, [])
        if had_group:
            self.groupSelectionChanged.emit(None)
        if had_analysis:
            # R14: ステージの選択が外れたらオーバーレイも外す
            self.analysisSelectionChanged.emit(None)
            self.stageSelectionChanged.emit(None, None)

    def _set_cell_lanes(self, lane_ids: list[LaneId]) -> None:
        order = self._all_lane_order()
        wanted = set(lane_ids)
        self._selected_cell_lanes = [lid for lid in order if lid in wanted]
        if not self._selected_cell_lanes:
            self._cell_anchor = None

    # -- 設置先 (空セル) の選択 (prompt14, v3 p.1 ②) ---------------------
    @property
    def selected_target(self) -> tuple[int, list[LaneId]] | None:
        """``(row_index, lane_ids)`` の設置先、無ければ ``None``。

        ``selected_cell_lanes`` (既存ブロックの内部セル, R8) とは**別の軸**。
        あちらは「このブロックのこの部分」、こちらは「まだ何も無いここ」。
        """
        if self._target_row is None:
            return None
        return self._target_row, list(self._target_lanes)

    @property
    def selected_target_path(self) -> GridPath | None:
        """設置先の Grid の ``GridPath``。root なら ``()``。

        prompt12 以降は展開したグループの中のセルも選べるので、ここが
        ``()`` 以外を返しうる。「どの Grid か」を答える口はこの 1 本。
        """
        return self._target_path

    def select_target(
        self, row_index: int, lane_ids: list[LaneId], *, path: GridPath = ()
    ) -> bool:
        """``row_index`` の ``lane_ids`` を設置先にする。

        Returns whether the selection moved. 拒否する条件は 2 つ ——
        その row を持たない Grid と、**空でないセル**が混じっていること
        (空セルの定義は INV-2)。

        prompt12 で「非 root の Grid」は拒否理由ではなくなった: 展開した
        グループの中の空セルも設置先になる。``path`` はそのまま
        ``selected_target_path`` に載り、``InsertBlock`` は span から
        ``resolve_grid`` で同じ Grid に行き着く。
        """
        scope = self._scope_of_row(row_index, tuple(path))
        if scope is None:
            return False
        wanted = {LaneId(str(lane_id)) for lane_id in lane_ids}
        lanes = [
            lane_id
            for lane_id in scope.lane_order
            if lane_id in wanted and self._cell_is_empty(scope, row_index, lane_id)
        ]
        if not lanes:
            return False
        self._target_path = tuple(path)
        self._target_row = int(row_index)
        self._target_lanes = lanes
        if self._target_anchor not in lanes:
            self._target_anchor = lanes[0]
        # 「位置」を 2 つ持たない: 列選択もブロック選択もここで降ろす。
        had_lanes = bool(self._selected_lane_ids)
        had_block = self._selected_block_id is not None
        self._selected_lane_ids = []
        self._anchor_column = None
        self._selected_block_id = None
        self._set_cell_lanes([])
        self._apply_selection()
        if had_lanes:
            self.laneSelectionChanged.emit([])
        if had_block:
            self.blockSelectionChanged.emit(None)
            self.cellSelectionChanged.emit(None, [])
        self.targetSelectionChanged.emit(self._target_row, list(lanes))
        return True

    def clear_target(self) -> None:
        """設置先の選択を解く。選ばれていなければ何も起きない (無音)。"""
        if not self._reset_target():
            return
        self._apply_selection()
        self.targetSelectionChanged.emit(None, [])

    def _reset_target(self) -> bool:
        """Drop the target state silently. Returns whether there was one.

        The emit is the caller's, so a gesture that moves several selections
        at once (``select_lanes``, ``clear_selection``) still fires one signal
        per axis and in a fixed order.
        """
        had = self._target_row is not None
        self._target_path = None
        self._target_row = None
        self._target_lanes = []
        self._target_anchor = None
        return had

    def _cell_is_empty(
        self, scope: GridScope, row_index: int, lane_id: LaneId
    ) -> bool:
        """INV-2 そのものの問い: その Row にその lane を含むブロックが無いか。

        まだ存在しない Row は「空」—— ``InsertBlock`` がその Row を作る。
        """
        try:
            return scope.grid.cell(lane_id, row_index) is None
        except KeyError:
            return True

    def _select_target_cell(self, item: EmptyCellItem, modifiers) -> None:
        """空セルの押下 (閾値未満で離された) を設置先の選択に変える。

        Shift / Ctrl は**同じ row の中でだけ**成立する (確認事項(5))。行や
        Grid をまたいだら、後から選んだ側にまるごと切り替える —— 1 つの
        ブロックは 1 つの Row・1 つの Grid に閉じるため。
        """
        if not item.selectable:
            return
        scope = self._scope_of_row(item.row_index, item.path)
        if scope is None:
            return
        same_place = (
            self._target_row == item.row_index
            and (self._target_path or ()) == item.path
        )
        lane_id = item.cell_lane_id
        ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        if same_place and ctrl:
            current = set(self._target_lanes)
            current.symmetric_difference_update({lane_id})
            lanes = [lid for lid in scope.lane_order if lid in current]
            anchor = lane_id
        elif same_place and shift and self._target_anchor is not None:
            lanes = self._empty_run(
                scope, item.row_index, self._target_anchor, lane_id
            )
            anchor = self._target_anchor
        else:
            lanes = [lane_id]
            anchor = lane_id
        if not lanes:
            self.clear_target()
            return
        self._target_anchor = anchor
        if not self.select_target(item.row_index, lanes, path=item.path):
            self._target_anchor = None

    def _empty_run(
        self, scope: GridScope, row_index: int, anchor: LaneId, target: LaneId
    ) -> list[LaneId]:
        """アンカーから target へ向かって、**ブロックに当たる手前まで**。

        飛ばして向こう側まで選ばないのは、飛び番の span が INV-5 の分割規則
        (縮めた span は連続) と噛み合わないから —— 「範囲を手前で止める」
        (確認事項(5))。
        """
        order = list(scope.lane_order)
        if anchor not in order or target not in order:
            return [target]
        start, end = order.index(anchor), order.index(target)
        step = 1 if end >= start else -1
        run: list[LaneId] = []
        for position in range(start, end + step, step):
            lane_id = order[position]
            if not self._cell_is_empty(scope, row_index, lane_id):
                break
            run.append(lane_id)
        chosen = set(run)
        return [lane_id for lane_id in order if lane_id in chosen]

    def _find_block(self, block_id: BlockId) -> Block | None:
        if self._document is None:
            return None
        return self._document.find_block(block_id)

    def _apply_selection(self) -> None:
        selected = set(self._selected_lane_ids)
        for header in self._scene.lane_headers:
            header.set_selected(header.lane_id in selected)
        cells = set(self._selected_cell_lanes)
        for block in self._scene.block_items:
            is_selected = block.block_id == self._selected_block_id
            block.set_selected(is_selected)
            block.set_selected_lanes(cells if is_selected else ())
            # v2 p.3: 列を選ぶと、その列に掛かるブロックのセルも
            # 「押下されたモード」になる。反映口はここ 1 本のまま。
            block.set_lane_selected_cells(selected)
        for group in self._scene.group_items:
            group.set_selected(group.lane_id == self._selected_group_id)
        for analysis in self._scene.analysis_items:
            analysis.set_selected(analysis.block_id == self._selected_analysis_id)
        for stage in self._scene.stage_items:
            stage.set_selected(
                stage.block_id == self._selected_analysis_id
                and stage.stage_id == self._selected_stage_id
            )
        target_lanes = set(self._target_lanes)
        target_path = self._target_path or ()
        for cell in self._scene.empty_cells:
            cell.set_selected(
                self._target_row is not None
                and cell.row_index == self._target_row
                and cell.path == target_path
                and cell.cell_lane_id in target_lanes
            )

    # -- group / analysis / stage selection (prompt6) -------------------
    @property
    def selected_group_id(self) -> LaneId | None:
        """The GroupLane whose Group tools are enabled (タスク3)."""
        return self._selected_group_id

    @property
    def selected_analysis_id(self) -> BlockId | None:
        return self._selected_analysis_id

    @property
    def selected_stage_id(self) -> str | None:
        return self._selected_stage_id

    def select_group(self, lane_id: LaneId | None) -> None:
        self._selected_group_id = LaneId(str(lane_id)) if lane_id else None
        self._selected_lane_ids = []
        self._selected_block_id = None
        self._set_cell_lanes([])
        self._select_analysis_internal(None, None)
        self._apply_selection()
        self.laneSelectionChanged.emit([])
        self.blockSelectionChanged.emit(None)
        self.groupSelectionChanged.emit(
            str(self._selected_group_id) if self._selected_group_id else None
        )

    def select_analysis(
        self,
        block_id: BlockId | None,
        *,
        stage_id: str | None = None,
        emit_stage: bool = True,
    ) -> None:
        """Select an AnalysisBlock, optionally one of its stages (R13/R14).

        Selecting a stage keeps the block selected — the mock's p.56-57 has
        the block outlined *and* the stage highlighted, and the controller
        needs both ids to know which overrides an overlay belongs to.

        ``emit_stage=False`` は**クリック経路専用**。ダブルクリック判定の
        あいだ R14 の副作用を保留するために使う。
        """
        self._select_analysis_internal(
            BlockId(str(block_id)) if block_id else None, stage_id
        )
        previous_group_id = self._selected_group_id
        if self._selected_analysis_id is not None and self._document is not None:
            group = self._document.group_of_analysis(self._selected_analysis_id)
            self._selected_group_id = group.id if group is not None else None
        self._apply_selection()
        if self._selected_group_id != previous_group_id:
            # 解析を選ぶとその親グループも選択状態になる。黙って書き換えると
            # Group tools パレットの有効/無効 (``groupSelectionChanged`` だけを
            # 見ている) が取り残され、グループが選択表示なのにパレットが
            # 無効のまま —— 解析を消した後に D&D できない、になる。
            self.groupSelectionChanged.emit(
                str(self._selected_group_id) if self._selected_group_id else None
            )
        self.analysisSelectionChanged.emit(
            str(self._selected_analysis_id) if self._selected_analysis_id else None
        )
        if emit_stage:
            self.stageSelectionChanged.emit(
                str(self._selected_analysis_id) if self._selected_analysis_id else None,
                self._selected_stage_id,
            )

    def _begin_stage_selection(self, item: StageItem) -> None:
        """Stage 行のプレス: 選択は即座に、R14 の通知だけを遅らせる。

        ダブルクリックの 1 回目のプレスと区別が付くのは
        ``doubleClickInterval()`` 経過後なので、それまで
        ``stageSelectionChanged`` を握っておく。ハイライトと
        ``analysisSelectionChanged`` は即座に出す (要件 U4)。
        """
        self.select_analysis(item.block_id, stage_id=item.stage_id, emit_stage=False)
        self._pending_stage_selection = (item.block_id, item.stage_id)
        delay = self.STAGE_SELECTION_DELAY_MS
        if delay is None:
            delay = QApplication.doubleClickInterval()
        self._stage_selection_timer.start(int(delay))

    def _cancel_stage_selection(self) -> None:
        """保留中の ``stageSelectionChanged`` を捨てる (ダブルクリック / 全解除)。"""
        self._stage_selection_timer.stop()
        self._pending_stage_selection = None

    def _flush_stage_selection(self) -> None:
        """猶予を過ぎた = 単クリックだった。いま R14 の通知を出す。

        発火までに選択が別対象へ移っていたら**撃たない** —— 消えた stage の
        オーバーレイが後から湧くのを防ぐ (plan35 §6.3 / §12 R2,R3)。
        """
        pending = self._pending_stage_selection
        self._pending_stage_selection = None
        if pending is None:
            return
        block_id, stage_id = pending
        if (
            self._selected_analysis_id != block_id
            or self._selected_stage_id != stage_id
        ):
            return
        self.stageSelectionChanged.emit(str(block_id), stage_id)

    def _select_analysis_internal(
        self, block_id: BlockId | None, stage_id: str | None
    ) -> None:
        self._selected_analysis_id = block_id
        self._selected_stage_id = stage_id if block_id is not None else None

    def set_analysis_running(self, block_id: BlockId | str, running: bool) -> None:
        """Grey the Run button while a heavy job is in flight (p.52-53).

        Only the button's own label changes — the rest of the GUI stays
        live, which is the 受け入れ条件 "グループ解析の実行中も UI が操作可能".
        """
        block_id = BlockId(str(block_id))
        if running:
            self._running_analysis_ids.add(block_id)
        else:
            self._running_analysis_ids.discard(block_id)
        for item in self._scene.analysis_items:
            if item.block_id == block_id:
                item.running = running
                item.update()

    def set_analysis_stale(self, block_ids: Iterable[BlockId | str]) -> None:
        """「要再実行」を出す解析ブロックを差し替える (prompt12 層2)。

        ``set_analysis_running`` と同じ経路 —— 状態は View が持ち、
        ``_build_group_body`` が rebuild のたびに読み直す。
        """
        wanted = {BlockId(str(block_id)) for block_id in block_ids}
        if wanted == self._stale_analysis_ids:
            return
        self._stale_analysis_ids = wanted
        for item in self._scene.analysis_items:
            stale = item.block_id in wanted
            if item.stale != stale:
                item.stale = stale
                item.update()

    def group_items_for(self, lane_id: LaneId) -> list[GroupLaneItem]:
        return [
            item for item in self._scene.group_items if item.lane_id == LaneId(str(lane_id))
        ]

    def analysis_item_for(self, block_id: BlockId) -> AnalysisBlockItem | None:
        for item in self._scene.analysis_items:
            if item.block_id == BlockId(str(block_id)):
                return item
        return None

    def stage_item_for(self, block_id: BlockId, stage_id: str) -> StageItem | None:
        for item in self._scene.stage_items:
            if item.block_id == BlockId(str(block_id)) and item.stage_id == stage_id:
                return item
        return None

    def request_make_group(self) -> bool:
        """R11 (p.45): fold the current lane selection into a group."""
        lane_ids = self.selected_lane_ids
        if len(lane_ids) < 2:
            return False
        self.makeGroupRequested.emit([str(lane_id) for lane_id in lane_ids])
        return True

    def request_toggle_expand(
        self, target_id: str, *, analysis: bool = False
    ) -> None:
        self.toggleExpandRequested.emit(str(target_id), analysis)

    def _click_group(self, lane_id: LaneId) -> None:
        """畳まれたグループのシングルクリック (``UImodify_v2.pdf`` p.7)。

        p.7 は「押下すると展開される」と書いているが、シングルクリックを
        素直に開閉トグルにすると、``Group tools`` を使うための「グループを
        選ぶ」操作 (prompt6) が開閉と不可分になる。そこで **選択 +
        「閉じていれば開く」** に倒す —— 開いているときは閉じない
        (閉じたいならダブルクリック、これは従来どおりトグル)。

        既に開いているときに ``ToggleExpanded`` を出さないのが要点:
        ``toggle_expanded`` は ``Document.apply`` を通る Command なので、
        出すと選択操作が Undo 履歴を埋めてしまう。
        """
        self.select_group(lane_id)
        if self._document is None:
            return
        group = self._document.find_group(LaneId(str(lane_id)))
        if group is None or group.expanded:
            return
        self.request_toggle_expand(str(lane_id))

    def _on_run_clicked(self, block_id: BlockId) -> None:
        self.runAnalysisRequested.emit(str(block_id))

    # -- Grid スコープ seam (prompt13.md タスク0, View 側) ---------------
    def _scopes(self) -> list[GridScope]:
        """Every drawn Grid — root first, then expanded/collapsed children.

        The single place the View walks the group tree. ``_scope_for`` /
        ``_scope_of_block`` / ``_scope_of_row`` are lookups into this list,
        so there is exactly one definition of "which Grid" for the whole
        view (prompt13.md タスク0 「1 つのヘルパに集約」).
        """
        if self._document is None:
            return []
        scopes: list[GridScope] = []

        def walk(grid: Grid, path: GridPath, depth: int) -> None:
            columns = grid.columns()
            scopes.append(
                GridScope(
                    grid=grid,
                    path=path,
                    depth=depth,
                    lane_order=tuple(lane.id for lane in grid.lanes_by_order()),
                    column_order=tuple(column.id for column in columns),
                    slot_spans=tuple(
                        (column.id, first, n_slots)
                        for column, first, n_slots in slot_spans(columns)
                    ),
                )
            )
            for group in sorted(grid.group_lanes, key=lambda g: g.order):
                walk(group.child, path + (group.id,), depth + 1)

        walk(self._document.grid, (), 0)
        return scopes

    def _scope_for(self, lane_id: LaneId | None = None) -> GridScope | None:
        """The Grid holding ``lane_id`` — or the **root** scope for ``None``.

        ``None`` is not a degenerate case: "the grid the user is editing"
        is the root until prompt12 makes a child selectable, and spelling
        that as ``_scope_for()`` keeps even the root-only callers going
        through the seam instead of reaching for ``document.grid``.
        """
        scopes = self._scopes()
        if not scopes:
            return None
        if lane_id is None:
            return scopes[0]
        target = LaneId(str(lane_id))
        for scope in scopes:
            if target in scope.column_order:
                return scope
        return None

    def _scope_of_block(self, block_id: BlockId) -> GridScope | None:
        """The Grid holding ``block_id`` (a folded block lives in a child)."""
        target = BlockId(str(block_id))
        for scope in self._scopes():
            for row in scope.grid.rows:
                if any(block.id == target for block in row.blocks):
                    return scope
        return None

    def _scope_of_row(self, row_index: int, path: GridPath = ()) -> GridScope | None:
        """The scope at ``path``, if it actually carries ``row_index``."""
        for scope in self._scopes():
            if scope.path != path:
                continue
            try:
                scope.grid.row(row_index)
            except KeyError:
                return None
            return scope
        return None

    def _scope_of_path(self, path: GridPath = ()) -> GridScope | None:
        """``path`` の Grid の ``GridScope``(``()`` は root)。未知なら ``None``。"""
        target = tuple(path)
        for scope in self._scopes():
            if tuple(scope.path) == target:
                return scope
        return None

    # -- rebuild -------------------------------------------------------
    def _lane_order(self) -> list[LaneId]:
        """Display order of the *plain* lanes in the root grid.

        Groups are excluded because everything this feeds — span resize,
        header drag, cell selection — operates on data columns. A group bar
        is not a data column: it cannot be swept into a span, and reordering
        it is a different gesture.
        """
        scope = self._scope_for()
        return list(scope.lane_order) if scope is not None else []

    def _all_lane_order(self) -> list[LaneId]:
        """Every data column at every depth, in the order they are drawn.

        ``_lane_order()`` is root-only because the gestures that use it index
        into the root grid's columns. *Selection* cannot be: a folded lane is
        still on screen whenever its group is expanded (INV-7 moves lanes,
        it does not delete them), and filtering the selection against the
        root order would silently drop every child-grid lane a rubber band
        caught.
        """
        if self._document is None:
            return []
        order: list[LaneId] = []

        def walk(grid: Grid) -> None:
            order.extend(lane.id for lane in grid.lanes_by_order())
            for group in sorted(grid.group_lanes, key=lambda g: g.order):
                walk(group.child)

        walk(self._document.grid)
        return order

    def _column_order(self) -> list[LaneId]:
        """Every root column, groups included — the drawn left-to-right order."""
        scope = self._scope_for()
        return list(scope.column_order) if scope is not None else []

    def rebuild(self) -> None:
        with self._one_section_frame_pass():
            self._rebuild()

    def _rebuild(self) -> None:
        scene = self._scene
        # ``scene.clear()`` は C++ オブジェクトごと消すので、押下中の空セル
        # とブロックへの参照はここで手放す (押下と離しの間にモデルが変わった
        # 場合)。ゴーストも新しい item には付いていないので忘れてよい。
        self._pending_target = None
        self._pending_block_click = None
        self._move_ghost_id = None
        self._grid_offsets = {}
        self._drop_op_id = None
        self._group_drop_op_id = None
        self._group_drop_zones = []
        scene.clear()
        scene.lane_headers = []
        scene.block_items = []
        scene.row_guides = []
        scene.row_gaps = []
        scene.row_plus_buttons = []
        scene.empty_cells = []
        scene.group_items = []
        scene.analysis_items = []
        scene.stage_items = []
        scene.output_items = []
        scene.output_rules = []
        scene.output_captions = []
        scene.analysis_previews = []
        scene.analysis_placeholders = []
        # scene.clear() deletes the C++ objects, so the drag overlays are
        # recreated per rebuild rather than kept as long-lived members.
        scene.span_preview = SpanPreviewItem()
        scene.drop_indicator = LaneDropIndicator()
        scene.rubber_band = RubberBandItem()
        scene.tool_drop_ghost = ToolDropGhostItem()
        scene.grid_bands = []
        scene.addItem(scene.span_preview)
        scene.addItem(scene.drop_indicator)
        scene.addItem(scene.rubber_band)
        scene.addItem(scene.tool_drop_ghost)
        if self._document is None:
            return

        self._prune_selection()

        metrics = self.metrics
        bottom = self._build_grid(
            self._document.grid, y_offset=0.0, depth=0, path=()
        )
        widest = max(
            (total_slots(grid.columns()) for grid in self._document.all_grids()),
            default=0,
        )
        width, _height = metrics.content_size(widest, 0)
        scene.setSceneRect(QRectF(0, 0, width, bottom + metrics.margin_bottom))
        self._apply_selection()
        self.refresh_outputs()
        self._apply_analysis_previews()

    def _prune_selection(self) -> None:
        """Drop selections whose target no longer exists.

        Grouping *moves* lanes into a child grid rather than deleting them
        (INV-7), so the live set has to be the document-wide one — pruning
        against the root grid alone would clear the selection every time a
        column was folded, even though it is still on screen.
        """
        document = self._document
        assert document is not None
        live_lanes = document.all_lane_ids()
        self._selected_lane_ids = [
            lid for lid in self._selected_lane_ids if lid in live_lanes
        ]
        selected_block = (
            document.find_block(self._selected_block_id)
            if self._selected_block_id is not None
            else None
        )
        if self._selected_block_id is not None and selected_block is None:
            self._selected_block_id = None
        # 部分選択は「選択中ブロックの span の一部」でしかありえない。
        # ShrinkSpan で外れた lane がそのまま残っていると、次の削除が
        # 存在しない cell を指してしまう。
        live_cells = (
            selected_block.span & live_lanes if selected_block is not None else set()
        )
        self._selected_cell_lanes = [
            lid for lid in self._selected_cell_lanes if lid in live_cells
        ]
        if self._target_row is not None:
            # 設置先はモデル上の (Grid, row, lane) を指しているので、行が
            # 消えても列が畳まれても、そこにブロックが入っても指し先を失う。
            scope = self._scope_of_row(self._target_row, self._target_path or ())
            lanes = (
                [
                    lane_id
                    for lane_id in self._target_lanes
                    if lane_id in scope.lane_order
                    and self._cell_is_empty(scope, self._target_row, lane_id)
                ]
                if scope is not None
                else []
            )
            if lanes:
                self._target_lanes = lanes
            else:
                self._reset_target()
        if (
            self._selected_group_id is not None
            and document.find_group(self._selected_group_id) is None
        ):
            self._selected_group_id = None
            # select_analysis と同じ理由: パレットの有効/無効を取り残さない。
            self.groupSelectionChanged.emit(None)
        if self._selected_analysis_id is not None:
            analysis = document.find_analysis(self._selected_analysis_id)
            if analysis is None:
                self._selected_analysis_id = None
                self._selected_stage_id = None
            elif (
                self._selected_stage_id is not None
                and analysis.find_stage(self._selected_stage_id) is None
            ):
                self._selected_stage_id = None

    # -- recursive grid drawing (prompt6 タスク2) -----------------------
    def _build_grid(
        self, grid: Grid, *, y_offset: float, depth: int, path: GridPath = ()
    ) -> float:
        """Draw one Grid at ``y_offset`` and return its bottom edge.

        Recursion is what makes the accordion (p.47-49) fall out: an
        expanded GroupLane simply draws its child Grid inside a frame under
        the parent's rows, using the same code that drew the parent. The
        alternative — a second "group grid" renderer — would have to keep
        every hit-test, selection and gesture rule in step with this one by
        hand.
        """
        scene = self._scene
        metrics = self.metrics
        # 「この Grid はどの高さから描かれたか」。scene 座標を行ランクに
        # 直すジェスチャ (prompt16 の移動) は metrics だけでは足りない ——
        # metrics は 1 つの Grid を原点から描いた座標しか知らないため。
        self._grid_offsets[tuple(path)] = y_offset
        columns = grid.columns()
        # prompt19 (v4 p.3): 横位置は**スロット**で数える。``Lane`` は 1
        # スロット、``GroupLane`` は畳んだ列数ぶん —— これで畳んだバーが
        # 元の列と同じ幅になり、``enumerate(columns)`` は使えなくなる
        # (リスト上の位置と描かれる位置がずれるため)。
        spans = slot_spans(columns)
        lanes = grid.lanes_by_order()
        lane_order = [lane.id for lane in lanes]
        total = total_slots(columns)
        entry_at_slot = {first: entry for entry, first, _n in spans}
        n_lane_columns = len([c for c in columns if not isinstance(c, GroupLane)])

        if depth == 0:
            caption = QGraphicsSimpleTextItem("Data index")
            caption_font = QFont(caption.font())
            caption_font.setBold(True)
            caption.setFont(caption_font)
            caption.setBrush(_CAPTION_COLOR)
            caption.setPos(
                metrics.margin_left,
                metrics.index_row_y + y_offset + metrics.index_row_height / 4,
            )
            scene.addItem(caption)

        rows = sorted(grid.rows, key=lambda row: row.index)
        for position, row in enumerate(rows):
            guide = RowGuide(
                _shift(metrics.row_band_rect(position, total), y_offset),
                row_index=row.index,
                gutter_width=metrics.gutter_width,
                text_inset=metrics.gutter_text_inset,
                path=path,
            )
            scene.addItem(guide)
            scene.row_guides.append(guide)

        # prompt13 (v3 p.1 ①): 行と行の隙間と、その隙間を開くガターの [+]。
        # n 本の row には n+1 個 — 先頭 (ヘッダの下) と末尾 (output 罫線の上)
        # を含む。空の Grid でも 1 個は出る (そこが最初の行になる)。
        for position in range(len(rows) + 1):
            gap = RowGapItem(
                _shift(metrics.row_gap_rect(position, total), y_offset),
                position=position,
                path=path,
            )
            gap.on_click = self._on_item_clicked
            scene.addItem(gap)
            scene.row_gaps.append(gap)

            plus = RowInsertButton(
                _shift(metrics.row_plus_rect(position), y_offset),
                position=position,
                path=path,
            )
            plus.on_click = self._on_item_clicked
            scene.addItem(plus)
            scene.row_plus_buttons.append(plus)

        # 列ヘッダ: 通常レーンは Data index + 名前、GroupLane は p.47 のバー。
        # 位置はスロット番号 —— グループは元の列位置に、元の列数ぶんの幅で
        # 居座る (v4 p.3 修正案 1「group の横幅を小さくしない」)。
        data_index = 0
        for entry, first_slot, n_slots in spans:
            if isinstance(entry, GroupLane):
                item = GroupLaneItem(
                    _shift(
                        metrics.header_rect(first_slot, n_slots=n_slots), y_offset
                    ),
                    lane_id=entry.id,
                    name=entry.name,
                    member_count=entry.member_count(),
                    expanded=entry.expanded,
                )
                item.on_click = self._on_item_clicked
                scene.addItem(item)
                scene.group_items.append(item)
                continue
            data_index += 1
            index_item = LaneIndexItem(
                _shift(metrics.index_cell_rect(first_slot), y_offset),
                lane_id=entry.id,
                index=data_index,
            )
            index_item.on_click = self._on_item_clicked
            scene.addItem(index_item)

            header = LaneHeaderItem(
                _shift(metrics.header_rect(first_slot), y_offset),
                lane_id=entry.id,
                name=_lane_name(entry),
                index=data_index,
                total=max(n_lane_columns, 1),
                valid_axes=_lane_valid_axes(entry),
            )
            header.on_click = self._on_item_clicked
            scene.addItem(header)
            scene.lane_headers.append(header)

        # 「その列はどのスロットから始まるか」。以前はリスト上の位置だった
        # —— グループが 1 列より広くなった時点で、その 2 つは別物になる。
        slot_of = {entry.id: first for entry, first, _n in spans}
        for position, row in enumerate(rows):
            occupied: set[int] = set()
            for block in row.blocks:
                title, subtitle = self._block_labels(block)
                positions = sorted(
                    slot_of[lane_id] for lane_id in block.span if lane_id in slot_of
                )
                runs = _runs(positions)
                for run_index, (first, last) in enumerate(runs):
                    covered = [entry_at_slot[i].id for i in range(first, last + 1)]
                    occupied.update(range(first, last + 1))
                    item = BlockItem(
                        _shift(metrics.span_rect(first, last, position), y_offset),
                        block_id=block.id,
                        title=title,
                        subtitle=subtitle,
                        row_index=row.index,
                        lane_ids=covered,
                        first_column=first,
                        # v3 p.2: 掴み手は**ブロックに 1 対**。非連続 span は
                        # run ごとに箱があるので、最左の箱にだけ左を、最右の
                        # 箱にだけ右を出す (途中の箱の端はブロックの「内側」)。
                        has_left_handle=run_index == 0,
                        has_right_handle=run_index == len(runs) - 1,
                    )
                    item.on_click = self._on_item_clicked
                    scene.addItem(item)
                    scene.block_items.append(item)

            # prompt14 (v3 p.1 ②): ブロックに覆われていない列に空セルを敷く。
            # ``GroupLane`` の列には敷かない —— グループバーは span に入れ
            # られないので、そこは「置ける空セル」ではない。
            for entry, first_slot, _n_slots in spans:
                if isinstance(entry, GroupLane) or first_slot in occupied:
                    continue
                cell = EmptyCellItem(
                    _shift(
                        metrics.span_rect(first_slot, first_slot, position), y_offset
                    ),
                    row_index=row.index,
                    lane_id=entry.id,
                    path=path,
                    # prompt12: 子 Grid の空セルも設置先に選べる。
                    # 「描かれているのに押せない」状態はここで終わる。
                    selectable=True,
                )
                scene.addItem(cell)
                scene.empty_cells.append(cell)

        bottom = (
            metrics.row_y(len(rows) - 1) + metrics.row_height
            if rows
            else metrics.header_y + metrics.header_height
        ) + y_offset

        # output 行は「rows を描き終えた直後・group body より前」(prompt8)。
        # bottom を伸ばすので、_build_group_body も sceneRect もその下から
        # 始まる — 追随のために足す計算はここ 1 箇所だけになる。
        bottom = self._build_output_row(
            spans, n_rows=len(rows), y_offset=y_offset, bottom=bottom
        )

        # ラバーバンドが「どの Grid の上で引かれたか」を後から答えられるよう、
        # 描いた範囲と列を記録する (group body の前 — 子 Grid の帯は子自身が
        # 自分の深さで積む)。
        scene.grid_bands.append(
            GridBand(
                top=metrics.index_row_y + y_offset,
                bottom=bottom,
                depth=depth,
                lane_slots=tuple(
                    (entry.id, first_slot)
                    for entry, first_slot, _n in spans
                    if not isinstance(entry, GroupLane)
                ),
            )
        )

        for group in sorted(grid.group_lanes, key=lambda g: g.order):
            first_slot = slot_of[group.id]
            bottom = self._build_group_body(
                group,
                top=bottom,
                depth=depth,
                path=path,
                first_slot=first_slot,
                n_slots=next(n for e, _f, n in spans if e is group),
            )

        # 未使用。``lane_order`` を組み立てたまま捨てているのは、この
        # 関数が「描く順序」を 1 度だけ確定させる場所だからで、順序その
        # ものは ``GridScope`` (と、そこから引くスロット) が持っている。
        del lane_order
        return bottom

    # -- output row (prompt8.md タスク4, UImodify_v1.pdf p.3) -----------
    def set_output_source(self, source: OutputPreviewSource | None) -> None:
        """Inject where chain-output previews come from.

        Without one there is no output row at all — a bare ``GridStackView``
        (which is how most of the existing tests build it) must keep
        drawing exactly what it drew before.
        """
        self._output_source = source
        self._thumbnails.clear()
        self.rebuild()

    @property
    def output_source(self) -> OutputPreviewSource | None:
        return self._output_source

    def _build_output_row(
        self,
        spans: list[tuple[object, int, int]],
        *,
        n_rows: int,
        y_offset: float,
        bottom: float,
    ) -> float:
        """Rule + ``output`` caption + one thumbnail per data column.

        Drawn for the root grid *and* for every expanded child grid: a
        child grid has its own columns and its own rows, so "the output
        after every row" means the same thing there and needs saying.

        Takes the slot spans rather than the columns: a ``GroupLane`` has no
        thumbnail, and prompt19 makes it leave **its whole slot span** empty
        so the data columns to its right keep the x their headers have.
        """
        if self._output_source is None:
            return bottom
        scene = self._scene
        metrics = self.metrics
        total = sum(n_slots for _entry, _first, n_slots in spans)

        rule = OutputRuleItem(
            _shift(metrics.output_rule_rect(n_rows, total), y_offset)
        )
        scene.addItem(rule)
        scene.output_rules.append(rule)

        caption = OutputCaptionItem(
            _shift(metrics.output_caption_rect(n_rows), y_offset)
        )
        scene.addItem(caption)
        scene.output_captions.append(caption)

        for entry, first_slot, _n_slots in spans:
            if isinstance(entry, GroupLane):
                continue  # データ列ではないので空欄 (prompt8.md タスク3)
            item = OutputPreviewItem(
                _shift(metrics.output_cell_rect(first_slot, n_rows), y_offset),
                lane_id=entry.id,
            )
            item.on_click = self._on_output_preview_clicked
            scene.addItem(item)
            scene.output_items.append(item)

        return max(bottom, metrics.output_bottom(n_rows) + y_offset)

    def refresh_outputs(self) -> None:
        """Re-read every thumbnail's state and picture, in place.

        Deliberately does **not** call ``rebuild()``: ``outputsUpdated``
        fires on every recompute, and tearing down/rebuilding the whole
        scene each time would cost far more than the thumbnails it is
        trying to update — and would drop selection and in-flight drags
        with it (prompt8.md タスク4).
        """
        self.refresh_lane_headers()
        source = self._output_source
        if source is None:
            return
        for item in self._scene.output_items:
            frame = source.frame_for(item.lane_id)
            state = source.state_for(item.lane_id)
            pixmap: QPixmap | None = None
            if state != "invalid" and frame is not None:
                rect = item.rect()
                size = (max(int(rect.width()), 1), max(int(rect.height()), 1))
                pixmap = self._thumbnails.get_or_create(
                    lane_id=item.lane_id,
                    frame=frame,
                    size=size,
                    revision=revision_of(source, item.lane_id),
                    factory=lambda f=frame, sz=size: render_thumbnail(f, sz),
                )
            item.set_preview(state, pixmap)

    def refresh_lane_headers(self) -> None:
        """ヘッダ下段の軸チップを読み直す (v6 p.1)。

        ``refresh_outputs`` と同じ流儀で **in-place**: ``rebuild()`` は
        呼ばない。``valid_axes`` はその列が最初に実行されたときに
        (``Executor`` が ``lane.data.geometry`` に触るのと同じ
        ``load()`` で) 判るので、``outputsUpdated`` の 1 往復で
        「空欄 → チップ」に変わればよく、そのためにシーンごと組み直す
        のは選択とドラッグを道連れにするだけである。

        ``_output_source`` が無くても動く —— チップはデータの持ち物の
        話で、プレビューを誰が供給するかとは関係が無い。
        """
        document = self._document
        if document is None:
            return
        for header in self._scene.lane_headers:
            # ``find_lane`` は深さを問わない —— 展開されたグループの
            # 子 Grid にもヘッダは並ぶ。
            lane = document.find_lane(header.lane_id)
            if lane is not None:
                header.set_valid_axes(_lane_valid_axes(lane))

    # -- 解析プレビュー (prompt21 タスク4, v5 p.2) ----------------------
    def set_analysis_preview_source(
        self, source: AnalysisPreviewSource | None
    ) -> None:
        """解析結果のプレビューをどこから引くかを注入する。

        ``set_output_source`` と同じ形。無ければプレビュー枠は 1 つも
        出ない —— 素の ``GridStackView`` (既存テストのほとんどがこれ) が
        今までどおりの絵を描き続けることが条件。
        """
        self._analysis_source = source
        self._section_thumbnails.clear()
        self.rebuild()

    @property
    def analysis_preview_source(self) -> AnalysisPreviewSource | None:
        return self._analysis_source

    def _section_frame_for(self, block_id: BlockId) -> SectionFrame | None:
        """供給元に「この解析の絵はあるか」を訊く。**解析は走らせない**。

        1 回の描画・更新の中では答えを使い回す (:attr:`_section_frame_pass`)。
        ``build_section_frame`` は結果を読み直して 2–98 パーセンタイルを取る
        ので、``_build_group_body`` と ``_apply_analysis_previews`` が
        別々に呼ぶと、解析 1 つあたり同じ計算が 2 度走る。
        """
        source = self._analysis_source
        if source is None:
            return None
        cached = self._section_frame_pass
        if cached is not None and block_id in cached:
            return cached[block_id]
        frame = source.section_frame_for(str(block_id))
        if cached is not None:
            cached[block_id] = frame
        return frame

    def _line_frame_for(self, block_id: BlockId) -> LineFrame | None:
        """供給元に「この解析の折れ線はあるか」を訊く。**解析は走らせない**。

        断面を返さない解析 (``group.backscatter_distribution``) のための口。
        供給元が ``line_frame_for`` を持たなければ常に ``None``。
        """
        source = self._analysis_source
        if source is None:
            return None
        line_frame_for = getattr(source, "line_frame_for", None)
        if line_frame_for is None:
            return None
        return line_frame_for(str(block_id))

    def _has_analysis_preview(self, block_id: BlockId) -> bool:
        """プレビュー枠を出すか —— 断面か折れ線のどちらかが取れる解析だけ。"""
        return (
            self._section_frame_for(block_id) is not None
            or self._line_frame_for(block_id) is not None
        )

    @contextmanager
    def _one_section_frame_pass(self):
        """この中では ``section_frame_for`` を解析 1 つにつき 1 度だけ呼ぶ。

        入れ子は外側の 1 回に畳む —— ``refresh_analysis_previews`` の中の
        ``rebuild()`` がまさにそれで、集合の判定と描画で同じ答えを使う。
        """
        if self._section_frame_pass is not None:
            yield
            return
        self._section_frame_pass = {}
        try:
            yield
        finally:
            self._section_frame_pass = None

    def refresh_analysis_previews(self) -> None:
        """プレビューの状態と絵を、その場で読み直す (「終了次第」の実装点)。

        ``refresh_outputs()`` と同じ流儀で、**``rebuild()`` を呼ばない** ——
        シーンを組み直すと選択と進行中のドラッグが落ちる。

        ただ 1 つの例外が、枠の**有無**が変わったとき。プレビューは
        「フレームが取れる解析にだけ」出るので、初めての ``Run`` は
        グリッドの高さを変える = 組み直しが要る。それを判定して 1 回だけ
        やるので、Run のたびに縦の伸び縮みが起きるのは高々 1 回になる
        (確認事項(1))。2 回目以降の ``Run`` は枠の集合が変わらないため、
        絵の差し替えだけで済む。
        """
        if self._analysis_source is None:
            return
        with self._one_section_frame_pass():
            if self._analysis_previews_out_of_date():
                # ``rebuild()`` の末尾は :meth:`_apply_analysis_previews` を
                # 呼ぶ (この関数ではない) —— 畳んだグループの中の解析は枠を
                # 描かれないので、ここから rebuild を再帰させると集合が永久に
                # 一致せず回り続ける。組み直しは 1 回で終わる。
                self.rebuild()
                return
            self._apply_analysis_completion()
            self._apply_analysis_previews()

    def _apply_analysis_completion(self) -> None:
        """v10 p.1: ``Run`` ボタンの不透明度を、組み直さずに読み直す。

        ``refresh_analysis_previews`` はプレビューの絵だけを差し替える
        (``AnalysisBlockItem`` は作り直さない) ので、``Run`` の直後に
        ``completed`` を更新する経路がここにも要る。
        """
        source = self._analysis_source
        if source is None:
            return
        get_completed = getattr(source, "analysis_completed", lambda _b: False)
        for item in self._scene.analysis_items:
            completed = bool(get_completed(item.block_id))
            if item.completed != completed:
                item.completed = completed
                item.update()

    def _apply_analysis_previews(self) -> None:
        """いま描かれている枠の絵と状態だけを差し替える (組み直さない)。"""
        source = self._analysis_source
        if source is None:
            return
        for item in self._scene.analysis_previews:
            block_id = str(item.block_id)
            frame = self._section_frame_for(item.block_id)
            state = source.preview_state_for(block_id)
            pixmap: QPixmap | None = None
            detail = ""
            if frame is not None:
                rect = item.rect()
                size = (max(int(rect.width()), 1), max(int(rect.height()), 1))
                pixmap = self._section_thumbnails.get_or_create(
                    lane_id=block_id,
                    frame=frame,
                    size=size,
                    factory=lambda f=frame, sz=size: render_section_thumbnail(f, sz),
                )
                detail = _section_range_text(frame)
            else:
                line = self._line_frame_for(item.block_id)
                if line is not None:
                    rect = item.rect()
                    size = (max(int(rect.width()), 1), max(int(rect.height()), 1))
                    # 点数は高々チャンネル数なのでキャッシュせず毎回描く。
                    pixmap = render_line_thumbnail(line, size)
                    detail = _line_range_text(line)
            note = getattr(source, "picking_edit_note", lambda _b: "")(block_id)
            item.set_preview(state, pixmap, detail=detail, note=note)

    def _analysis_previews_out_of_date(self) -> bool:
        """描かれている枠の集合が、いま出るべき集合と違うか。"""
        drawn = {item.block_id for item in self._scene.analysis_previews}
        wanted = {
            analysis.id
            for grid in (self._document.all_grids() if self._document else [])
            for group in grid.group_lanes
            for analysis in group.analyses
            if self._has_analysis_preview(analysis.id)
        }
        return drawn != wanted

    def analysis_preview_for(
        self, block_id: BlockId | str
    ) -> AnalysisPreviewItem | None:
        target = BlockId(str(block_id))
        for item in self._scene.analysis_previews:
            if item.block_id == target:
                return item
        return None

    def output_item_for(self, lane_id: LaneId | str) -> OutputPreviewItem | None:
        target = LaneId(str(lane_id))
        for item in self._scene.output_items:
            if item.lane_id == target:
                return item
        return None

    def _on_output_preview_clicked(self, item: GridItem, event) -> None:
        """A thumbnail click opens the waveform window — it never selects.

        Routed here rather than through ``_on_item_clicked`` on purpose:
        that handler would read the item's ``lane_id`` and move the column
        selection, which would make clicking a preview silently change what
        the next ``Go`` applies to.
        """
        del event
        lane_id = getattr(item, "lane_id", None)
        if lane_id is None:
            return
        self.outputPreviewActivated.emit(str(lane_id))

    def _build_group_body(
        self,
        group: GroupLane,
        *,
        top: float,
        depth: int,
        path: GridPath = (),
        first_slot: int,
        n_slots: int,
    ) -> float:
        """The expanded child grid (p.49) and the group's analyses (p.51-55).

        The analyses are drawn whether or not the group is expanded: p.47
        collapses the *data* into one bar but still shows the new grid below
        it, and p.51-53 run a tomography on a collapsed group.

        ``first_slot`` / ``n_slots`` are the group's own span in the parent
        grid, and v4 p.3 is exactly the statement that the analyses use them:
        the bar, the expanded frame and every analysis block are all
        ``n_slots`` wide, and the analyses start where the bar starts instead
        of at the grid's left edge.
        """
        scene = self._scene
        metrics = self.metrics
        cursor = top + metrics.group_gap

        if group.expanded:
            frame_top = cursor
            child_top = frame_top + metrics.group_frame_header
            child_offset = child_top - metrics.index_row_y
            child_bottom = self._build_grid(
                group.child,
                y_offset=child_offset,
                depth=depth + 1,
                path=path + (group.id,),
            )
            # 枠の幅は従来どおり「子の列ぶん + ガター」。prompt19 で畳んだ
            # バーがこの幅に**寄せられた**ので、展開しても畳んでも幅は同じ
            # (確認事項(4)、v4 p.3 の「チャカチャカしない」)。子 Grid は
            # 親と同じ x 原点に描かれるため、枠だけは margin_left 始まり。
            frame = GroupFrameItem(
                (
                    metrics.margin_left,
                    frame_top,
                    metrics.gutter_width + metrics.slot_width(n_slots),
                    child_bottom - frame_top + metrics.group_frame_pad,
                ),
                name=group.name,
            )
            scene.addItem(frame)
            cursor = child_bottom + metrics.group_frame_pad + metrics.group_gap

        stack_top = cursor
        boundaries: list[float] = []
        block_rects: list[Rect] = []
        show_empty_slot = not group.analyses and self._output_source is not None

        for analysis in group.analyses:
            boundaries.append(cursor)
            height = metrics.analysis_height(len(analysis.stages), analysis.expanded)
            title = self._analysis_title(analysis)
            stale = analysis.id in self._stale_analysis_ids
            source = self._analysis_source
            completed = bool(
                getattr(source, "analysis_completed", lambda _b: False)(analysis.id)
            ) if source is not None else False
            rect = metrics.analysis_rect(
                cursor,
                first_slot,
                n_slots,
                height,
                min_width=self._analysis_min_width(
                    title,
                    has_caution=bool(getattr(analysis, "_has_caution", False)),
                    stale=stale,
                ),
            )
            block_rects.append(rect)
            item = AnalysisBlockItem(
                rect,
                block_id=analysis.id,
                title=title,
                subtitle=format_params(analysis.params),
                expanded=analysis.expanded,
                running=analysis.id in self._running_analysis_ids,
                has_caution=bool(getattr(analysis, "_has_caution", False)),
                stale=stale,
                completed=completed,
            )
            item.on_click = self._on_item_clicked
            item.on_run = self._on_run_clicked
            scene.addItem(item)
            scene.analysis_items.append(item)

            if analysis.expanded:
                for position, stage in enumerate(analysis.stages):
                    stage_item = StageItem(
                        metrics.stage_rect(rect, position),
                        block_id=analysis.id,
                        stage_id=stage.id,
                        title=self._stage_title(analysis, stage),
                        color_index=position,
                        override_lanes=list(stage.overrides),
                    )
                    stage_item.on_click = self._on_item_clicked
                    scene.addItem(stage_item)
                    scene.stage_items.append(stage_item)

            cursor += height + metrics.row_gap

            # v5 p.2: 解析ブロックの直下に結果のプレビュー。**フレームが
            # 取れる解析にだけ**枠を作る (確認事項(1)) —— 空の枠を並べて
            # おくより、何も無いことのほうが「まだ Run していない」を
            # 正確に言う。幅は解析ブロックと同じ式 (v4 p.3)。
            if self._has_analysis_preview(analysis.id):
                preview = AnalysisPreviewItem(
                    metrics.analysis_preview_rect(
                        cursor,
                        first_slot,
                        n_slots,
                        min_width=self._analysis_min_width(
                            title,
                            has_caution=bool(
                                getattr(analysis, "_has_caution", False)
                            ),
                            stale=stale,
                        ),
                    ),
                    block_id=analysis.id,
                    title=title,
                )
                preview.on_click = self._on_item_clicked
                scene.addItem(preview)
                scene.analysis_previews.append(preview)
                cursor += metrics.analysis_preview_height + metrics.row_gap

        # plan49: 解析 0 個のグループは output 直下に置き場を出し、
        # ドラッグ&ドロップの受け先にする。畳んだ解析ブロック 1 個と
        # 同じ高さにするのは、最初の 1 個を置いた瞬間に下の要素が
        # 跳ねないようにするため。
        if show_empty_slot:
            boundaries.append(cursor)
            slot_height = metrics.analysis_height(0, False)
            slot = EmptyAnalysisSlotItem(
                metrics.analysis_rect(cursor, first_slot, n_slots, slot_height),
                group_lane_id=group.id,
            )
            scene.addItem(slot)
            scene.analysis_placeholders.append(slot)
            cursor += slot_height + metrics.row_gap
        else:
            boundaries.append(cursor)
        width = max(
            [metrics.analysis_span_width(n_slots)] + [r[2] for r in block_rects]
        )
        self._group_drop_zones.append(
            GroupDropZone(
                group_lane_id=str(group.id),
                bar_rect=_shift(
                    metrics.header_rect(first_slot, n_slots=n_slots),
                    self._grid_offsets.get(tuple(path), 0.0),
                ),
                stack_rect=(
                    metrics.slot_x(first_slot),
                    stack_top,
                    width,
                    cursor - stack_top,
                ),
                boundaries=tuple(boundaries),
                block_rects=tuple(block_rects),
            )
        )

        return cursor

    def _analysis_min_width(
        self, title: str, *, has_caution: bool = False, stale: bool = False
    ) -> float:
        """Width an ``AnalysisBlockItem`` needs for its own contents.

        v4 p.3 「横幅の決定方法は、ブロック内の文字が十分入る程度にしてくだ
        さい」. The pieces are the ones ``AnalysisBlockItem.paint`` actually
        lays out: the title (bold, with the ⚠ prefix when there is a
        caution), the space it reserves on the right for ``Run`` and the
        「要再実行」 badge, and the 12 px it insets the title by.

        Only a *floor*: a group wider than this keeps the group's width
        (確認事項(2) —— 広がるのは解析ブロックだけで、上段のバーは動かない).
        """
        key = (title, has_caution, stale)
        cached = self._analysis_min_widths.get(key)
        if cached is not None:
            return cached
        font = QFont(self.font())
        font.setBold(True)
        text = f"⚠ {title}" if has_caution else title
        reserved = (
            AnalysisBlockItem.RUN_WIDTH
            + 16.0
            + (AnalysisBlockItem.STALE_WIDTH + 6.0 if stale else 0.0)
        )
        width = 12.0 + QFontMetricsF(font).horizontalAdvance(text) + reserved + 4.0
        self._analysis_min_widths[key] = width
        return width

    def _stage_title(self, analysis, stage) -> str:
        """Stage 行に出す字面。

        既定は ``Stage.display_name`` (無ければ ``op_id``)。op が
        ``stage_title(stage_id)`` を持っていればそちらが勝つ ——
        ``UImodify_v8.pdf`` p.1 の
        ``(*Pick first arrivals) Tomography Calculation`` のように、
        ``display_name`` そのものには混ぜたくない飾りを足すための任意の口
        である (``gather_label`` と同じ「任意、``getattr`` で読む」流儀)。
        新しい描画コードは 1 行も要らない —— ここで文字列を選ぶだけ。
        """
        default = stage.display_name or stage.op_id
        if (
            self.group_op_registry is None
            or analysis.op_id not in self.group_op_registry
        ):
            return default
        op = self.group_op_registry.get(analysis.op_id)
        title = getattr(op, "stage_title", None)
        if title is None:
            return default
        return title(stage.id) or default

    def _analysis_title(self, analysis) -> str:
        if (
            self.group_op_registry is not None
            and analysis.op_id in self.group_op_registry
        ):
            return self.group_op_registry.get(analysis.op_id).display_name
        return analysis.op_id

    def _block_labels(self, block) -> tuple[str, str]:
        title = block.op_id
        if self.op_registry is not None and block.op_id in self.op_registry:
            title = self.op_registry.get(block.op_id).display_name
        return title, format_params(block.params)

    # -- input ---------------------------------------------------------
    def _on_item_clicked(self, item: GridItem, event) -> None:
        modifiers = event.modifiers()
        if isinstance(item, (RowGapItem, RowInsertButton)):
            # ガターの [+] も隙間のクリックも同じ 1 本の口へ (v3 p.1)。
            self.request_insert_row(item.position, item.path)
            return
        if isinstance(item, StageItem):
            # p.56: 内部ブロックを選ぶと、そのステージのピッキングが見える。
            # ただし通知は遅らせる —— ダブルクリックなら 結果を表示 だけにする
            # (plan35 §6.2/§6.3。右クリックが下の contextMenuEvent で既にやっている回避と同趣旨)。
            self._begin_stage_selection(item)
            return
        if isinstance(item, (AnalysisBlockItem, AnalysisPreviewItem)):
            # v5 p.2 のプレビューは操作 UI ではない。シングルクリックは
            # 「その解析を選ぶ」—— 絵の上でも枠の上でも同じ意味になる。
            self.select_analysis(item.block_id)
            return
        if isinstance(item, GroupLaneItem):
            self._click_group(item.lane_id)
            return
        if isinstance(item, BlockItem):
            self._select_cell(item, event.scenePos().x(), modifiers)
            return
        lane_id = getattr(item, "lane_id", None)
        if lane_id is None:
            return
        # 展開中の子 Grid のヘッダもここに来る。数えるのは**その列が属する
        # Grid の中で** (prompt12): 範囲選択もトグルも 1 つの Grid に閉じる
        # ので、全 Grid 通しの順序で数えると親から子へ跨いだ範囲が引ける。
        scope = self._scope_for(lane_id)
        if scope is None:
            return
        order = list(scope.lane_order)
        if lane_id not in order:
            return
        column = order.index(lane_id)
        if self._anchor_path != scope.path:
            # 別の Grid のヘッダを触った: アンカーは持ち越さない
            # (「後から選んだ側の Grid に切り替える」)。
            self._anchor_column = None
            self._anchor_path = scope.path
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        if shift and self._anchor_column is not None:
            low, high = sorted((self._anchor_column, column))
            lane_ids = order[low : high + 1]
        elif modifiers & Qt.KeyboardModifier.ControlModifier:
            current = set(self._selected_lane_ids)
            current.symmetric_difference_update({lane_id})
            lane_ids = [lid for lid in order if lid in current]
            self._anchor_column = column
        else:
            lane_ids = [lane_id]
            self._anchor_column = column
        self.select_lanes(lane_ids)

    def _select_cell(self, item: BlockItem, scene_x: float, modifiers) -> None:
        """Click on a block: select it, and pick the cell(s) inside its span.

        Plain click -> just the column under the pointer; Ctrl toggles a
        column in or out; Shift extends from the anchor. All three stay
        *inside one block's span*, because that is the only place a partial
        selection means anything (R8).
        """
        block = self._find_block(item.block_id)
        lane_id = item.lane_at(scene_x)
        if block is None or lane_id is None:
            self.select_block(item.block_id)
            return

        order = [lid for lid in self._lane_order() if lid in block.span]
        same_block = self._selected_block_id == item.block_id
        current = set(self._selected_cell_lanes) if same_block else set()

        if same_block and modifiers & Qt.KeyboardModifier.ControlModifier:
            current.symmetric_difference_update({lane_id})
            cells = [lid for lid in order if lid in current]
        elif (
            same_block
            and modifiers & Qt.KeyboardModifier.ShiftModifier
            and self._cell_anchor in order
        ):
            low, high = sorted((order.index(self._cell_anchor), order.index(lane_id)))
            cells = order[low : high + 1]
        else:
            cells = [lane_id]
            self._cell_anchor = lane_id

        anchor = self._cell_anchor
        self.select_block(item.block_id, cells=cells)
        self._cell_anchor = anchor if cells else None

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        # Qt6: QMouseEvent.pos() is deprecated; position() is the float one.
        point = event.position().toPoint()
        scene_pos = self.mapToScene(point)
        item = self.itemAt(point)
        if event.button() == Qt.MouseButton.LeftButton:
            direction = (
                self._handle_direction_at(item, scene_pos)
                if isinstance(item, BlockItem)
                else 0
            )
            if direction:
                # 掴んだのはリサイズハンドル: 選択だけして item には渡さない
                # (渡すと部分選択が走り、伸張の起点が変わってしまう)。
                # v3 p.2 で左端も掴めるようになったが、この「item に渡さない」
                # 分岐はそのまま —— 端 = リサイズ、内部 = それ以外、という
                # BlockItem 上の縄張りはここ 1 箇所で決まる。
                self.select_block(item.block_id)
                self.begin_span_resize(
                    item.block_id, scene_pos.x(), direction=direction
                )
                event.accept()
                return
            if isinstance(item, BlockItem) and self.begin_block_move(
                item.block_id, scene_pos.x(), scene_pos.y()
            ):
                # v3 p.3: 端でなければ**内部** —— 移動のスタンバイ。
                # ここで ``super()`` に流さないのが確認事項(4)の答え: 流すと
                # item の ``on_click`` が走って押下の瞬間に R8 部分選択と
                # 調整モードまで入り、ドラッグのたびにパレットがちらつく。
                # 代わりに押下を控えておき、閾値未満で離れたときだけ
                # ``finish_block_move`` が従来どおり ``_select_cell`` を通す。
                #
                # ``begin_block_move`` が断ったとき (= 今は展開中の子 Grid の
                # ブロック) は**何も横取りしない** —— そのまま item へ流れ、
                # prompt16 以前とまったく同じ選択が起きる。動かせないものを
                # 押せなくもする、が最悪の答えなので。
                self._pending_block_click = (
                    item, scene_pos.x(), event.modifiers()
                )
                event.accept()
                return
            if isinstance(item, (LaneHeaderItem, LaneIndexItem)):
                self.begin_lane_drag(item.lane_id, scene_pos.x())
            elif isinstance(item, EmptyCellItem):
                # 空セルは ``GridItem`` なので ``_is_background`` は False を
                # 返す —— この枝が無いと、行の空きスペースから引いていた
                # ラバーバンド (v2 p.2) が引けなくなる。そこで**バンドは
                # 今までどおり始めた上で**、閾値未満で離されたときにだけ
                # 設置先の選択に倒す (確認事項(4)「クリックは選択、ドラッグ
                # はバンド」)。``_is_background()`` の定義は触らない ——
                # あれは 隙間 (``RowGapItem``) の「バンドの起点にしない」も
                # 兼ねており、ここで例外を足すと 2 つの規則が混ざる。
                self._pending_target = (item, event.modifiers())
                self.begin_rubber_band(
                    scene_pos.x(),
                    scene_pos.y(),
                    additive=bool(
                        event.modifiers()
                        & (
                            Qt.KeyboardModifier.ControlModifier
                            | Qt.KeyboardModifier.ShiftModifier
                        )
                    ),
                )
                event.accept()
                return
            elif _is_background(item):
                # v2 p.2: 空きスペースから引くと領域選択。ヘッダ (R10) と
                # ハンドル (R5) の枝は触らない — 始点がそこなら今までどおり。
                self.begin_rubber_band(
                    scene_pos.x(),
                    scene_pos.y(),
                    additive=bool(
                        event.modifiers()
                        & (
                            Qt.KeyboardModifier.ControlModifier
                            | Qt.KeyboardModifier.ShiftModifier
                        )
                    ),
                )
                event.accept()
                return
        if item is None:
            self.clear_selection()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        """Branch order: ``_resize`` -> ``_block_move`` -> ``_lane_drag``
        -> ``_band`` (prompt16 タスク4), and the same order on release.

        Only one can ever be live — each is started by a press on a
        different thing — so the order is a statement of *priority if that
        ever stopped being true*: the edge handle wins over the block body
        (端 = 伸張, 内部 = 移動, prompt15 が決めた縄張り), and a press that
        landed on a block is never also a band.
        """
        point = event.position().toPoint()
        scene_pos = self.mapToScene(point)
        if self._resize.is_active:
            self._update_edge_scroll(point)
            self.update_span_resize(scene_pos.x())
            event.accept()
            return
        if self._block_move.is_active:
            self.update_block_move(scene_pos.x(), scene_pos.y())
            event.accept()
            return
        if self._lane_drag.is_active:
            self.update_lane_drag(scene_pos.x())
            event.accept()
            return
        if self._band.is_active:
            self.update_rubber_band(scene_pos.x(), scene_pos.y())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        if self._resize.is_active:
            self.finish_span_resize()
            event.accept()
            return
        if self._block_move.is_active:
            self.finish_block_move()
            event.accept()
            return
        if self._lane_drag.is_active:
            self.finish_lane_drag()
            event.accept()
            return
        if self._band.is_active:
            self.finish_rubber_band()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        point = event.position().toPoint()
        scene_pos = self.mapToScene(point)
        item = self.itemAt(point)
        # p.48/54: ダブルクリックでアコーディオンを開閉する
        if isinstance(item, GroupLaneItem):
            self.request_toggle_expand(str(item.lane_id), analysis=False)
        elif isinstance(item, AnalysisPreviewItem):
            # v5 p.2 は絵しか描いていないが、同じ場所の output サムネイルが
            # クリックで開く以上、こちらだけ開かないのは読めない (確認事項(3))。
            self.analysisPreviewActivated.emit(str(item.block_id))
        elif isinstance(item, AnalysisBlockItem):
            self.request_toggle_expand(str(item.block_id), analysis=True)
        elif isinstance(item, StageItem):
            # v4 p.1: 「この欄をクリックすると、cmp 重合した結果の波形が
            # 表示される」。選択(=オーバーレイ)は既に press で済んでいる。
            self.stageActivated.emit(str(item.block_id), item.stage_id)
        elif isinstance(item, BlockItem):
            direction = self._handle_direction_at(item, scene_pos)
            if direction:
                # plan43 FL1/FL2: 端グリップのダブルクリックは fill。
                if self._resize.is_active:
                    # 1 回目の press が既にリサイズを始めている(§4.5) ——
                    # ポインタが動いていないので finish() は None を返すが、
                    # 念のため片付けてから fill する。
                    self.finish_span_resize()
                self.select_block(item.block_id)
                self.request_fill_span(item.block_id, direction)
                self._cancel_stage_selection()
                event.accept()
                return  # super() を呼ばない —— 未処理ダブルクリックの
                # press への再転送で、もう 1 回リサイズが始まるのを防ぐ。
            self.blockActivated.emit(str(item.block_id))  # FL11: 内部は従来どおり
        elif isinstance(item, (LaneHeaderItem, LaneIndexItem)):
            self.laneActivated.emit(str(item.lane_id))
        super().mouseDoubleClickEvent(event)
        # 1 回目のプレスが握っている R14 の通知を捨てる —— ダブルクリックは
        # 結果を表示 だけを走らせる (plan35 §5 U1)。``super()`` の既定実装は
        # 未処理のダブルクリックを ``mousePressEvent`` として転送するので
        # (Qt の仕様)、その再転送で新たに握られた分もここで一緒に捨てる。
        self._cancel_stage_selection()

    # -- span resize (R5) ----------------------------------------------
    def block_items_for(self, block_id: BlockId) -> list[BlockItem]:
        """Every drawn run of one block, left to right."""
        return sorted(
            (item for item in self._scene.block_items if item.block_id == block_id),
            key=lambda item: item.first_column,
        )

    @staticmethod
    def _handle_direction_at(item: BlockItem, scene_pos: QPointF) -> int:
        """``+1`` / ``-1`` if ``scene_pos`` is on this run's right/left grip.

        Right first, so a run narrow enough for the two 10 px grips to meet
        keeps the pre-v3 answer.
        """
        if item.has_right_handle and item.right_handle_rect().contains(scene_pos):
            return 1
        if item.has_left_handle and item.left_handle_rect().contains(scene_pos):
            return -1
        return 0

    def begin_span_resize(
        self,
        block_id: BlockId,
        scene_x: float | None = None,
        *,
        direction: int = 1,
    ) -> bool:
        """Grab an edge handle of ``block_id`` and start extending (R5).

        ``direction=+1`` grabs the right edge of the last drawn run,
        ``-1`` the left edge of the first (v3 p.2). ``scene_x=None`` starts
        the drag at the handle itself, which is where the pointer is when a
        real press lands on it.

        The sweep is counted in **slots**, because that is the space the
        preview rect and the item rects are already in
        (``GridMetrics.span_rect`` takes slots). A group bar occupies its
        slots but can never end up in the span: it is what
        ``_span_resize_limit`` stops at (prompt19).
        """
        items = self.block_items_for(block_id)
        block = self._find_block(block_id)
        if not items or block is None:
            return False
        direction = 1 if direction >= 0 else -1
        item = items[-1] if direction > 0 else items[0]
        anchor = item.last_column if direction > 0 else item.first_column
        # 列インデックスは**そのブロックの Grid の**列空間 (``_build_grid``
        # は Grid ごとに 0 から数え直す)。root の列順で読むと、展開した
        # グループの中のブロックが別の列を掃いたことになる (prompt12)。
        scope = self._scope_of_block(block_id)
        if scope is None:
            return False
        order = list(scope.slot_columns())
        limit, reason = self._span_resize_limit(block_id, anchor, direction)
        self._resize_stop_reason = reason
        self._resize.start(
            block_id=block_id,
            lane_order=order,
            span_columns=[i for i, lid in enumerate(order) if lid in block.span],
            anchor_column=anchor,
            direction=direction,
            limit_column=limit,
        )
        handle = item.right_handle_rect() if direction > 0 else item.left_handle_rect()
        self.update_span_resize(handle.center().x() if scene_x is None else scene_x)
        return True

    def _span_resize_limit(
        self, block_id: BlockId, anchor: int, direction: int
    ) -> tuple[int, str | None]:
        """Furthest **slot** the sweep may reach, and what stopped it there.

        Three walls, whichever comes first walking outwards from ``anchor``
        (v3 p.2 「感覚的に操作できる」 wants the preview to *stop*, not the
        drop to be refused):

        * a column another block in the same Row already owns — INV-2 says
          two blocks of one Row cannot share a lane, and
          ``StudioController.extend_span`` would answer with ``errorRaised``
        * a ``GroupLane`` bar — INV-3 says a span's lanes must be lanes of
          the block's own Grid, and a group bar is not one
        * the end of the grid

        Columns the block *itself* already covers are not walls: a
        non-contiguous span has to be able to sweep back across its own
        gap.
        """
        scope = self._scope_of_block(block_id)
        if scope is None:
            return (anchor, None)
        row = next(
            (
                r
                for r in scope.grid.rows
                if any(b.id == block_id for b in r.blocks)
            ),
            None,
        )
        limit = anchor
        slot = anchor + direction
        while 0 <= slot < scope.total_slots:
            lane_id = scope.lane_at_slot(slot)
            if lane_id is None:
                # スロットの持ち主がデータ列でない = ``GroupLane`` のバー。
                # 何スロットぶん占めていようと、手前で止まるのは 1 回だけ。
                return (limit, "group")
            if row is not None:
                occupant = scope.grid.cell(lane_id, row.index)
                if occupant is not None and occupant.id != block_id:
                    return (limit, "block")
            limit = slot
            slot += direction
        return (limit, "edge")

    def _fill_lanes(
        self, block_id: BlockId, direction: int
    ) -> tuple[list[LaneId], str | None, int | None]:
        """アンカーから ``direction`` 側の端まで、fill が覆う lane と、止まった理由。

        ``_span_resize_limit`` との違いはただ 1 つ —— **同じ行の別ブロックは
        壁ではない**(FL5: 上書きする)。GroupLane バー(INV-3)と Grid の端は
        そのまま壁である。
        """
        items = self.block_items_for(block_id)
        scope = self._scope_of_block(block_id)
        if not items or scope is None:
            return ([], None, None)
        direction = 1 if direction >= 0 else -1
        item = items[-1] if direction > 0 else items[0]
        anchor = item.last_column if direction > 0 else item.first_column

        lanes: list[LaneId] = []
        last_slot = anchor
        reason = "edge"
        slot = anchor + direction
        while 0 <= slot < scope.total_slots:
            lane_id = scope.lane_at_slot(slot)
            if lane_id is None:  # GroupLane バー(FL9)
                reason = "group"
                break
            lanes.append(lane_id)
            last_slot = slot
            slot += direction
        stop_index = (
            self._data_index_of_slot(last_slot, scope) if reason == "group" else None
        )
        return (lanes, reason, stop_index)

    def request_fill_span(self, block_id: BlockId | str, direction: int) -> bool:
        """端まで fill する意図を 1 つ出す。テストはここを直接叩いてよい。"""
        block_id = BlockId(str(block_id))
        lanes, reason, stop_index = self._fill_lanes(block_id, direction)
        if not lanes:
            self._last_fill = None
            return False
        self._last_fill = SpanResizeReport(
            direction=1 if direction >= 0 else -1,
            n_lanes=len(lanes),
            stopped_by=reason if reason == "group" else None,
            stop_index=stop_index,
        )
        self.fillSpanRequested.emit(str(block_id), [str(lane_id) for lane_id in lanes])
        return True

    def update_span_resize(self, scene_x: float) -> None:
        lanes = self._resize.update(scene_x)
        self._show_span_preview(lanes)

    def _update_edge_scroll(self, pos: QPoint) -> None:
        """Arm / re-aim / disarm the edge auto-scroll for a resize in flight.

        Measured in **viewport** px so the feel does not change with the zoom
        (the zoom is a view transform — plan37 §3.5).
        """
        margin = self.EDGE_SCROLL_MARGIN
        depth_left = margin - pos.x()
        depth_right = pos.x() - (self.viewport().width() - margin)
        if depth_left > 0:
            depth, sign = depth_left, -1.0
        elif depth_right > 0:
            depth, sign = depth_right, 1.0
        else:
            self._stop_edge_scroll()
            return
        ratio = min(depth / margin, 1.0) if margin > 0 else 1.0
        speed = self.EDGE_SCROLL_MIN_STEP + ratio * (
            self.EDGE_SCROLL_MAX_STEP - self.EDGE_SCROLL_MIN_STEP
        )
        self._edge_scroll_pos = pos
        self._edge_scroll_step = sign * speed
        if not self._edge_scroll_timer.isActive():
            self._edge_scroll_timer.start()

    def _on_edge_scroll_tick(self) -> None:
        """Scroll one step, then re-point the drag at what is now under it."""
        if not self._resize.is_active or self._edge_scroll_pos is None:
            self._stop_edge_scroll()
            return
        bar = self.horizontalScrollBar()
        before = bar.value()
        bar.setValue(before + int(round(self._edge_scroll_step)))
        if bar.value() == before:
            # 端まで来た —— これ以上見せるものが無い (plan37 §5.2 B5)。
            self._stop_edge_scroll()
            return
        self.update_span_resize(self.mapToScene(self._edge_scroll_pos).x())

    def _stop_edge_scroll(self) -> None:
        self._edge_scroll_timer.stop()
        self._edge_scroll_pos = None
        self._edge_scroll_step = 0.0

    @property
    def span_resize_preview(self) -> list[LaneId]:
        """Lanes the in-flight resize would add (for tests / status text)."""
        return self._resize.preview_lanes()

    @property
    def last_span_resize(self) -> "SpanResizeReport | None":
        """How the last finished resize went — direction, and what stopped it.

        ``extendSpanRequested`` deliberately does not carry either (the
        Command means "also cover these lanes"; the edge the pointer came
        from is a *View* fact), but the status bar has to say 「左へ」 and
        「…で止めました」, so the View keeps the answer here for
        ``MainWindow`` to read right after the signal.
        """
        return self._last_resize

    @property
    def last_span_fill(self) -> "SpanResizeReport | None":
        """直前の fill が何をしたか —— ステータスバーが直後に 1 回読む揮発値。"""
        return self._last_fill

    def finish_span_resize(self) -> None:
        """End a span-resize drag and emit the intent (if any)."""
        self._stop_edge_scroll()
        direction = self._resize.direction
        clamped = self._resize.clamped
        limit_column = self._resize.limit_column
        reason = self._resize_stop_reason
        intent = self._resize.finish()
        self._show_span_preview([])
        self._resize_stop_reason = None
        if intent is None:
            self._last_resize = None
            return
        # 列順も「何列目」も、そのブロックの Grid の中で数える (prompt12)。
        scope = self._scope_of_block(intent.block_id)
        order = list(scope.column_order) if scope is not None else self._column_order()
        lanes = [lid for lid in order if lid in intent.lanes]
        self._last_resize = SpanResizeReport(
            direction=direction,
            n_lanes=len(lanes),
            stopped_by=reason if clamped else None,
            stop_index=(
                self._data_index_of_slot(limit_column, scope)
                if clamped and limit_column is not None
                else None
            ),
        )
        self.extendSpanRequested.emit(str(intent.block_id), lanes)

    def _data_index_of_slot(
        self, slot: int, scope: "GridScope | None" = None
    ) -> int | None:
        """1-based 「n 列目」 of the column at ``slot`` — its header number.

        ``GroupLane`` bars take slots but no data index (see ``_build_grid``'s
        header loop), so this counts the plain lanes up to ``slot`` rather
        than adding one to it.

        ``scope=None`` は root。子 Grid の列を root で数えると、そこに無い
        列として端まで数え切ってしまう (prompt12)。
        """
        if scope is None:
            scope = self._scope_for()
        if scope is None:
            return None
        if not 0 <= slot < scope.total_slots:
            return None
        index = sum(
            1
            for lane_id, first in scope.lane_order_slots()
            if first <= slot
        )
        return index or None

    def _show_span_preview(self, lanes: list[LaneId]) -> None:
        """Ghost the columns the drag has swept over.

        Drawn from the gesture's anchor to its target rather than from
        ``lanes``: the swept range is contiguous by construction, whereas
        the *new* lanes need not be (a block with a non-contiguous span
        being widened skips the columns it already owns), and one rect
        cannot honestly represent a gapped set.
        """
        preview = self._scene.span_preview
        if preview is None:
            return
        gesture = self._resize
        position = (
            self._row_position(gesture.block_id)
            if gesture.block_id is not None
            else None
        )
        if not lanes or position is None:
            preview.show_rect(None)
            return
        first, last = gesture.swept_columns()
        preview.show_rect(self.metrics.span_rect(first, last, position))

    def _row_position(self, block_id: BlockId) -> int | None:
        """Display rank of the row holding ``block_id`` (rows may be sparse).

        Asks the block's own scope rather than the root grid, so a block in
        an expanded group reports its rank *inside that group* — which is
        the rank ``span_rect`` was drawn at.
        """
        scope = self._scope_of_block(block_id)
        if scope is None:
            return None
        for row in scope.grid.rows:
            if any(block.id == block_id for block in row.blocks):
                return scope.row_position(row.index)
        return None

    # -- block move (v3 p.3) -------------------------------------------
    def begin_block_move(
        self, block_id: BlockId, scene_x: float, scene_y: float
    ) -> bool:
        """Press inside a block. **Not** a move yet — see ``update_block_move``.

        Everything the gesture will need is frozen here, once: the drawn
        column order, the block's columns, its row rank, and the set of
        cells it may land on. Recomputing the last of those per frame would
        be wasted work — the Document cannot change while the pointer is
        down (プロンプト16 タスク3) — and would also let the answer drift
        mid-drag, which the highlight would then have to chase.

        どの Grid のブロックでも動かせる (prompt12)。ただし**移動は 1 つの
        Grid の中で閉じる**: ``allowed_cells`` はこの ``scope`` の行と列だけ
        を並べるので、親から子へ (あるいはその逆へ) 落とす目標は最初から
        存在しない。それでも ``MoveBlock.do()`` は INV-7 で断る —— View の
        都合ではなくモデルの不変条件だからである。
        """
        scope = self._scope_of_block(block_id)
        block = self._find_block(block_id)
        if scope is None or block is None:
            return False
        row_position = self._row_position(block_id)
        if row_position is None:
            return False
        # スロット空間で数える (prompt19)。データ列は 1 スロットなので
        # 「幅(列数)を保ったまま動く」の形はそのまま、グループを挟んだ
        # 距離だけが実際の見た目と一致するようになる。
        slots = list(scope.slot_columns())
        span_columns = [
            slot for slot, lane_id in enumerate(slots) if lane_id in block.span
        ]
        if not span_columns:
            return False
        self._block_move.start(
            block_id=block_id,
            lane_order=slots,
            span_columns=span_columns,
            row_position=row_position,
            scene_x=scene_x,
            scene_y=scene_y,
            grab_column=self._slot_at(scene_x, len(slots)),
            allowed_cells=self._move_allowed_cells(scope, block),
            row_count=len(scope.grid.rows),
            y_offset=self._grid_offsets.get(scope.path, 0.0),
        )
        return True

    def grid_y_offset(self, path: GridPath = ()) -> float:
        """``path`` の Grid が描かれている scene y の原点 (prompt12)。

        展開したグループの中は親の下に積まれるので、scene 座標を組み立てる
        側 (ジェスチャ・テスト) はこれを足す必要がある。
        """
        return self._grid_offsets.get(tuple(path), 0.0)

    def _move_scope(self) -> GridScope | None:
        """いま動かしているブロックの Grid。移動中でなければ ``None``。

        ドラッグ中に Document は変わらない (prompt16 タスク3) ので、
        ``block_id`` から引き直すのは常に同じ答えになる —— 別の状態として
        持つと、rebuild を挟んだときに実物とずれる余地ができる。
        """
        block_id = self._block_move.block_id
        if block_id is None:
            return None
        return self._scope_of_block(block_id)

    def _slot_at(self, scene_x: float, n_slots: int) -> int:
        """Slot under ``scene_x``, clamped rather than ``None``.

        ``GridMetrics.column_at`` answers ``None`` in the gutter and in the
        4 px inter-slot gaps, which is right for a click and wrong for the
        press that starts a drag — a press landing 1 px into a gap would
        lose the grab slot and make the block jump.

        The same arithmetic the gestures do, and deliberately so: they are
        handed a slot-indexed ``lane_order`` (``GridScope.slot_columns``),
        so both sides of the drag agree on what a number means (prompt19).
        """
        if n_slots <= 0:
            return 0
        offset = scene_x - self.metrics.content_left
        if offset < 0:
            return 0
        return min(int(offset // self.metrics.lane_pitch), n_slots - 1)

    def _move_allowed_cells(
        self, scope: GridScope, block: Block
    ) -> frozenset[tuple[int, int]]:
        """``(row rank, slot)`` the block may be dropped on.

        The four refusals of 確認事項(2), all expressed as *absence* from
        this set so that 「受け入れ可能なときだけ光る」 needs no second rule:

        * a cell another block of that Row owns — INV-2;
        * a ``GroupLane`` bar's slots — INV-3 (a group bar is not a data
          column, so no span may cover it). They are simply not among
          ``lane_order_slots()``, which is where prompt19 states that rule
          once for every gesture;
        * anything past the grid's edges — those columns/ranks simply are
          not enumerated here, so a shape hanging off the end cannot fit;
        * another Grid — this walks one ``GridScope``, and the ranks are
          that grid's own.

        The block's **own** cells are allowed: sliding one column sideways
        overlaps where it already is, and treating that as a collision would
        make short moves impossible.
        """
        rows = sorted(scope.grid.rows, key=lambda row: row.index)
        allowed: set[tuple[int, int]] = set()
        for position, row in enumerate(rows):
            for lane_id, slot in scope.lane_order_slots():
                occupant = scope.grid.cell(lane_id, row.index)
                if occupant is None or occupant.id == block.id:
                    allowed.add((position, slot))
        return frozenset(allowed)

    def update_block_move(self, scene_x: float, scene_y: float) -> None:
        """Point the move at ``(scene_x, scene_y)``; paint what it would do."""
        target = self._block_move.update(scene_x, scene_y)
        if not self._block_move.armed:
            return
        # 閾値を超えた時点でこれは「クリック」ではなくなった。控えていた
        # 押下は捨てる —— 離したときに ``_select_cell`` を通さないため。
        self._pending_block_click = None
        self._set_move_ghost(self._block_move.block_id)
        self._show_accepting_cells(target)

    @property
    def block_move_target(self) -> tuple[int, list[LaneId]] | None:
        """``(row_index, lanes)`` the in-flight move would drop on.

        ``Row.index`` rather than the gesture's rank, so tests and status
        text speak the same language the model does. ``None`` while the
        press is still just a click, and whenever the pointer is somewhere
        the block cannot land.
        """
        target = self._block_move.target
        if target is None or not self._block_move.armed:
            return None
        row_index = self._row_index_at(target[0], self._move_scope())
        if row_index is None:
            return None
        return row_index, self._block_move.target_lanes()

    def _row_index_at(
        self, row_position: int, scope: "GridScope | None" = None
    ) -> int | None:
        """``Row.index`` of ``scope``'s ``row_position``-th row band.

        ``scope=None`` は root —— 子 Grid の行ランクを root で読むと、
        ``Row.index`` が Grid ごとに独立に採番される (子の 1 本目は 0) ぶん
        だけ黙って別の行を指す (prompt12)。
        """
        if scope is None:
            scope = self._scope_for()
        if scope is None:
            return None
        rows = sorted(scope.grid.rows, key=lambda row: row.index)
        if not 0 <= row_position < len(rows):
            return None
        return rows[row_position].index

    def _set_move_ghost(self, block_id: BlockId | None) -> None:
        """Fade the block being moved (v3 p.3 keeps the source box drawn)."""
        if self._move_ghost_id == block_id:
            return
        for item in self._scene.block_items:
            item.set_ghost(block_id is not None and item.block_id == block_id)
        self._move_ghost_id = block_id

    def _show_accepting_cells(self, target: tuple[int, int] | None) -> None:
        """Light the cells a release would drop onto — and only those.

        ``path`` まで見て突き合わせる (prompt12)。親と子は ``Row.index`` を
        独立に採番するので、``(row_index, lane_id)`` だけで比べると root の
        ドラッグが同じ番号の**子の**セルまで光らせてしまう。
        """
        wanted: set[tuple[int, LaneId]] = set()
        scope = self._move_scope()
        path = scope.path if scope is not None else ()
        if target is not None:
            row_index = self._row_index_at(target[0], scope)
            if row_index is not None:
                wanted = {
                    (row_index, lane_id)
                    for lane_id in self._block_move.target_lanes()
                }
        for cell in self._scene.empty_cells:
            cell.set_accepting(
                cell.path == path
                and (cell.row_index, cell.cell_lane_id) in wanted
            )

    def finish_block_move(self) -> None:
        """End the drag: emit the move, or fall back to the plain click.

        Three outcomes, and the middle one is the regression that matters
        most (受け入れ条件「閾値未満のクリックは従来どおり」):

        * never armed -> run the press that was held back, so a click on a
          block still selects it, still does R8 部分選択, and still enters
          調整モード — through the *same* ``_select_cell`` as before;
        * armed but nowhere legal (or back where it started) -> nothing at
          all, not even a Command (確認事項(2));
        * armed and legal -> one ``moveBlockRequested``.
        """
        armed = self._block_move.armed
        pending = self._pending_block_click
        intent = self._block_move.finish()
        self._set_move_ghost(None)
        self._show_accepting_cells(None)
        self._pending_block_click = None
        if not armed:
            if pending is not None:
                item, scene_x, modifiers = pending
                self._select_cell(item, scene_x, modifiers)
            return
        if intent is None:
            return
        scope = self._scope_of_block(intent.block_id)
        row_index = self._row_index_at(intent.to_row_position, scope)
        if row_index is None:
            return
        # 列順もそのブロックの Grid のもの。``MoveBlock`` は span から
        # ``resolve_grid`` で同じ Grid に行き着くので、Signal に path を
        # 足す必要は無い —— block_id と span で行き先は一意に決まる。
        order = list(scope.column_order) if scope is not None else self._column_order()
        lanes = [lane_id for lane_id in order if lane_id in intent.to_lanes]
        self.moveBlockRequested.emit(str(intent.block_id), row_index, lanes)

    def cancel_block_move(self) -> None:
        """`Escape` mid-drag: drop the move, change nothing."""
        self._block_move.cancel()
        self._pending_block_click = None
        self._set_move_ghost(None)
        self._show_accepting_cells(None)

    # -- tool palette drop (v12 p.4-6, T4; plan42 §4.8) -----------------
    def _tool_drop_scope_at(self, scene_pos: QPointF) -> tuple[GridScope, float] | None:
        """``(scope, y_offset)``: 点がその Grid の有効領域に入る、一番深い
        **描画済み** Grid。どれにも入らなければ ``None``。

        畳んだグループの子は ``_grid_offsets`` に居ない (描かれていない) の
        で候補にしない (plan42 §12 R3)。候補が複数あれば深い方を返す —
        ``_band_for`` と同じ「deepest wins」規約。
        """
        x, y = scene_pos.x(), scene_pos.y()
        best: tuple[GridScope, float] | None = None
        for scope in self._scopes():
            path = tuple(scope.path)
            if path not in self._grid_offsets:
                continue
            offset = self._grid_offsets[path]
            left, top, width, height = self.metrics.drop_area_rect(
                len(scope.grid.rows), scope.total_slots
            )
            if not (left <= x < left + width and top + offset <= y < top + offset + height):
                continue
            if best is None or scope.depth > best[0].depth:
                best = (scope, offset)
        return best

    def _resolve_tool_drop_at(
        self, scene_pos: QPointF
    ) -> tuple[GridScope, float, ToolDropTarget] | None:
        """``resolve_tool_drop`` fed from whichever drawn Grid (root or an
        expanded child) the point falls in (plan42 §4.8 D2)."""
        found = self._tool_drop_scope_at(scene_pos)
        if found is None:
            return None
        scope, offset = found
        target = resolve_tool_drop(
            self.metrics,
            scene_pos.x(),
            scene_pos.y() - offset,
            len(scope.grid.rows),
            scope.total_slots,
        )
        if target is None:
            return None
        if scope.lane_at_slot(target.slot) is None:
            return None
        return (scope, offset, target)

    def _show_tool_drop_ghost(
        self, target: ToolDropTarget | None, y_offset: float = 0.0
    ) -> None:
        ghost = self._scene.tool_drop_ghost
        if ghost is None:
            return
        if target is None or self._drop_op_id is None:
            ghost.show_rect(None)
            return
        if target.kind == "row":
            rect = self.metrics.span_rect(target.slot, target.slot, target.row_position)
        else:
            top = self.metrics.row_y(target.row_position) - self.metrics.row_gap
            rect = self.metrics.column_rect(target.slot, 1, top, self.metrics.row_gap)
        rect = _shift(rect, y_offset)
        ghost.show_rect(rect, tool_color(self._drop_op_id))

    def _resolve_group_tool_drop_at(
        self, scene_pos: QPointF
    ) -> GroupToolDropTarget | None:
        return resolve_group_tool_drop(
            self._group_drop_zones, scene_pos.x(), scene_pos.y()
        )

    def _show_group_drop_ghost(self, target: GroupToolDropTarget | None) -> None:
        ghost = self._scene.tool_drop_ghost
        if ghost is None:
            return
        if target is None or self._group_drop_op_id is None:
            ghost.show_rect(None)
            return
        zone = next(
            (z for z in self._group_drop_zones if z.group_lane_id == target.group_lane_id),
            None,
        )
        if zone is None:
            ghost.show_rect(None)
            return
        rect = group_drop_ghost_rect(zone, target.index, self.metrics.analysis_height(0, False))
        ghost.show_rect(rect, group_tool_color(self._group_drop_op_id))

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.mimeData().hasFormat(GROUP_TOOL_MIME):
            self._group_drop_op_id = bytes(
                event.mimeData().data(GROUP_TOOL_MIME)
            ).decode("utf-8")
            event.acceptProposedAction()
            return
        if not event.mimeData().hasFormat(TOOL_MIME):
            event.ignore()
            return
        self._drop_op_id = bytes(event.mimeData().data(TOOL_MIME)).decode("utf-8")
        event.acceptProposedAction()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.mimeData().hasFormat(GROUP_TOOL_MIME):
            target = self._resolve_group_tool_drop_at(
                self.mapToScene(event.position().toPoint())
            )
            self._show_group_drop_ghost(target)
            if target is None:
                event.ignore()
            else:
                event.acceptProposedAction()
            return
        if not event.mimeData().hasFormat(TOOL_MIME):
            event.ignore()
            return
        scene_pos = self.mapToScene(event.position().toPoint())
        found = self._resolve_tool_drop_at(scene_pos)
        if found is None:
            self._show_tool_drop_ghost(None)
            event.ignore()
            return
        _scope, offset, target = found
        self._show_tool_drop_ghost(target, offset)
        event.acceptProposedAction()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._show_group_drop_ghost(None)
        self._group_drop_op_id = None
        self._show_tool_drop_ghost(None)
        self._drop_op_id = None

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.mimeData().hasFormat(GROUP_TOOL_MIME):
            op_id = self._group_drop_op_id
            target = self._resolve_group_tool_drop_at(
                self.mapToScene(event.position().toPoint())
            )
            try:
                if target is None or op_id is None:
                    event.ignore()
                    return
                self.groupToolDropped.emit(op_id, target.group_lane_id, target.index)
                event.acceptProposedAction()
            finally:
                self._show_group_drop_ghost(None)
                self._group_drop_op_id = None
            return
        if not event.mimeData().hasFormat(TOOL_MIME):
            event.ignore()
            return
        op_id = self._drop_op_id
        scene_pos = self.mapToScene(event.position().toPoint())
        found = self._resolve_tool_drop_at(scene_pos)
        try:
            if found is None or op_id is None:
                event.ignore()
                return
            scope, _offset, target = found
            self.toolDropped.emit(
                op_id, target.kind, target.row_position, target.slot, tuple(scope.path)
            )
            event.acceptProposedAction()
        finally:
            self._show_tool_drop_ghost(None)
            self._drop_op_id = None

    # -- lane reorder (R10) --------------------------------------------
    def begin_lane_drag(self, lane_id: LaneId, scene_x: float | None = None) -> bool:
        """Press on a header. Still just a click until the pointer moves
        ``DRAG_THRESHOLD_PX`` (``gestures.LaneDragGesture``).

        The gesture keeps counting in *data columns* — its result is a
        ``lane_id -> order`` map, and a group bar is not something a header
        drag reorders — but the pointer moves over **slots**, so it is also
        handed where each of those columns is drawn (prompt19). Without that
        the drop column was read off an even 168 px grid that stopped being
        the truth the moment a group was folded.
        """
        scope = self._scope_for(lane_id) or self._scope_for()
        if scope is None:
            return False
        order = list(scope.lane_order)
        if lane_id not in order:
            return False
        slots = [slot for _lane_id, slot in scope.lane_order_slots()]
        if scene_x is None:
            scene_x = self.slot_center_x(slots[order.index(lane_id)])
        self._lane_drag.start(
            lane_id=lane_id, lane_order=order, scene_x=scene_x, slots=slots
        )
        return True

    def update_lane_drag(self, scene_x: float) -> None:
        column = self._lane_drag.update(scene_x)
        if not self._lane_drag.armed:
            return
        self._set_dragged_header(self._lane_drag.lane_id)
        self._show_drop_indicator(column)

    def slot_center_x(self, slot: int) -> float:
        """Scene x at the middle of one **slot** (drag targets)."""
        return self.metrics.slot_x(slot) + self.metrics.lane_width / 2

    def lane_center_x(self, slot: int) -> float:
        """Alias of :meth:`slot_center_x`.

        Kept under its old name because every caller means 「その列の真ん中
        を指せ」 and that is still what it does — but the argument is a slot
        now, so with a group on screen the number to pass is the column's
        slot, not its position in ``Grid.columns()`` (prompt19).
        """
        return self.slot_center_x(slot)

    def finish_lane_drag(self) -> None:
        """End a header drag and emit the new order (if it changed)."""
        intent = self._lane_drag.finish()
        self._set_dragged_header(None)
        self._show_drop_indicator(None)
        if intent is None:
            return
        self.reorderLanesRequested.emit(dict(intent.new_order))

    def _set_dragged_header(self, lane_id: LaneId | None) -> None:
        for header in self._scene.lane_headers:
            header.set_dragging(lane_id is not None and header.lane_id == lane_id)

    def _show_drop_indicator(self, column: int | None) -> None:
        indicator = self._scene.drop_indicator
        if indicator is None:
            return
        if column is None:
            indicator.show_at(None)
            return
        metrics = self.metrics
        # 「この列の左に入る」を示すので、落下先の左端に立てる。
        # 元の位置より右へ動かしたときは右端側に寄せる。
        # ``column`` はデータ列の番号なので、x はそのスロットから引く
        # (グループを挟むと 2 つは一致しない — prompt19)。
        slots = self._lane_drag.slots
        slot = slots[column] if 0 <= column < len(slots) else column
        edge = slot + (1 if column > self._lane_drag.from_column else 0)
        x = metrics.slot_x(edge) - metrics.lane_gap / 2
        height = metrics.row_y(0) - metrics.index_row_y
        rows = len(self._document.grid.rows) if self._document is not None else 0
        if rows:
            height = metrics.row_y(rows - 1) + metrics.row_height - metrics.index_row_y
        indicator.show_at(x, metrics.index_row_y, height)

    # -- rubber band selection (prompt11 タスク2, v2 p.2-3) --------------
    def begin_rubber_band(
        self, scene_x: float, scene_y: float, *, additive: bool = False
    ) -> None:
        """Press on empty space. Still just a click until the pointer moves
        ``BAND_THRESHOLD_PX`` (``gestures.RubberBandGesture``)."""
        self._band_additive = additive
        self._band.start(scene_x, scene_y)
        self._show_rubber_band(None)

    def update_rubber_band(self, scene_x: float, scene_y: float) -> None:
        rect = self._band.update(scene_x, scene_y)
        self._show_rubber_band(rect if self._band.armed else None)

    def finish_rubber_band(self) -> list[LaneId]:
        """End the band and move the selection. Returns what is selected.

        A press that never passed the threshold is 「ただのクリック」 on empty
        space, which keeps its pre-prompt11 meaning: clear the selection.
        """
        rect = self._band.finish()
        additive = self._band_additive
        pending = self._pending_target
        self._band_additive = False
        self._pending_target = None
        self._show_rubber_band(None)
        if rect is None:
            if pending is not None:
                # 空セルの上での「ただのクリック」= 設置先の選択 (prompt14)。
                # 背景の上でのそれは今までどおり選択の解除。
                self._select_target_cell(*pending)
                return []
            self.clear_selection()
            return []
        lanes = self.lanes_in_rect(rect)
        if additive:
            current = self._selected_lane_ids
            lanes = list(current) + [lid for lid in lanes if lid not in set(current)]
        self.select_lanes(lanes)
        return self.selected_lane_ids

    def cancel_rubber_band(self) -> None:
        """`Escape` mid-drag: drop the band, leave the selection alone."""
        self._band.cancel()
        self._band_additive = False
        self._pending_target = None
        self._show_rubber_band(None)

    def lanes_in_rect(self, rect: Rect) -> list[LaneId]:
        """Data columns the band touches, in display order.

        Only x is compared: v2 p.3's rectangle runs from the ``Data index``
        row down past row 1, and what it selects is the *columns* it crosses,
        not the cells it happens to cover. ``GroupLane`` bars are not in
        ``lane_slots`` at all, so a band drawn across one picks up the data
        columns either side of it and not the group — and since the columns
        to its right now sit at the slots their headers are drawn at, the
        band catches exactly what it looks like it catches (prompt19).
        """
        x, y, width, height = rect
        band = self._band_for(y, y + height)
        if band is None:
            return []
        left, right = x, x + width
        metrics = self.metrics
        return [
            lane_id
            for lane_id, slot in band.lane_slots
            if metrics.slot_x(slot) <= right
            and left <= metrics.slot_x(slot) + metrics.lane_width
        ]

    def _band_for(self, top: float, bottom: float) -> GridBand | None:
        """The Grid a band drawn between ``top`` and ``bottom`` belongs to.

        The deepest one it touches wins: a child grid's band sits *inside*
        its parent's, so preferring the parent would make an expanded group's
        columns unreachable. Nothing touched falls back to the root grid,
        which is where a drag entirely below the content lands.
        """
        bands = self._scene.grid_bands
        if not bands:
            return None
        touched = [b for b in bands if b.top <= bottom and top <= b.bottom]
        if not touched:
            return bands[0]
        return max(touched, key=lambda band: band.depth)

    def _show_rubber_band(self, rect: Rect | None) -> None:
        band = self._scene.rubber_band
        if band is not None:
            band.show_rect(rect)

    # -- context menu (R8) ---------------------------------------------
    def block_context_menu(self, block_id: BlockId) -> QMenu | None:
        """Build (but do not show) the 削除メニュー for one block.

        Split out from ``contextMenuEvent`` so a test can trigger the
        actions without ``QMenu.exec`` blocking on an event loop.
        """
        block = self._find_block(block_id)
        if block is None:
            return None
        cells = (
            self.selected_cell_lanes if self._selected_block_id == block_id else []
        )
        menu, this_data, all_data = build_block_menu(
            self, selected_lanes=cells, span_size=len(block.span)
        )
        this_data.triggered.connect(
            lambda _checked=False, b=block_id, c=list(cells): self.request_delete_cells(
                b, c
            )
        )
        all_data.triggered.connect(
            lambda _checked=False, b=block_id: self.request_delete_block(b)
        )
        return menu

    def request_delete_cells(self, block_id: BlockId, lane_ids: list[LaneId]) -> None:
        if not lane_ids:
            return
        self.deleteInThisDataRequested.emit(
            str(block_id), [str(lid) for lid in lane_ids]
        )

    def request_delete_block(self, block_id: BlockId) -> None:
        self.deleteInAllDataRequested.emit(str(block_id))

    def _span_selection_kind(self, block: Block) -> str:
        """'none' | 'partial' | 'full': how the current cell selection
        relates to ``block``'s span.

        Shared by ``block_context_menu()`` (実は disable 判定は count>0 の
        ままだが、この判断そのものは共有できる) and ``keyPressEvent``'s
        `Delete`/`Backspace` handling, so a keyboard press and a right-click
        can never land on different actions for the same selection
        (prompt7.md タスク4).
        """
        if self._selected_block_id != block.id:
            return "none"
        cells = set(self._selected_cell_lanes)
        if not cells:
            return "none"
        if cells == set(block.span):
            return "full"
        return "partial"

    def lane_context_menu(self, lane_id: LaneId) -> QMenu | None:
        """Build (but do not show) the 削除 / グループ化 メニュー for one lane.

        Same shape as ``block_context_menu``: split out so a test can
        trigger the actions without ``QMenu.exec`` blocking on an event loop.

        ``グループ化`` goes through ``request_make_group()`` — the very method
        ``Ctrl+G`` calls — so the mock's new right-click entry (v2 p.4) and
        the old shortcut cannot drift into two different behaviours.

        ``削除`` follows the same selection as ``グループ化`` and the
        `Delete` key: right-clicking inside a multi-column selection removes
        every selected column, not just the one under the pointer. A column
        outside the selection is removed alone (``_select_lane_for_menu``
        has already made it the selection on a real right-click).
        """
        header = next(
            (h for h in self._scene.lane_headers if h.lane_id == lane_id), None
        )
        if header is None:
            return None
        if lane_id in set(self._selected_lane_ids):
            remove_ids = list(self._selected_lane_ids)
        else:
            remove_ids = [lane_id]
        menu, remove_action, group_action = build_lane_menu(
            self,
            lane_name=header.name,
            index=header.index,
            total=header.total,
            selected_lane_count=len(self._selected_lane_ids),
            remove_count=len(remove_ids),
        )
        remove_action.triggered.connect(
            lambda _checked=False, ids=tuple(remove_ids): self.laneRemoveRequested.emit(
                [str(lid) for lid in ids]
            )
        )
        group_action.triggered.connect(
            lambda _checked=False: self.request_make_group()
        )
        return menu

    def request_remove_lane(self, lane_id: LaneId | str) -> None:
        self.laneRemoveRequested.emit([str(lane_id)])

    def stage_context_menu(self, block_id: BlockId, stage_id: str) -> QMenu | None:
        """Build (but do not show) the 結果を表示 メニュー for one stage row.

        Split out from ``contextMenuEvent`` the same way
        ``block_context_menu`` / ``lane_context_menu`` are, so a test can
        trigger the action without ``QMenu.exec`` blocking on an event loop.

        The action goes through ``request_stage_preview()`` — the very
        method the double click calls — so the mock's two entries cannot
        drift into two different behaviours.
        """
        item = self.stage_item_for(block_id, stage_id)
        if item is None:
            return None
        menu, preview_action = build_stage_menu(self, stage_name=item.title)
        preview_action.triggered.connect(
            lambda _checked=False, b=block_id, s=stage_id: self.request_stage_preview(
                b, s
            )
        )
        return menu

    def request_stage_preview(self, block_id: BlockId | str, stage_id: str) -> None:
        self.stageActivated.emit(str(block_id), str(stage_id))

    def analysis_context_menu(self, block_id: BlockId) -> QMenu | None:
        """Build (but do not show) the ブロックを消去 メニュー for one analysis
        block (v9 p.1).

        Split out the same way ``block_context_menu`` / ``stage_context_menu``
        are, so a test can trigger the action without ``QMenu.exec`` blocking
        on an event loop.
        """
        item = self.analysis_item_for(BlockId(str(block_id)))
        if item is None:
            return None
        menu, delete_action = build_analysis_menu(self, analysis_name=item.title)
        delete_action.triggered.connect(
            lambda _checked=False, b=block_id: self.request_remove_analysis(b)
        )
        return menu

    def request_remove_analysis(self, block_id: BlockId | str) -> None:
        self.analysisRemoveRequested.emit(str(block_id))
        self.select_analysis(None)

    # -- rows (prompt13, v3 p.1 ①) --------------------------------------
    def request_insert_row(self, position: int, path: GridPath = ()) -> bool:
        """Ask for an empty row before display rank ``position``.

        Returns whether the request went out. 展開したグループの中の隙間も
        ``[+]`` も、いまは自分の Grid の ``path`` を載せて出す (prompt12) ——
        prompt13 が「描くが押せない」に倒していたのは、Signal が
        ``Signal(int)`` で行き先を言えなかったからである。
        """
        self.rowInsertRequested.emit(int(position), [str(p) for p in path])
        return True

    def request_remove_row(self, row_index: int, path: GridPath = ()) -> bool:
        """Ask for the empty row ``row_index`` of ``path``'s Grid to go."""
        self.rowRemoveRequested.emit(int(row_index), [str(p) for p in path])
        return True

    def row_context_menu(self, row_index: int, path: GridPath = ()) -> QMenu | None:
        """Build (but do not show) the 行を削除 menu for one row.

        Split out from ``contextMenuEvent`` the same way
        ``block_context_menu`` / ``lane_context_menu`` are, so a test can
        trigger the action without ``QMenu.exec`` blocking on an event loop.
        """
        scope = self._scope_of_row(row_index, path)
        if scope is None:
            return None
        row = scope.grid.row(row_index)
        menu, remove_action = build_row_menu(
            self, row_index=row_index, is_empty=not row.blocks
        )
        remove_action.triggered.connect(
            lambda _checked=False, i=row_index, p=tuple(path): self.request_remove_row(
                i, p
            )
        )
        return menu

    def _select_lane_for_menu(self, lane_id: LaneId) -> None:
        """Right-clicking an unselected column selects it first (タスク3).

        Same rule as ``BlockItem``'s ``_select_cell``: a right-click must
        not act on stale selection state left over from whatever was
        clicked last.
        """
        if lane_id not in set(self._selected_lane_ids):
            self.select_lanes([lane_id])

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        item = self.itemAt(event.pos())
        if isinstance(item, StageItem):
            # 選択は動かさない —— Stage の選択は各列の波形ウィンドウを開いて
            # ピックを重ねる (R14) 副作用を持つので、プレビューを開きたい
            # だけの右クリックで巻き添えにしない。宛先はメニューが持つ。
            menu = self.stage_context_menu(item.block_id, item.stage_id)
            if menu is None:
                return
            menu.exec(event.globalPos())
            event.accept()
            return
        if isinstance(item, AnalysisBlockItem):
            if self._selected_analysis_id != item.block_id:
                self.select_analysis(item.block_id)
            menu = self.analysis_context_menu(item.block_id)
            if menu is None:
                return
            menu.exec(event.globalPos())
            event.accept()
            return
        if isinstance(item, BlockItem):
            if self._selected_block_id != item.block_id:
                scene_x = self.mapToScene(event.pos()).x()
                self._select_cell(item, scene_x, Qt.KeyboardModifier.NoModifier)
            menu = self.block_context_menu(item.block_id)
            if menu is None:
                return
            menu.exec(event.globalPos())
            event.accept()
            return
        if isinstance(item, (LaneHeaderItem, LaneIndexItem)):
            lane_id = item.lane_id
            self._select_lane_for_menu(lane_id)
            menu = self.lane_context_menu(lane_id)
            if menu is None:
                return
            menu.exec(event.globalPos())
            event.accept()
            return
        if isinstance(item, RowGuide) and item.gutter_rect().contains(
            self.mapToScene(event.pos())
        ):
            # 「ガターの row ラベルを右クリック」だけ (prompt13 確認事項(3))。
            # 帯の残り — 行の空きセル — は prompt14 が「ブロックを置く位置」
            # として使うので、行メニューで塞がない。
            menu = self.row_context_menu(item.row_index, item.path)
            if menu is not None:
                menu.exec(event.globalPos())
                event.accept()
                return
        super().contextMenuEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt API
        """`Delete` / `Backspace` (prompt7.md タスク4): same result as the
        matching context-menu action, only fired when the grid itself has
        focus (this is *not* a ``MainWindow`` QAction/QKeySequence on
        purpose — that would also fire while editing a Parameter settings
        text field).

        Exclusive priority, first match wins: (1) a block is selected and
        the cell selection is a proper subset of its span -> 「この列から
        削除」, (2) the whole span is selected -> 「全列から削除」, (3) one
        or more lanes are selected -> 列の 削除 (remove), (4) otherwise,
        fall through to the base implementation untouched.
        """
        if event.key() == Qt.Key.Key_Escape and self._band.is_active:
            # prompt11 タスク2: バンドを消すだけ。選択は動かさない。
            self.cancel_rubber_band()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self._block_move.is_active:
            # 同じ約束を移動にも: ゴーストと受け入れ表示を降ろすだけで、
            # 選択もモデルも動かさない (v3 p.3 の移動は Command 1 手なので、
            # 途中で降りたときに残ってよい痕跡は無い)。
            self.cancel_block_move()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self._drop_op_id is not None:
            # plan33 §6.2 の破棄経路 (d): ツールパレットのドロップ中も同じ
            # 約束で消す。モデルには一切触れない。
            self._show_tool_drop_ghost(None)
            self._drop_op_id = None
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape and self._group_drop_op_id is not None:
            # plan45 §4.7 D5 / G13: Group tools のドロップ中も同じ約束で消す。
            self._show_group_drop_ghost(None)
            self._group_drop_op_id = None
            event.accept()
            return
        no_modifiers = event.modifiers() == Qt.KeyboardModifier.NoModifier
        if no_modifiers and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self._selected_analysis_id is not None:
                self.request_remove_analysis(self._selected_analysis_id)
                event.accept()
                return
            block = (
                self._find_block(self._selected_block_id)
                if self._selected_block_id is not None
                else None
            )
            if block is not None:
                kind = self._span_selection_kind(block)
                if kind == "partial":
                    self.request_delete_cells(block.id, self.selected_cell_lanes)
                    # 元の block_id はもう存在しない (分割で新しい id に
                    # 置き換わる) — 調整モードがこの block を指していたなら
                    # ここで抜ける (受け入れ条件、ParamDock に残さない)。
                    self.select_block(None)
                    event.accept()
                    return
                if kind == "full":
                    self.request_delete_block(block.id)
                    self.select_block(None)
                    event.accept()
                    return
            if self._selected_lane_ids:
                self.laneRemoveRequested.emit(
                    [str(lane_id) for lane_id in self._selected_lane_ids]
                )
                event.accept()
                return
        super().keyPressEvent(event)

    # -- prompt33_2 (UImodify_v12.pdf p.1, T2) --------------------------

    @property
    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, value: float) -> None:
        """Clamp to ``[ZOOM_MIN, ZOOM_MAX]`` and apply as an absolute
        transform (plan33 §4.4.2/§13(3)): relative ``scale()`` calls would
        accumulate rounding error and eventually defeat the clamp."""
        clamped = max(self.ZOOM_MIN, min(self.ZOOM_MAX, value))
        if clamped == self._zoom:
            return
        self._zoom = clamped
        self.setTransform(QTransform().scale(clamped, clamped))
        self.zoomChanged.emit(clamped)

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom + self.ZOOM_STEP)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom - self.ZOOM_STEP)

    def _apply_pinch_scale(self, factor: float) -> None:
        """Apply a pinch gesture's relative ``scaleFactor()`` to the current
        zoom. Exposed as its own method because offscreen tests cannot
        synthesize a real pinch gesture (plan33 §13(2))."""
        if not (factor > 0):  # rejects <= 0 and NaN
            return
        self.set_zoom(self._zoom * factor)

    def event(self, e: QEvent) -> bool:  # noqa: N802 - Qt API
        if e.type() == QEvent.Type.Gesture:
            pinch = e.gesture(Qt.GestureType.PinchGesture)
            if pinch is not None:
                self._apply_pinch_scale(float(pinch.scaleFactor()))
                e.accept()
                return True
        return super().event(e)  # plan33 §12 R4: never drop this fallthrough

    def _position_zoom_palette(self) -> None:
        """Keep the zoom palette pinned to the bottom-right of the
        viewport, in front of the grid (plan36 §5.6, §6.6).

        The palette is a child of the *view*, not of ``viewport()``:
        ``QAbstractScrollArea`` scrolls its viewport with
        ``QWidget::scroll()``, which drags viewport children along with
        the content (plan36 §5.2). Being a view child is what makes the
        palette immune to scrolling, so the position only has to be
        recomputed when the viewport's geometry changes -- never on
        scroll.
        """
        margin = 12
        size = self.zoom_palette.sizeHint()
        self.zoom_palette.resize(size)
        viewport_rect = self.viewport().geometry()
        self.zoom_palette.move(
            max(
                viewport_rect.left(),
                viewport_rect.right() - size.width() - margin + 1,
            ),
            max(
                viewport_rect.top(),
                viewport_rect.bottom() - size.height() - margin + 1,
            ),
        )
        self.zoom_palette.raise_()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        # Qt sends a resize event to the view itself when a scroll bar
        # appears or disappears, so this also covers the viewport
        # shrinking under the palette (plan36 §5.4).
        self._position_zoom_palette()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._position_zoom_palette()


def _is_background(item) -> bool:
    """True when a press landed on scenery rather than on a target.

    Not the same as ``item is None``: ``RowGuide`` covers the *entire* width
    of every row band, gutter included, so in any grid that has rows the
    "empty space" v2 p.2 starts its drag in is occupied by one — a literal
    None test would make region selection work only on a grid with no
    processing rows at all, which is a grid nobody needs to group.

    ``GridItem`` is exactly the interactive set (headers, index cells,
    blocks, group bars, analyses, stages, output thumbnails). Everything
    else — row bands, the group frame, the output rule and caption, the
    "Data index" text, and the drag overlays — is painted background.
    """
    return not isinstance(item, GridItem)


def _shift(rect: Rect, dy: float) -> Rect:
    """Move a metrics rect down by ``dy``.

    ``GridMetrics`` computes absolute coordinates from the top of the
    scene, which is right for one grid and wrong for a stack of them. Rather
    than thread an offset through every metrics method (and change the
    signatures prompt3's tests pin), the offset is applied here, at the one
    place rects enter the scene.
    """
    x, y, width, height = rect
    return (x, y + dy, width, height)


def _runs(positions: list[int]) -> list[tuple[int, int]]:
    """Consecutive runs in a sorted list of column indices.

    ``layout.contiguous_runs`` does this from a lane *set* and a lane
    order; the group-aware renderer already has the column indices (a span
    may sit either side of a GroupLane bar), so it needs the same grouping
    one step later.
    """
    if not positions:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = positions[0]
    for position in positions[1:]:
        if position == previous + 1:
            previous = position
            continue
        runs.append((start, previous))
        start = previous = position
    runs.append((start, previous))
    return runs


def _lane_name(lane) -> str:
    """Display name for a lane: ``ShotDataRef.name`` when it has one."""
    name = getattr(lane.data, "name", None)
    return str(name) if name else str(lane.id)[:8]


def _lane_valid_axes(lane) -> tuple[str, ...] | None:
    """ヘッダ下段に出す軸。**判っているものだけ**を返す (v6 p.1)。

    読むのは ``known_valid_axes`` —— npz を**開かない**口である
    (v6 仕様確認事項(6))。``rebuild()`` は Document が変わるたびに
    走るので、ここで ``valid_axes`` を引くと列を 25 本置いた瞬間に
    25 ファイルを開くことになる。まだ判らない列は ``None`` (= 下段は
    空欄) で置いておき、その列が最初に実行された時点で
    ``refresh_lane_headers`` が埋める。

    ``ShotDataRef`` の Protocol には足していないので duck typing
    (``getattr``) で読む —— 既存の ref を 1 つも壊さないため。
    """
    axes = getattr(lane.data, "known_valid_axes", None)
    return None if axes is None else tuple(axes)


def format_params(params: dict) -> str:
    """Compact one-line parameter summary for a block box.

    Mirrors the PDF's ``Remove ch`` / ``[1,12]`` two-line box: the values
    only, no key names, so a narrow single-column block stays readable.
    """
    if not params:
        return ""
    parts: list[str] = []
    for key in sorted(params):
        value = params[key]
        if isinstance(value, float):
            text = f"{value:g}"
        elif isinstance(value, (list, tuple)):
            text = "[" + ",".join(str(v) for v in value) + "]"
        else:
            text = str(value)
        parts.append(text)
    return " ".join(parts)
