"""QGraphicsItems for the block grid (prompt3.md タスク2).

``LaneHeaderItem`` / ``BlockItem`` / ``RowGuide`` are the three drawable
kinds ``ui_compsition.pdf`` page 1 shows: a header band per data column, a
rounded box per block (spanning one or more columns), and the row band
behind them.

The grid is a hand-rolled ``QGraphicsScene`` rather than a ``QTableWidget``
because a block may span several columns and be selected partially
(prompt3.md タスク2) — a cell-per-widget table cannot express one box over
three columns without merge hacks that then fight with per-lane selection.

Items are not ``QObject``s, so they report clicks through a plain
``on_click`` callable that :class:`~ui.grid_view.grid_stack_view.GridScene`
assigns; that keeps the item classes free of signal plumbing.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QGraphicsItem,
    QGraphicsRectItem,
    QGraphicsSceneMouseEvent,
    QStyleOptionGraphicsItem,
    QWidget,
)

from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.ui.grid_view.layout import Rect

CORNER_RADIUS = 6.0
HANDLE_WIDTH = 10.0
"""Width of the *drawn* right-edge resize grip (prompt4.md タスク1, R5).

The hit zone that starts a resize is ``HANDLE_FRACTION`` of the block's
width, not this — see ``left_handle_rect`` / ``right_handle_rect``. This
constant only sizes the grip marks ``_draw_handle`` paints, via
``_grip_rect``."""

HANDLE_FRACTION = 1.0 / 6.0
"""Share of a block's width, at each side, that starts a span resize.

prompt37: 10 px 固定では掴み損ねて移動/セル選択に落ちるため、当たり判定
だけをブロック幅の 1/6 に広げた。描かれるグリップは ``HANDLE_WIDTH`` の
ままで端に貼り付いている —— 広げるのは掴み代であって見た目ではない
(plan37 §6.1)。
"""

_HEADER_FILL = QColor(233, 238, 246)
_HEADER_FILL_SELECTED = QColor(198, 219, 246)
_HEADER_BORDER = QColor(150, 163, 182)
_HEADER_FILL_DRAGGING = QColor(214, 228, 250)
_BLOCK_FILL = QColor(246, 243, 232)
_BLOCK_FILL_SELECTED = QColor(252, 232, 190)
_BLOCK_BORDER = QColor(176, 160, 118)
_CELL_FILL_SELECTED = QColor(246, 205, 122)
_CELL_FILL_LANE_SELECTED = QColor(176, 205, 242)
"""「押下されたモード」 of a cell whose *column* is selected
(``UImodify_v2.pdf`` p.3: 「選択された領域がすべて押下されたモードになり、
ブロックの色が変化する」).

Deliberately a different hue from ``_CELL_FILL_SELECTED`` (R8's partial span
selection, amber): the two mean different things — "this column is selected,
and a group/delete would take the whole chain" versus "this part of this one
block is selected" — and one colour for both would make the grid unable to
say which mode the user is in. Blue matches ``_HEADER_FILL_SELECTED``, which
is the header of the very column being tinted."""
_EMPTY_CELL_FILL_SELECTED = QColor(174, 174, 174, 148)
"""「設置先に選ばれた空セル」 (``UImodify_v3.pdf`` p.1 ②).

PDF 実測: 塗り ``0.682 g``、``ExtGState`` の ``ca 0.58`` —— 174/255 のグレーを
58% で重ねた色そのもの。ブロックの選択色 (琥珀) とも列の選択色 (青) とも
違う無彩色なのは、そこに**まだ何も無い**ことを言うため。
"""

_EMPTY_CELL_FILL_HOVER = QColor(174, 174, 174, 46)
"""ホバーの薄い反応。「ここは押せる」だけを言い、選択とは明確に濃さが違う。"""

_HANDLE_GRIP = QColor(140, 124, 84)
_PREVIEW_FILL = QColor(252, 232, 190, 110)
_PREVIEW_BORDER = QColor(176, 160, 118)
_GHOST_OPACITY = 0.45
"""How far the source block fades while it is being moved (v3 p.3).

Not a colour: fading the whole box keeps its fill, its border and its two
lines of text in the relationship they already have, which a second set of
"ghost" colours would have to re-derive and keep in step."""
_DROP_INDICATOR = QColor(58, 118, 200)
_BAND_FILL = QColor(58, 118, 200, 40)
_BAND_BORDER = QColor(58, 118, 200)
_ROW_BAND = QColor(0, 0, 0, 10)
_TEXT = QColor(32, 36, 44)
_SUBTEXT = QColor(96, 104, 118)
_INDEX_TEXT = QColor(70, 78, 92)

WARNING_COLOR = QColor(184, 96, 12)
"""⚠ の色 (v6 p.1「エラー明示アイコン」)。

このプロンプトが足す**唯一**の新色である。既存の語彙 (青系のヘッダ色と
灰系の文字色) には「注意」を意味する色が無く、灰色の ⚠ は
「読んでいないだけ」と見分けが付かない。``ui/grid_view/output_items.py``
の ⚠ も同じ定数を使う —— ヘッダ下段と output に別の色の ⚠ が並ぶのは、
同じ事実を 2 つの意味に見せてしまう。
"""

_CHIP_TEXT_POINT_SIZE = 7.0
"""ヘッダ下段の軸チップの字の大きさ。

実測 (offscreen, Sans Serif 9pt 既定): この大きさなら 5 個並べても
``lane_width=168`` に収まり (約 99px)、``header_height=46`` の下段
(約 21px) にチップ高 16px が収まる。つまり **layout は変えなくてよい**。
"""

CHIP_HEIGHT = 16.0
CHIP_PADDING = 4.0
CHIP_GAP = 3.0


def draw_warning_icon(
    painter: QPainter, rect: QRectF, size: float | None = None
) -> None:
    """⚠ を ``rect`` の中央に描く (v6 p.1「エラー明示アイコン」)。

    ``_draw_load_icon`` と同じ流儀: ``QPainter`` の自前描画で、**静止**。
    アニメーションさせるとタイマーで ``QGraphicsView`` 全体を塗り直す
    ことになり、offscreen のレンダリングテストが「いつ見たか」に
    依存するようになる。それに ⚠ は「待てば変わる」状態ではない。

    ``size`` は三角形の一辺 (既定は ``rect`` に収まる最大)。ヘッダの
    下段のように帯が低いところでは呼び出し側が小さめを渡す。
    """
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    side = min(rect.width(), rect.height()) * 0.62 if size is None else size
    side = max(side, 6.0)
    height = side * 0.88
    center = rect.center()
    top = QPointF(center.x(), center.y() - height / 2)
    left = QPointF(center.x() - side / 2, center.y() + height / 2)
    right = QPointF(center.x() + side / 2, center.y() + height / 2)

    pen = QPen(WARNING_COLOR)
    pen.setWidthF(max(side * 0.10, 1.2))
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
    painter.drawPolygon(QPolygonF([top, right, left]))

    # 「!」: 縦棒 + 点。フォントに頼らないのは、この大きさだと
    # ヒント無しのグリフが潰れて三角形の中で読めなくなるため。
    bar_width = max(side * 0.09, 1.2)
    bar_top = center.y() - height * 0.12
    bar_bottom = center.y() + height * 0.18
    bar_pen = QPen(WARNING_COLOR)
    bar_pen.setWidthF(bar_width)
    bar_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(bar_pen)
    painter.drawLine(QPointF(center.x(), bar_top), QPointF(center.x(), bar_bottom))
    dot = height * 0.11
    painter.setPen(QPen(Qt.PenStyle.NoPen))
    painter.setBrush(QBrush(WARNING_COLOR))
    painter.drawEllipse(
        QPointF(center.x(), center.y() + height * 0.31), dot / 2, dot / 2
    )
    painter.restore()


ClickHandler = Callable[["GridItem", QGraphicsSceneMouseEvent], None]


class GridItem(QGraphicsRectItem):
    """Common click/selection behaviour for the grid's boxes."""

    def __init__(self, rect: Rect, parent: QGraphicsItem | None = None) -> None:
        super().__init__(QRectF(*rect), parent)
        self.on_click: ClickHandler | None = None
        self._selected = False
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @property
    def is_selected(self) -> bool:
        return self._selected

    def set_selected(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            self.update()

    def mousePressEvent(self, event: QGraphicsSceneMouseEvent) -> None:  # noqa: N802
        """Left button only.

        A right-click reaches the item too (the scene delivers every button),
        and letting it run ``on_click`` would collapse a multi-column
        selection to the one column under the pointer *before*
        ``GridStackView.contextMenuEvent`` ever opened the menu — which is
        exactly the v2 p.3 → p.4 sequence 「複数選択したまま右クリック」.
        The View already selects what a right-click needs to act on
        (``_select_lane_for_menu`` / ``_select_cell``), and only when it is
        not already selected.
        """
        if (
            self.on_click is not None
            and event.button() == Qt.MouseButton.LeftButton
        ):
            self.on_click(self, event)
            event.accept()
            return
        super().mousePressEvent(event)

    def _draw_box(
        self,
        painter: QPainter,
        fill: QColor,
        border: QColor,
        *,
        dashed: bool = False,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(border)
        pen.setWidthF(2.0 if self._selected else 1.0)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill))
        painter.drawRoundedRect(self.rect(), CORNER_RADIUS, CORNER_RADIUS)


class LaneHeaderItem(GridItem):
    """One data column's header —— **2 段組** (UImodify_v6.pdf p.1 修正案 1).

    上段はデータの名前だけ、下段はそのデータが持っている有効な軸の
    チップ (1〜5 個)。``名前`` = ``SingleProcesser.name`` (npz の
    ファイル名の幹)。

    **``[i/n]`` はヘッダに出さない** (v6 p.1 赤字「[Index/total] の
    表示は無し」)。消えるのは*画面の* ``[i/n]`` だけで、:attr:`index` /
    :attr:`total` は属性として残っている —— ``Data index`` の行と
    ``lane_menu`` の削除確認文 (「どの列を消すのか」は名前だけでは
    判らない) がそれを使い続ける。specs/ui/sensor_geometry_schema.md §5
    はこの分担で書き直してある。
    """

    def __init__(
        self,
        rect: Rect,
        *,
        lane_id: LaneId,
        name: str,
        index: int,
        total: int,
        valid_axes: Sequence[str] | None = None,
    ) -> None:
        super().__init__(rect)
        self.lane_id = lane_id
        self.name = name
        self.index = index
        self.total = total
        self.is_dragging = False
        """Set while this header is the one being dragged to reorder (R10)."""
        self.valid_axes: tuple[str, ...] | None = (
            None if valid_axes is None else tuple(valid_axes)
        )
        """有効な軸。``None`` = **まだ読んでいない**、``()`` = **無い**。

        この 2 つは別の絵になる (空欄 / ⚠)。同じ絵にすると、npz を
        まだ開いていないだけの列が「壊れている」と見える —— 列を
        置いた瞬間に 25 ファイルを開かない (v6 仕様確認事項(6)) 以上、
        「まだ判らない」は普通に起きる状態である。
        """
        self._apply_tooltip()

    @property
    def label(self) -> str:
        """ヘッダに出る文字 = **名前だけ** (v6 p.1)。"""
        return self.name

    def set_dragging(self, dragging: bool) -> None:
        if self.is_dragging != dragging:
            self.is_dragging = dragging
            self.update()

    def set_valid_axes(self, valid_axes: Sequence[str] | None) -> None:
        """下段のチップを差し替える (シーンを組み直さずに)。

        ``valid_axes`` はその列が**初めて実行された**ときに判る
        (``Executor`` が ``lane.data.geometry`` に触る、その同じ
        ``load()``)。``outputsUpdated`` → ``refresh_outputs`` の既存の
        流れで in-place に埋まるので、``rebuild()`` は要らない。
        """
        axes = None if valid_axes is None else tuple(valid_axes)
        if axes == self.valid_axes:
            return
        self.valid_axes = axes
        self._apply_tooltip()
        self.update()

    def _apply_tooltip(self) -> None:
        base = f"{self.name} [{self.index}/{self.total}]"
        if self.valid_axes is None:
            self.setToolTip(base)
        elif self.valid_axes:
            self.setToolTip(f"{base} — 有効な軸: {', '.join(self.valid_axes)}")
        else:
            self.setToolTip(f"{base} — 有効な軸がありません")

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        if self.is_dragging:
            fill = _HEADER_FILL_DRAGGING
        elif self._selected:
            fill = _HEADER_FILL_SELECTED
        else:
            fill = _HEADER_FILL
        self._draw_box(painter, fill, _HEADER_BORDER)

        rect = self.rect()
        # 上段 55% に名前、下段 45% にチップ (v6 p.1「上段: データの
        # 名前のみ / 下段: データ内に存在する valid な axis の表示」)。
        name_rect = QRectF(
            rect.x() + 8, rect.y(), rect.width() - 16, rect.height() * 0.55
        )
        chips_rect = QRectF(
            rect.x() + 8,
            rect.y() + rect.height() * 0.55,
            rect.width() - 16,
            rect.height() * 0.45,
        )

        font = QFont(painter.font())
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QPen(_TEXT))
        painter.drawText(name_rect, int(Qt.AlignmentFlag.AlignCenter), self.label)
        self._draw_axis_chips(painter, chips_rect, fill)

    def _draw_axis_chips(
        self, painter: QPainter, rect: QRectF, header_fill: QColor
    ) -> None:
        """下段: 有効な軸のチップを ``AXIS_ORDER`` の順で 1 列に。

        まだ読んでいない (``None``) ときは**空**にする。読んだ結果
        1 本も無い (``()``) ときだけ ⚠ を出す (v6 p.1「万が一、有効な
        axis がない場合」)。

        色は新しく作らない: チップの地は**ヘッダ自身と違う方の**
        ヘッダ色を使う。そうしないと選択中 (``_HEADER_FILL_SELECTED``)
        の列でチップが地に沈む。
        """
        if self.valid_axes is None:
            return
        if not self.valid_axes:
            draw_warning_icon(painter, rect, size=min(rect.height(), 15.0))
            return

        painter.save()
        font = QFont(painter.font())
        font.setBold(False)
        font.setPointSizeF(_CHIP_TEXT_POINT_SIZE)
        painter.setFont(font)
        metrics = QFontMetricsF(font)

        widths = [
            metrics.horizontalAdvance(axis) + 2 * CHIP_PADDING
            for axis in self.valid_axes
        ]
        total = sum(widths) + CHIP_GAP * (len(widths) - 1)
        height = min(CHIP_HEIGHT, rect.height())
        x = rect.center().x() - total / 2
        y = rect.center().y() - height / 2

        chip_fill = (
            _HEADER_FILL if header_fill != _HEADER_FILL else _HEADER_FILL_SELECTED
        )
        for axis, width in zip(self.valid_axes, widths):
            box = QRectF(x, y, width, height)
            painter.setPen(QPen(_HEADER_BORDER))
            painter.setBrush(QBrush(chip_fill))
            painter.drawRoundedRect(box, 3.0, 3.0)
            painter.setPen(QPen(_TEXT))
            painter.drawText(box, int(Qt.AlignmentFlag.AlignCenter), axis)
            x += width + CHIP_GAP
        painter.restore()


class LaneIndexItem(GridItem):
    """The bare column number above each header (PDF 1 枚目: "1" "2" "3")."""

    def __init__(self, rect: Rect, *, lane_id: LaneId, index: int) -> None:
        super().__init__(rect)
        self.lane_id = lane_id
        self.index = index

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        painter.setPen(QPen(_INDEX_TEXT))
        painter.drawText(
            self.rect(), int(Qt.AlignmentFlag.AlignCenter), str(self.index)
        )


class BlockItem(GridItem):
    """One processing block over a contiguous run of display columns.

    A block whose span is *not* contiguous gets one ``BlockItem`` per run,
    all carrying the same ``block_id`` (see ``layout.contiguous_runs``).

    ``lane_ids`` names the lanes this run covers, left to right. Two prompt4
    features need it and cannot get it from the rect: the per-cell
    highlight for a *partial* span selection (R8 部分選択), and the lane an
    edge handle starts extending from (R5).

    ``has_left_handle`` / ``has_right_handle`` decide which grips this run
    draws. A block gets **one pair for the whole block**, not one per run
    (``UImodify_v3.pdf`` p.2 draws exactly two): the leftmost run carries
    the left handle, the rightmost run the right one. A middle run of a
    non-contiguous span carries neither — its edges are the *inside* of the
    block, and a handle there would offer to extend from a place the block
    already reaches past.
    """

    def __init__(
        self,
        rect: Rect,
        *,
        block_id: BlockId,
        title: str,
        subtitle: str = "",
        row_index: int = 0,
        lane_ids: Sequence[LaneId] = (),
        first_column: int = 0,
        has_left_handle: bool = True,
        has_right_handle: bool = True,
    ) -> None:
        super().__init__(rect)
        self.block_id = block_id
        self.title = title
        self.subtitle = subtitle
        self.row_index = row_index
        self.lane_ids: list[LaneId] = list(lane_ids)
        self.first_column = first_column
        self.has_left_handle = has_left_handle
        self.has_right_handle = has_right_handle
        self.selected_lanes: set[LaneId] = set()
        self.lane_selected_cells: set[LaneId] = set()
        """Columns of this run whose *lane* is selected (prompt11 タスク3)."""
        self._ghost = False
        self.setToolTip(f"{title} {subtitle}".strip())

    @property
    def last_column(self) -> int:
        return self.first_column + max(len(self.lane_ids) - 1, 0)

    @property
    def is_ghost(self) -> bool:
        return self._ghost

    def set_ghost(self, ghost: bool) -> None:
        """Draw this run as the *source* of a move in flight (v3 p.3).

        p.3 keeps the original box on screen while the red arrow points
        away from it — the block only disappears **on drop** — so a move
        cannot be previewed by hiding it. Faded + dashed instead, borrowing
        ``SpanPreviewItem``'s vocabulary (same dashed line, same "this is
        not committed yet" reading) rather than inventing a second one.
        """
        if self._ghost != ghost:
            self._ghost = ghost
            self.update()

    def set_selected_lanes(self, lane_ids: Iterable[LaneId]) -> None:
        selected = {lid for lid in lane_ids if lid in self.lane_ids}
        if selected != self.selected_lanes:
            self.selected_lanes = selected
            self.update()

    def set_lane_selected_cells(self, lane_ids: Iterable[LaneId]) -> None:
        """Tint the cells of the currently selected data *columns* (p.3).

        Same drawing path as ``set_selected_lanes`` on purpose: the per-cell
        highlight already exists and already tracks this box's own columns,
        so column selection reuses it rather than growing a second overlay
        that would have to be kept in step with every rebuild
        (prompt11.md タスク3 「新しい描画コードは足さず」).
        """
        selected = {lid for lid in lane_ids if lid in self.lane_ids}
        if selected != self.lane_selected_cells:
            self.lane_selected_cells = selected
            self.update()

    def left_handle_rect(self) -> QRectF:
        """The left-edge resize hit zone, in scene coordinates (v3 p.2).

        ``HANDLE_FRACTION`` of the block's width, pinned to the left edge
        (prompt37 §6.1 — widening the hit zone without moving the drawn
        grip, see ``_grip_rect``)."""
        rect = self.rect()
        width = rect.width() * HANDLE_FRACTION
        return QRectF(rect.left(), rect.top(), width, rect.height())

    def right_handle_rect(self) -> QRectF:
        """The right-edge resize hit zone, in scene coordinates.

        Items are added with their absolute rect and never moved, so item
        and scene coordinates coincide here (see ``GridStackView.rebuild``).

        ``HANDLE_FRACTION`` of the block's width, pinned to the right edge
        (prompt37 §6.1).
        """
        rect = self.rect()
        width = rect.width() * HANDLE_FRACTION
        return QRectF(rect.right() - width, rect.top(), width, rect.height())

    def handle_rect(self) -> QRectF:
        """Alias of :meth:`right_handle_rect`.

        Kept because "the handle" meant the right one for every caller
        written before v3 p.2 added the left one, and renaming them all
        would churn code that is still saying the right thing.
        """
        return self.right_handle_rect()

    def lane_at(self, scene_x: float) -> LaneId | None:
        """Which data column of this run sits under ``scene_x`` (R8 部分選択)."""
        if not self.lane_ids:
            return None
        width = self.rect().width() / len(self.lane_ids)
        index = int((scene_x - self.rect().x()) // width)
        index = max(0, min(index, len(self.lane_ids) - 1))
        return self.lane_ids[index]

    def cell_rect(self, lane_id: LaneId) -> QRectF | None:
        """The slice of this box belonging to one data column."""
        if lane_id not in self.lane_ids:
            return None
        index = self.lane_ids.index(lane_id)
        width = self.rect().width() / len(self.lane_ids)
        return QRectF(
            self.rect().x() + index * width,
            self.rect().y(),
            width,
            self.rect().height(),
        )

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        if self._ghost:
            painter.setOpacity(_GHOST_OPACITY)
        self._draw_box(
            painter,
            _BLOCK_FILL_SELECTED if self._selected else _BLOCK_FILL,
            _BLOCK_BORDER,
            dashed=self._ghost,
        )
        self._draw_selected_cells(painter)
        self._draw_handle(painter)
        rect = self.rect().adjusted(8, 4, -8, -4)
        if self.subtitle:
            top = QRectF(rect.x(), rect.y(), rect.width(), rect.height() / 2)
            bottom = QRectF(
                rect.x(), rect.y() + rect.height() / 2, rect.width(), rect.height() / 2
            )
            painter.setPen(QPen(_TEXT))
            painter.drawText(top, int(Qt.AlignmentFlag.AlignCenter), self.title)
            painter.setPen(QPen(_SUBTEXT))
            painter.drawText(bottom, int(Qt.AlignmentFlag.AlignCenter), self.subtitle)
        else:
            painter.setPen(QPen(_TEXT))
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), self.title)

    def _draw_selected_cells(self, painter: QPainter) -> None:
        """Tint the columns of a selection — column-wide (p.3) or partial (R8).

        Drawn *inside* the box rather than as a separate overlay item so it
        can never be left behind by a rebuild that drops this block.

        Two layers, column selection underneath: a block can be selected
        while its columns are too (clicking a block does not clear the lane
        selection), and in that overlap the R8 amber has to win — it is the
        narrower, more specific statement about what the next `Delete` does.
        """
        if not self.selected_lanes and not self.lane_selected_cells:
            return
        painter.save()
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        for fill, lanes in (
            (_CELL_FILL_LANE_SELECTED, self.lane_selected_cells),
            (_CELL_FILL_SELECTED, self.selected_lanes),
        ):
            painter.setBrush(QBrush(fill))
            for lane_id in lanes:
                cell = self.cell_rect(lane_id)
                if cell is not None:
                    painter.drawRect(cell.adjusted(1.5, 1.5, -1.5, -1.5))
        painter.restore()

    def _grip_rect(self, *, right: bool) -> QRectF:
        """The 10 px band the grip marks are drawn in, pinned to that edge.

        Deliberately **not** ``left/right_handle_rect()``: those are the hit
        zone (1/6 of the width) since prompt37, and drawing the marks in
        *their* centre would float them ``width/12`` inside the box — two
        stray vertical lines near the middle of a wide block, saying nothing
        about where the edge is (plan37 §6.1).
        """
        rect = self.rect()
        left = rect.right() - HANDLE_WIDTH if right else rect.left()
        return QRectF(left, rect.top(), HANDLE_WIDTH, rect.height())

    def _draw_handle(self, painter: QPainter) -> None:
        """Two short vertical grips at each *outer* edge (R5 の掴み手).

        Only the sides this run actually owns — see ``has_left_handle`` —
        so a non-contiguous span shows one pair for the block, not one per
        box.
        """
        handles = []
        if self.has_left_handle:
            handles.append(self._grip_rect(right=False))
        if self.has_right_handle:
            handles.append(self._grip_rect(right=True))
        if not handles:
            return
        painter.save()
        pen = QPen(_HANDLE_GRIP)
        pen.setWidthF(1.4)
        painter.setPen(pen)
        for handle in handles:
            middle = handle.center().y()
            for offset in (-2.0, 2.0):
                x = handle.center().x() + offset
                painter.drawLine(
                    QPointF(x, middle - handle.height() / 5),
                    QPointF(x, middle + handle.height() / 5),
                )
        painter.restore()


class SpanPreviewItem(QGraphicsRectItem):
    """Dashed ghost of the lanes a span-resize drag would swallow (R5).

    ``ui_compsition.pdf`` has no state for "mid-drag", so this is the
    minimum that makes the gesture legible: the same fill as a selected
    block at low opacity, dashed, sitting on top of the row it would cover.
    """

    def __init__(self) -> None:
        super().__init__(QRectF())
        self.setZValue(20)
        pen = QPen(_PREVIEW_BORDER)
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setWidthF(1.6)
        self.setPen(pen)
        self.setBrush(QBrush(_PREVIEW_FILL))
        self.setVisible(False)

    def show_rect(self, rect: Rect | None) -> None:
        if rect is None:
            self.setVisible(False)
            return
        self.setRect(QRectF(*rect))
        self.setVisible(True)


class RubberBandItem(QGraphicsRectItem):
    """The sweep rectangle of a region selection (``UImodify_v2.pdf`` p.2).

    Same lifecycle as ``SpanPreviewItem`` / ``LaneDropIndicator``: recreated
    by every ``GridStackView.rebuild()`` and moved with ``show_rect()``.
    ``scene.clear()`` deletes the underlying C++ object, so an overlay held
    as a long-lived member would be a dangling reference the first time the
    document changed mid-drag.
    """

    def __init__(self) -> None:
        super().__init__(QRectF())
        self.setZValue(22)
        pen = QPen(_BAND_BORDER)
        pen.setWidthF(1.2)
        self.setPen(pen)
        self.setBrush(QBrush(_BAND_FILL))
        self.setVisible(False)

    def show_rect(self, rect: Rect | None) -> None:
        if rect is None:
            self.setVisible(False)
            return
        self.setRect(QRectF(*rect))
        self.setVisible(True)


class ToolDropGhostItem(QGraphicsRectItem):
    """ドラッグ中の「ここに置く」を示す同色半透明ブロック (v12 p.5/p.6)。

    ``SpanPreviewItem`` と同じ寿命規約: ``scene.clear()`` が C++ オブジェクト
    ごと消すので、``GridStackView._rebuild`` が毎回作り直す (plan33 §12 R8)。
    """

    def __init__(self) -> None:
        super().__init__(QRectF())
        self.setZValue(23)
        self.setVisible(False)

    def show_rect(self, rect: Rect | None, color: QColor | None = None) -> None:
        if rect is None:
            self.setVisible(False)
            return
        if color is not None:
            border = QColor(color)
            fill = QColor(color)
            fill.setAlpha(128)
            self.setPen(QPen(border))
            self.setBrush(QBrush(fill))
        self.setRect(QRectF(*rect))
        self.setVisible(True)


class LaneDropIndicator(QGraphicsRectItem):
    """Vertical bar marking where a dragged data column would land (R10)."""

    WIDTH = 3.0

    def __init__(self) -> None:
        super().__init__(QRectF())
        self.setZValue(21)
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setBrush(QBrush(_DROP_INDICATOR))
        self.setVisible(False)

    def show_at(self, x: float | None, top: float = 0.0, height: float = 0.0) -> None:
        if x is None:
            self.setVisible(False)
            return
        self.setRect(QRectF(x - self.WIDTH / 2, top, self.WIDTH, height))
        self.setVisible(True)


class RowGuide(QGraphicsRectItem):
    """The tinted band behind a row, with its row number in the gutter.

    The ``row N`` label is the reason the gutter ``[+]``s (``RowInsertButton``)
    mean anything: v3 p.1 stacks the ``+``s in this same column, and a ``+``
    with no labels either side of it does not say *which* gap it opens. The
    two share ``GridMetrics.gutter_text_inset`` so they line up exactly.
    """

    def __init__(
        self,
        rect: Rect,
        *,
        row_index: int,
        gutter_width: float,
        text_inset: float = 10.0,
        path: tuple = (),
    ) -> None:
        super().__init__(QRectF(*rect))
        self.row_index = row_index
        self.gutter_width = gutter_width
        self.text_inset = text_inset
        self.path = tuple(path)
        """``GridPath`` of the Grid this row belongs to (``()`` = root).

        A child Grid can hold a row with the *same* ``Row.index`` as the
        root's, so 「この row を消せ」 is ambiguous without it."""
        self.setZValue(-10)
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setBrush(QBrush(_ROW_BAND))

    def gutter_rect(self) -> QRectF:
        """The left caption box of this band, in scene coordinates.

        ``GridStackView.contextMenuEvent`` needs it to tell 「ガターの row
        ラベルを右クリック」 (行を削除) from a right-click on the row's empty
        cells, which prompt14 claims for placing a block.
        """
        return QRectF(
            self.rect().x(), self.rect().y(), self.gutter_width, self.rect().height()
        )

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        super().paint(painter, option, widget)
        painter.setPen(QPen(_SUBTEXT))
        painter.drawText(
            self.gutter_rect().adjusted(6, 0, -self.text_inset, 0),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
            f"row {self.row_index}",
        )


class EmptyCellItem(GridItem):
    """ブロックの載っていない (row × データ列) —— 「空セル」 (v3 p.1 ②).

    ここを選んでから ``設置`` を押すと、その row のその列にブロックが入る
    (prompt14)。空セルの定義は INV-2 そのもの —— ``Grid.cell(lane, row)``
    が ``None`` であること。

    覆う理由は ``RowGapItem`` と同じで、結論だけが逆になる。``RowGuide`` は
    行の帯を**全幅で**覆っているが ``GridItem`` ではないので、
    ``_is_background()`` は行の空きスペースを「背景」と見なしてラバーバンドの
    起点にする (v2 p.2)。空セルを ``GridItem`` で覆うだけだと、そのバンドが
    引けなくなってしまう —— そこで ``GridStackView.mousePressEvent`` は空セル
    でも**バンドを開始**し、閾値未満で離されたときにだけ選択に倒す
    (prompt14 確認事項(4)「クリックは選択、ドラッグはバンド」)。

    未選択のときは**何も描かない**: 空セルは grid の全域に敷かれるので、
    常時見える枠を持たせると「まだ何も無い」はずの場所が罫線で埋まる。
    """

    def __init__(
        self,
        rect: Rect,
        *,
        row_index: int,
        lane_id: LaneId,
        path: tuple = (),
        selectable: bool = True,
    ) -> None:
        super().__init__(rect)
        self.row_index = row_index
        self.cell_lane_id = lane_id
        """The data column this cell sits in.

        Deliberately **not** named ``lane_id``: ``_on_item_clicked`` ends with
        a generic ``getattr(item, "lane_id", None)`` branch that moves the
        *column* selection, and a cell answering to that name would silently
        fall into it (prompt14 確認事項(1)「名前を混同しないこと」).
        """

        self.path = tuple(path)
        """``GridPath`` of the Grid this cell belongs to (``()`` = root)."""

        self.selectable = bool(selectable)
        """押して設置先に選べるか。

        prompt14 は child Grid のセルをここで ``False`` にしていた ——
        描画は再帰するので子にもセルは出るが、「その Grid の row に置け」と
        言える Signal がまだ無かったため。prompt12 でその口が開いたので、
        いまはどの深さの Grid でも ``True``。残してあるのは、押せないものに
        ホバーの反応だけ返すのは嘘になる、という判断の置き場所として
        (``_select_target_cell`` が最初に見る)。
        """

        self._hovered = False
        self._accepting = False
        self.setZValue(-1)
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setBrush(QBrush(Qt.BrushStyle.NoBrush))

    def hoverEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    @property
    def is_hovered(self) -> bool:
        return self._hovered

    @property
    def is_accepting(self) -> bool:
        return self._accepting

    def set_accepting(self, accepting: bool) -> None:
        """「受け入れ」状態 (v3 p.3「色が周囲と変わるなどの変化が起きる」)。

        ドラッグ中のブロックがここに落ちる、という表示。**受け入れ可能な
        ときだけ**立つ (確認事項(2)) —— 落とせそうに見えて落ちない、を作ら
        ないため、不可の場所は最初から光らない。

        配色は増やさず ``SpanPreviewItem`` の破線プレビュー
        (``_PREVIEW_FILL`` / ``_PREVIEW_BORDER``) をそのまま借りる: v3 p.3 の
        行き先はまさに**破線の枠**で描かれており、「掃いた先はこうなる」と
        いう意味も伸張のプレビューと同じ。空セルの選択色 (無彩色) や R8 の
        琥珀とも重ならない。
        """
        if self._accepting != accepting:
            self._accepting = accepting
            self.update()

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._accepting:
            # 受け入れ中は選択にもホバーにも優先する: ドラッグ中に問われて
            # いるのは「ここに落ちるか」であって「何が選ばれているか」ではない。
            pen = QPen(_PREVIEW_BORDER)
            pen.setStyle(Qt.PenStyle.DashLine)
            pen.setWidthF(1.6)
            painter.setPen(pen)
            painter.setBrush(QBrush(_PREVIEW_FILL))
            painter.drawRoundedRect(self.rect(), CORNER_RADIUS, CORNER_RADIUS)
            return
        if self._selected:
            fill = _EMPTY_CELL_FILL_SELECTED
        elif self._hovered and self.selectable:
            fill = _EMPTY_CELL_FILL_HOVER
        else:
            return
        painter.setPen(QPen(Qt.PenStyle.NoPen))
        painter.setBrush(QBrush(fill))
        painter.drawRoundedRect(self.rect(), CORNER_RADIUS, CORNER_RADIUS)


class RowGapItem(GridItem):
    """The clickable strip between two rows (prompt13, v3 p.1 備考).

    Covers the gap explicitly rather than leaving it to the scene's
    background for one reason beyond hit-testing: ``_is_background()`` treats
    anything that is not a ``GridItem`` as empty space and starts prompt11's
    rubber band there. Being a ``GridItem`` is therefore what stops a press
    in the gap from being stolen by the band — and, deliberately, also what
    makes the gap unusable as a band *origin*. A 14px strip is not somewhere
    a region drag is aimed from; the row bands either side of it still are
    (prompt13 「隙間からはバンドを引けない」と割り切る).

    Draws nothing until hovered: 3 always-visible insertion lines in a grid
    with 2 rows would read as grid furniture rather than as an offer.
    """

    def __init__(self, rect: Rect, *, position: int, path: tuple = ()) -> None:
        super().__init__(rect)
        self.position = position
        self.path = tuple(path)
        """The ``GridPath`` of the Grid this gap belongs to (``()`` = root).

        Carried from ``_build_grid`` so 「row 1 の隙間」 can be told apart in a
        parent and in an expanded child. prompt12 以降はこれが
        ``rowInsertRequested`` に載って Command まで届く。"""
        self._hovered = False
        self.setZValue(-5)
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setBrush(QBrush(Qt.BrushStyle.NoBrush))

    def hoverEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    @property
    def is_hovered(self) -> bool:
        return self._hovered

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        if not self._hovered:
            return
        rect = self.rect()
        pen = QPen(_HEADER_BORDER)
        pen.setWidthF(2.0)
        painter.setPen(pen)
        middle = rect.center().y()
        painter.drawLine(
            QPointF(rect.left(), middle), QPointF(rect.right(), middle)
        )


class RowInsertButton(GridItem):
    """The gutter ``[+]`` that opens an empty row (v3 p.1 ①).

    One per gap, so ``n`` rows get ``n + 1`` buttons, stacked down the same
    column as ``RowGuide``'s ``row N`` labels.
    """

    def __init__(self, rect: Rect, *, position: int, path: tuple = ()) -> None:
        super().__init__(rect)
        self.position = position
        self.path = tuple(path)
        self._hovered = False
        self.setZValue(6)
        self.setToolTip(f"ここに空の row を挿入 (row {position} の前)")

    def hoverEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hovered = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._hovered = False
        self.update()
        super().hoverLeaveEvent(event)

    @property
    def is_hovered(self) -> bool:
        return self._hovered

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        if self._hovered:
            painter.setPen(QPen(Qt.PenStyle.NoPen))
            painter.setBrush(QBrush(_ROW_BAND))
            painter.drawRoundedRect(rect, 3.0, 3.0)
        pen = QPen(_TEXT if self._hovered else _SUBTEXT)
        pen.setWidthF(2.2)  # v3 p.1 は「太い +」
        painter.setPen(pen)
        arm = rect.width() / 2.0 - 3.0
        center = rect.center()
        painter.drawLine(
            QPointF(center.x() - arm, center.y()),
            QPointF(center.x() + arm, center.y()),
        )
        painter.drawLine(
            QPointF(center.x(), center.y() - arm),
            QPointF(center.x(), center.y() + arm),
        )
