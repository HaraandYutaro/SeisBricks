"""Grid gesture state machines (prompt4.md タスク1/タスク5, prompt11.md タスク2).

Four drags, all pure state machines:

* :class:`SpanResizeGesture` — grab **either** of a Block's edge handles
  and pull it across the neighbouring data columns (``Seismo_UI.pdf``
  p.33-39: one ``Gain`` box grows until it covers every column, becoming
  the "common filter"; ``UImodify_v3.pdf`` p.2 adds the left handle).
  Releasing yields one ``ExtendSpan``.
* :class:`BlockMoveGesture` — grab a Block **anywhere but its edges** and
  slide it to another cell (``UImodify_v3.pdf`` p.3: 「波形処理ブロックの
  内部をドラッグしてスライドさせると、スライドした箇所にブロックが設置され、
  元の位置では削除される」). Releasing yields one ``MoveBlock``.
* :class:`LaneDragGesture` — drag a ``LaneHeaderItem`` sideways to a new
  display position (p.40-42). Releasing yields one ``ReorderLanes``.
* :class:`RubberBandGesture` — drag across the empty grid to sweep a
  rectangle over data columns (``UImodify_v2.pdf`` p.2-3). Releasing yields
  a **rectangle**, not an intent: the band changes *selection*, and
  selection is not a Command (prompt11.md 前提コンテキスト — the only
  Command in this gesture chain is issued by 「グループ化」 afterwards).

They are deliberately **pure**: they take scene coordinates (and, where the
answer depends on it, a lane order) and return an intent or a rectangle. No
QGraphicsItem, no QMouseEvent, no Document.

Since prompt19 (``UImodify_v4.pdf`` p.3) the number ``int(offset //
lane_pitch)`` yields is a **slot**, not a position in ``Grid.columns()``: a
folded ``GroupLane`` is drawn as wide as the columns it swallowed and so
occupies that many slots. The arithmetic here did not have to change — that
is the whole reason the slot rule keeps ``lane_pitch`` constant — only what
the View hands in and how it reads the answer back. ``SpanResizeGesture``
and ``BlockMoveGesture`` take a *slot-indexed* ``lane_order``
(``GridScope.slot_columns``), so their ``span_columns`` / ``target_columns``
are slots; ``LaneDragGesture`` keeps counting data columns (its result is a
lane order) and is handed ``slots`` to relate the two.
That is what makes the state transitions — which prompt4.md calls the core
of this prompt — testable directly, and it keeps
:mod:`ui.grid_view.grid_stack_view` down to "feed coordinates in, draw the
preview, emit the intent".

The View never applies an intent itself; it emits it and
:mod:`ui.controller` turns it into exactly one Command (prompt3.md 前提コン
テキスト: View から model を直接変更しない).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.ui.grid_view.layout import GridMetrics, Rect

DRAG_THRESHOLD_PX = 6.0
"""Pointer travel before a press on a header becomes a reorder drag.

Without it every click on a header would start (and immediately finish) a
zero-distance drag, and the click-to-select behaviour prompt3 shipped would
turn into a no-op ``ReorderLanes``."""


# -- intents ------------------------------------------------------------
@dataclass(frozen=True)
class ExtendSpanIntent:
    """"Widen this block to also cover these lanes" (R5)."""

    block_id: BlockId
    lanes: frozenset[LaneId]


@dataclass(frozen=True)
class ReorderLanesIntent:
    """"Lane display order is now this" (R10).

    Carries the full ``lane_id -> order`` mapping rather than a (from, to)
    pair because that is what ``ReorderLanes`` takes, and because a partial
    mapping would leave the untouched lanes' orders colliding with the
    moved one.
    """

    new_order: dict[LaneId, int]
    moved_lane: LaneId
    from_column: int
    to_column: int


@dataclass(frozen=True)
class MoveBlockIntent:
    """"Take this block out of where it is and put it *here*" (v3 p.3).

    ``to_row_position`` is a **display rank**, not a ``Row.index``: the
    gesture only ever sees the grid the way it is drawn (rows stacked top to
    bottom), and ``Grid.rows`` may carry sparse indices. Translating rank ->
    index is the View's job, exactly as it is for ``rowInsertRequested``.

    ``to_lanes`` is the block's **whole new span**, not a delta: 「移動」 is
    "the span is now this", and a delta would need a second field to say
    what left. Confirmed with the user: a drag moves the *whole* block with
    its width intact, never the single cell that was grabbed (that would be
    部分削除 + 新規挿入, which is R8's meaning and splits per INV-5).
    """

    block_id: BlockId
    to_row_position: int
    to_lanes: frozenset[LaneId]


def move_in_order(
    lane_order: Sequence[LaneId], from_column: int, to_column: int
) -> list[LaneId]:
    """``lane_order`` with the lane at ``from_column`` moved to ``to_column``."""
    lanes = list(lane_order)
    if not lanes:
        return lanes
    from_column = max(0, min(from_column, len(lanes) - 1))
    to_column = max(0, min(to_column, len(lanes) - 1))
    lane = lanes.pop(from_column)
    lanes.insert(to_column, lane)
    return lanes


# -- span resize (R5) ---------------------------------------------------
@dataclass
class SpanResizeGesture:
    """Edge drag of a Block: extend it over the adjacent columns.

    **Either** edge (``UImodify_v3.pdf`` p.2 「右だけでなく、左側もドラッグ
    ＆コピーできるようにする」): ``direction`` says which handle was grabbed,
    and the rule is symmetric —

    ==============  ==================  ==================
    grabbed handle  pointer moves out   pointer moves in
    ==============  ==================  ==================
    right (``+1``)  extend rightwards   back to its own right edge = cancel
    left (``-1``)   back to its own     extend leftwards
                    left edge = cancel
    ==============  ==================  ==================

    i.e. **outward extends, inward cancels, on both handles**. Extension
    only, in either direction: narrowing a span is R8's job (部分削除 →
    分割), which is a *destructive* edit routed through a context menu with
    an explicit "delete in this data / in all data" choice — silently
    dropping lanes by dragging inwards would bypass that choice. So the
    inward half of each handle's travel only walks the preview back to the
    edge the drag started from and, at the origin, cancels.

    ``limit_column`` is the furthest column the sweep may reach, inclusive.
    The View computes it (nearest column owned by another block in the same
    row — INV-2, nearest ``GroupLane`` bar — INV-3, or the end of the grid)
    because those are *its* facts; clamping here rather than raising keeps
    the gesture pure and matches p.2's 「感覚的に操作できる」 — the preview
    stops at the obstacle instead of the drop being refused.
    """

    metrics: GridMetrics
    block_id: BlockId | None = None
    lane_order: list[LaneId] = field(default_factory=list)
    span_columns: frozenset[int] = frozenset()
    anchor_column: int = 0
    target_column: int = 0
    direction: int = 1
    """``+1`` when the right handle was grabbed, ``-1`` for the left one."""

    limit_column: int | None = None
    """Furthest slot the sweep may reach, inclusive (``None`` = unbounded)."""

    clamped: bool = False
    """True once the pointer has gone past ``limit_column`` — the preview
    stopped short, and the View can say why."""

    @property
    def is_active(self) -> bool:
        return self.block_id is not None

    def start(
        self,
        *,
        block_id: BlockId,
        lane_order: Sequence[LaneId],
        span_columns: Sequence[int],
        anchor_column: int | None = None,
        last_column: int | None = None,
        direction: int = 1,
        limit_column: int | None = None,
    ) -> None:
        """Begin dragging the handle sitting at the outer edge of
        ``anchor_column`` (the run the user actually grabbed).

        ``last_column`` is the pre-prompt15 spelling of ``anchor_column``
        and still works: for a rightward drag the two are the same column,
        and every existing caller means the right edge.
        """
        if anchor_column is None:
            anchor_column = last_column
        if anchor_column is None:
            raise TypeError("start() needs anchor_column (or last_column)")
        self.block_id = block_id
        self.lane_order = list(lane_order)
        self.span_columns = frozenset(span_columns)
        self.direction = 1 if direction >= 0 else -1
        self.anchor_column = anchor_column
        self.target_column = anchor_column
        self.limit_column = limit_column
        self.clamped = False

    def update(self, scene_x: float) -> list[LaneId]:
        """Point the drag at ``scene_x``; returns the previewed new lanes."""
        if not self.is_active:
            return []
        column = self._column_at(scene_x)
        if self.direction > 0:
            column = max(self.anchor_column, column)
            if self.limit_column is not None and column > self.limit_column:
                column = self.limit_column
                self.clamped = True
        else:
            column = min(self.anchor_column, column)
            if self.limit_column is not None and column < self.limit_column:
                column = self.limit_column
                self.clamped = True
        self.target_column = column
        return self.preview_lanes()

    def swept_columns(self) -> tuple[int, int]:
        """The inclusive column range the drag has swept *past* the anchor.

        ``(low, high)`` with ``high < low`` when nothing has been swept yet,
        so ``range(low, high + 1)`` is empty — which is what both callers
        (``preview_lanes`` here, the preview rect in the View) want.
        """
        if self.direction > 0:
            return (self.anchor_column + 1, self.target_column)
        return (self.target_column, self.anchor_column - 1)

    def preview_lanes(self) -> list[LaneId]:
        """Lanes the release would add, **in display order** (left to right
        for either direction, so the caller never has to reverse anything),
        and never the ones the block already covers — re-adding those is not
        a change."""
        if not self.is_active:
            return []
        low, high = self.swept_columns()
        return [
            self.lane_order[column]
            for column in range(max(low, 0), high + 1)
            if column < len(self.lane_order) and column not in self.span_columns
        ]

    def finish(self) -> ExtendSpanIntent | None:
        """End the drag. ``None`` when nothing new would be covered.

        The direction is deliberately **not** on the intent: to
        ``ExtendSpan`` this is "also cover these lanes", and which edge the
        pointer came from carries no meaning there (nor for the undo).
        """
        block_id = self.block_id
        lanes = self.preview_lanes()
        self.cancel()
        if block_id is None or not lanes:
            return None
        return ExtendSpanIntent(block_id=block_id, lanes=frozenset(lanes))

    def cancel(self) -> None:
        self.block_id = None
        self.lane_order = []
        self.span_columns = frozenset()
        self.anchor_column = 0
        self.target_column = 0
        self.direction = 1
        self.limit_column = None
        self.clamped = False

    def _column_at(self, scene_x: float) -> int:
        """Nearest **slot** to ``scene_x``, gaps included.

        ``GridMetrics.column_at`` returns ``None`` in the gutter and in the
        gaps between slots — right for a click, wrong for a drag, where
        the pointer crossing a 4 px gap must not make the preview flicker
        back. So this clamps instead of rejecting.

        ``lane_order`` is slot-indexed (prompt19), so the number this
        returns indexes it directly, exactly as it did when a slot and a
        column were the same thing.
        """
        n_lanes = len(self.lane_order)
        if n_lanes == 0:
            return 0
        offset = scene_x - self.metrics.content_left
        if offset < 0:
            return 0
        return min(int(offset // self.metrics.lane_pitch), n_lanes - 1)



# -- block move (v3 p.3) ------------------------------------------------
@dataclass
class BlockMoveGesture:
    """Inner drag of a Block: slide the whole box to another cell.

    v3 p.3 「波形処理ブロックの内部をクリックした状態でそのブロックは
    『選択』状態となり、『移動』のためのスタンバイとなる」 — hence the
    ``armed`` pattern borrowed from :class:`LaneDragGesture`: below
    ``DRAG_THRESHOLD_PX`` the press is still the plain click that selects
    (R8 部分選択 → 調整モード), and only past it does the block start
    moving. Unlike ``LaneDragGesture`` this watches **x and y both**: p.3's
    red arrow runs from ``row 0`` to ``row 1``, and changing rows is the
    whole point — ``Row.index`` の大小 = op 実行順, so moving a block down a
    row is how 「設置場所ミス」 gets fixed.

    Two things keep it pure:

    * the **grab offset** (``grab_column - first_column``) is arithmetic on
      column indices, so 「掴んだセルがポインタの下に居続ける」 needs no
      item geometry;
    * ``allowed_cells`` — a frozen set of ``(row_position, column)`` the
      block may legally land on — is handed in once by the View. INV-2
      collisions, ``GroupLane`` bars, the grid's edges and 「別の Grid」 are
      all *Document* facts, and a callback into the Document would break the
      one rule these state machines have. It is safe to freeze at drag start
      because the Document cannot change mid-drag (prompt16 タスク3).

    When the shape the pointer implies is not entirely inside
    ``allowed_cells`` the target becomes **``None``** rather than sticking
    to the last legal spot: 確認事項(2) says an unacceptable position must
    not light up *and* must do nothing on release, and a target that lags
    behind the pointer would drop the block somewhere the pointer is not.
    """

    metrics: GridMetrics
    block_id: BlockId | None = None
    lane_order: list[LaneId] = field(default_factory=list)
    column_offsets: tuple[int, ...] = ()
    """Each covered column relative to the block's leftmost one.

    ``(0, 1, 2)`` for a 3-wide contiguous span, ``(0, 2)`` for one with a
    hole in it — the shape travels with the block, which is what 「幅(列数)
    を保ったまま動く」 means for a span ``ExtendSpan`` left non-contiguous.
    """

    row_count: int = 0
    allowed_cells: frozenset[tuple[int, int]] = frozenset()
    y_offset: float = 0.0
    """Scene y の原点。展開したグループの中の Grid は ``_build_grid`` に
    ``y_offset > 0`` で描かれる (prompt12)。``metrics`` は 1 つの Grid を
    原点から描いた座標しか知らないので、``_row_at`` はここを引いてから
    行を数える —— 引かないと子 Grid のドラッグが root の行ランクに化ける。
    """

    from_row_position: int = 0
    from_first_column: int = 0
    grab_offset: int = 0
    press_x: float = 0.0
    press_y: float = 0.0
    armed: bool = False
    """True once the pointer has travelled past ``DRAG_THRESHOLD_PX``; until
    then the press is still the click that selects."""

    target: tuple[int, int] | None = None
    """``(row_position, first_column)`` of the drop, or ``None`` when the
    pointer is somewhere the block cannot land."""

    @property
    def is_active(self) -> bool:
        return self.block_id is not None

    def start(
        self,
        *,
        block_id: BlockId,
        lane_order: Sequence[LaneId],
        span_columns: Sequence[int],
        row_position: int,
        scene_x: float,
        scene_y: float,
        grab_column: int,
        allowed_cells: frozenset[tuple[int, int]] = frozenset(),
        row_count: int = 0,
        y_offset: float = 0.0,
    ) -> None:
        """Press inside a block. Not a move yet — see ``armed``."""
        columns = sorted(set(int(column) for column in span_columns))
        if not columns:
            raise ValueError("start() needs at least one span column")
        first = columns[0]
        self.block_id = block_id
        self.lane_order = list(lane_order)
        self.column_offsets = tuple(column - first for column in columns)
        self.from_row_position = int(row_position)
        self.from_first_column = first
        # 掴んだ列が span の外(非連続 span の穴)なら、いちばん近い自分の列に
        # 寄せる。ポインタの下に「掴んだセル」が無いまま offset を作ると、
        # 箱がポインタから離れて動いてしまう。
        grab = min(columns, key=lambda column: abs(column - int(grab_column)))
        self.grab_offset = grab - first
        self.allowed_cells = frozenset(allowed_cells)
        self.row_count = int(row_count)
        self.y_offset = float(y_offset)
        self.press_x = scene_x
        self.press_y = scene_y
        self.armed = False
        self.target = None

    def update(self, scene_x: float, scene_y: float) -> tuple[int, int] | None:
        """Point the drag at ``(scene_x, scene_y)``; returns the drop spot."""
        if not self.is_active:
            return None
        if not self.armed and self._travel(scene_x, scene_y) >= DRAG_THRESHOLD_PX:
            self.armed = True
        if not self.armed:
            return None
        first_column = self._column_at(scene_x) - self.grab_offset
        row_position = self._row_at(scene_y)
        self.target = (
            (row_position, first_column)
            if self._fits(row_position, first_column)
            else None
        )
        return self.target

    def target_columns(self) -> list[int]:
        """Drawn columns the drop would cover, or ``[]`` when there is none."""
        if self.target is None:
            return []
        _row_position, first_column = self.target
        return [first_column + offset for offset in self.column_offsets]

    def target_lanes(self) -> list[LaneId]:
        """Those columns as lane ids, in display order."""
        return [
            self.lane_order[column]
            for column in self.target_columns()
            if 0 <= column < len(self.lane_order)
        ]

    def finish(self) -> MoveBlockIntent | None:
        """End the drag. ``None`` for a plain click, an illegal spot, or a
        drop back where the block already was (nothing to undo)."""
        block_id = self.block_id
        armed = self.armed
        target = self.target
        lanes = self.target_lanes()
        moved = target is not None and target != (
            self.from_row_position,
            self.from_first_column,
        )
        self.cancel()
        if block_id is None or not armed or not moved or not lanes:
            return None
        assert target is not None
        return MoveBlockIntent(
            block_id=block_id,
            to_row_position=target[0],
            to_lanes=frozenset(lanes),
        )

    def cancel(self) -> None:
        self.block_id = None
        self.lane_order = []
        self.column_offsets = ()
        self.row_count = 0
        self.allowed_cells = frozenset()
        self.y_offset = 0.0
        self.from_row_position = 0
        self.from_first_column = 0
        self.grab_offset = 0
        self.press_x = 0.0
        self.press_y = 0.0
        self.armed = False
        self.target = None

    def _fits(self, row_position: int, first_column: int) -> bool:
        """Every column the block would cover is offered by the View."""
        return all(
            (row_position, first_column + offset) in self.allowed_cells
            for offset in self.column_offsets
        )

    def _travel(self, scene_x: float, scene_y: float) -> float:
        return max(abs(scene_x - self.press_x), abs(scene_y - self.press_y))

    def _column_at(self, scene_x: float) -> int:
        """Nearest **slot** to ``scene_x``, gaps and gutter clamped.

        Same clamping as its two siblings, and for the same reason: mid-drag
        the pointer crossing a 4 px inter-slot gap must not make the drop
        target blink out. ``lane_order`` is slot-indexed (prompt19).
        """
        n_columns = len(self.lane_order)
        if n_columns == 0:
            return 0
        offset = scene_x - self.metrics.content_left
        if offset < 0:
            return 0
        return min(int(offset // self.metrics.lane_pitch), n_columns - 1)

    def _row_at(self, scene_y: float) -> int:
        """Display rank under ``scene_y``, clamped into the drawn rows.

        The row gaps clamp *down* to the row above rather than reading as
        "between rows": prompt13 gave the gap its own meaning (空 row を
        挿入), and a move that silently created a row would be a second,
        undocumented way to do that. Below the last row it pins to the last
        one.

        ``y_offset`` makes the count relative to **this** grid's first row
        band. prompt12 まではここが常に root 原点だったので、展開した
        グループの上をドラッグすると root の最終行に張り付いていた。
        """
        if self.row_count <= 0:
            return 0
        pitch = self.metrics.row_height + self.metrics.row_gap
        offset = scene_y - (self.metrics.row_y(0) + self.y_offset)
        if offset < 0:
            return 0
        return min(int(offset // pitch), self.row_count - 1)


# -- lane reorder (R10) -------------------------------------------------
@dataclass
class LaneDragGesture:
    """Header drag: move one data column to another display position.

    Counts in **data columns** — its result is a ``lane_id -> order`` map,
    and a ``GroupLane`` bar is not something a header drag reorders — while
    the pointer moves over **slots** (prompt19, v4 p.3: a folded group is as
    wide as the columns it swallowed). ``slots`` bridges the two: entry *i*
    is the slot ``lane_order[i]`` is drawn at. It is plain data handed in by
    the View, exactly like ``BlockMoveGesture.allowed_cells``, so this stays
    a pure state machine with no idea that groups exist.
    """

    metrics: GridMetrics
    lane_id: LaneId | None = None
    lane_order: list[LaneId] = field(default_factory=list)
    slots: list[int] = field(default_factory=list)
    """Where each entry of ``lane_order`` is drawn. Empty = one slot each,
    which is what every grid without a group looks like."""

    from_column: int = 0
    target_column: int = 0
    press_x: float = 0.0
    armed: bool = False
    """True once the pointer has travelled past ``DRAG_THRESHOLD_PX``; until
    then the press is still just a click."""

    @property
    def is_active(self) -> bool:
        return self.lane_id is not None

    def start(
        self,
        *,
        lane_id: LaneId,
        lane_order: Sequence[LaneId],
        scene_x: float,
        slots: Sequence[int] | None = None,
    ) -> None:
        self.lane_id = lane_id
        self.lane_order = list(lane_order)
        self.slots = (
            list(slots) if slots is not None else list(range(len(self.lane_order)))
        )
        self.from_column = self.lane_order.index(lane_id)
        self.target_column = self.from_column
        self.press_x = scene_x
        self.armed = False

    def update(self, scene_x: float) -> int:
        """Point the drag at ``scene_x``; returns the drop column."""
        if not self.is_active:
            return 0
        if not self.armed and abs(scene_x - self.press_x) >= DRAG_THRESHOLD_PX:
            self.armed = True
        if self.armed:
            self.target_column = self._drop_column(scene_x)
        return self.target_column

    def finish(self) -> ReorderLanesIntent | None:
        """End the drag. ``None`` for a plain click or a drop in place."""
        lane_id = self.lane_id
        armed = self.armed
        from_column = self.from_column
        to_column = self.target_column
        lane_order = list(self.lane_order)
        self.cancel()
        if lane_id is None or not armed or to_column == from_column:
            return None
        moved = move_in_order(lane_order, from_column, to_column)
        return ReorderLanesIntent(
            new_order={lid: index for index, lid in enumerate(moved)},
            moved_lane=lane_id,
            from_column=from_column,
            to_column=to_column,
        )

    def cancel(self) -> None:
        self.lane_id = None
        self.lane_order = []
        self.slots = []
        self.from_column = 0
        self.target_column = 0
        self.press_x = 0.0
        self.armed = False

    def _drop_column(self, scene_x: float) -> int:
        """Data column the pointer is currently over.

        Clamped rather than ``None``-in-the-gaps like
        ``GridMetrics.column_at``: mid-drag the pointer crossing a 4 px
        inter-slot gap must not drop the indicator, and dragging out past
        either end must pin to the first/last column instead of aborting.

        The division answers a **slot**; the last column starting at or
        before it is the one the pointer is over. Anywhere on a group bar
        that is the column to the group's left, which is the honest answer:
        「その手前に落とす」 — a group's own slots are not a drop position
        for a data column, and clamping *forward* would make dragging onto a
        wide bar jump the lane past it (prompt19).
        """
        n_lanes = len(self.lane_order)
        if n_lanes == 0:
            return 0
        offset = scene_x - self.metrics.content_left
        if offset < 0:
            return 0
        slot = int(offset // self.metrics.lane_pitch)
        column = 0
        for index, lane_slot in enumerate(self.slots[:n_lanes]):
            if lane_slot <= slot:
                column = index
        return column


# -- rubber band selection (UImodify_v2.pdf p.2-3) ----------------------
BAND_THRESHOLD_PX = 4.0
"""Pointer travel before a press on empty space becomes a band drag.

Below it the press is 「ただのクリック」 and keeps the pre-prompt11
behaviour — an empty click clears the selection (prompt11.md タスク2). The
threshold is smaller than ``DRAG_THRESHOLD_PX`` because there is nothing to
protect here: a header press that does not travel is a *click that selects*,
whereas an empty-space press that does not travel is a click that clears,
and clearing twice costs nothing."""


@dataclass
class RubberBandGesture:
    """Drag across empty grid space: sweep a rectangle over data columns.

    Pure like its two siblings — it takes scene coordinates and returns a
    rectangle, and knows nothing about lanes, items or the Document. Which
    columns a rectangle catches is the View's question (it needs the metrics
    *and* the grid the band was drawn in), and answering it here would drag
    the whole column layout into what is otherwise four floats.
    """

    origin_x: float = 0.0
    origin_y: float = 0.0
    current_x: float = 0.0
    current_y: float = 0.0
    active: bool = False
    armed: bool = False
    """True once the pointer has travelled past ``BAND_THRESHOLD_PX``; until
    then the press is still just a click on empty space."""

    @property
    def is_active(self) -> bool:
        return self.active

    def start(self, scene_x: float, scene_y: float) -> None:
        self.origin_x = self.current_x = scene_x
        self.origin_y = self.current_y = scene_y
        self.active = True
        self.armed = False

    def update(self, scene_x: float, scene_y: float) -> Rect:
        """Point the drag at ``(scene_x, scene_y)``; returns the band rect."""
        if not self.active:
            return (0.0, 0.0, 0.0, 0.0)
        self.current_x = scene_x
        self.current_y = scene_y
        if not self.armed and self._travel() >= BAND_THRESHOLD_PX:
            self.armed = True
        return self.rect()

    def rect(self) -> Rect:
        """The band, normalised — dragging up-left is the same rectangle as
        dragging down-right (``UImodify_v2.pdf`` p.2 draws it right-to-left,
        top-to-bottom)."""
        left = min(self.origin_x, self.current_x)
        top = min(self.origin_y, self.current_y)
        return (
            left,
            top,
            abs(self.current_x - self.origin_x),
            abs(self.current_y - self.origin_y),
        )

    def finish(self) -> Rect | None:
        """End the drag. ``None`` for a press that never passed the
        threshold — the caller treats that as a plain click."""
        armed = self.armed
        rect = self.rect()
        self.cancel()
        return rect if armed else None

    def cancel(self) -> None:
        self.origin_x = self.origin_y = 0.0
        self.current_x = self.current_y = 0.0
        self.active = False
        self.armed = False

    def _travel(self) -> float:
        return max(
            abs(self.current_x - self.origin_x), abs(self.current_y - self.origin_y)
        )


# -- tool palette drop (T4, UImodify_v12.pdf p.4-6) ----------------------
@dataclass(frozen=True)
class ToolDropTarget:
    """Where a dragged ``Tools`` palette block would land.

    Pure data, no Qt: plan33 §4.5.2/§4.5.3 keeps the drop-resolution rule a
    plain function of ``GridMetrics`` + scene coordinates, same as every
    other gesture in this module.
    """

    kind: str
    """``"row"`` (inside an existing row band) or ``"gap"`` (between rows,
    or ``n_rows == 0``: no row exists yet)."""

    row_position: int
    """Display rank. For ``"gap"`` this is "insert a new row just before
    this rank" (the same convention ``InsertRow`` and ``row_gap_at`` use)."""

    slot: int


def resolve_tool_drop(
    metrics: GridMetrics,
    scene_x: float,
    scene_y: float,
    n_rows: int,
    n_slots: int,
) -> ToolDropTarget | None:
    """Resolve a palette-block drop to a target, or ``None`` outside the
    valid area (v12 p.4 要件 P6/P7, p.5/p.6 要件 G2-G4).

    plan33 §10.2 の規則そのもの:

    1. ``drop_area_rect`` の外 -> ``None``
    2. x が列に当たらない -> ``None``
    3. row が 0 本 -> 常に ``("gap", 0, slot)``
    4. 行間 (``row_gap_at``) -> ``("gap", position, slot)``
    5. 行帯の中 -> ``("row", i, slot)``
    6. どれにも当たらない -> ``None``
    """
    left, top, width, height = metrics.drop_area_rect(n_rows, n_slots)
    if not (left <= scene_x < left + width and top <= scene_y < top + height):
        return None
    slot = metrics.column_at(scene_x, n_slots)
    if slot is None:
        return None
    if n_rows == 0:
        return ToolDropTarget("gap", 0, slot)
    gap_position = metrics.row_gap_at(scene_y, n_rows)
    if gap_position is not None:
        return ToolDropTarget("gap", gap_position, slot)
    for position in range(n_rows):
        row_top = metrics.row_y(position)
        if row_top <= scene_y < row_top + metrics.row_height:
            return ToolDropTarget("row", position, slot)
    return None


# -- group tool palette drop (T2, plan45 §4.7 D3/D4) ---------------------
@dataclass(frozen=True)
class GroupDropZone:
    """1 つのグループが受けられるドロップ領域(すべてシーン絶対座標)。

    ``GridStackView._build_group_body`` が描画のついでに 1 グループ 1 個作る、
    ``Grid`` から毎回導出できる派生データ(plan45 §6.1)。真実の座ではない。
    """

    group_lane_id: str
    bar_rect: Rect
    """グループのバー。解析が 0 個でも必ず落とせる場所を確保する(D3)。"""
    stack_rect: Rect
    """解析スタック帯。解析 0 個なら高さ 0.0。"""
    boundaries: tuple[float, ...]
    """挿入境界の絶対 y。``len == len(block_rects) + 1``。"""
    block_rects: tuple[Rect, ...]
    """各解析ブロックの矩形。``len`` は解析数と同じ。"""


@dataclass(frozen=True)
class GroupToolDropTarget:
    group_lane_id: str
    index: int
    """0 <= index <= 解析数。バーへのドロップは末尾追加(= 解析数)。"""


def resolve_group_tool_drop(
    zones: Sequence[GroupDropZone], scene_x: float, scene_y: float
) -> GroupToolDropTarget | None:
    """plan45 §4.7 D3 の規則:

    1. ``bar_rect`` の中 -> 末尾に追加(``index = len(boundaries) - 1``)
    2. ``stack_rect`` の中 -> 鉛直中心が ``scene_y`` より上にある
       ``block_rects`` の個数
    3. どの矩形にも入らない -> ``None``

    ゾーン同士は幾何的に重ならない(plan45 §4.5)ので、最初に当たったものを
    返す。
    """
    for zone in zones:
        bar_x, bar_y, bar_w, bar_h = zone.bar_rect
        if bar_x <= scene_x < bar_x + bar_w and bar_y <= scene_y < bar_y + bar_h:
            return GroupToolDropTarget(zone.group_lane_id, len(zone.boundaries) - 1)
        stack_x, stack_y, stack_w, stack_h = zone.stack_rect
        if (
            stack_x <= scene_x < stack_x + stack_w
            and stack_y <= scene_y < stack_y + stack_h
        ):
            index = 0
            for rect in zone.block_rects:
                _rx, ry, _rw, rh = rect
                center_y = ry + rh / 2.0
                if center_y < scene_y:
                    index += 1
            return GroupToolDropTarget(zone.group_lane_id, index)
    return None


def group_drop_ghost_rect(
    zone: GroupDropZone, index: int, height: float
) -> Rect:
    """暗示ブロックの矩形。x と幅は ``stack_rect`` と同じ(v4 p.3 の
    「group と group 解析ブロックの横幅は合わせる」)、y は
    ``boundaries[index]``。"""
    x, _y, width, _height = zone.stack_rect
    return (x, zone.boundaries[index], width, height)
