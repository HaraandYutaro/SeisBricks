"""Grid geometry (prompt3.md タスク2 "座標レイアウト計算").

Pure arithmetic, no Qt import: the coordinate rules are the part of the
custom grid most worth testing, and they should be testable without a
QApplication. Proportions are taken from ``ui_compsition.pdf`` page 1,
where (in the PDF's 960×540 page) a lane cell is 133.2 wide with a 1.9 gap,
the header band is 32.9 tall and block rows are ~32 tall on a ~35 pitch.

Row *position* vs ``Row.index``: ``Grid.rows`` may carry sparse, arbitrary
indices, so the view lays rows out by their rank in ascending index order.
That keeps the drawing stable when a row index is skipped.

**Slots** (prompt19, ``UImodify_v4.pdf`` p.3). Horizontal position is counted
in *slots*, not in displayed columns: a ``Lane`` is one slot, a ``GroupLane``
is as many slots as the columns it swallowed. ``lane_pitch`` stays the same
for every slot, so a folded group is drawn exactly as wide as the columns it
replaced — v4 p.3 「group と group 解析ブロックの横幅は合わせる。」 and its
修正案 1 「Group 化したときに、group の横幅を小さくしない」 — and every
``int(offset // lane_pitch)`` in :mod:`ui.grid_view.gestures` keeps working,
answering with a slot number that the View turns into a column.

Slot number != position in ``Grid.columns()``: use :func:`slot_spans` to get
both at once, never ``enumerate(columns)``.

The 「ブロック UI のグリッドの横幅を拡大 / 縮小」 v4 p.3 defers to later is
out of scope here, but the slot rule is orthogonal to it: scaling
``lane_width`` (and with it ``lane_pitch``) by one factor zooms the whole
grid without any slot arithmetic changing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.seisbricks.core.model.ids import LaneId

Rect = tuple[float, float, float, float]


def column_slots(column: object) -> int:
    """How many slots one displayed column occupies.

    A plain ``Lane`` is 1. A ``GroupLane`` is the width of what it folded —
    the slots of its child grid's own columns — which is 修正案 1 stated as
    arithmetic: folding N columns into a bar takes N slots, so the bar keeps
    the width those columns had and 展開しても畳んでも幅が変わらない.

    Duck-typed on ``child`` rather than importing ``GroupLane``: this module
    is pure geometry (no Qt, no model imports), and "a column that contains
    a grid is as wide as that grid" is the whole rule. The recursion also
    keeps a group *inside* a group honest, should one ever be foldable.
    """
    child = getattr(column, "child", None)
    if child is None:
        return 1
    return max(sum(column_slots(inner) for inner in child.columns()), 1)


def slot_spans(columns: Sequence[object]) -> list[tuple[object, int, int]]:
    """``(column, first_slot, n_slots)`` for each column, left to right.

    The replacement for ``enumerate(columns)``: with groups on screen the
    position of a column in the list is no longer the position it is drawn
    at, and every x in this module is measured in slots.
    """
    spans: list[tuple[object, int, int]] = []
    slot = 0
    for column in columns:
        count = column_slots(column)
        spans.append((column, slot, count))
        slot += count
    return spans


def total_slots(columns: Sequence[object]) -> int:
    """Width of a whole grid in slots (``len(columns)`` before groups)."""
    return sum(column_slots(column) for column in columns)


@dataclass(frozen=True)
class GridMetrics:
    """Scene-coordinate sizes for :mod:`ui.grid_view`."""

    lane_width: float = 168.0
    lane_gap: float = 4.0
    index_row_height: float = 22.0
    header_height: float = 46.0
    row_height: float = 44.0
    row_gap: float = 14.0
    """Vertical gap between two row bands — and a **click target**
    (prompt13, v3 p.1 「row と row との間には隙間を開け、row の間の領域を
    クリックすると空の row が挿入されるようにする」).

    Widened from 6.0: at 6px the band is not something a pointer can be
    aimed at. Kept under ``row_height / 3`` so the grid still reads as rows
    with gaps rather than gaps with rows (``ui_compsition.pdf`` の比率).
    ``output_rule_gap`` tracks this value — see there.
    """

    row_plus_size: float = 14.0
    """Side of the gutter ``[+]`` hit box (v3 p.1 ①).

    Clamped to ``row_gap`` by ``row_plus_rect`` so the button can never
    spill into the row bands either side of the gap it belongs to.
    """

    margin_left: float = 12.0
    margin_top: float = 8.0
    margin_right: float = 24.0
    margin_bottom: float = 24.0
    gutter_width: float = 92.0
    """Left caption column carrying the "Data index" label (PDF 1 枚目)."""

    gutter_text_inset: float = 10.0
    """Right inset of the gutter's ``row N`` label — and of the ``[+]``
    above it, so the two line up in one column (prompt13, v3 p.1)."""

    # -- groups (prompt6, p.47-49/55) ----------------------------------
    group_frame_pad: float = 10.0
    """Inset of an expanded group's child grid inside its frame (p.49)."""

    group_frame_header: float = 20.0
    """Room for the frame's "Group1" caption above the child grid."""

    group_gap: float = 10.0
    """Vertical gap between a group bar and the panel it opens."""

    analysis_row_height: float = 30.0
    """One Stage row inside an expanded AnalysisBlock (p.55)."""

    analysis_row_gap: float = 4.0

    analysis_title_height: float = 26.0
    """The AnalysisBlock's own title strip, which carries ``Run``."""

    analysis_preview_height: float = 140.0
    """解析ブロックの直下に出す結果プレビューの高さ (prompt21, v5 p.2)。

    固定。中身 (断面の縦横比) に合わせて伸ばすと、Run のたびにグリッドの
    高さが違う量だけ動く —— v4 p.3 の「いちいち横幅が変化したらチャカ
    チャカやかましい」は縦にもそのまま当てはまる。``output_row_height``
    (76) の約 1.8 倍で、pcolormesh の絵に軸 2 本ぶんの余白が要らない
    (サムネイルなので軸は描かない) ぶんを見込んだ値。
    """

    analysis_min_width: float = 120.0
    """Floor for an AnalysisBlock's width, before its text is measured.

    Replaces ``analysis_indent`` (「grid の左端からどれだけ内側か」), which
    v4 p.3 overturns: the dotted lines there run down **both** edges of the
    ``Group1`` bar to both edges of the ``Cmp Gathering`` block, so an
    analysis block is flush with its group, not inset from it. What is left
    of the old number's job is this floor, for a group narrow enough that
    even the measured text width would not be sane.
    """

    # -- output row (prompt8, UImodify_v1.pdf p.3) ----------------------
    output_rule_gap: float = 14.0
    """Gap between the last row band and the black rule under it.

    Deliberately equal to ``row_gap``: the *trailing* row gap (the one after
    the last row, where the last ``[+]`` sits — v3 p.1 draws it between the
    last row and the ``output`` rule) is a gap like any other, and giving it
    a different height would make the ``[+]`` column stop being evenly
    spaced exactly where the mock shows it evenly spaced. Change one and
    change the other.
    """

    output_rule_width: float = 2.0
    """Thickness of that rule."""

    output_row_gap: float = 10.0
    """Gap between the rule and the top of the output row."""

    output_row_height: float = 76.0
    """One preview thumbnail's height.

    p.3 draws the thumbnail taller than a row (measured ~1.9x there); this
    is 1.7x, inside the "1.5〜2 倍" the mock allows, and the one number to
    change if the ratio should track the mock exactly.
    """

    @property
    def lane_pitch(self) -> float:
        return self.lane_width + self.lane_gap

    @property
    def content_left(self) -> float:
        return self.margin_left + self.gutter_width

    def lane_x(self, slot: int) -> float:
        """Left edge of **slot** ``slot`` (0-based).

        prompt19: the argument is a slot, not a position in
        ``Grid.columns()`` — they differ as soon as a ``GroupLane`` is on
        screen. The arithmetic is unchanged, which is the point of the slot
        rule: ``lane_pitch`` is constant, so every ``// lane_pitch`` in the
        gestures still inverts this exactly.
        """
        return self.content_left + slot * self.lane_pitch

    def slot_x(self, slot: int) -> float:
        """Alias of :meth:`lane_x`, for callers that think in slots."""
        return self.lane_x(slot)

    def slot_width(self, n_slots: int) -> float:
        """Width of ``n_slots`` adjacent slots drawn as **one** box.

        The inner gaps are swallowed (they are inside the box), only the
        trailing one is not — which is why a 5-slot group bar is exactly as
        wide as the 5 columns it folded, gaps and all.
        """
        return max(n_slots, 1) * self.lane_pitch - self.lane_gap

    def column_rect(
        self, first_slot: int, n_slots: int, top: float, height: float
    ) -> Rect:
        """The box one displayed column occupies, whatever its slot width."""
        return (self.slot_x(first_slot), top, self.slot_width(n_slots), height)

    @property
    def index_row_y(self) -> float:
        return self.margin_top

    @property
    def header_y(self) -> float:
        return self.margin_top + self.index_row_height

    def row_y(self, position: int) -> float:
        """Top edge of the ``position``-th row band (0-based rank)."""
        return (
            self.header_y
            + self.header_height
            + self.row_gap
            + position * (self.row_height + self.row_gap)
        )

    def index_cell_rect(self, slot: int) -> Rect:
        """A data column's index cell. Always one slot wide (only a
        ``GroupLane`` takes more than one, and it has no Data index)."""
        return (
            self.lane_x(slot),
            self.index_row_y,
            self.lane_width,
            self.index_row_height,
        )

    def header_rect(self, slot: int, n_slots: int = 1) -> Rect:
        """The header box starting at ``slot``.

        ``n_slots > 1`` is the folded group bar (v4 p.3 修正案 1): it keeps
        the width of the columns it swallowed instead of shrinking to one.
        """
        return self.column_rect(slot, n_slots, self.header_y, self.header_height)

    def span_rect(self, first_slot: int, last_slot: int, position: int) -> Rect:
        """Box covering **slots** ``first..last`` inclusive on a row.

        A block only ever covers data columns, and those are one slot each,
        so a run of adjacent lanes is still a run of adjacent slots. Two
        lanes with a group between them are *not* adjacent — their slots are
        as far apart as the group is wide — and are drawn as two runs, which
        is what they already were.
        """
        if last_slot < first_slot:
            raise ValueError(
                f"last_slot ({last_slot}) must be >= first_slot ({first_slot})"
            )
        return self.column_rect(
            first_slot,
            last_slot - first_slot + 1,
            self.row_y(position),
            self.row_height,
        )

    def row_band_rect(self, position: int, n_slots: int) -> Rect:
        """Full-width band behind one row, gutter included (``RowGuide``).

        ``n_slots`` is the grid's width in slots (``total_slots(columns)``),
        so a row band stays as wide as the header row above it when a group
        is folded — the fold does not narrow the grid (v4 p.3 修正案 1).
        """
        width = self.gutter_width + self.slot_width(n_slots)
        return (self.margin_left, self.row_y(position), width, self.row_height)

    # -- row gaps and the gutter [+] (prompt13, v3 p.1 ①) ---------------
    def row_gap_rect(self, position: int, n_slots: int) -> Rect:
        """The gap band **immediately before** display rank ``position``.

        ``position == 0`` is the gap between the header and the first row;
        ``position == n_rows`` is the trailing gap under the last row. So a
        grid with ``n`` rows has ``n + 1`` of them — which is exactly the
        number of places an empty row can be inserted, and the number of
        ``[+]`` buttons v3 p.1 stacks in the gutter.

        Full band width, gutter included, like ``row_band_rect``: the click
        target and the ``[+]`` have to live in the same strip or they would
        mean two different things. ``n_slots`` is the grid width in slots,
        as it is there.
        """
        width = self.gutter_width + self.slot_width(n_slots)
        return (
            self.margin_left,
            self.row_y(position) - self.row_gap,
            width,
            self.row_gap,
        )

    def row_gap_at(self, scene_y: float, n_rows: int) -> int | None:
        """Which gap ``scene_y`` falls in, or ``None`` inside a row/elsewhere."""
        for position in range(n_rows + 1):
            top = self.row_y(position) - self.row_gap
            if top <= scene_y < top + self.row_gap:
                return position
        return None

    def row_plus_rect(self, position: int) -> Rect:
        """The gutter ``[+]`` for the gap before display rank ``position``.

        Right-aligned to the same inset ``RowGuide`` right-aligns its
        ``row N`` label to, so the ``+``s and the row labels form one
        vertical column (v3 p.1 draws them that way — without the labels the
        ``+`` positions would not say *which* gap they open).
        """
        size = min(self.row_plus_size, self.row_gap)
        gap_top = self.row_y(position) - self.row_gap
        right = self.margin_left + self.gutter_width - self.gutter_text_inset
        return (
            right - size,
            gap_top + (self.row_gap - size) / 2.0,
            size,
            size,
        )

    def content_size(self, n_slots: int, n_rows: int) -> tuple[float, float]:
        """Scene size for a grid ``n_slots`` wide and ``n_rows`` tall."""
        width = self.content_left + self.slot_width(n_slots) + self.margin_right
        bottom = (
            self.row_y(max(n_rows - 1, 0)) + self.row_height
            if n_rows
            else self.header_y + self.header_height
        )
        return width, bottom + self.margin_bottom

    # -- output row (prompt8) ------------------------------------------
    def output_rule_y(self, n_rows: int) -> float:
        """Top edge of the black rule drawn under the last row.

        Everything about the output row is derived from ``n_rows`` rather
        than cached, which is what makes "row が増えたら output 行も下がる"
        (p.3) automatic: one more row moves this down by exactly one row
        pitch, including the 0 -> 1 step.
        """
        bottom = (
            self.row_y(n_rows - 1) + self.row_height
            if n_rows
            else self.header_y + self.header_height
        )
        return bottom + self.output_rule_gap

    def output_row_y(self, n_rows: int) -> float:
        """Top edge of the output row itself."""
        return self.output_rule_y(n_rows) + self.output_rule_width + self.output_row_gap

    def output_rule_rect(self, n_rows: int, n_slots: int) -> Rect:
        """The rule spans the same width as a row band (gutter included)."""
        width = self.gutter_width + self.slot_width(n_slots)
        return (
            self.margin_left,
            self.output_rule_y(n_rows),
            width,
            self.output_rule_width,
        )

    def output_caption_rect(self, n_rows: int) -> Rect:
        """The left gutter box carrying the "output" caption."""
        return (
            self.margin_left,
            self.output_row_y(n_rows),
            self.gutter_width,
            self.output_row_height,
        )

    def output_cell_rect(self, slot: int, n_rows: int) -> Rect:
        """One data column's thumbnail. Width is ``lane_width`` exactly (p.3:
        「プレビューアイコン幅は data の横幅に一致させる」).

        A ``GroupLane`` has no thumbnail, so its slots are simply left
        empty and the next data column keeps the x it would have had
        unfolded (prompt8.md タスク3 + prompt19).
        """
        return (
            self.lane_x(slot),
            self.output_row_y(n_rows),
            self.lane_width,
            self.output_row_height,
        )

    def output_bottom(self, n_rows: int) -> float:
        """Bottom edge of the output row.

        Deliberately *not* folded into ``content_size``: prompt3's tests
        pin what that returns, so the output row is added by the caller
        (``GridStackView._build_grid``) instead of changing its meaning.
        """
        return self.output_row_y(n_rows) + self.output_row_height

    # -- group geometry (prompt6) --------------------------------------
    def analysis_height(self, n_stages: int, expanded: bool) -> float:
        """Total height of an AnalysisBlock box (p.51 collapsed / p.55 open)."""
        if not expanded or n_stages <= 0:
            return self.analysis_title_height + 8.0
        rows = n_stages * self.analysis_row_height
        gaps = max(n_stages - 1, 0) * self.analysis_row_gap
        return self.analysis_title_height + rows + gaps + 10.0

    def analysis_rect(
        self,
        top: float,
        first_slot: int,
        n_slots: int,
        height: float,
        *,
        min_width: float = 0.0,
    ) -> Rect:
        """An analysis block, aligned to **its own group** (v4 p.3).

        Left edge, right edge and width all come from the group's slot span,
        which is exactly what p.3's two dotted verticals ask for: 「group と
        group 解析ブロックの横幅は合わせる。」 Before prompt19 this always
        started at ``content_left`` and spanned the grid, so a group that was
        not in column 0 left its analyses stranded at the far left.

        ``min_width`` is 修正案 2 taken only half way (確認事項(2)): when the
        group is too narrow for 「ブロック内の文字」 — the title plus the
        ``Run`` button — the **analysis block alone** grows past the group's
        right edge. The bar above it does not follow, because the user's own
        priority was 「いちいち group の横幅が変化したらチャカチャカやかま
        しい」: one block overhanging is quieter than a column that resizes
        whenever an analysis is added or renamed.
        """
        return (
            self.slot_x(first_slot),
            top,
            self.analysis_span_width(n_slots, min_width),
            height,
        )

    def analysis_span_width(self, n_slots: int, min_width: float = 0.0) -> float:
        """解析ブロックと、その直下のプレビューが**共有する**幅 (prompt21)。

        式が 1 本しかないことが 受け入れ条件 「プレビューの横幅が解析ブロック
        (= グループ)と揃っている」 そのものである。2 か所に書けば、``Run``
        ボタンの文字が 1 文字増えた日に片方だけ広がる。
        """
        return max(self.slot_width(n_slots), min_width, self.analysis_min_width)

    def analysis_preview_rect(
        self,
        top: float,
        first_slot: int,
        n_slots: int,
        *,
        min_width: float = 0.0,
    ) -> Rect:
        """解析ブロックの直下に出す結果プレビューの枠 (v5 p.2)。

        x と幅は :meth:`analysis_rect` と**同じ** —— 呼び手が同じ
        ``min_width`` を渡す限り、1 px も違わない。高さだけは固定
        (:attr:`analysis_preview_height`)。
        """
        return (
            self.slot_x(first_slot),
            top,
            self.analysis_span_width(n_slots, min_width),
            self.analysis_preview_height,
        )

    def stage_rect(self, block_rect: Rect, position: int) -> Rect:
        """One Stage row inside ``block_rect`` (0-based from the top)."""
        x, y, width, _height = block_rect
        top = (
            y
            + self.analysis_title_height
            + position * (self.analysis_row_height + self.analysis_row_gap)
        )
        return (x + 8.0, top, max(width - 16.0, 40.0), self.analysis_row_height)

    def drop_area_rect(self, n_rows: int, n_slots: int) -> Rect:
        """ツールブロックを落とせる矩形 (UImodify_v12.pdf p.4 の赤い点線枠)。

        上端 = 列ヘッダの下端 / 下端 = output 境界線の上端 /
        左端 = 最も左の波形ブロックの左端 / 右端 = 最も右の波形ブロックの右端。
        """
        top = self.header_y + self.header_height
        bottom = self.output_rule_y(n_rows)
        left = self.content_left
        right = self.content_left + self.slot_width(n_slots)
        return (left, top, right - left, bottom - top)

    def column_at(self, x: float, n_slots: int) -> int | None:
        """**Slot** under scene x, or ``None`` in a gap/gutter/past the end.

        Still a slot, not a column: which column owns a slot depends on the
        Grid, and this module never sees one. The View's ``GridScope`` turns
        the answer into a column (``column_at_slot``), which is also where
        「``GroupLane`` の上ではブロックを作れない」 is enforced.

        The 4 px inter-slot gap keeps answering ``None`` — that is the rule
        for a *click*; drags clamp instead, in the gestures.
        """
        if x < self.content_left:
            return None
        offset = x - self.content_left
        slot = int(offset // self.lane_pitch)
        if slot >= n_slots:
            return None
        if offset - slot * self.lane_pitch > self.lane_width:
            return None  # 列間の隙間
        return slot


def contiguous_runs(
    span: set[LaneId], lane_order: Sequence[LaneId]
) -> list[tuple[int, int]]:
    """Split ``span`` into ``(first, last)`` runs of *positions in
    ``lane_order``*.

    Positions, not slots: the caller supplies the order it wants counted.
    The group-aware renderer works in slots instead and has its own
    grouping one step later (``grid_stack_view._runs``) — two lanes with a
    ``GroupLane`` between them are adjacent in a lane order but not in slot
    space, and it is the slot answer that decides how many boxes are drawn.

    INV-5 guarantees a *shrunk* span is contiguous, but ``ExtendSpan`` can
    legitimately hand a block two non-adjacent lanes, so the drawing layer
    (INV-4 territory — reserved for exactly this kind of rule) renders one
    box per contiguous run rather than one box straddling the lanes in
    between, which would falsely claim to cover them.
    """
    positions = sorted(
        index for index, lane_id in enumerate(lane_order) if lane_id in span
    )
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
