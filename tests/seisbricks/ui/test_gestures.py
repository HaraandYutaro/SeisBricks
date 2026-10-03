"""Pure gesture state machines (prompt11.md テスト).

``RubberBandGesture`` gets its own module because it is the first gesture
with no Qt in it *and* no ``GridMetrics`` either — it is four floats and a
threshold, and the point of testing it here is that the state transitions
(armed / not armed / cancelled) can be checked without a QApplication, a
scene, or a Document.

prompt15 (``UImodify_v3.pdf`` p.2) adds ``SpanResizeGesture``'s **direction
and limit** cases here, and prompt16 (p.3) ``BlockMoveGesture``'s whole
state machine, for the same reason: which column a two-way sweep
lands on, and where a clamp stops it, is decided entirely inside the state
machine. Its original prompt4 tests stay in ``test_workflows.py``, next to
the wiring they guard; so do ``LaneDragGesture``'s.
"""

from __future__ import annotations

from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.ui.grid_view.gestures import (
    BAND_THRESHOLD_PX,
    DRAG_THRESHOLD_PX,
    BlockMoveGesture,
    ExtendSpanIntent,
    MoveBlockIntent,
    RubberBandGesture,
    SpanResizeGesture,
)
from src.seisbricks.ui.grid_view.layout import GridMetrics


def test_rubber_band_returns_a_normalised_rect_without_qt():
    gesture = RubberBandGesture()
    gesture.start(300.0, 200.0)

    # v2 p.2 は右上から左下へ引いている: 負の幅にはしない
    assert gesture.update(100.0, 260.0) == (100.0, 200.0, 200.0, 60.0)
    assert gesture.finish() == (100.0, 200.0, 200.0, 60.0)
    assert not gesture.is_active


def test_rubber_band_is_a_plain_click_below_the_threshold():
    gesture = RubberBandGesture()
    gesture.start(100.0, 100.0)
    gesture.update(100.0 + BAND_THRESHOLD_PX - 1.0, 100.0)

    assert gesture.armed is False
    assert gesture.finish() is None


def test_rubber_band_arms_at_the_threshold_in_either_direction():
    for dx, dy in ((BAND_THRESHOLD_PX, 0.0), (0.0, BAND_THRESHOLD_PX)):
        gesture = RubberBandGesture()
        gesture.start(50.0, 50.0)
        gesture.update(50.0 + dx, 50.0 + dy)
        assert gesture.armed is True, (dx, dy)


def test_rubber_band_stays_armed_after_coming_back_to_the_origin():
    """一度引いたあと始点へ戻しても「クリック」には戻らない。"""
    gesture = RubberBandGesture()
    gesture.start(10.0, 10.0)
    gesture.update(200.0, 200.0)
    gesture.update(10.0, 10.0)

    assert gesture.armed is True
    assert gesture.finish() == (10.0, 10.0, 0.0, 0.0)


def test_rubber_band_cancel_yields_nothing():
    gesture = RubberBandGesture()
    gesture.start(0.0, 0.0)
    gesture.update(400.0, 400.0)
    gesture.cancel()

    assert gesture.is_active is False
    assert gesture.armed is False
    assert gesture.finish() is None


def test_rubber_band_update_before_start_is_inert():
    gesture = RubberBandGesture()
    assert gesture.update(10.0, 10.0) == (0.0, 0.0, 0.0, 0.0)
    assert gesture.finish() is None


# ======================================================= SpanResizeGesture
# prompt15 (UImodify_v3.pdf p.2): ブロックの**左右どちらの端**でも掴んで
# 掃けるようになった。ここは QApplication も scene も Document も要らない
# 純テスト —— 向きのクランプと限界のクランプは状態機械の中だけの話。
_ORDER = [LaneId(x) for x in ("a", "b", "c", "d")]


def _span_gesture(*, span_columns, anchor_column, direction, limit_column=None):
    metrics = GridMetrics()
    gesture = SpanResizeGesture(metrics)
    gesture.start(
        block_id=BlockId("b1"),
        lane_order=_ORDER,
        span_columns=span_columns,
        anchor_column=anchor_column,
        direction=direction,
        limit_column=limit_column,
    )
    return metrics, gesture


def test_span_resize_leftwards_previews_in_display_order():
    """v3 p.2: 4 列目のブロックの左端を 1 列目まで引くと 3 列ぶん覆う。

    返る順は**表示順** (左→右)。左向きだからといって逆順にしない ——
    呼び出し側 (ステータス文言・プレビュー矩形) が並びを気にしなくて済む。
    """
    metrics, gesture = _span_gesture(span_columns=[3], anchor_column=3, direction=-1)
    assert gesture.preview_lanes() == []

    assert gesture.update(metrics.lane_x(0) + 10) == [
        LaneId("a"),
        LaneId("b"),
        LaneId("c"),
    ]


def test_span_resize_leftwards_cancels_when_the_pointer_goes_right():
    """左端を掴んで**内向き**(右)へ動かしても何も足さない。

    「外向きが伸張、内向きがキャンセル」の左側の半分。縮小は R8 だけ。
    """
    metrics, gesture = _span_gesture(
        span_columns=[2, 3], anchor_column=2, direction=-1
    )
    assert gesture.update(metrics.lane_x(3) + 10) == []
    assert gesture.finish() is None


def test_span_resize_rightwards_is_unchanged_by_the_left_handle():
    """右向きの既存の振る舞い (R5) が 1 つも変わっていないこと。"""
    metrics, gesture = _span_gesture(
        span_columns=[0, 1], anchor_column=1, direction=+1
    )
    assert gesture.update(metrics.lane_x(2) + 10) == [LaneId("c")]
    assert gesture.update(metrics.lane_x(3) + 10) == [LaneId("c"), LaneId("d")]
    # 内向き (左) はキャンセル: 右端でも規則は同じ
    assert gesture.update(metrics.lane_x(0) + 5) == []

    assert gesture.update(metrics.lane_x(3) + 10)
    intent = gesture.finish()
    assert intent == ExtendSpanIntent(
        block_id=BlockId("b1"), lanes=frozenset({LaneId("c"), LaneId("d")})
    )


def test_span_resize_stops_at_the_limit_column_in_either_direction():
    """掃ける限界を渡すと、掃きすぎてもその手前で止まる (INV-2 / GroupLane)。

    止まるのは正常動作なので例外も拒否も無い —— ``clamped`` が立つだけで、
    View はそれを見て「なぜ止まったか」を言う。
    """
    metrics, gesture = _span_gesture(
        span_columns=[3], anchor_column=3, direction=-1, limit_column=2
    )
    assert gesture.update(metrics.lane_x(0) + 10) == [LaneId("c")]
    assert gesture.clamped is True
    assert gesture.target_column == 2

    metrics, gesture = _span_gesture(
        span_columns=[0], anchor_column=0, direction=+1, limit_column=1
    )
    assert gesture.update(metrics.lane_x(3) + 10) == [LaneId("b")]
    assert gesture.clamped is True


def test_span_resize_does_not_re_add_columns_the_span_already_has():
    """非連続 span を左へ掃いても、既に持っている列は二重に足さない。"""
    metrics, gesture = _span_gesture(
        span_columns=[1, 3], anchor_column=3, direction=-1
    )
    assert gesture.update(metrics.lane_x(0) + 10) == [LaneId("a"), LaneId("c")]


def test_span_resize_finish_returns_one_intent_or_none():
    metrics, gesture = _span_gesture(span_columns=[2], anchor_column=2, direction=-1)
    gesture.update(metrics.lane_x(1) + 10)
    assert gesture.finish() == ExtendSpanIntent(
        block_id=BlockId("b1"), lanes=frozenset({LaneId("b")})
    )
    # finish() は 1 回きり: 2 度目は動いていないジェスチャなので None
    assert gesture.is_active is False
    assert gesture.finish() is None


def test_span_resize_swept_columns_is_empty_before_the_pointer_moves():
    """anchor に居るうちは range() が空になる (low > high)。"""
    for direction in (+1, -1):
        _metrics, gesture = _span_gesture(
            span_columns=[2], anchor_column=2, direction=direction
        )
        low, high = gesture.swept_columns()
        assert list(range(low, high + 1)) == []


def test_span_resize_start_still_accepts_the_old_last_column_keyword():
    """prompt15 以前の呼び方 (``last_column=``) がそのまま通ること。"""
    metrics = GridMetrics()
    gesture = SpanResizeGesture(metrics)
    gesture.start(
        block_id=BlockId("b1"), lane_order=_ORDER, span_columns=[0], last_column=0
    )
    assert (gesture.direction, gesture.anchor_column) == (1, 0)
    assert gesture.update(metrics.lane_x(1) + 10) == [LaneId("b")]


# ---------------------------------------------- ブロックの移動 (v3 p.3)
# 掴みオフセット、閾値、受け入れ可否 —— 移動の判断はすべて状態機械の中で
# 完結する。ここも QApplication も scene も Document も要らない。
_MOVE_ORDER = [LaneId(x) for x in ("a", "b", "c", "d", "e")]
_ROWS = 2
_ALL_CELLS = frozenset(
    (row, column) for row in range(_ROWS) for column in range(len(_MOVE_ORDER))
)


def _move_gesture(
    *,
    span_columns=(1, 2, 3),
    grab_column=2,
    row_position=0,
    allowed_cells=_ALL_CELLS,
):
    """3 列 span (b,c,d) の真ん中 (c) を掴んだところ、が既定。"""
    metrics = GridMetrics()
    gesture = BlockMoveGesture(metrics)
    gesture.start(
        block_id=BlockId("b1"),
        lane_order=_MOVE_ORDER,
        span_columns=span_columns,
        row_position=row_position,
        scene_x=metrics.lane_x(grab_column) + metrics.lane_width / 2,
        scene_y=metrics.row_y(row_position) + metrics.row_height / 2,
        grab_column=grab_column,
        allowed_cells=allowed_cells,
        row_count=_ROWS,
    )
    return metrics, gesture


def _at(metrics, column, row_position):
    """Scene point in the middle of a (row rank, column) cell."""
    return (
        metrics.lane_x(column) + metrics.lane_width / 2,
        metrics.row_y(row_position) + metrics.row_height / 2,
    )


def test_block_move_stays_a_click_below_the_threshold():
    """閾値未満は「クリック」のまま: armed にならず、``finish()`` は None。

    これが崩れると、ブロックを押しただけで移動 Command が飛ぶ ——
    R8 部分選択と調整モード (prompt4/prompt9) がまるごと使えなくなる。
    """
    metrics, gesture = _move_gesture()
    x, y = _at(metrics, 2, 0)

    assert gesture.update(x + DRAG_THRESHOLD_PX - 1.0, y) is None
    assert gesture.armed is False
    assert gesture.finish() is None


def test_block_move_arms_at_the_threshold_in_either_axis():
    """行をまたぐのが目的なので、x だけでなく y でも armed になる (p.3 の赤矢印)。"""
    for dx, dy in ((DRAG_THRESHOLD_PX, 0.0), (0.0, DRAG_THRESHOLD_PX)):
        metrics, gesture = _move_gesture()
        x, y = _at(metrics, 2, 0)
        gesture.update(x + dx, y + dy)
        assert gesture.armed is True, (dx, dy)


def test_block_move_keeps_the_grab_offset():
    """3 列 span の真ん中を掴んで 2 列右へ → ``first_column`` が +2 される。

    掴んだセル (c) がポインタの下に居続ける、が「感覚的に意図した場所へ」
    (p.3 の意図) の意味。
    """
    metrics, gesture = _move_gesture(span_columns=(0, 1, 2), grab_column=1)

    # ポインタを掴んだ列の 2 つ右 (c) へ
    assert gesture.update(*_at(metrics, 3, 0)) == (0, 2)
    assert gesture.target_columns() == [2, 3, 4]
    # 掴んだセルはポインタの下 (3 列目) に居続ける
    assert gesture.target_columns()[gesture.grab_offset] == 3


def test_block_move_keeps_the_width_and_the_shape():
    """幅 (列数) は保たれる。非連続 span なら穴の位置ごと運ぶ。"""
    metrics, gesture = _move_gesture(
        span_columns=(0, 2), grab_column=0, allowed_cells=_ALL_CELLS
    )

    gesture.update(*_at(metrics, 2, 1))
    assert gesture.target_columns() == [2, 4]
    assert gesture.target_lanes() == [LaneId("c"), LaneId("e")]


def test_block_move_target_is_none_over_a_cell_that_cannot_accept():
    """受け入れ不可の上ではドロップ先が **None** になる (確認事項(2))。

    「直前の可能な位置に留まる」は採らない —— 留めると、ポインタの居ない
    場所に落ちてしまい、「落としても何も起きない」と両立しない。
    """
    blocked = frozenset(cell for cell in _ALL_CELLS if cell != (1, 3))
    metrics, gesture = _move_gesture(
        span_columns=(3,), grab_column=3, allowed_cells=blocked
    )

    assert gesture.update(*_at(metrics, 3, 1)) is None
    assert gesture.target_lanes() == []
    assert gesture.finish() is None


def test_block_move_target_is_none_when_only_part_of_the_shape_fits():
    """幅の一部でもはみ出したら不可 —— ブロックは分割されない。"""
    metrics, gesture = _move_gesture(span_columns=(0, 1), grab_column=0)

    # 4 列目に左端を置くと右端が 5 列目 = グリッドの外
    assert gesture.update(*_at(metrics, 4, 0)) is None
    assert gesture.finish() is None


def test_block_move_dropped_back_where_it_started_yields_nothing():
    """元の位置に戻して離したら Command は出ない。"""
    metrics, gesture = _move_gesture()
    gesture.update(*_at(metrics, 4, 1))
    assert gesture.armed is True

    gesture.update(*_at(metrics, 2, 0))  # 掴んだ位置へ戻す
    assert gesture.target == (0, 1)
    assert gesture.finish() is None


def test_block_move_finish_returns_one_intent_and_resets():
    metrics, gesture = _move_gesture(span_columns=(1,), grab_column=1)
    gesture.update(*_at(metrics, 3, 1))

    intent = gesture.finish()
    assert intent == MoveBlockIntent(
        block_id=BlockId("b1"),
        to_row_position=1,
        to_lanes=frozenset({LaneId("d")}),
    )
    assert not gesture.is_active
    assert gesture.armed is False


def test_block_move_row_is_clamped_into_the_drawn_rows():
    """行の隙間もグリッドの外も、いちばん近い row にクランプする。"""
    metrics, gesture = _move_gesture(span_columns=(0,), grab_column=0)
    x = metrics.lane_x(0) + metrics.lane_width / 2

    gesture.update(x, metrics.row_y(0) - 1000.0)
    assert gesture.target == (0, 0)
    gesture.update(x, metrics.row_y(_ROWS - 1) + 1000.0)
    assert gesture.target == (_ROWS - 1, 0)


def test_block_move_update_before_start_is_inert():
    gesture = BlockMoveGesture(GridMetrics())
    assert gesture.update(10.0, 10.0) is None
    assert gesture.finish() is None
    assert gesture.target_lanes() == []
