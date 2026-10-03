from __future__ import annotations

import pytest

from src.seisbricks.app.commands import (
    CompositeCommand,
    ExtendSpan,
    InsertBlock,
    InsertRow,
    MoveBlock,
    RemoveBlock,
    RemoveLane,
    RemoveRow,
    ReorderLanes,
    ShrinkSpan,
    UpdateParams,
    resolve_grid,
    resolve_path,
)
from src.seisbricks.core.model.grid import Block, Grid, Lane, Row
from src.seisbricks.core.model.group import GroupLane
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.model.invariants import InvariantViolation, validate

LANE_IDS = [LaneId("A"), LaneId("B"), LaneId("C"), LaneId("D")]


class _FakeShotDataRef:
    def __init__(self, name: str) -> None:
        self._name = name

    def fingerprint(self) -> str:
        return self._name

    def load(self):
        return None

    @property
    def geometry(self):
        return None


def _fresh_grid() -> Grid:
    lanes = [
        Lane(id=lane_id, data=_FakeShotDataRef(str(lane_id)), order=i)
        for i, lane_id in enumerate(LANE_IDS)
    ]
    return Grid(lanes=lanes, rows=[])


def _snapshot(grid: Grid):
    return (
        tuple(sorted((lane.id, lane.order) for lane in grid.lanes)),
        tuple(
            sorted(
                (
                    row.index,
                    tuple(
                        sorted(
                            (
                                b.id,
                                b.op_id,
                                tuple(sorted(b.params.items())),
                                frozenset(b.span),
                            )
                            for b in row.blocks
                        )
                    ),
                )
                for row in grid.rows
            )
        ),
    )


def _assert_round_trip(grid: Grid, command) -> None:
    before = _snapshot(grid)
    command.do(grid)
    command.undo(grid)
    after = _snapshot(grid)
    assert before == after


def test_insert_block_do_undo_round_trip_new_row():
    grid = _fresh_grid()
    block = Block(
        id=BlockId("b1"), op_id="highpass", params={"f": 5}, span={LaneId("A")}
    )
    _assert_round_trip(grid, InsertBlock(row_index=0, block=block))
    assert grid.rows == []


def test_insert_block_do_undo_round_trip_existing_row():
    grid = _fresh_grid()
    existing = Block(id=BlockId("b0"), op_id="op", params={}, span={LaneId("D")})
    grid.rows = [Row(index=0, blocks=[existing])]
    new_block = Block(id=BlockId("b1"), op_id="op", params={}, span={LaneId("A")})
    _assert_round_trip(grid, InsertBlock(row_index=0, block=new_block))
    assert grid.rows == [Row(index=0, blocks=[existing])]


def test_remove_block_do_undo_round_trip():
    grid = _fresh_grid()
    block = Block(id=BlockId("b1"), op_id="op", params={"a": 1}, span={LaneId("A")})
    grid.rows = [Row(index=0, blocks=[block])]
    _assert_round_trip(grid, RemoveBlock(block_id=BlockId("b1")))


def test_extend_span_do_undo_round_trip():
    grid = _fresh_grid()
    block = Block(id=BlockId("b1"), op_id="op", params={}, span={LaneId("A")})
    grid.rows = [Row(index=0, blocks=[block])]
    _assert_round_trip(grid, ExtendSpan(block_id=BlockId("b1"), lane_id=LaneId("B")))


def test_shrink_span_do_undo_round_trip_with_split():
    grid = _fresh_grid()
    block = Block(
        id=BlockId("b1"),
        op_id="op",
        params={"k": "v"},
        span={LaneId("A"), LaneId("B"), LaneId("C"), LaneId("D")},
    )
    grid.rows = [Row(index=0, blocks=[block])]
    cmd = ShrinkSpan(block_id=BlockId("b1"), remove={LaneId("B")})
    before = _snapshot(grid)
    cmd.do(grid)
    assert len(cmd.result_blocks) == 2
    assert {frozenset(b.span) for b in cmd.result_blocks} == {
        frozenset({LaneId("A")}),
        frozenset({LaneId("C"), LaneId("D")}),
    }
    assert all(b.params == {"k": "v"} for b in cmd.result_blocks)
    cmd.undo(grid)
    assert _snapshot(grid) == before


def test_reorder_lanes_do_undo_round_trip():
    grid = _fresh_grid()
    _assert_round_trip(grid, ReorderLanes(new_order={LaneId("A"): 3, LaneId("D"): 0}))


def test_reorder_lanes_preserves_chains():
    grid = _fresh_grid()
    block = Block(
        id=BlockId("b1"), op_id="op", params={}, span={LaneId("A"), LaneId("B")}
    )
    grid.rows = [Row(index=0, blocks=[block])]
    before_chains = grid.chains()
    ReorderLanes(
        new_order={LaneId("A"): 3, LaneId("B"): 2, LaneId("C"): 1, LaneId("D"): 0}
    ).do(grid)
    assert grid.chains() == before_chains


def test_update_params_do_undo_round_trip():
    grid = _fresh_grid()
    block = Block(id=BlockId("b1"), op_id="op", params={"a": 1}, span={LaneId("A")})
    grid.rows = [Row(index=0, blocks=[block])]
    _assert_round_trip(
        grid, UpdateParams(block_id=BlockId("b1"), params={"a": 2, "b": 3})
    )


# ------------------------------------------------------------ RemoveLane
def test_remove_lane_drops_the_lane_and_compacts_order():
    grid = _fresh_grid()
    RemoveLane(LaneId("B")).do(grid)
    validate(grid)
    assert [lane.id for lane in grid.lanes] == [LaneId("A"), LaneId("C"), LaneId("D")]
    assert [lane.order for lane in grid.lanes_by_order()] == [0, 1, 2]


def test_remove_lane_splits_a_block_when_the_middle_lane_is_removed():
    """PDF p.2 の 3 列ブロックの真ん中を消す: INV-5 どおり 2 つに分割される。"""
    grid = _fresh_grid()
    block = Block(
        id=BlockId("b1"),
        op_id="op",
        params={"k": "v"},
        span={LaneId("A"), LaneId("B"), LaneId("C")},
    )
    grid.rows = [Row(index=0, blocks=[block])]

    cmd = RemoveLane(LaneId("B"))
    cmd.do(grid)
    validate(grid)

    blocks = grid.rows[0].blocks
    assert len(blocks) == 2
    assert {frozenset(b.span) for b in blocks} == {
        frozenset({LaneId("A")}),
        frozenset({LaneId("C")}),
    }
    assert all(b.params == {"k": "v"} for b in blocks)


def test_remove_lane_at_either_end_keeps_the_remainder_as_one_block():
    grid = _fresh_grid()
    block = Block(
        id=BlockId("b1"),
        op_id="op",
        params={},
        span={LaneId("A"), LaneId("B"), LaneId("C")},
    )
    grid.rows = [Row(index=0, blocks=[block])]

    RemoveLane(LaneId("A")).do(grid)
    validate(grid)
    blocks = grid.rows[0].blocks
    assert len(blocks) == 1
    assert blocks[0].span == {LaneId("B"), LaneId("C")}


def test_remove_lane_drops_an_emptied_block_and_row():
    grid = _fresh_grid()
    block = Block(id=BlockId("b1"), op_id="op", params={}, span={LaneId("A")})
    grid.rows = [Row(index=0, blocks=[block])]

    RemoveLane(LaneId("A")).do(grid)
    validate(grid)
    assert grid.rows == []


def test_remove_lane_leaves_an_untouched_row_alone():
    grid = _fresh_grid()
    touched = Block(id=BlockId("b1"), op_id="op", params={}, span={LaneId("A")})
    other = Block(id=BlockId("b2"), op_id="op", params={}, span={LaneId("D")})
    grid.rows = [Row(index=0, blocks=[touched]), Row(index=5, blocks=[other])]

    RemoveLane(LaneId("A")).do(grid)
    validate(grid)
    assert [row.index for row in grid.rows] == [5]  # index は詰め直さない


def test_remove_lane_do_undo_round_trip_with_split():
    grid = _fresh_grid()
    block = Block(
        id=BlockId("b1"),
        op_id="op",
        params={"k": "v"},
        span={LaneId("A"), LaneId("B"), LaneId("C"), LaneId("D")},
    )
    grid.rows = [Row(index=0, blocks=[block])]
    before = _snapshot(grid)

    cmd = RemoveLane(LaneId("B"))
    cmd.do(grid)
    validate(grid)
    assert LaneId("B") not in {lane.id for lane in grid.lanes}

    cmd.undo(grid)
    validate(grid)
    assert _snapshot(grid) == before
    assert [lane.order for lane in grid.lanes_by_order()] == [0, 1, 2, 3]


def test_remove_lane_undo_restores_a_dropped_row():
    grid = _fresh_grid()
    block = Block(id=BlockId("b1"), op_id="op", params={"a": 1}, span={LaneId("A")})
    grid.rows = [Row(index=3, blocks=[block])]
    before = _snapshot(grid)

    cmd = RemoveLane(LaneId("A"))
    cmd.do(grid)
    validate(grid)
    assert grid.rows == []

    cmd.undo(grid)
    validate(grid)
    assert _snapshot(grid) == before
    assert grid.rows[0].index == 3


def test_remove_lane_raises_for_an_unknown_lane():
    grid = _fresh_grid()
    try:
        RemoveLane(LaneId("Z")).do(grid)
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError")


# ------------------------------------------------------------- CompositeCommand
def test_composite_command_runs_do_forward_and_undo_in_reverse():
    order: list[str] = []

    class _Recording:
        def __init__(self, name: str) -> None:
            self.name = name

        def do(self, grid) -> None:
            order.append(f"do:{self.name}")

        def undo(self, grid) -> None:
            order.append(f"undo:{self.name}")

    grid = _fresh_grid()
    composite = CompositeCommand([_Recording("a"), _Recording("b"), _Recording("c")])
    composite.do(grid)
    composite.undo(grid)

    assert order == ["do:a", "do:b", "do:c", "undo:c", "undo:b", "undo:a"]


def test_composite_command_of_remove_lanes_is_one_undo_step():
    grid = _fresh_grid()
    composite = CompositeCommand([RemoveLane(LaneId("A")), RemoveLane(LaneId("B"))])
    composite.do(grid)
    validate(grid)
    assert [lane.id for lane in grid.lanes] == [LaneId("C"), LaneId("D")]

    composite.undo(grid)
    validate(grid)
    assert [lane.id for lane in grid.lanes_by_order()] == LANE_IDS


# ------------------------------------------------------- Grid スコープ (タスク0)
def _grouped_grid() -> tuple[Grid, GroupLane]:
    """Root holding lanes A/B plus a ``Group1`` that swallowed C/D.

    The shape ``MakeGroup`` produces (INV-7: the lanes *move* into the
    child), built by hand so the seam can be tested without the group
    command's preconditions getting in the way.
    """
    root = _fresh_grid()
    child_lanes = [lane for lane in root.lanes if lane.id in (LaneId("C"), LaneId("D"))]
    for lane in child_lanes:
        root.lanes.remove(lane)
    for order, lane in enumerate(child_lanes):
        lane.order = order
    group = GroupLane(
        id=LaneId("G1"), name="Group1", child=Grid(lanes=child_lanes, rows=[]), order=2
    )
    root.group_lanes.append(group)
    return root, group


def test_resolve_path_returns_the_root_for_the_empty_path():
    root, _group = _grouped_grid()
    assert resolve_path(root, ()) is root


def test_resolve_path_walks_into_a_group_lane():
    root, group = _grouped_grid()
    assert resolve_path(root, (group.id,)) is group.child


def test_resolve_path_raises_for_an_unknown_group_lane():
    root, _group = _grouped_grid()
    with pytest.raises(KeyError):
        resolve_path(root, (LaneId("nope"),))


def test_resolve_grid_returns_the_child_for_a_child_span():
    root, group = _grouped_grid()
    assert resolve_grid(root, {LaneId("C"), LaneId("D")}) is group.child


def test_resolve_grid_returns_the_root_for_a_root_span():
    root, _group = _grouped_grid()
    assert resolve_grid(root, {LaneId("A"), LaneId("B")}) is root


def test_resolve_grid_refuses_a_span_straddling_a_group_boundary():
    """グループの内と外を跨ぐブロックは作らせない (INV-7)。"""
    root, _group = _grouped_grid()
    with pytest.raises(ValueError):
        resolve_grid(root, {LaneId("A"), LaneId("C")})


def test_resolve_grid_falls_back_to_the_root_for_unknown_lanes():
    root, _group = _grouped_grid()
    assert resolve_grid(root, {LaneId("Z")}) is root


# -------------------------------------------------------------- InsertRow
def test_insert_row_at_the_front_shifts_every_existing_index():
    grid = _fresh_grid()
    grid.rows = [
        Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})]),
        Row(index=1, blocks=[Block(BlockId("b1"), "op", {}, {LaneId("B")})]),
    ]

    InsertRow(0).do(grid)

    validate(grid)
    by_rank = sorted(grid.rows, key=lambda row: row.index)
    assert [(row.index, len(row.blocks)) for row in by_rank] == [(0, 0), (1, 1), (2, 1)]


def test_insert_row_between_two_rows_keeps_the_chain_order():
    """``Row.index`` の大小がその lane の op 実行順 (``Grid.chains()``)。"""
    grid = _fresh_grid()
    first = Block(BlockId("b0"), "op", {}, {LaneId("A")})
    second = Block(BlockId("b1"), "op", {}, {LaneId("A")})
    grid.rows = [Row(index=0, blocks=[first]), Row(index=1, blocks=[second])]

    InsertRow(1).do(grid)

    validate(grid)
    assert grid.chains()[LaneId("A")] == [first, second]
    assert sorted(row.index for row in grid.rows) == [0, 1, 2]
    assert grid.row(1).blocks == []


def test_insert_row_at_the_end_appends():
    grid = _fresh_grid()
    grid.rows = [Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})])]

    InsertRow(len(grid.rows)).do(grid)

    validate(grid)
    assert sorted(row.index for row in grid.rows) == [0, 1]
    assert grid.row(1).blocks == []


def test_insert_row_into_an_empty_grid():
    grid = _fresh_grid()
    InsertRow(0).do(grid)
    validate(grid)
    assert [row.index for row in grid.rows] == [0]


def test_insert_row_keeps_sparse_indices_apart():
    """``RemoveLane`` は index を詰め直さないので疎な Grid は普通に起きる。"""
    grid = _fresh_grid()
    grid.rows = [
        Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})]),
        Row(index=7, blocks=[Block(BlockId("b1"), "op", {}, {LaneId("A")})]),
    ]

    InsertRow(1).do(grid)

    validate(grid)
    assert sorted(row.index for row in grid.rows) == [0, 7, 8]
    assert grid.row(7).blocks == []


def test_insert_row_undo_restores_every_index_exactly():
    grid = _fresh_grid()
    grid.rows = [
        Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})]),
        Row(index=5, blocks=[Block(BlockId("b1"), "op", {}, {LaneId("B")})]),
    ]

    _assert_round_trip(grid, InsertRow(1))

    assert sorted(row.index for row in grid.rows) == [0, 5]


def test_insert_row_out_of_range_is_refused():
    grid = _fresh_grid()
    with pytest.raises(ValueError):
        InsertRow(1).do(grid)
    with pytest.raises(ValueError):
        InsertRow(-1).do(grid)


def test_insert_row_targets_the_grid_its_path_names():
    root, group = _grouped_grid()
    group.child.rows = [
        Row(index=0, blocks=[Block(BlockId("c0"), "op", {}, {LaneId("C")})])
    ]

    InsertRow(0, path=(group.id,)).do(root)

    validate(root)
    assert root.rows == []
    assert sorted(row.index for row in group.child.rows) == [0, 1]
    assert group.child.row(0).blocks == []


def test_a_grid_with_an_empty_row_validates():
    grid = _fresh_grid()
    grid.rows = [
        Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})]),
        Row(index=1, blocks=[]),
    ]
    validate(grid)  # 空 Row は INV-1/2/3 のどれにも違反しない
    assert grid.chains()[LaneId("A")] == [grid.row(0).blocks[0]]


def test_insert_row_then_insert_block_undoes_in_reverse():
    grid = _fresh_grid()
    grid.rows = [Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})])]
    before = _snapshot(grid)

    insert_row = InsertRow(0)
    insert_row.do(grid)
    block = Block(BlockId("b1"), "op", {}, {LaneId("A")})
    insert_block = InsertBlock(row_index=0, block=block)
    insert_block.do(grid)
    validate(grid)
    assert grid.chains()[LaneId("A")] == [block, grid.row(1).blocks[0]]

    insert_block.undo(grid)
    insert_row.undo(grid)
    validate(grid)
    assert _snapshot(grid) == before


# -------------------------------------------------------------- RemoveRow
def test_remove_row_drops_an_empty_row():
    grid = _fresh_grid()
    grid.rows = [
        Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})]),
        Row(index=1, blocks=[]),
    ]

    RemoveRow(1).do(grid)

    validate(grid)
    assert [row.index for row in grid.rows] == [0]


def test_remove_row_refuses_a_row_with_blocks():
    grid = _fresh_grid()
    grid.rows = [Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})])]
    with pytest.raises(ValueError):
        RemoveRow(0).do(grid)
    assert [row.index for row in grid.rows] == [0]


def test_remove_row_raises_for_an_unknown_index():
    grid = _fresh_grid()
    with pytest.raises(KeyError):
        RemoveRow(3).do(grid)


def test_remove_row_undo_restores_the_row_and_its_index():
    grid = _fresh_grid()
    grid.rows = [
        Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})]),
        Row(index=4, blocks=[]),
        Row(index=9, blocks=[Block(BlockId("b1"), "op", {}, {LaneId("B")})]),
    ]

    _assert_round_trip(grid, RemoveRow(4))

    assert [row.index for row in grid.rows] == [0, 4, 9]


def test_remove_row_targets_the_grid_its_path_names():
    root, group = _grouped_grid()
    root.rows = [Row(index=0, blocks=[])]
    group.child.rows = [Row(index=0, blocks=[])]

    RemoveRow(0, path=(group.id,)).do(root)

    validate(root)
    assert [row.index for row in root.rows] == [0]
    assert group.child.rows == []


def test_insert_row_survives_a_lane_removal():
    """ユーザが作った空 Row は列削除では消えない (仕様確認事項(1))。"""
    grid = _fresh_grid()
    grid.rows = [Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})])]
    InsertRow(1).do(grid)  # 末尾に空 Row

    RemoveLane(LaneId("A")).do(grid)

    validate(grid)
    # b0 の行は空になったので消えるが、明示的に作った空 Row は残る
    assert [row.index for row in grid.rows] == [1]


# ================================ 明示位置への設置 (prompt14, v3 p.1 項目2)
def test_insert_block_into_an_existing_row_lands_in_that_row():
    """指定した Row が既にあれば、新しい Row は作られずそこへ入る。"""
    grid = _fresh_grid()
    first = Block(BlockId("b0"), "op", {}, {LaneId("A")})
    grid.rows = [Row(index=0, blocks=[first]), Row(index=1, blocks=[])]
    placed = Block(BlockId("b1"), "op", {}, {LaneId("A")})

    InsertBlock(row_index=1, block=placed).do(grid)

    validate(grid)
    assert [row.index for row in grid.rows] == [0, 1]
    assert grid.row(1).blocks == [placed]
    # Row.index の大小 = その lane の op 実行順
    assert grid.chains()[LaneId("A")] == [first, placed]


def test_insert_block_before_the_tip_reorders_the_chain():
    """チェーン先端より前の row に置くと、その lane の op 順が変わる。"""
    grid = _fresh_grid()
    tip = Block(BlockId("b0"), "op", {}, {LaneId("A")})
    grid.rows = [Row(index=0, blocks=[]), Row(index=1, blocks=[tip])]
    placed = Block(BlockId("b1"), "op", {}, {LaneId("A")})

    InsertBlock(row_index=0, block=placed).do(grid)

    validate(grid)
    assert grid.chains()[LaneId("A")] == [placed, tip]


def test_two_blocks_on_the_same_lane_and_row_break_inv_2():
    """空でないセルを指定したら、最終防衛線の ``validate()`` が弾く。

    ``StudioController.insert_block`` は理由を返すために事前確認をするが、
    不変条件のほうは変えていない —— これがその確認。
    """
    grid = _fresh_grid()
    grid.rows = [Row(index=0, blocks=[Block(BlockId("b0"), "op", {}, {LaneId("A")})])]
    clashing = Block(BlockId("b1"), "op", {}, {LaneId("A"), LaneId("B")})

    InsertBlock(row_index=0, block=clashing).do(grid)

    with pytest.raises(InvariantViolation, match="INV-2"):
        validate(grid)



# ================================== ブロックの移動 (prompt16, v3 p.3)
def _two_row_grid() -> tuple[Grid, Block, Block]:
    """row 0 に A のブロック 2 つ (順序が見えるように)、row 1 は空。"""
    grid = _fresh_grid()
    first = Block(BlockId("b0"), "op", {"k": 1}, {LaneId("A")})
    second = Block(BlockId("b1"), "op", {"k": 2}, {LaneId("B")})
    grid.rows = [Row(index=0, blocks=[first, second]), Row(index=1, blocks=[])]
    return grid, first, second


def test_move_block_moves_the_row_and_the_span_keeping_the_id():
    """PDF は「コピーを挿入し、元を除去」と書くが ``Block.id`` は変えない。

    id が変わると 調整モード (``ParamDock.adjust_block_id``) も選択も迷子に
    なる —— 仕様の確認事項(3) 案A。
    """
    grid, first, second = _two_row_grid()

    MoveBlock(BlockId("b0"), 1, {LaneId("C")}).do(grid)

    validate(grid)
    assert grid.row(0).blocks == [second], "元の行には残りのブロックだけ"
    moved = grid.row(1).blocks[0]
    assert moved is first, "同じ Block オブジェクトが移る"
    assert moved.id == BlockId("b0")
    assert moved.span == {LaneId("C")}
    assert moved.params == {"k": 1}


def test_move_block_undo_restores_the_row_the_span_and_the_order():
    """並び順まで戻る —— ``RemoveBlock`` + ``InsertBlock`` では戻らない点。"""
    grid, first, second = _two_row_grid()
    before = _snapshot(grid)
    assert grid.row(0).blocks == [first, second]

    command = MoveBlock(BlockId("b0"), 1, {LaneId("C"), LaneId("D")})
    command.do(grid)
    command.undo(grid)

    validate(grid)
    assert _snapshot(grid) == before
    assert grid.row(0).blocks == [first, second], "row.blocks 内の位置まで復元"
    assert first.span == {LaneId("A")}


def test_move_block_creates_the_destination_row_and_undo_removes_it():
    grid, first, _second = _two_row_grid()
    assert [row.index for row in grid.rows] == [0, 1]

    command = MoveBlock(BlockId("b0"), 7, {LaneId("C")})
    command.do(grid)
    assert sorted(row.index for row in grid.rows) == [0, 1, 7]
    assert grid.row(7).blocks == [first]

    command.undo(grid)
    assert sorted(row.index for row in grid.rows) == [0, 1]


def test_move_block_leaves_an_emptied_source_row_behind():
    """空になった元 row は**残す** (prompt13 で空 row は正規の状態)。

    ``RemoveLane`` の掃除とは別の話 —— あちらは「列が消えたせいで空になった
    行」だけを落とす。ここで行まで消すと、``InsertRow`` でわざわざ作った行が
    移動のたびに消えることになる。
    """
    grid = _fresh_grid()
    only = Block(BlockId("b0"), "op", {}, {LaneId("A")})
    grid.rows = [Row(index=0, blocks=[only]), Row(index=1, blocks=[])]

    MoveBlock(BlockId("b0"), 1, {LaneId("A")}).do(grid)

    assert [row.index for row in grid.rows] == [0, 1]
    assert grid.row(0).blocks == []
    validate(grid)


def test_move_block_result_still_validates():
    grid, _first, _second = _two_row_grid()
    MoveBlock(BlockId("b0"), 1, {LaneId("C"), LaneId("D")}).do(grid)
    validate(grid)


def test_move_block_onto_an_occupied_cell_breaks_inv_2():
    """最終防衛線は変わらない: 塞がった行へ動かせば ``validate()`` が弾く。

    ``StudioController.move_block`` は理由を返すために事前確認をするが、
    不変条件そのものはここで担保されている。
    """
    grid, _first, _second = _two_row_grid()

    MoveBlock(BlockId("b0"), 0, {LaneId("B")}).do(grid)

    with pytest.raises(InvariantViolation, match="INV-2"):
        validate(grid)


def test_move_block_across_grids_raises():
    """親 ↔ 子をまたぐ移動は Command が拒む (INV-7)。

    UI から child Grid を触れるようになるのは prompt12 だが、防壁はここに
    張っておく —— そのときブロックごと Grid を移す経路が黙って通ると、
    「どちらの Grid の行に入るのか」に答えの無い状態が作れてしまう。
    """
    root, group = _grouped_grid()
    block = Block(BlockId("b0"), "op", {}, {LaneId("A")})
    root.rows = [Row(index=0, blocks=[block])]
    group.child.rows = [Row(index=0, blocks=[])]

    with pytest.raises(ValueError, match="another Grid"):
        MoveBlock(BlockId("b0"), 0, {LaneId("C")}).do(root)

    # 拒まれたのだから、モデルは 1 ミリも動いていない
    assert root.row(0).blocks == [block]
    assert block.span == {LaneId("A")}


def test_move_block_inside_a_child_grid_is_allowed():
    """同じ子 Grid の中でなら動く —— 弾くのは「またぐ」ときだけ。"""
    root, group = _grouped_grid()
    block = Block(BlockId("b0"), "op", {}, {LaneId("C")})
    group.child.rows = [Row(index=0, blocks=[block]), Row(index=1, blocks=[])]

    MoveBlock(BlockId("b0"), 1, {LaneId("D")}).do(root)

    assert group.child.row(1).blocks == [block]
    assert block.span == {LaneId("D")}
    validate(root)


def test_move_block_raises_for_an_unknown_block():
    grid, _first, _second = _two_row_grid()
    with pytest.raises(KeyError):
        MoveBlock(BlockId("nope"), 1, {LaneId("C")}).do(grid)


# ========== prompt12: block-id しか持たない Command を child まで通す ==========
def _child_block_grid() -> tuple[Grid, GroupLane, Block]:
    """root に row を 2 本、child の row 0 にブロック 1 つ。

    root にも同じ番号の row を用意してあるのが要点 —— ``undo`` が
    ``grid.row(index)`` を root に向けて呼ぶと、ここへ復活してしまう。
    """
    root, group = _grouped_grid()
    root.rows = [Row(index=0, blocks=[]), Row(index=1, blocks=[])]
    block = Block(BlockId("c0"), "op", {"factor": 2.0}, {LaneId("C")})
    group.child.rows = [Row(index=0, blocks=[block])]
    return root, group, block


def test_remove_block_reaches_into_a_child_grid():
    root, group, block = _child_block_grid()

    command = RemoveBlock(BlockId("c0"))
    command.do(root)

    assert group.child.row(0).blocks == []
    # root は無傷 —— 同じ番号の row があるからこそ確かめる価値がある
    assert root.row(0).blocks == []
    assert root.row(1).blocks == []


def test_remove_block_undo_puts_a_child_block_back_in_its_own_grid():
    """所属 Grid を控えていないと、root の同番の row に復活する。"""
    root, group, block = _child_block_grid()

    command = RemoveBlock(BlockId("c0"))
    command.do(root)
    command.undo(root)

    assert group.child.row(0).blocks == [block]
    assert root.row(0).blocks == []
    validate(root)


def test_extend_span_reaches_into_a_child_grid():
    root, group, block = _child_block_grid()

    command = ExtendSpan(BlockId("c0"), lanes={LaneId("D")})
    command.do(root)
    assert block.span == {LaneId("C"), LaneId("D")}
    validate(root)

    command.undo(root)
    assert block.span == {LaneId("C")}


def test_update_params_reaches_into_a_child_grid():
    root, _group, block = _child_block_grid()

    command = UpdateParams(BlockId("c0"), {"factor": 9.0})
    command.do(root)
    assert block.params == {"factor": 9.0}

    command.undo(root)
    assert block.params == {"factor": 2.0}


def test_shrink_span_splits_a_child_block_in_the_childs_lane_order():
    """分割の並び順は**その Grid の**列順で決まる (root の順ではない)。"""
    root, group, block = _child_block_grid()
    block.span = {LaneId("C"), LaneId("D")}

    command = ShrinkSpan(BlockId("c0"), {LaneId("C")})
    command.do(root)

    survivors = group.child.row(0).blocks
    assert [b.span for b in survivors] == [{LaneId("D")}]
    assert root.row(0).blocks == []
    validate(root)

    command.undo(root)
    assert group.child.row(0).blocks == [block]
    assert block.span == {LaneId("C"), LaneId("D")}


def test_insert_block_into_a_child_row_and_undo_removes_it():
    root, group, _block = _child_block_grid()
    new_block = Block(BlockId("c1"), "op", {}, {LaneId("D")})

    command = InsertBlock(0, new_block)
    command.do(root)
    assert new_block in group.child.row(0).blocks
    validate(root)

    command.undo(root)
    assert new_block not in group.child.row(0).blocks
    assert root.row(0).blocks == []


def test_validate_sees_an_invariant_violation_inside_a_child_grid():
    """``Document.apply`` の最後の砦は child の中も見ている (INV-2)。"""
    root, group, _block = _child_block_grid()
    clash = Block(BlockId("c9"), "op", {}, {LaneId("C")})
    group.child.row(0).blocks.append(clash)

    with pytest.raises(InvariantViolation):
        validate(root)
