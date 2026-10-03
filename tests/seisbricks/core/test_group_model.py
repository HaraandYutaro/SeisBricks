"""GroupLane / AnalysisBlock / Stage model + INV-7 / INV-8 (prompt6.md タスク1)."""

from __future__ import annotations

import pytest

from src.seisbricks.app.group_commands import MakeGroup, ToggleExpanded
from src.seisbricks.core.model.grid import Block, Grid, Lane, Row
from src.seisbricks.core.model.group import (
    AnalysisBlock,
    GroupLane,
    PortBinding,
    Stage,
)
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.model.invariants import (
    InvariantViolation,
    validate,
    validate_acyclic,
    validate_group_fold,
)


class FakeRef:
    def __init__(self, name: str, fs: float = 1000.0) -> None:
        self.name = name
        self.fs = fs

    def fingerprint(self) -> str:
        return f"fake:{self.name}"

    def load(self):
        return object()

    @property
    def geometry(self):
        return None


def _grid(n_lanes: int = 4) -> Grid:
    return Grid(
        lanes=[
            Lane(id=LaneId(f"L{i}"), data=FakeRef(f"shot{i}"), order=i)
            for i in range(n_lanes)
        ]
    )


def _snapshot(grid: Grid) -> Grid:
    """A deep-enough copy for before/after INV-7 comparison."""
    return Grid(
        lanes=[Lane(id=l.id, data=l.data, order=l.order) for l in grid.lanes],
        rows=[
            Row(
                index=row.index,
                blocks=[
                    Block(id=b.id, op_id=b.op_id, params=dict(b.params), span=set(b.span))
                    for b in row.blocks
                ],
            )
            for row in grid.rows
        ],
        group_lanes=list(grid.group_lanes),
    )


# ----------------------------------------------------------------- INV-7
def test_make_group_moves_lanes_and_their_chains_into_a_child_grid():
    grid = _grid(4)
    grid.rows = [
        Row(0, [Block(BlockId("b0"), "hp", {"f": 10}, {LaneId("L0"), LaneId("L1")})]),
        Row(1, [Block(BlockId("b1"), "gain", {"g": 2}, {LaneId("L1")})]),
    ]
    before = _snapshot(grid)

    command = MakeGroup([LaneId("L0"), LaneId("L1")], "Group1")
    command.do(grid)

    group = command.group
    assert group is not None
    assert {lane.id for lane in grid.lanes} == {LaneId("L2"), LaneId("L3")}
    assert set(group.member_lane_ids()) == {LaneId("L0"), LaneId("L1")}
    # チェーンが子グリッドへそのまま移っている
    child_chains = group.child.chains()
    assert [b.op_id for b in child_chains[LaneId("L0")]] == ["hp"]
    assert [b.op_id for b in child_chains[LaneId("L1")]] == ["hp", "gain"]
    validate_group_fold(before, grid, {LaneId("L0"), LaneId("L1")}, group.id)


def test_make_group_splits_a_block_that_straddles_the_boundary():
    """INV-7「上位の他 lane は不変」: 境界をまたぐ Block は分割される."""
    grid = _grid(4)
    grid.rows = [
        Row(
            0,
            [
                Block(
                    BlockId("b0"),
                    "hp",
                    {"f": 10},
                    {LaneId("L0"), LaneId("L1"), LaneId("L2")},
                )
            ],
        )
    ]
    before = _snapshot(grid)

    command = MakeGroup([LaneId("L0"), LaneId("L1")], "Group1")
    command.do(grid)
    group = command.group
    assert group is not None

    # 親側: L2 は hp を保ったまま
    assert [b.op_id for b in grid.chains()[LaneId("L2")]] == ["hp"]
    # 子側: L0/L1 も hp を保ったまま
    child = group.child.chains()
    assert [b.op_id for b in child[LaneId("L0")]] == ["hp"]
    assert [b.op_id for b in child[LaneId("L1")]] == ["hp"]
    validate_group_fold(before, grid, {LaneId("L0"), LaneId("L1")}, group.id)


def test_make_group_keeps_untouched_lane_order_and_puts_the_group_in_place():
    grid = _grid(4)
    command = MakeGroup([LaneId("L1"), LaneId("L2")], "Group1")
    command.do(grid)
    columns = [column.id for column in grid.columns()]
    # 元の位置(左から 2 番目)に Group が入り、残りは詰められる
    assert columns == [LaneId("L0"), command.group.id, LaneId("L3")]
    assert [c.order for c in grid.columns()] == [0, 1, 2]


def test_make_group_is_undoable():
    grid = _grid(3)
    grid.rows = [Row(0, [Block(BlockId("b0"), "hp", {}, {LaneId("L0")})])]
    before = _snapshot(grid)
    command = MakeGroup([LaneId("L0"), LaneId("L1")], "Group1")
    command.do(grid)
    command.undo(grid)
    assert [lane.id for lane in grid.lanes] == [lane.id for lane in before.lanes]
    assert grid.group_lanes == []
    assert [b.op_id for b in grid.chains()[LaneId("L0")]] == ["hp"]


def test_validate_group_fold_detects_a_lost_chain_step():
    grid = _grid(3)
    grid.rows = [Row(0, [Block(BlockId("b0"), "hp", {}, {LaneId("L0")})])]
    before = _snapshot(grid)
    # 故意に壊した "after": chain を落としたまま畳んだことにする
    after = Grid(
        lanes=[Lane(id=LaneId("L2"), data=FakeRef("shot2"), order=1)],
        group_lanes=[
            GroupLane(
                id=LaneId("G"),
                name="Group1",
                child=Grid(
                    lanes=[
                        Lane(id=LaneId("L0"), data=FakeRef("shot0"), order=0),
                        Lane(id=LaneId("L1"), data=FakeRef("shot1"), order=1),
                    ]
                ),
                order=0,
            )
        ],
    )
    with pytest.raises(InvariantViolation) as excinfo:
        validate_group_fold(before, after, {LaneId("L0"), LaneId("L1")}, LaneId("G"))
    assert "INV-7" in str(excinfo.value)


def test_validate_recurses_into_child_grids():
    """子グリッドの INV-2 違反も validate() が見つける."""
    child = Grid(
        lanes=[Lane(id=LaneId("L0"), data=FakeRef("s"), order=0)],
        rows=[
            Row(
                0,
                [
                    Block(BlockId("a"), "hp", {}, {LaneId("L0")}),
                    Block(BlockId("b"), "lp", {}, {LaneId("L0")}),
                ],
            )
        ],
    )
    grid = Grid(
        group_lanes=[GroupLane(id=LaneId("G"), name="G1", child=child, order=0)]
    )
    with pytest.raises(InvariantViolation) as excinfo:
        validate(grid)
    assert "INV-2" in str(excinfo.value)


# ----------------------------------------------------------------- INV-8
def _analysis(block_id: str, upstream: list[str]) -> AnalysisBlock:
    return AnalysisBlock(
        id=BlockId(block_id),
        op_id="group.x",
        input_ports={
            f"p{i}": PortBinding("analysis", up, "ground_model")
            for i, up in enumerate(upstream)
        },
    )


def test_inv8_accepts_a_chain_of_analyses():
    validate_acyclic([_analysis("a", []), _analysis("b", ["a"]), _analysis("c", ["b"])])


def test_inv8_rejects_a_cycle():
    with pytest.raises(InvariantViolation) as excinfo:
        validate_acyclic([_analysis("a", ["b"]), _analysis("b", ["a"])])
    assert "INV-8" in str(excinfo.value)


def test_inv8_rejects_a_self_loop():
    with pytest.raises(InvariantViolation):
        validate_acyclic([_analysis("a", ["a"])])


def test_validate_rejects_a_cycle_inside_a_group():
    group = GroupLane(
        id=LaneId("G"),
        name="G1",
        child=Grid(),
        order=0,
        analyses=[_analysis("a", ["b"]), _analysis("b", ["a"])],
    )
    with pytest.raises(InvariantViolation) as excinfo:
        validate(Grid(group_lanes=[group]))
    assert "INV-8" in str(excinfo.value)


# ------------------------------------------------------------ expansion
def test_toggle_expanded_round_trips_for_group_and_analysis():
    analysis = AnalysisBlock(id=BlockId("a"), op_id="group.x")
    group = GroupLane(
        id=LaneId("G"), name="G1", child=Grid(), order=0, analyses=[analysis]
    )
    grid = Grid(group_lanes=[group])

    command = ToggleExpanded("G")
    command.do(grid)
    assert group.expanded is True
    command.undo(grid)
    assert group.expanded is False

    command = ToggleExpanded("a", analysis=True)
    command.do(grid)
    assert analysis.expanded is True
    command.undo(grid)
    assert analysis.expanded is False


def test_stage_overrides_are_keyed_by_lane_id():
    stage = Stage(id="pick", op_id="p", display_name="Picking")
    stage.overrides[LaneId("L1")] = {"pick_times": [0.1, 0.2]}
    assert stage.override_for(LaneId("L1")) == {"pick_times": [0.1, 0.2]}
    assert stage.override_for(LaneId("L2")) is None


def test_group_lane_member_order_follows_child_display_order():
    child = Grid(
        lanes=[
            Lane(id=LaneId("L1"), data=FakeRef("b"), order=1),
            Lane(id=LaneId("L0"), data=FakeRef("a"), order=0),
        ]
    )
    group = GroupLane(id=LaneId("G"), name="G1", child=child, order=0)
    assert group.member_lane_ids() == [LaneId("L0"), LaneId("L1")]
