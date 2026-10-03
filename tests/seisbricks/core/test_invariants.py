from __future__ import annotations

import pytest
from hypothesis import assume, settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    Bundle,
    RuleBasedStateMachine,
    invariant,
    rule,
)

from src.seisbricks.app.commands import (
    ExtendSpan,
    InsertBlock,
    RemoveBlock,
    ShrinkSpan,
)
from src.seisbricks.core.model.grid import Block, Grid, Lane, Row
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.model.invariants import (
    InvariantViolation,
    connected_components,
    validate,
    validate_reorder,
    validate_split,
)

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


# ---------------------------------------------------------------------------
# Direct, deliberately-broken examples: prove validate() detects violations.
# ---------------------------------------------------------------------------


def test_inv1_duplicate_row_index_detected():
    grid = _fresh_grid()
    grid.rows = [Row(index=0), Row(index=0)]
    with pytest.raises(InvariantViolation) as exc:
        validate(grid)
    assert any("INV-1" in v for v in exc.value.violations)


def test_inv2_overlapping_spans_detected():
    grid = _fresh_grid()
    b1 = Block(id=BlockId("b1"), op_id="op", params={}, span={LaneId("A"), LaneId("B")})
    b2 = Block(id=BlockId("b2"), op_id="op", params={}, span={LaneId("B"), LaneId("C")})
    grid.rows = [Row(index=0, blocks=[b1, b2])]
    with pytest.raises(InvariantViolation) as exc:
        validate(grid)
    assert any("INV-2" in v for v in exc.value.violations)


def test_inv3_dangling_lane_reference_detected():
    grid = _fresh_grid()
    b1 = Block(id=BlockId("b1"), op_id="op", params={}, span={LaneId("ghost")})
    grid.rows = [Row(index=0, blocks=[b1])]
    with pytest.raises(InvariantViolation) as exc:
        validate(grid)
    assert any("INV-3" in v for v in exc.value.violations)


def test_valid_grid_passes():
    grid = _fresh_grid()
    b1 = Block(id=BlockId("b1"), op_id="op", params={}, span={LaneId("A"), LaneId("B")})
    grid.rows = [Row(index=0, blocks=[b1])]
    validate(grid)  # must not raise


def test_inv5_correct_split_via_connected_components():
    lane_order = LANE_IDS
    original = {LaneId("A"), LaneId("B"), LaneId("C"), LaneId("D")}
    removed = {LaneId("B")}
    remaining = original - removed
    expected = connected_components(remaining, lane_order)
    assert {frozenset(c) for c in expected} == {
        frozenset({LaneId("A")}),
        frozenset({LaneId("C"), LaneId("D")}),
    }
    validate_split(original, removed, lane_order, expected)  # must not raise


def test_inv5_broken_split_detected():
    lane_order = LANE_IDS
    original = {LaneId("A"), LaneId("B"), LaneId("C"), LaneId("D")}
    removed = {LaneId("B")}
    remaining = original - removed
    # Bug: left one merged block instead of splitting at the removed gap.
    broken_result = [remaining]
    with pytest.raises(InvariantViolation) as exc:
        validate_split(original, removed, lane_order, broken_result)
    assert any("INV-5" in v for v in exc.value.violations)


def test_inv5_end_removal_stays_connected():
    lane_order = LANE_IDS
    original = {LaneId("A"), LaneId("B"), LaneId("C")}
    removed = {LaneId("A")}
    remaining = original - removed
    expected = connected_components(remaining, lane_order)
    assert len(expected) == 1
    validate_split(original, removed, lane_order, expected)


def test_inv6_reorder_changing_span_detected():
    before = _fresh_grid()
    b1 = Block(id=BlockId("b1"), op_id="op", params={}, span={LaneId("A")})
    before.rows = [Row(index=0, blocks=[b1])]

    after = _fresh_grid()
    b1_mutated = Block(
        id=BlockId("b1"), op_id="op", params={}, span={LaneId("A"), LaneId("B")}
    )
    after.rows = [Row(index=0, blocks=[b1_mutated])]

    with pytest.raises(InvariantViolation) as exc:
        validate_reorder(before, after)
    assert any("INV-6" in v for v in exc.value.violations)


def test_inv6_pure_reorder_passes():
    before = _fresh_grid()
    b1 = Block(id=BlockId("b1"), op_id="op", params={}, span={LaneId("A"), LaneId("B")})
    before.rows = [Row(index=0, blocks=[b1])]

    after = _fresh_grid()
    for lane in after.lanes:
        lane.order = len(LANE_IDS) - 1 - lane.order  # reverse the order
    after.rows = [Row(index=0, blocks=[b1])]

    validate_reorder(before, after)  # must not raise


# ---------------------------------------------------------------------------
# Property-based fuzzing: random insert/extend/shrink/reorder sequences must
# always leave the grid satisfying INV-1/2/3.
# ---------------------------------------------------------------------------


class GridStateMachine(RuleBasedStateMachine):
    blocks: Bundle = Bundle("blocks")

    def __init__(self) -> None:
        super().__init__()
        self.grid = _fresh_grid()
        self._next_block_num = 0

    def _new_id(self) -> BlockId:
        self._next_block_num += 1
        return BlockId(f"blk{self._next_block_num}")

    def _free_lane_in_row(self, row_index: int, data: st.DataObject) -> LaneId | None:
        try:
            row = self.grid.row(row_index)
        except KeyError:
            covered: set[LaneId] = set()
        else:
            covered = (
                set().union(*(b.span for b in row.blocks)) if row.blocks else set()
            )
        free = [lid for lid in LANE_IDS if lid not in covered]
        if not free:
            return None
        return data.draw(st.sampled_from(free))

    @rule(
        target=blocks,
        row_index=st.integers(min_value=0, max_value=2),
        data=st.data(),
    )
    def insert_block(self, row_index: int, data: st.DataObject):
        lane_id = self._free_lane_in_row(row_index, data)
        assume(lane_id is not None)
        block = Block(id=self._new_id(), op_id="op", params={"p": 1}, span={lane_id})
        InsertBlock(row_index, block).do(self.grid)
        validate(self.grid)
        return (row_index, block.id)

    @rule(target=blocks, entry=blocks, data=st.data())
    def extend_span(self, entry, data: st.DataObject):
        row_index, block_id = entry
        try:
            row = self.grid.row(row_index)
            block = next(b for b in row.blocks if b.id == block_id)
        except (KeyError, StopIteration):
            return entry
        order = {lane.id: lane.order for lane in self.grid.lanes_by_order()}
        ordered_lane_ids = sorted(order, key=lambda lid: order[lid])
        positions = {lid: i for i, lid in enumerate(ordered_lane_ids)}
        span_positions = {positions[lid] for lid in block.span}
        candidates = {p - 1 for p in span_positions if p - 1 not in span_positions} | {
            p + 1 for p in span_positions if p + 1 not in span_positions
        }
        candidates = {p for p in candidates if 0 <= p < len(ordered_lane_ids)}
        covered = set().union(*(b.span for b in row.blocks))
        candidate_lanes = [
            ordered_lane_ids[p]
            for p in candidates
            if ordered_lane_ids[p] not in covered
        ]
        if not candidate_lanes:
            return entry
        lane_id = data.draw(st.sampled_from(candidate_lanes))
        ExtendSpan(block_id, lane_id).do(self.grid)
        validate(self.grid)
        return entry

    @rule(entry=blocks)
    def remove_block(self, entry):
        row_index, block_id = entry
        try:
            row = self.grid.row(row_index)
            next(b for b in row.blocks if b.id == block_id)
        except (KeyError, StopIteration):
            return
        RemoveBlock(block_id).do(self.grid)
        validate(self.grid)

    @rule(target=blocks, entry=blocks, data=st.data())
    def shrink_span(self, entry, data: st.DataObject):
        row_index, block_id = entry
        try:
            row = self.grid.row(row_index)
            block = next(b for b in row.blocks if b.id == block_id)
        except (KeyError, StopIteration):
            return entry
        if len(block.span) < 2:
            return entry
        remove_count = data.draw(
            st.integers(min_value=1, max_value=len(block.span) - 1)
        )
        to_remove = set(
            data.draw(
                st.permutations(sorted(block.span)).map(lambda p: p[:remove_count])
            )
        )
        cmd = ShrinkSpan(block_id, to_remove)
        cmd.do(self.grid)
        validate(self.grid)
        if cmd.result_blocks:
            new_block = cmd.result_blocks[0]
            return (row_index, new_block.id)
        return entry

    @rule(data=st.data())
    def reorder(self, data: st.DataObject):
        perm = data.draw(st.permutations(LANE_IDS))
        new_order = {lane_id: i for i, lane_id in enumerate(perm)}
        from src.seisbricks.app.commands import ReorderLanes

        before_chains = self.grid.chains()
        ReorderLanes(new_order).do(self.grid)
        validate(self.grid)
        after_chains = self.grid.chains()
        assert before_chains == after_chains

    @invariant()
    def model_is_valid(self):
        validate(self.grid)


TestGridStateMachine = GridStateMachine.TestCase
TestGridStateMachine.settings = settings(max_examples=50, stateful_step_count=25)
