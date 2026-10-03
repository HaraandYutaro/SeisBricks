from __future__ import annotations

from src.seisbricks.core.dag import compile as compile_graph
from src.seisbricks.core.model.grid import Block, Grid, Lane, Row
from src.seisbricks.core.model.ids import BlockId, LaneId


class _FakeShotDataRef:
    def fingerprint(self) -> str:
        return "fp"

    def load(self):
        return None

    @property
    def geometry(self):
        return None


def _lane(lane_id: str, order: int) -> Lane:
    return Lane(id=LaneId(lane_id), data=_FakeShotDataRef(), order=order)


def test_compile_empty_grid_has_no_nodes() -> None:
    grid = Grid(lanes=[_lane("A", 0)], rows=[])
    graph = compile_graph(grid)
    assert graph.nodes == {}
    assert graph.lane_chains == {LaneId("A"): []}


def test_compile_nodes_are_block_lane_pairs() -> None:
    lanes = [_lane("A", 0), _lane("B", 1)]
    b1 = Block(id=BlockId("b1"), op_id="op.one", params={}, span={LaneId("A"), LaneId("B")})
    b2 = Block(id=BlockId("b2"), op_id="op.two", params={"x": 1}, span={LaneId("A")})
    grid = Grid(lanes=lanes, rows=[Row(index=0, blocks=[b1]), Row(index=1, blocks=[b2])])

    graph = compile_graph(grid)

    assert set(graph.nodes) == {
        (BlockId("b1"), LaneId("A")),
        (BlockId("b1"), LaneId("B")),
        (BlockId("b2"), LaneId("A")),
    }
    assert graph.nodes[(BlockId("b2"), LaneId("A"))].op_id == "op.two"
    assert graph.nodes[(BlockId("b2"), LaneId("A"))].params == {"x": 1}


def test_compile_edges_follow_row_order_within_a_lane() -> None:
    lanes = [_lane("A", 0)]
    b1 = Block(id=BlockId("b1"), op_id="op.one", params={}, span={LaneId("A")})
    b2 = Block(id=BlockId("b2"), op_id="op.two", params={}, span={LaneId("A")})
    b3 = Block(id=BlockId("b3"), op_id="op.three", params={}, span={LaneId("A")})
    grid = Grid(
        lanes=lanes,
        rows=[
            Row(index=5, blocks=[b2]),
            Row(index=1, blocks=[b1]),
            Row(index=9, blocks=[b3]),
        ],
    )

    graph = compile_graph(grid)

    chain = graph.lane_chains[LaneId("A")]
    assert chain == [
        (BlockId("b1"), LaneId("A")),
        (BlockId("b2"), LaneId("A")),
        (BlockId("b3"), LaneId("A")),
    ]
    assert graph.predecessors[(BlockId("b1"), LaneId("A"))] is None
    assert graph.predecessors[(BlockId("b2"), LaneId("A"))] == (BlockId("b1"), LaneId("A"))
    assert graph.predecessors[(BlockId("b3"), LaneId("A"))] == (BlockId("b2"), LaneId("A"))


def test_compile_lane_not_covered_by_any_block_has_empty_chain() -> None:
    lanes = [_lane("A", 0), _lane("B", 1)]
    b1 = Block(id=BlockId("b1"), op_id="op.one", params={}, span={LaneId("A")})
    grid = Grid(lanes=lanes, rows=[Row(index=0, blocks=[b1])])

    graph = compile_graph(grid)

    assert graph.lane_chains[LaneId("B")] == []
    assert all(key[1] != LaneId("B") for key in graph.nodes)
