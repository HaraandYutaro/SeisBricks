"""compile(grid) -> TaskGraph (prompt2.md タスク2).

A thin, executor-friendly restatement of ``Grid.chains()``
(core/model/grid.py): one node per ``(block_id, lane_id)`` pair, edges being
"comes right before, in this lane's row order". There is no cross-lane
branching in this graph — each lane's blocks form a simple path — because a
Block's ``span`` only ever names *which* lanes it applies to, not a shared
data-flow edge between lanes (see specs/ui/images/model_class.svg: "span は
lane ID の集合(表示座標ではない)").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.seisbricks.core.model.grid import Grid
from src.seisbricks.core.model.ids import BlockId, LaneId

NodeKey = tuple[BlockId, LaneId]


@dataclass(frozen=True)
class TaskNode:
    block_id: BlockId
    lane_id: LaneId
    op_id: str
    params: dict[str, Any]

    @property
    def key(self) -> NodeKey:
        return (self.block_id, self.lane_id)


@dataclass
class TaskGraph:
    nodes: dict[NodeKey, TaskNode] = field(default_factory=dict)
    # predecessor within the same lane's chain; None = lane root (ShotDataRef)
    predecessors: dict[NodeKey, NodeKey | None] = field(default_factory=dict)
    # per-lane execution order, root-to-tip
    lane_chains: dict[LaneId, list[NodeKey]] = field(default_factory=dict)


def compile(grid: Grid) -> TaskGraph:  # noqa: A001 - name matches prompt2.md タスク2
    """Compile ``grid`` into a ``TaskGraph``."""
    chains = grid.chains()
    graph = TaskGraph()
    for lane_id, blocks in chains.items():
        order: list[NodeKey] = []
        previous: NodeKey | None = None
        for block in blocks:
            key: NodeKey = (block.id, lane_id)
            graph.nodes[key] = TaskNode(
                block_id=block.id,
                lane_id=lane_id,
                op_id=block.op_id,
                params=dict(block.params),
            )
            graph.predecessors[key] = previous
            order.append(key)
            previous = key
        graph.lane_chains[lane_id] = order
    return graph
