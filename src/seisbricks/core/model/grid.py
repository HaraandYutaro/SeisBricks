"""Grid/Lane/Row/Block: the GUI-independent processing-pipeline data model.

See specs/ui/images/model_class.svg for the class relationships and
specs/ui/images/architecture_layers.svg for how this fits into the layer
stack. GroupLane/AnalysisBlock/Stage live in ``group.py`` (prompt6); a Grid
holds them in ``group_lanes``, a list kept *separate* from ``lanes`` so that
every existing consumer of ``lanes`` / ``lanes_by_order()`` / ``chains()``
keeps seeing exactly what it did before groups existed. The two lists share
one ``order`` space, and ``columns()`` is the merged display order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.model.shot_data import ShotDataRef

if TYPE_CHECKING:  # 循環 import 回避: group.py は Grid を import している
    from src.seisbricks.core.model.group import GroupLane


@dataclass
class Lane:
    id: LaneId
    data: ShotDataRef
    order: int


@dataclass
class Block:
    id: BlockId
    op_id: str
    params: dict[str, Any]
    span: set[LaneId] = field(default_factory=set)


@dataclass
class Row:
    index: int
    blocks: list[Block] = field(default_factory=list)


@dataclass
class Grid:
    lanes: list[Lane] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)
    group_lanes: list["GroupLane"] = field(default_factory=list)
    """Folded columns (prompt6, INV-7). Empty for every pre-group Grid."""

    def lane(self, lane_id: LaneId) -> Lane:
        for lane in self.lanes:
            if lane.id == lane_id:
                return lane
        raise KeyError(f"unknown lane id: {lane_id!r}")

    def row(self, index: int) -> Row:
        for row in self.rows:
            if row.index == index:
                return row
        raise KeyError(f"unknown row index: {index!r}")

    def cell(self, lane_id: LaneId, row_index: int) -> Block | None:
        """The Block covering ``lane_id`` in row ``row_index``, or None."""
        row = self.row(row_index)
        for block in row.blocks:
            if lane_id in block.span:
                return block
        return None

    def chains(self) -> dict[LaneId, list[Block]]:
        """Per-lane op sequence: rows in ascending index order, skipping
        rows that don't include the lane (INV-3: identity pass-through)."""
        ordered_rows = sorted(self.rows, key=lambda r: r.index)
        result: dict[LaneId, list[Block]] = {lane.id: [] for lane in self.lanes}
        for row in ordered_rows:
            for block in row.blocks:
                for lane_id in block.span:
                    if lane_id in result:
                        result[lane_id].append(block)
        return result

    def lanes_by_order(self) -> list[Lane]:
        return sorted(self.lanes, key=lambda lane: lane.order)

    # -- groups (prompt6) ----------------------------------------------
    def group_lane(self, lane_id: LaneId) -> "GroupLane":
        for group in self.group_lanes:
            if group.id == lane_id:
                return group
        raise KeyError(f"unknown group lane id: {lane_id!r}")

    def find_group_lane(self, lane_id: LaneId) -> "GroupLane | None":
        for group in self.group_lanes:
            if group.id == lane_id:
                return group
        return None

    def columns(self) -> list[Any]:
        """Every displayed column — plain lanes and GroupLanes — in display
        order. ``Lane`` and ``GroupLane`` share one ``order`` space, so a
        group sits exactly where the leftmost lane it swallowed used to."""
        return sorted(
            [*self.lanes, *self.group_lanes], key=lambda column: column.order
        )

    def all_lanes(self) -> list[Lane]:
        """Plain lanes at *every* depth, this grid's and its groups' children.

        The engine needs it to publish results into windows opened on lanes
        that have since been folded into a group (they are still on screen
        whenever the group is expanded, p.49).
        """
        result = list(self.lanes)
        for group in self.group_lanes:
            result.extend(group.child.all_lanes())
        return result

    def all_lane_ids(self) -> set[LaneId]:
        return {lane.id for lane in self.all_lanes()}
