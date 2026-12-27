"""Document: the edited Grid plus its undo stack (architecture_layers.svg
"app/ … Document + UndoStack").

Every model mutation goes through ``Document.apply(command)``. The View
never touches ``Grid`` directly (prompt3.md 前提コンテキスト: "View から
model を直接変更しない(必ず Command 経由)"), which is also what makes the
``cancel`` acceptance condition checkable: ``cancel`` must leave
``Document.command_count`` untouched.
"""

from __future__ import annotations

from typing import Callable

from src.seisbricks.app.commands import Command, resolve_grid
from src.seisbricks.app.row_alignment import plan_row_for
from src.seisbricks.core.model.grid import Block, Grid, Lane
from src.seisbricks.core.model.group import AnalysisBlock, GroupLane
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.model.invariants import validate

Listener = Callable[["Document"], None]


class Document:
    """A ``Grid`` plus undo/redo, command accounting, and change signals."""

    def __init__(self, grid: Grid | None = None) -> None:
        self.grid = grid if grid is not None else Grid()
        self._undo: list[Command] = []
        self._redo: list[Command] = []
        self._listeners: list[Listener] = []
        self.command_count = 0
        """Total commands ever applied. Never decremented (undo pushes no
        new command) — tests assert it does not move when nothing ran."""

    # -- observation ---------------------------------------------------
    def add_listener(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def remove_listener(self, listener: Listener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def notify(self) -> None:
        for listener in list(self._listeners):
            listener(self)

    # -- editing -------------------------------------------------------
    def apply(self, command: Command) -> Command:
        command.do(self.grid)
        validate(self.grid)
        self._undo.append(command)
        self._redo.clear()
        self.command_count += 1
        self.notify()
        return command

    def undo(self) -> Command | None:
        if not self._undo:
            return None
        command = self._undo.pop()
        command.undo(self.grid)
        validate(self.grid)
        self._redo.append(command)
        self.notify()
        return command

    def redo(self) -> Command | None:
        if not self._redo:
            return None
        command = self._redo.pop()
        command.do(self.grid)
        validate(self.grid)
        self._undo.append(command)
        self.notify()
        return command

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # -- lanes ---------------------------------------------------------
    def add_lane(self, lane: Lane) -> Lane:
        """Append a data column.

        Lanes are *not* added through a ``Command``: prompt1.md タスク5's
        command set covers block/span/order edits only, and adding a lane
        has no inverse defined there. It still goes through the Document so
        listeners and the re-execution scheduler see it.
        """
        self.grid.lanes.append(lane)
        validate(self.grid)
        self.notify()
        return lane

    def lane_index(self, lane_id: LaneId) -> int:
        """0-based display position of the lane (``Lane.order`` sorted)."""
        for index, lane in enumerate(self.grid.lanes_by_order()):
            if lane.id == lane_id:
                return index
        raise KeyError(f"unknown lane id: {lane_id!r}")

    def next_lane_order(self) -> int:
        columns = (*self.grid.lanes, *self.grid.group_lanes)
        return max((column.order for column in columns), default=-1) + 1

    def lane_ids(self) -> set[LaneId]:
        return {lane.id for lane in self.grid.lanes}

    # -- rows ----------------------------------------------------------
    def next_free_row_index(self, span: set[LaneId]) -> int:
        """Row index a new Block over ``span`` belongs in (R6 / INV-1).

        Delegates to ``app/row_alignment.py`` so the View, the controller
        and this convenience accessor cannot drift apart on the rule. The
        original implementation here returned the first *non-colliding* row,
        which is subtly wrong for a sparse grid: a lane whose chain already
        ends at row 5 would have a new op inserted at row 3 and silently
        reordered ahead of its own earlier steps.

        ``span`` が展開したグループの中の列を指していれば、答えは**その子
        Grid の**行番号である (prompt12)。子 Grid の ``Row.index`` は root
        とは独立に採番されるので、root で数えると「row 5 まで埋まっている
        root」に引きずられて子の 1 本目が 5 になってしまう。
        """
        return plan_row_for(resolve_grid(self.grid, span), span).row_index

    def find_block(self, block_id: BlockId) -> Block | None:
        """A Block anywhere in the document — folded grids included.

        Once a lane is grouped its Blocks live in a child Grid (INV-7), and
        the expanded accordion (p.49) still shows them and still lets them
        be selected, so lookup has to reach into groups or 調整モード would
        stop working the moment a column was grouped.
        """
        for grid in self.all_grids():
            for row in grid.rows:
                for block in row.blocks:
                    if block.id == block_id:
                        return block
        return None

    # -- groups (prompt6) ----------------------------------------------
    def all_grids(self) -> list[Grid]:
        """The root grid and every child grid, outermost first."""
        grids: list[Grid] = []

        def walk(grid: Grid) -> None:
            grids.append(grid)
            for group in grid.group_lanes:
                walk(group.child)

        walk(self.grid)
        return grids

    def all_groups(self) -> list[GroupLane]:
        return [
            group for grid in self.all_grids() for group in grid.group_lanes
        ]

    def find_group(self, lane_id: LaneId) -> GroupLane | None:
        for group in self.all_groups():
            if group.id == lane_id:
                return group
        return None

    def find_analysis(self, block_id: BlockId) -> AnalysisBlock | None:
        for group in self.all_groups():
            block = group.find_analysis(block_id)
            if block is not None:
                return block
        return None

    def group_of_analysis(self, block_id: BlockId) -> GroupLane | None:
        for group in self.all_groups():
            if group.find_analysis(block_id) is not None:
                return group
        return None

    def find_lane(self, lane_id: LaneId) -> Lane | None:
        """A plain lane at any depth (a folded lane is still a lane)."""
        for grid in self.all_grids():
            for lane in grid.lanes:
                if lane.id == lane_id:
                    return lane
        return None

    def all_lane_ids(self) -> set[LaneId]:
        """Every plain lane id, folded ones included.

        ``lane_ids()`` stays root-only on purpose: it feeds
        ``WindowRegistry.prune_lanes``, and *that* now uses this one —
        pruning on the root set alone would close the waveform window of
        every lane the moment its column was grouped.
        """
        return {
            lane.id for grid in self.all_grids() for lane in grid.lanes
        }
