"""GroupLane / AnalysisBlock / Stage: the group-analysis half of the model
(prompt6.md タスク1, specs/ui/images/model_class.svg).

``Seismo_UI.pdf`` p.43-49 folds a set of data columns *and their whole
chains* into one ``GroupLane`` column, and p.50-55 hangs multi-shot
analyses off it. Three types carry that:

``GroupLane``
    One folded column. ``child`` is a complete :class:`Grid` holding the
    lanes that were folded plus the rows that applied to them, so the fold
    is lossless and reversible (INV-7). ``expanded`` drives the accordion
    (p.47 collapsed / p.49 expanded); it is *view* state kept on the model
    because the project file has to round-trip it (タスク7).

``AnalysisBlock``
    One Group tool applied to a GroupLane (p.51 "Travel Time Tomography"
    with its own ``Run``). It is deliberately *not* a :class:`Block`: a
    Block spans lanes inside one grid and re-runs automatically, whereas an
    AnalysisBlock consumes the whole group at once and only runs when its
    Run button is pressed (prompt6.md 前提コンテキスト).

``Stage``
    One step inside an AnalysisBlock (p.55: First arrival Picking /
    Inversion / Image stacking). ``overrides`` is the per-lane manual patch
    — the thing manual picking writes (p.59-61) — keyed by ``LaneId``
    rather than by display position so a lane reorder cannot silently
    reassign someone's hand-edited picks.

Nothing here imports Qt or the engine: this is the same GUI-independent
layer as ``grid.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Literal

from src.seisbricks.core.model.grid import Grid
from src.seisbricks.core.model.ids import BlockId, LaneId

Patch = dict[str, Any]
"""One lane's manual override for one Stage (e.g. ``{"pick_times": [...]}``)."""

SourceKind = Literal["group", "analysis"]


@dataclass(frozen=True)
class PortBinding:
    """What is plugged into one input port of an ``AnalysisBlock``.

    ``source_kind="group"`` means "the shots of the GroupLane this block
    hangs off"; ``"analysis"`` means "another AnalysisBlock's output"
    (p.70: feeding a tomography result into a reflection survey).
    ``data_type`` records what the *source* actually produces, so the typed
    connection check (p.71-72) can compare it against what this port wants
    without re-deriving it.
    """

    source_kind: SourceKind
    source_id: str
    data_type: str


@dataclass
class Stage:
    """One step inside an ``AnalysisBlock`` (p.55)."""

    id: str
    op_id: str
    display_name: str
    params: dict[str, Any] = field(default_factory=dict)
    overrides: dict[LaneId, Patch] = field(default_factory=dict)

    def override_for(self, lane_id: LaneId) -> Patch | None:
        return self.overrides.get(lane_id)


@dataclass
class AnalysisBlock:
    """One Group tool instance, with its stages and its input wiring."""

    id: BlockId
    op_id: str
    params: dict[str, Any] = field(default_factory=dict)
    stages: list[Stage] = field(default_factory=list)
    input_ports: dict[str, PortBinding] = field(default_factory=dict)
    expanded: bool = False
    """R13 (p.54-55): clicking the block opens its stage list."""

    def stage(self, stage_id: str) -> Stage:
        for stage in self.stages:
            if stage.id == stage_id:
                return stage
        raise KeyError(f"unknown stage id: {stage_id!r}")

    def find_stage(self, stage_id: str) -> Stage | None:
        for stage in self.stages:
            if stage.id == stage_id:
                return stage
        return None

    def upstream_analysis_ids(self) -> list[BlockId]:
        """AnalysisBlocks this one reads from (INV-8's edge set)."""
        return [
            BlockId(binding.source_id)
            for binding in self.input_ports.values()
            if binding.source_kind == "analysis"
        ]


@dataclass
class GroupLane:
    """One folded column: a child ``Grid`` plus the analyses run on it."""

    id: LaneId
    name: str
    child: Grid
    order: int
    expanded: bool = False
    analyses: list[AnalysisBlock] = field(default_factory=list)

    # -- child lanes ---------------------------------------------------
    def member_lane_ids(self) -> list[LaneId]:
        """The folded lanes, in child display order (Data index order)."""
        return [lane.id for lane in self.child.lanes_by_order()]

    def member_count(self) -> int:
        return len(self.child.lanes)

    # -- analyses ------------------------------------------------------
    def analysis(self, block_id: BlockId) -> AnalysisBlock:
        for block in self.analyses:
            if block.id == block_id:
                return block
        raise KeyError(f"unknown analysis block id: {block_id!r}")

    def find_analysis(self, block_id: BlockId) -> AnalysisBlock | None:
        for block in self.analyses:
            if block.id == block_id:
                return block
        return None

    def __iter__(self) -> Iterator[AnalysisBlock]:
        return iter(self.analyses)
