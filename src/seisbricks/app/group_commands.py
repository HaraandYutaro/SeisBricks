"""Commands for the group half of the model (prompt6.md タスク1).

Same contract as ``app/commands.py``: ``do()`` mutates the Grid in place,
``undo()`` restores the exact prior state, and ``Document.apply`` runs
``validate()`` after each. They live in their own module only because the
group model is its own file; ``Command`` is the same base class.

``MakeGroup`` snapshots the parent grid's lane and row lists wholesale
rather than trying to invert the fold step by step. The fold moves lanes,
moves whole Blocks, and *splits* Blocks that straddle the boundary; undoing
that by replaying inverse operations would need a fourth representation of
INV-5's splitting rule, and the grids this operates on are tens of objects.

**fs consistency is not enforced here.** ``GroupProcesser.__init__`` rejects
a mismatched ``fs`` by raising, and prompt6.md requires the UI to explain
the reason *without issuing a Command at all* — so the check is a
precondition (:func:`check_group_precondition`) the controller runs first,
not an exception thrown from inside ``do()``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Iterable

from src.seisbricks.app.commands import Command
from src.seisbricks.core.model.grid import Block, Grid, Lane, Row
from src.seisbricks.core.model.group import (
    AnalysisBlock,
    GroupLane,
    Patch,
    PortBinding,
    Stage,
)
from src.seisbricks.core.model.ids import BlockId, LaneId


def _new_id() -> str:
    return uuid.uuid4().hex


# ---------------------------------------------------------------- 事前条件


@dataclass(frozen=True)
class GroupPrecondition:
    """The answer to "can these lanes be grouped?" (prompt6.md タスク1).

    ``axes_by_lane`` / ``common_axes`` are prompt11.md タスク1's half of the
    answer: ``UImodify_v2.pdf`` p.6 lists 「データ取得軸の不一致」 beside the
    fs mismatch as a reason the fold is refused, and the dialog has to be
    able to say *which* column is the odd one out.
    """

    ok: bool
    reason: str = ""
    fs_by_lane: dict[LaneId, float | None] = None  # type: ignore[assignment]
    axes_by_lane: dict[LaneId, frozenset[str] | None] = None  # type: ignore[assignment]
    common_axes: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.fs_by_lane is None:
            object.__setattr__(self, "fs_by_lane", {})
        if self.axes_by_lane is None:
            object.__setattr__(self, "axes_by_lane", {})


def resolve_fs(ref: Any) -> float | None:
    """The sampling frequency behind a ``ShotDataRef``, cheaply if possible.

    ``ShotDataRef`` does not promise an ``fs``, so this tries the ref itself
    first (``SyntheticShotDataRef`` and friends expose one without touching
    the disk) and only falls back to ``load()``. A ref that cannot produce
    one at all yields ``None``, which
    :func:`check_group_precondition` reports rather than guesses about.
    """
    fs = getattr(ref, "fs", None)
    if fs is not None:
        try:
            return float(fs)
        except (TypeError, ValueError):
            return None
    try:
        loaded = ref.load()
    except Exception:  # noqa: BLE001 - a broken ref is a *reason*, not a crash
        return None
    fs = getattr(loaded, "fs", None)
    try:
        return float(fs) if fs is not None else None
    except (TypeError, ValueError):
        return None


AXIS_NAMES = ("x", "y", "z")
"""The acquisition axes ``GroupProcesser._check_consistency_axis`` looks for.

That method (``src/processor/group_processor.py:143``) asks
``hasattr(data, ax)`` for exactly these three, because
``SingleProcesser._input_axis`` only sets ``self.x`` / ``self.y`` / ``self.z``
for the keys the npz actually carries. So "which axes does this record
have" is literally "which of these three attributes exist"."""


def resolve_axes(ref: Any) -> frozenset[str] | None:
    """The acquisition axes behind a ``ShotDataRef``, cheaply if possible.

    Same shape as :func:`resolve_fs` — ref attribute first, ``load()`` only
    as a fallback — but note that *today every ref takes the fallback*:
    neither ``SyntheticShotDataRef`` nor ``NpzShotDataRef`` exposes the axis
    set, and ``geometry.channels.axis`` is **not** it (that is a single
    "which waveform axis the position arrays line up 1:1 with", picked by
    count-matching in ``geometry_bridge._infer_channel_axis``, not the set
    of axes recorded). The ref-side branch is here so a ref that *can*
    answer without materialising arrays — an ``NpzShotDataRef`` reading
    ``np.load(path).files``, say — only has to grow an ``axes`` property.

    ``None`` means "cannot tell", which
    :func:`check_group_precondition` reports rather than guesses about. A
    record carrying none of the three is also ``None``: an object with no
    ``x``/``y``/``z`` at all is not a shot record, so treating it as "has no
    axes" would report the wrong reason.
    """
    declared = getattr(ref, "axes", None)
    if declared is not None:
        try:
            axes = frozenset(str(axis) for axis in declared) & frozenset(AXIS_NAMES)
        except TypeError:
            return None
        return axes or None
    try:
        loaded = ref.load()
    except Exception:  # noqa: BLE001 - a broken ref is a *reason*, not a crash
        return None
    axes = frozenset(axis for axis in AXIS_NAMES if hasattr(loaded, axis))
    return axes or None


def check_group_precondition(
    grid: Grid, lane_ids: Iterable[LaneId]
) -> GroupPrecondition:
    """``GroupProcesser.__init__``'s ``_check_consistency_fs``, up front.

    The existing constructor raises ``ValueError("Sampling frequency
    mismatch.")`` when two records disagree, which would surface in the GUI
    as a failed run *after* the grid had already been rearranged. Checking
    here means a mismatched selection never becomes a Command
    (prompt6.md 既存コード実測メモ: "例外を握り潰さない" — the reason is
    shown, not swallowed).

    prompt11.md タスク1 adds the second half of ``UImodify_v2.pdf`` p.6's
    reason list, 「データ取得軸の不一致」. That one has no counterpart inside
    ``GroupProcesser``: ``_check_consistency_axis()`` only *reports* a
    ``{"x": bool, ...}`` map and never raises, so a selection with no axis in
    common would fold happily and fail later, somewhere else. It is a UI
    precondition by construction, not a mirror of an existing exception.
    """
    wanted = [LaneId(str(lane_id)) for lane_id in lane_ids]
    if len(wanted) < 2:
        return GroupPrecondition(
            ok=False, reason="グループ化するにはデータ列を 2 つ以上選択してください。"
        )

    known = {lane.id: lane for lane in grid.lanes}
    missing = [lane_id for lane_id in wanted if lane_id not in known]
    if missing:
        return GroupPrecondition(
            ok=False,
            reason=f"グリッドに存在しないデータ列が含まれています: {missing!r}",
        )

    fs_by_lane: dict[LaneId, float | None] = {
        lane_id: resolve_fs(known[lane_id].data) for lane_id in wanted
    }

    unknown = [lane_id for lane_id, fs in fs_by_lane.items() if fs is None]
    if unknown:
        names = ", ".join(_lane_name(known[lane_id]) for lane_id in unknown)
        return GroupPrecondition(
            ok=False,
            reason=(
                f"サンプリング周波数を取得できないデータ列があります: {names}。"
                "グループ化には全列の fs が必要です。"
            ),
            fs_by_lane=fs_by_lane,
        )

    distinct = sorted({fs for fs in fs_by_lane.values() if fs is not None})
    if len(distinct) > 1:
        detail = ", ".join(
            f"{_lane_name(known[lane_id])}={fs_by_lane[lane_id]:g} Hz"
            for lane_id in wanted
        )
        return GroupPrecondition(
            ok=False,
            reason=(
                "サンプリング周波数が一致しないためグループ化できません "
                f"({detail})。GroupProcesser は全レコードの fs 一致を要求します。"
            ),
            fs_by_lane=fs_by_lane,
        )

    # -- 取得軸 (prompt11.md タスク1, UImodify_v2.pdf p.6) ---------------
    # fs の *後* に見る: p.6 の理由書きが fs 不一致と並記であるうえ、既存
    # テストが fs 側の文言に依存しているので、両方おかしい選択では今までと
    # 同じ理由が出る必要がある。
    axes_by_lane: dict[LaneId, frozenset[str] | None] = {
        lane_id: resolve_axes(known[lane_id].data) for lane_id in wanted
    }

    unreadable = [lane_id for lane_id, axes in axes_by_lane.items() if axes is None]
    if unreadable:
        names = ", ".join(_lane_name(known[lane_id]) for lane_id in unreadable)
        return GroupPrecondition(
            ok=False,
            reason=(
                f"データ取得軸を取得できないデータ列があります: {names}。"
                "グループ化には全列の取得軸が必要です。"
            ),
            fs_by_lane=fs_by_lane,
            axes_by_lane=axes_by_lane,
        )

    common_axes = frozenset.intersection(
        *(axes for axes in axes_by_lane.values() if axes is not None)
    )
    if not common_axes:
        # どの列が浮いているかを出す。共通部分が空だとしか言われなければ、
        # 4 列のうちどれを外せばよいのか判らない。
        detail = ", ".join(
            f"{_lane_name(known[lane_id])}={_axis_label(axes_by_lane[lane_id])}"
            for lane_id in wanted
        )
        return GroupPrecondition(
            ok=False,
            reason=(
                "全列に共通するデータ取得軸がないためグループ化できません "
                f"({detail})。GroupProcesser は全レコードに共通の取得軸を要求します。"
            ),
            fs_by_lane=fs_by_lane,
            axes_by_lane=axes_by_lane,
        )

    return GroupPrecondition(
        ok=True,
        fs_by_lane=fs_by_lane,
        axes_by_lane=axes_by_lane,
        common_axes=common_axes,
    )


def _axis_label(axes: frozenset[str] | None) -> str:
    return "[" + ",".join(sorted(axes or ())) + "]"


def _lane_name(lane: Lane) -> str:
    name = getattr(lane.data, "name", None)
    return str(name) if name else str(lane.id)[:8]


# ---------------------------------------------------------------- Commands


class MakeGroup(Command):
    """R11 (p.43-47): fold ``lane_ids`` and their chains into one GroupLane.

    A Block whose span straddles the boundary is *split*: the folded part
    moves into the child grid, the rest stays in the parent with the same
    ``BlockId``. That is what keeps INV-7's "上位の他 lane は不変" true —
    an unfolded lane's chain must not lose a step just because a neighbour
    was grouped — and, because the executor's fingerprint never includes
    ``BlockId`` (see ``core/engine/executor.py``), the unfolded lanes' nodes
    stay cache hits afterwards.
    """

    def __init__(
        self,
        lane_ids: Iterable[LaneId],
        name: str,
        *,
        group_lane_id: LaneId | None = None,
    ) -> None:
        self.lane_ids = {LaneId(str(lane_id)) for lane_id in lane_ids}
        self.name = name
        self.group_lane_id = group_lane_id or LaneId(_new_id())
        self._before_lanes: list[Lane] | None = None
        self._before_rows: list[Row] | None = None
        self._before_groups: list[GroupLane] | None = None
        self.group: GroupLane | None = None

    def do(self, grid: Grid) -> None:
        self._before_lanes = list(grid.lanes)
        self._before_rows = [Row(row.index, list(row.blocks)) for row in grid.rows]
        self._before_groups = list(grid.group_lanes)

        folded = [lane for lane in grid.lanes if lane.id in self.lane_ids]
        if not folded:
            raise KeyError(f"no such lanes to group: {sorted(self.lane_ids)!r}")

        # 折り畳んだ列は、いちばん左だった列の位置に GroupLane として残る
        # (p.47: 元の位置に "Group1" のバーが出る)。
        insert_order = min(lane.order for lane in folded)

        child = Grid(
            lanes=[
                Lane(id=lane.id, data=lane.data, order=position)
                for position, lane in enumerate(
                    sorted(folded, key=lambda lane: lane.order)
                )
            ]
        )
        child_rows: list[Row] = []

        for row in sorted(grid.rows, key=lambda r: r.index):
            child_blocks: list[Block] = []
            kept_blocks: list[Block] = []
            for block in row.blocks:
                inside = block.span & self.lane_ids
                outside = block.span - self.lane_ids
                if not inside:
                    kept_blocks.append(block)
                    continue
                if not outside:
                    child_blocks.append(block)
                    continue
                # 境界をまたぐブロック: 折り畳み側を複製し、親側は縮める。
                child_blocks.append(
                    Block(
                        id=BlockId(_new_id()),
                        op_id=block.op_id,
                        params=dict(block.params),
                        span=set(inside),
                    )
                )
                kept_blocks.append(
                    Block(
                        id=block.id,
                        op_id=block.op_id,
                        params=dict(block.params),
                        span=set(outside),
                    )
                )
            if child_blocks:
                child_rows.append(Row(index=row.index, blocks=child_blocks))
            row.blocks = kept_blocks

        child.rows = child_rows

        grid.lanes = [lane for lane in grid.lanes if lane.id not in self.lane_ids]
        grid.rows = [row for row in grid.rows if row.blocks]
        # 折り畳みで空いた列位置を詰める (表示順は連番のままにする)。
        self.group = GroupLane(
            id=self.group_lane_id,
            name=self.name,
            child=child,
            order=insert_order,
            expanded=False,
        )
        grid.group_lanes.append(self.group)
        _compact_orders(grid, pinned=(self.group.id, insert_order))

    def undo(self, grid: Grid) -> None:
        assert self._before_lanes is not None
        assert self._before_rows is not None
        assert self._before_groups is not None
        grid.lanes = list(self._before_lanes)
        grid.rows = [Row(row.index, list(row.blocks)) for row in self._before_rows]
        grid.group_lanes = list(self._before_groups)


def _compact_orders(grid: Grid, *, pinned: tuple[LaneId, int]) -> None:
    """Renumber ``order`` 0..n-1 while keeping the pinned column in place.

    The fold removes several columns at once, leaving gaps in the order
    sequence. Gaps are harmless to ``lanes_by_order()`` but they break the
    "display order == column index" assumption the view's hit-testing and
    the drop indicator rely on, so they are closed here.
    """
    pinned_id, pinned_order = pinned
    columns = sorted(grid.columns(), key=lambda column: (column.order, column.id != pinned_id))
    # 固定列を元の位置(左から数えて何番目だったか)に置き直す
    others = [column for column in columns if column.id != pinned_id]
    pinned_column = next(
        (column for column in columns if column.id == pinned_id), None
    )
    if pinned_column is None:
        for position, column in enumerate(others):
            column.order = position
        return
    before = [column for column in others if column.order < pinned_order]
    after = [column for column in others if column.order >= pinned_order]
    for position, column in enumerate([*before, pinned_column, *after]):
        column.order = position


class ToggleExpanded(Command):
    """R11/R13: open or close a GroupLane (p.47/49) or an AnalysisBlock
    (p.54/55). Undoable so the accordion participates in the undo stack
    like every other edit."""

    def __init__(
        self,
        target_id: str,
        *,
        analysis: bool = False,
        expanded: bool | None = None,
    ) -> None:
        self.target_id = target_id
        self.analysis = analysis
        self.expanded = expanded
        self._previous: bool | None = None

    def _target(self, grid: Grid):
        if self.analysis:
            block = find_analysis(grid, BlockId(self.target_id))
            if block is None:
                raise KeyError(f"unknown analysis block: {self.target_id!r}")
            return block
        group = find_group(grid, LaneId(self.target_id))
        if group is None:
            raise KeyError(f"unknown group lane: {self.target_id!r}")
        return group

    def do(self, grid: Grid) -> None:
        target = self._target(grid)
        self._previous = target.expanded
        target.expanded = (
            not target.expanded if self.expanded is None else self.expanded
        )

    def undo(self, grid: Grid) -> None:
        assert self._previous is not None
        self._target(grid).expanded = self._previous


class InsertAnalysisBlock(Command):
    """Attach one Group tool to a GroupLane (p.51).

    ``index`` は ``GroupLane.analyses`` への挿入位置 (plan45 §4.7 D6).
    ``None``(既定)は従来どおり末尾追加で、既存の呼び手は無改変で挙動が変わらない。
    範囲外の値は ``[0, len]`` にクランプする —— 描画とモデルのあいだに
    1 フレームのずれがあっても、ドロップが例外で落ちないほうがよい。
    """

    def __init__(
        self, group_lane_id: LaneId, block: AnalysisBlock, index: int | None = None
    ) -> None:
        self.group_lane_id = LaneId(str(group_lane_id))
        self.block = block
        self.index = index

    def do(self, grid: Grid) -> None:
        group = find_group(grid, self.group_lane_id)
        if group is None:
            raise KeyError(f"unknown group lane: {self.group_lane_id!r}")
        if self.index is None:
            group.analyses.append(self.block)
        else:
            group.analyses.insert(
                max(0, min(self.index, len(group.analyses))), self.block
            )

    def undo(self, grid: Grid) -> None:
        group = find_group(grid, self.group_lane_id)
        if group is not None and self.block in group.analyses:
            group.analyses.remove(self.block)


class RemoveAnalysisBlock(Command):
    def __init__(self, block_id: BlockId) -> None:
        self.block_id = BlockId(str(block_id))
        self._group: GroupLane | None = None
        self._block: AnalysisBlock | None = None
        self._index = 0

    def do(self, grid: Grid) -> None:
        for group in _iter_groups(grid):
            block = group.find_analysis(self.block_id)
            if block is not None:
                self._group = group
                self._block = block
                self._index = group.analyses.index(block)
                group.analyses.remove(block)
                return
        raise KeyError(f"unknown analysis block: {self.block_id!r}")

    def undo(self, grid: Grid) -> None:
        if self._group is not None and self._block is not None:
            self._group.analyses.insert(self._index, self._block)


class UpdateAnalysisParams(Command):
    def __init__(self, block_id: BlockId, params: dict[str, Any]) -> None:
        self.block_id = BlockId(str(block_id))
        self.params = dict(params)
        self._old: dict[str, Any] | None = None

    def do(self, grid: Grid) -> None:
        block = _require_analysis(grid, self.block_id)
        self._old = block.params
        block.params = dict(self.params)

    def undo(self, grid: Grid) -> None:
        assert self._old is not None
        _require_analysis(grid, self.block_id).params = self._old


class ApplyOverride(Command):
    """Write one lane's manual patch into one Stage (p.60-61 の ``Go``).

    This is the command ``PickDialog``'s ``Go`` produces — and the one
    ``cancel`` must *not* produce (受け入れ条件). ``patch=None`` clears an
    existing override, which is how "revert this lane to the automatic
    pick" is expressed without a second command type.
    """

    def __init__(
        self,
        block_id: BlockId,
        stage_id: str,
        lane_id: LaneId,
        patch: Patch | None,
    ) -> None:
        self.block_id = BlockId(str(block_id))
        self.stage_id = stage_id
        self.lane_id = LaneId(str(lane_id))
        self.patch = dict(patch) if patch is not None else None
        self._had = False
        self._old: Patch | None = None

    def do(self, grid: Grid) -> None:
        stage = _require_analysis(grid, self.block_id).stage(self.stage_id)
        self._had = self.lane_id in stage.overrides
        self._old = stage.overrides.get(self.lane_id)
        if self.patch is None:
            stage.overrides.pop(self.lane_id, None)
        else:
            stage.overrides[self.lane_id] = dict(self.patch)

    def undo(self, grid: Grid) -> None:
        stage = _require_analysis(grid, self.block_id).stage(self.stage_id)
        if self._had:
            stage.overrides[self.lane_id] = self._old  # type: ignore[assignment]
        else:
            stage.overrides.pop(self.lane_id, None)


class ConnectAnalysis(Command):
    """Wire something into one of an AnalysisBlock's input ports (p.70).

    The *type* check is not done here: p.72 requires a bad connection to be
    made, reported, and run with a fallback — refusing it in the Command
    would be the "kill" the mock rules out. INV-8 (no cycles) *is*
    enforced, via ``Document.apply``'s ``validate()``, because a cycle has
    no fallback behaviour to continue with.
    """

    def __init__(self, block_id: BlockId, port: str, binding: PortBinding | None) -> None:
        self.block_id = BlockId(str(block_id))
        self.port = port
        self.binding = binding
        self._had = False
        self._old: PortBinding | None = None

    def do(self, grid: Grid) -> None:
        block = _require_analysis(grid, self.block_id)
        self._had = self.port in block.input_ports
        self._old = block.input_ports.get(self.port)
        if self.binding is None:
            block.input_ports.pop(self.port, None)
        else:
            block.input_ports[self.port] = self.binding

    def undo(self, grid: Grid) -> None:
        block = _require_analysis(grid, self.block_id)
        if self._had:
            block.input_ports[self.port] = self._old  # type: ignore[assignment]
        else:
            block.input_ports.pop(self.port, None)


# ---------------------------------------------------------------- lookups


def _iter_groups(grid: Grid):
    """Every GroupLane at any depth (groups can nest, p.47's new grid)."""
    for group in grid.group_lanes:
        yield group
        yield from _iter_groups(group.child)


def find_group(grid: Grid, lane_id: LaneId) -> GroupLane | None:
    for group in _iter_groups(grid):
        if group.id == lane_id:
            return group
    return None


def find_analysis(grid: Grid, block_id: BlockId) -> AnalysisBlock | None:
    for group in _iter_groups(grid):
        block = group.find_analysis(block_id)
        if block is not None:
            return block
    return None


def find_analysis_group(grid: Grid, block_id: BlockId) -> GroupLane | None:
    for group in _iter_groups(grid):
        if group.find_analysis(block_id) is not None:
            return group
    return None


def _require_analysis(grid: Grid, block_id: BlockId) -> AnalysisBlock:
    block = find_analysis(grid, block_id)
    if block is None:
        raise KeyError(f"unknown analysis block: {block_id!r}")
    return block


def stages_from_specs(specs) -> list[Stage]:
    """Instantiate a Group tool's declared ``StageSpec``s for one block.

    Copies ``default_params`` per stage: the block owns its stages, so
    editing one block's picking parameters must not reach into the op's
    template or another block using the same op.
    """
    return [
        Stage(
            id=spec.id,
            op_id=spec.op_id,
            display_name=spec.display_name,
            params=dict(spec.default_params),
        )
        for spec in specs
    ]
