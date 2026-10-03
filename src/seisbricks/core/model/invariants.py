"""Invariant checks for the Grid/Lane/Row/Block model (prompt1.md タスク4).

Two kinds of invariant live here:

* **Static** (INV-1, INV-2, INV-3): checkable from a single Grid snapshot.
  ``validate(grid)`` checks all three and raises ``InvariantViolation``
  (aggregating every failure found) if any fail.
* **Transitional** (INV-5, INV-6): properties of an *operation* (a span
  shrink / a lane reorder), not of a bare snapshot — there is no way to tell
  from a Grid alone whether a given Block's span "should" have been split,
  or whether a given Lane.order permutation preserved chains. These are
  exposed as standalone ``validate_*`` functions that commands
  (``app/commands.py``) use to build correct results, and that tests can
  call directly with a deliberately-broken "after" state to prove detection.

INV-4 is reserved for the rendering layer and is intentionally not
implemented here (see comment below).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from src.seisbricks.core.model.grid import Block, Grid
from src.seisbricks.core.model.ids import BlockId, LaneId

if TYPE_CHECKING:
    from src.seisbricks.core.model.group import AnalysisBlock, GroupLane


class InvariantViolation(Exception):
    """Raised by validate() with every violation message it found."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__("; ".join(violations))


# INV-4: 描画層ルール(番号予約)。core/model では検証しない。


def validate(grid: Grid) -> None:
    """Check INV-1, INV-2, INV-3 against a single Grid snapshot.

    Raises InvariantViolation with every failure found (not just the first).
    """
    violations: list[str] = []
    violations.extend(_check_inv1_row_alignment(grid))
    violations.extend(_check_inv2_non_overlap(grid))
    violations.extend(_check_inv3_chain_domain(grid))
    violations.extend(_check_group_lanes(grid))
    # INV-8 はドキュメント全体で一度だけ。解析どうしの接続はグループを
    # またげる (p.70) ので、1 グループ分の analyses だけを見ると、他グループ
    # への正当な参照が「未知のブロック」に見えてしまう。
    violations.extend(validate_acyclic(_all_analyses(grid), raise_on_violation=False))
    if violations:
        raise InvariantViolation(violations)


def _check_group_lanes(grid: Grid) -> list[str]:
    """Recurse INV-1/2/3 into every child Grid, and check INV-8 per group.

    A folded chain is still a chain: nothing about being inside a GroupLane
    makes an overlapping span or a dangling lane reference acceptable.
    Checking it from ``validate`` means ``Document.apply`` covers group
    edits with no extra call site.
    """
    violations: list[str] = []
    orders: dict[int, int] = {}
    for lane in grid.lanes:
        orders[lane.order] = orders.get(lane.order, 0) + 1
    for group in grid.group_lanes:
        orders[group.order] = orders.get(group.order, 0) + 1
        violations.extend(_check_inv1_row_alignment(group.child))
        violations.extend(_check_inv2_non_overlap(group.child))
        violations.extend(_check_inv3_chain_domain(group.child))
        violations.extend(_check_group_lanes(group.child))
    for order, count in orders.items():
        if count > 1:
            violations.append(
                f"INV-7: display order {order} is claimed by {count} columns"
            )
    return violations


def _all_analyses(grid: Grid) -> list["AnalysisBlock"]:
    blocks: list["AnalysisBlock"] = []
    for group in grid.group_lanes:
        blocks.extend(group.analyses)
        blocks.extend(_all_analyses(group.child))
    return blocks


# ---------------------------------------------------------------- INV-7


def validate_group_fold(
    before: Grid,
    after: Grid,
    folded: set[LaneId],
    group_lane_id: LaneId,
) -> None:
    """INV-7 (グループ畳み込み).

    Three claims, all checkable by comparing the two snapshots:

    1. every folded lane left the parent grid and reappeared, unchanged, in
       the new GroupLane's child grid;
    2. every folded lane's *chain* survived the move intact — a Block that
       covered both folded and unfolded lanes must have been split, not
       dropped, so ``chains()`` for a folded lane reads the same op sequence
       before and after;
    3. **上位の他 lane は不変**: the lanes that were not folded keep their
       id, order and their own chains.
    """
    violations: list[str] = []

    group = after.find_group_lane(group_lane_id)
    if group is None:
        raise InvariantViolation(
            [f"INV-7: group lane {group_lane_id!r} is missing after the fold"]
        )

    still_in_parent = folded & {lane.id for lane in after.lanes}
    if still_in_parent:
        violations.append(
            f"INV-7: folded lane(s) {sorted(still_in_parent)!r} are still in "
            "the parent grid"
        )

    child_lanes = {lane.id for lane in group.child.lanes}
    if child_lanes != folded:
        violations.append(
            f"INV-7: child grid holds {sorted(child_lanes)!r}, expected "
            f"{sorted(folded)!r}"
        )

    before_chains = before.chains()
    after_chains = {**after.chains(), **group.child.chains()}
    for lane_id in sorted(folded | {lane.id for lane in before.lanes}):
        if lane_id not in before_chains:
            continue
        expected = [(block.op_id, _params_key(block)) for block in before_chains[lane_id]]
        got = [
            (block.op_id, _params_key(block))
            for block in after_chains.get(lane_id, [])
        ]
        if expected != got:
            where = "folded" if lane_id in folded else "untouched"
            violations.append(
                f"INV-7: {where} lane {lane_id!r} chain changed: "
                f"{expected!r} -> {got!r}"
            )

    # 「上位の他 lane は不変」= *相対順序* が変わらないこと。畳み込みは列を
    # 減らすので order の整数値は詰め直される (0..n-1 を保つのは表示側の
    # 前提)。整数一致を要求すると、正しい畳み込みまで違反扱いになる。
    kept = {lane.id for lane in before.lanes} - folded
    before_sequence = [
        lane.id for lane in sorted(before.lanes, key=lambda l: l.order)
        if lane.id in kept
    ]
    after_sequence = [
        lane.id for lane in sorted(after.lanes, key=lambda l: l.order)
        if lane.id in kept
    ]
    if before_sequence != after_sequence:
        violations.append(
            "INV-7: untouched lanes changed display order: "
            f"{before_sequence!r} -> {after_sequence!r}"
        )

    if violations:
        raise InvariantViolation(violations)


def _params_key(block: Block) -> tuple:
    return tuple(sorted((key, repr(value)) for key, value in block.params.items()))


# ---------------------------------------------------------------- INV-8


def _check_inv8_acyclic(group: "GroupLane") -> list[str]:
    """INV-8 (依存の一方向性): an AnalysisBlock graph must be a DAG."""
    return validate_acyclic(list(group.analyses), raise_on_violation=False)


def validate_acyclic(
    analyses: Sequence["AnalysisBlock"], *, raise_on_violation: bool = True
) -> list[str]:
    """INV-8: no cycles among AnalysisBlock ``input_ports`` edges.

    Wiring one analysis's output into another's input (p.70) is the whole
    point of typed connections, so the graph is genuinely a graph — and a
    cycle would make the manual ``Run`` recurse forever rather than merely
    produce a wrong answer.

    A *dangling* edge (a port wired to a block that does not exist, or no
    longer does) is deliberately **not** a violation. p.72's rule is that a
    bad connection produces a Caution at Run time and the analysis
    continues with its fallback; raising here instead would make deleting
    an upstream block corrupt the document. ``GroupExecutor.check_ports``
    reports it. Only a genuine cycle, which has no fallback behaviour to
    continue with, is refused.
    """
    edges: dict[BlockId, list[BlockId]] = {
        block.id: block.upstream_analysis_ids() for block in analyses
    }
    known = set(edges)
    violations: list[str] = []

    WHITE, GREY, BLACK = 0, 1, 2
    color: dict[BlockId, int] = {block_id: WHITE for block_id in edges}

    def visit(node: BlockId, path: list[BlockId]) -> None:
        color[node] = GREY
        for upstream in edges.get(node, []):
            if upstream not in known:
                continue  # 未接続/削除済み: Run 時の Caution 扱い (p.72)
            if color[upstream] == GREY:
                cycle = [*path, node, upstream]
                violations.append(f"INV-8: dependency cycle {cycle!r}")
            elif color[upstream] == WHITE:
                visit(upstream, [*path, node])
        color[node] = BLACK

    for block_id in edges:
        if color[block_id] == WHITE:
            visit(block_id, [])

    if violations and raise_on_violation:
        raise InvariantViolation(violations)
    return violations


def _check_inv1_row_alignment(grid: Grid) -> list[str]:
    """INV-1: every Row.index in grid.rows is unique.

    Block carries no row_index field of its own (see model_class.svg), so
    "all Blocks in a Row share the same row.index" can only mean that each
    index unambiguously identifies a single Row object in the grid.
    """
    seen: dict[int, int] = {}
    violations = []
    for row in grid.rows:
        seen[row.index] = seen.get(row.index, 0) + 1
    for index, count in seen.items():
        if count > 1:
            violations.append(
                f"INV-1: row index {index} is used by {count} Row objects"
            )
    return violations


def _check_inv2_non_overlap(grid: Grid) -> list[str]:
    """INV-2: no two Blocks in the same Row share a lane in their span."""
    violations = []
    for row in grid.rows:
        seen: dict[LaneId, Block] = {}
        for block in row.blocks:
            for lane_id in block.span:
                other = seen.get(lane_id)
                if other is not None and other is not block:
                    violations.append(
                        f"INV-2: row {row.index}: blocks {other.id!r} and "
                        f"{block.id!r} both cover lane {lane_id!r}"
                    )
                seen[lane_id] = block
    return violations


def _check_inv3_chain_domain(grid: Grid) -> list[str]:
    """INV-3: every lane a Block's span names must exist in the grid.

    chains() is only defined over lanes that exist; a span referencing a
    lane that has since been removed from the grid is a corrupted chain
    definition (chains() would silently drop it).
    """
    known = {lane.id for lane in grid.lanes}
    violations = []
    for row in grid.rows:
        for block in row.blocks:
            unknown = block.span - known
            if unknown:
                violations.append(
                    f"INV-3: row {row.index}: block {block.id!r} spans "
                    f"unknown lane(s) {sorted(unknown)!r}"
                )
    return violations


def connected_components(
    lane_ids: Iterable[LaneId], lane_order: Sequence[LaneId]
) -> list[set[LaneId]]:
    """Group ``lane_ids`` into maximal runs contiguous in ``lane_order``.

    Used by ShrinkSpan (INV-5) to decide how a reduced span must be split.
    Lanes in ``lane_ids`` that aren't present in ``lane_order`` are ignored.
    """
    positions = {lane_id: i for i, lane_id in enumerate(lane_order)}
    members = sorted((positions[lid] for lid in lane_ids if lid in positions))
    if not members:
        return []
    components: list[list[int]] = [[members[0]]]
    for pos in members[1:]:
        if pos == components[-1][-1] + 1:
            components[-1].append(pos)
        else:
            components.append([pos])
    return [{lane_order[pos] for pos in comp} for comp in components]


def validate_split(
    original_span: set[LaneId],
    removed: set[LaneId],
    lane_order: Sequence[LaneId],
    result_spans: list[set[LaneId]],
) -> None:
    """INV-5: a span shrink must split the remainder into display-order-
    contiguous components, one new Block span per component.

    Raises InvariantViolation if ``result_spans`` doesn't match the expected
    partition of ``original_span - removed``.
    """
    remaining = original_span - removed
    expected = connected_components(remaining, lane_order)
    got_union: set[LaneId] = set()
    for s in result_spans:
        got_union |= s
    violations: list[str] = []
    if got_union != remaining:
        violations.append(
            "INV-5: split result covers "
            f"{sorted(got_union)!r}, expected {sorted(remaining)!r}"
        )
    expected_as_sets = {frozenset(c) for c in expected}
    got_as_sets = {frozenset(s) for s in result_spans if s}
    if expected_as_sets != got_as_sets:
        violations.append(
            "INV-5: split produced components "
            f"{[sorted(s) for s in got_as_sets]!r}, expected "
            f"{[sorted(s) for s in expected_as_sets]!r} "
            "(display-order-contiguous runs)"
        )
    if violations:
        raise InvariantViolation(violations)


def validate_reorder(before: Grid, after: Grid) -> None:
    """INV-6: a Lane.order change must not alter span/params/chains.

    Compares block identities (id/op_id/params/span) row by row and the
    per-lane chains() output between ``before`` and ``after``.
    """
    violations: list[str] = []

    def _snapshot(grid: Grid) -> dict[int, list[tuple]]:
        return {
            row.index: sorted(
                (b.id, b.op_id, tuple(sorted(b.params.items())), frozenset(b.span))
                for b in row.blocks
            )
            for row in grid.rows
        }

    if _snapshot(before) != _snapshot(after):
        violations.append("INV-6: reorder changed block id/op_id/params/span")

    def _chains_snapshot(grid: Grid) -> dict[LaneId, list[tuple]]:
        return {
            lane_id: [(b.id, b.op_id) for b in blocks]
            for lane_id, blocks in grid.chains().items()
        }

    if _chains_snapshot(before) != _chains_snapshot(after):
        violations.append("INV-6: reorder changed chains()")

    if violations:
        raise InvariantViolation(violations)
