"""Editing commands for the Grid model (prompt1.md タスク5).

Each Command mutates a Grid in place via ``do()`` and must be able to
restore the exact prior state via ``undo()``. Commands trust their inputs to
keep the model within INV-1/2/3 (callers — the state machine test, and
eventually the UI — are responsible for only requesting valid edits);
ShrinkSpan additionally enforces INV-5 by construction using
``invariants.connected_components``.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any, Iterable, Sequence

from src.seisbricks.core.model.grid import Block, Grid, Lane, Row
from src.seisbricks.core.model.group import GroupLane
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.model.invariants import connected_components


def _new_block_id() -> BlockId:
    return BlockId(uuid.uuid4().hex)


def _locate_block(grid: Grid, block_id: BlockId) -> tuple[Grid, Row, Block]:
    """``(owning grid, row, block)`` for ``block_id`` at **any** depth.

    prompt16 が「移動」のために導入した (移動先が別 Grid なら INV-7 で
    断るために、まず所属 Grid を知る必要があった)。prompt12 では
    ``RemoveBlock`` / ``ExtendSpan`` / ``ShrinkSpan`` / ``UpdateParams`` も
    これを使う —— 展開したグループの中のブロックを編集できるということは、
    block id だけを持つ Command が root 以外の Grid も引けるということである。

    ``do`` で得た所属 Grid は ``undo`` まで控えておくこと ——
    ``grid.row(index)`` を root に向けて呼ぶと、子 Grid で消したブロックが
    同じ番号の **root の行**に復活する。
    """
    for row in grid.rows:
        for block in row.blocks:
            if block.id == block_id:
                return grid, row, block
    for group in grid.group_lanes:
        try:
            return _locate_block(group.child, block_id)
        except KeyError:
            continue
    raise KeyError(f"unknown block id: {block_id!r}")


def _split_block_span(
    row: Row, block: Block, remove: set[LaneId], lane_order: Sequence[LaneId]
) -> list[Block]:
    """Remove ``remove`` from ``block``'s span, splitting per INV-5, and
    replace ``block`` in ``row.blocks`` in place with the result.

    Shared by ``ShrinkSpan`` (a block-level partial delete) and
    ``RemoveLane`` (a whole column disappearing, which the row's Blocks
    must react to exactly the same way) so the two never disagree about
    how a span splits (prompt7.md 既存コード実測メモ).
    """
    remaining = block.span - remove
    components = connected_components(remaining, lane_order)

    index = row.blocks.index(block)
    row.blocks.pop(index)
    result_blocks = [
        Block(
            id=_new_block_id(),
            op_id=block.op_id,
            params=dict(block.params),
            span=component,
        )
        for component in components
    ]
    for offset, new_block in enumerate(result_blocks):
        row.blocks.insert(index + offset, new_block)
    return result_blocks


def _find_column(grid: Grid, column_id: object) -> Lane | GroupLane | None:
    for lane in grid.lanes:
        if lane.id == column_id:
            return lane
    for group in grid.group_lanes:
        if group.id == column_id:
            return group
    return None


def _recompact_orders(grid: Grid) -> dict[object, int]:
    """Renumber ``grid``'s columns (lanes + group lanes) 0..n-1, preserving
    relative order. Returns the pre-compaction ``id -> order`` map so a
    caller can undo it exactly (same rule as
    ``app/group_commands.py:_compact_orders``, without the "pinned column"
    complication that only ``MakeGroup`` needs)."""
    columns = sorted(grid.columns(), key=lambda column: column.order)
    old_orders = {column.id: column.order for column in columns}
    for position, column in enumerate(columns):
        column.order = position
    return old_orders


def _restore_orders(grid: Grid, old_orders: dict[object, int]) -> None:
    for column_id, old_order in old_orders.items():
        column = _find_column(grid, column_id)
        if column is not None:
            column.order = old_order


def _locate_lane_owner(
    grid: Grid, lane_id: LaneId, path: list[GroupLane] | None = None
) -> tuple[Grid, list[GroupLane]] | None:
    """Find the ``Grid`` (root or a ``GroupLane`` child, any depth) that
    holds ``lane_id``, plus the chain of ``GroupLane`` ancestors from the
    root down to (and including) its immediate parent."""
    if path is None:
        path = []
    if any(lane.id == lane_id for lane in grid.lanes):
        return grid, path
    for group in grid.group_lanes:
        found = _locate_lane_owner(group.child, lane_id, path + [group])
        if found is not None:
            return found
    return None


# ------------------------------------------------------------- Grid スコープ
# (prompt13.md タスク0)
#
# v3 の編集操作は「どの Grid を編集するのか」を必ず問う。root しか無かった
# 頃はその問いが暗黙で済んでいたが、prompt12 がグループの中を編集できるように
# する時点で、答えを出す場所がコード中に散っていると同じ修正を何度も繰り返す
# ことになる。**Grid を特定する手段はこの 2 つだけ**にして、prompt12 は
# この 2 つと、これを呼ぶ UI 側だけを書き換えれば済むようにしておく。

GridPath = tuple[LaneId, ...]
"""root から目的の Grid までの ``GroupLane`` id の並び。root は ``()``。

``Lane.id`` ではなく ``GroupLane.id`` の列であることに注意 —— 経路の各段は
「どの折り畳み列に入るか」であって「どのデータ列か」ではない。
"""


def resolve_path(root: Grid, path: GridPath = ()) -> Grid:
    """``path`` の指す Grid (``()`` なら ``root`` そのもの)。

    未知の ``GroupLane`` id は ``Grid.group_lane()`` がそのまま ``KeyError``
    にする —— 存在しない Grid を黙って root に読み替えると、``InsertRow`` が
    「意図しない Grid に行を足した」ことに誰も気づけない。
    """
    grid = root
    for lane_id in path:
        grid = grid.group_lane(lane_id).child
    return grid


def resolve_grid(root: Grid, span: Iterable[LaneId]) -> Grid:
    """``span`` の全 lane を含む Grid。

    グループの内と外を跨ぐブロックは作らせない (INV-7: 折り畳みは lane を
    子 Grid へ *移す*ので、跨いだ span は「どちらの Grid の行に入るのか」に
    答えが無い) —— 2 つ以上の Grid にまたがっていれば ``ValueError``。

    どの Grid にも居ない lane id は**黙って無視する**。span 全部が未知なら
    ``root`` を返す: Command はモデルを信頼する側 (モジュール docstring) で
    あり、まだ Grid に追加されていない lane を指す span を組み立てるのは
    呼び出し側の自由 —— ここで ``KeyError`` にすると、そういう Grid を直に
    組み立てるテストが「Grid の特定」とは無関係な理由で落ちる。
    """
    owners: list[Grid] = []
    for lane_id in span:
        located = _locate_lane_owner(root, lane_id)
        if located is None:
            continue
        owning_grid, _ancestors = located
        if not any(owning_grid is known for known in owners):
            owners.append(owning_grid)
    if len(owners) > 1:
        raise ValueError(
            "span がグループの内と外にまたがっています: "
            f"{sorted(str(lane_id) for lane_id in span)}"
        )
    return owners[0] if owners else root


class Command(ABC):
    """Base class for reversible Grid edits."""

    @abstractmethod
    def do(self, grid: Grid) -> None: ...

    @abstractmethod
    def undo(self, grid: Grid) -> None: ...


class InsertBlock(Command):
    """Insert ``block`` into the Row at ``row_index`` (creating the Row if
    it doesn't exist yet).

    The Row is looked up in the Grid that owns ``block.span`` (タスク0's
    ``resolve_grid``), not in the root: a block over folded lanes belongs in
    the child Grid those lanes moved into (INV-7). Today the UI only ever
    builds root spans, so this resolves to ``grid`` itself every time — it
    is written recursively anyway so prompt12 changes ``resolve_grid`` and
    its callers, not this command.
    """

    def __init__(self, row_index: int, block: Block) -> None:
        self.row_index = row_index
        self.block = block
        self._created_row = False

    def do(self, grid: Grid) -> None:
        target = resolve_grid(grid, self.block.span)
        try:
            row = target.row(self.row_index)
        except KeyError:
            row = Row(index=self.row_index)
            target.rows.append(row)
            self._created_row = True
        row.blocks.append(self.block)

    def undo(self, grid: Grid) -> None:
        target = resolve_grid(grid, self.block.span)
        row = target.row(self.row_index)
        row.blocks.remove(self.block)
        if self._created_row:
            target.rows.remove(row)


class InsertRow(Command):
    """表示ランク ``position`` の直前に空 Row を挿す (v3 p.1 項目1)。

    ``position`` は ``Row.index`` ではなく**表示ランク** ——
    ``sorted(grid.rows, key=index)`` の何番目の前か。``Grid.rows`` は疎で
    任意の index を持てるので (``RemoveLane`` は詰め直さない)、「row 0 と
    row 1 の間」を index で言い表す方法が無い。``position == len(rows)`` は
    末尾追加。

    ``Row.index`` の大小が**その lane の op 実行順**そのもの
    (``Grid.chains()``) なので、間に挿すには挿入点以降を +1 するしかない。
    ``RemoveLane`` の docstring が言う「never renumbered」は*削除*時の話で、
    INV-1 は一意性しか要求しない —— 挿入時に詰め直すのはそれと矛盾しない。

    空 Row は ``chains()`` から読み飛ばされるので、これ 1 つでは
    **どの lane の fingerprint も動かない** (= 再実行ノード 0)。
    """

    def __init__(self, position: int, path: GridPath = ()) -> None:
        self.position = position
        self.path: GridPath = tuple(path)
        self._inserted: Row | None = None
        self._shifted: list[tuple[Row, int]] = []
        """(Row, do 前の index)。undo は「+1 したものを -1 する」のではなく
        **控えた値を書き戻す** —— 途中で他の Command が index に触っても
        戻し先がぶれないのはこちらだけ。"""

    def do(self, grid: Grid) -> None:
        target = resolve_path(grid, self.path)
        rows = sorted(target.rows, key=lambda row: row.index)
        if not 0 <= self.position <= len(rows):
            raise ValueError(
                f"row position out of range: {self.position} (rows={len(rows)})"
            )

        if self.position < len(rows):
            new_index = rows[self.position].index
            list_position = target.rows.index(rows[self.position])
        else:
            new_index = max((row.index for row in rows), default=-1) + 1
            list_position = len(target.rows)

        # 昇順に並んだ末尾側をまとめて +1 する。元が狭義単調増加なので
        # +1 後も単調増加のままで、空いた ``new_index`` は直前の row の
        # index より大きく、ずらした先頭より小さい (INV-1 の一意性は保たれる)。
        self._shifted = [(row, row.index) for row in rows[self.position :]]
        for row, _old in self._shifted:
            row.index += 1

        self._inserted = Row(index=new_index)
        target.rows.insert(list_position, self._inserted)

    def undo(self, grid: Grid) -> None:
        assert self._inserted is not None
        target = resolve_path(grid, self.path)
        target.rows.remove(self._inserted)
        for row, old_index in self._shifted:
            row.index = old_index


class RemoveRow(Command):
    """空 Row を 1 本消す (prompt13 仕様確認事項(3)、ユーザ確認済み)。

    **空 Row 限定**。ブロックの載った行を消すのは R8 の削除経路
    (``ShrinkSpan`` / ``RemoveBlock``) の仕事で、そちらは分割規則 INV-5 を
    伴う —— 同じことを 2 通りに実装しないため、ここでは ``ValueError``。

    残った Row の index は**詰め直さない** (``RemoveLane`` と同じ規則)。
    INV-1 は一意性しか要求せず、表示は ``Row.index`` ではなく昇順ランクで
    行うので、抜けた番号は画面に出ない。
    """

    def __init__(self, row_index: int, path: GridPath = ()) -> None:
        self.row_index = row_index
        self.path: GridPath = tuple(path)
        self._row: Row | None = None
        self._list_position: int | None = None

    def do(self, grid: Grid) -> None:
        target = resolve_path(grid, self.path)
        row = target.row(self.row_index)  # 未知の index は KeyError
        if row.blocks:
            raise ValueError(
                f"row {self.row_index} is not empty "
                f"({len(row.blocks)} block(s)); use ShrinkSpan/RemoveBlock"
            )
        self._row = row
        self._list_position = target.rows.index(row)
        target.rows.remove(row)

    def undo(self, grid: Grid) -> None:
        assert self._row is not None and self._list_position is not None
        target = resolve_path(grid, self.path)
        target.rows.insert(self._list_position, self._row)


class RemoveBlock(Command):
    """Remove the block with id ``block_id`` from wherever it lives."""

    def __init__(self, block_id: BlockId) -> None:
        self.block_id = block_id
        self._row_index: int | None = None
        self._block: Block | None = None
        self._grid: Grid | None = None
        """所属 Grid。``undo`` が root の同番の行に戻さないための控え。"""

    def do(self, grid: Grid) -> None:
        owning_grid, row, block = _locate_block(grid, self.block_id)
        self._grid = owning_grid
        self._row_index = row.index
        self._block = block
        row.blocks.remove(block)

    def undo(self, grid: Grid) -> None:
        assert self._block is not None and self._row_index is not None
        assert self._grid is not None
        self._grid.row(self._row_index).blocks.append(self._block)


class MoveBlock(Command):
    """Move one block to another Row/span, **keeping its ``Block.id``**
    (``UImodify_v3.pdf`` p.3).

    p.3 says 「コピーが挿入され、元の位置にあったブロックは除去される」,
    which reads as ``RemoveBlock`` + ``InsertBlock``. That is not what this
    does, and the id is the reason (prompt16 仕様の確認事項(3)): a new id
    loses 調整モード's ``ParamDock.adjust_block_id``, loses the grid's
    ``_selected_block_id``, and makes 「undo で同じブロックに戻った」
    unprovable. A ``CompositeCommand`` of the two would keep the id if
    handed the same ``Block`` object, but ``RemoveBlock.undo()`` does
    ``row.blocks.append``, so the block would come back **at the end of its
    old row** — a different model state from the one the user undid.

    So the state to restore is spelled out here: the source ``Row.index``,
    the span, and the block's **position inside ``row.blocks``**.

    Two deliberate non-behaviours:

    * a source Row left empty is **kept**. Since prompt13 an empty Row is a
      legitimate state the user can create on purpose (``InsertRow``), so
      「移動したら行が消えた」 would destroy something they built. This is a
      different question from ``RemoveLane``'s cleanup, which only drops
      rows *that removal itself emptied* and is about a column ceasing to
      exist;
    * the destination Row is created when it does not exist (and removed
      again by ``undo``), exactly like ``InsertBlock``. The UI only ever
      drops onto drawn cells, so this arm is for model-level callers.
    """

    def __init__(
        self,
        block_id: BlockId,
        to_row_index: int,
        to_span: Iterable[LaneId],
    ) -> None:
        self.block_id = BlockId(str(block_id))
        self.to_row_index = int(to_row_index)
        self.to_span: set[LaneId] = {LaneId(str(lane_id)) for lane_id in to_span}
        self._grid: Grid | None = None
        self._block: Block | None = None
        self._from_row_index: int | None = None
        self._from_position: int | None = None
        """Index in ``row.blocks`` — restoring the row alone is not enough."""

        self._from_span: set[LaneId] | None = None
        self._created_row: Row | None = None

    def do(self, grid: Grid) -> None:
        owning_grid, row, block = _locate_block(grid, self.block_id)
        target_grid = resolve_grid(grid, self.to_span)
        if target_grid is not owning_grid:
            # INV-7: 折り畳みは lane を子 Grid へ *移す* ので、親から子へ
            # (あるいはその逆へ) 動かした先の「行」はもうそのブロックの
            # Grid の行ではない。root 限定の今の UI では発火しないが、
            # prompt12 が child Grid を触れるようにしたときここが効く。
            raise ValueError(
                f"block {self.block_id!r} cannot be moved into another Grid"
            )
        self._grid = owning_grid
        self._block = block
        self._from_row_index = row.index
        self._from_position = row.blocks.index(block)
        self._from_span = set(block.span)

        row.blocks.remove(block)
        block.span = set(self.to_span)
        try:
            target_row = owning_grid.row(self.to_row_index)
            self._created_row = None
        except KeyError:
            target_row = Row(index=self.to_row_index)
            owning_grid.rows.append(target_row)
            self._created_row = target_row
        target_row.blocks.append(block)

    def undo(self, grid: Grid) -> None:
        assert self._grid is not None and self._block is not None
        assert self._from_row_index is not None and self._from_position is not None
        assert self._from_span is not None
        owning_grid = self._grid
        owning_grid.row(self.to_row_index).blocks.remove(self._block)
        if self._created_row is not None:
            owning_grid.rows.remove(self._created_row)
            self._created_row = None
        self._block.span = set(self._from_span)
        source_row = owning_grid.row(self._from_row_index)
        source_row.blocks.insert(self._from_position, self._block)



class ExtendSpan(Command):
    """Add lane(s) to an existing block's span (R5 横伸張).

    A single right-edge drag can sweep across several columns at once
    (``Seismo_UI.pdf`` p.33-39), and prompt4.md requires one gesture to
    produce exactly one Command — hence ``lanes`` alongside the original
    single ``lane_id``.

    ``undo`` removes only the lanes this command actually *added*: dragging
    back over a lane the block already covered must not delete it on undo.
    """

    def __init__(
        self,
        block_id: BlockId,
        lane_id: LaneId | None = None,
        *,
        lanes: Iterable[LaneId] | None = None,
    ) -> None:
        self.block_id = block_id
        self.lane_id = lane_id
        self.lanes: set[LaneId] = set(lanes) if lanes is not None else set()
        if lane_id is not None:
            self.lanes.add(lane_id)
        self._added: set[LaneId] = set()

    def do(self, grid: Grid) -> None:
        _, _, block = _locate_block(grid, self.block_id)
        self._added = self.lanes - block.span
        block.span |= self._added

    def undo(self, grid: Grid) -> None:
        _, _, block = _locate_block(grid, self.block_id)
        block.span -= self._added


class ShrinkSpan(Command):
    """Remove ``remove`` from a block's span (INV-5: partial removal splits
    the remainder into display-order-contiguous new Blocks; copies params).

    If the removed lanes are only at one end of the span, the "split"
    degenerates into a single surviving Block (the end stays connected).
    If nothing remains, the block is simply removed.
    """

    def __init__(self, block_id: BlockId, remove: set[LaneId]) -> None:
        self.block_id = block_id
        self.remove = set(remove)
        self._row_index: int | None = None
        self._original_block: Block | None = None
        self.result_blocks: list[Block] = []
        self._grid: Grid | None = None
        """所属 Grid。分割の並び順は**その Grid の**列順で決まる。"""

    def do(self, grid: Grid) -> None:
        owning_grid, row, block = _locate_block(grid, self.block_id)
        self._grid = owning_grid
        self._row_index = row.index
        self._original_block = block
        lane_order = [lane.id for lane in owning_grid.lanes_by_order()]
        self.result_blocks = _split_block_span(row, block, self.remove, lane_order)

    def undo(self, grid: Grid) -> None:
        assert self._original_block is not None and self._row_index is not None
        assert self._grid is not None
        row = self._grid.row(self._row_index)
        if self.result_blocks:
            index = row.blocks.index(self.result_blocks[0])
            for new_block in self.result_blocks:
                row.blocks.remove(new_block)
        else:
            index = len(row.blocks)
        row.blocks.insert(index, self._original_block)


class ReorderLanes(Command):
    """Set Lane.order per ``new_order`` (a mapping of lane id -> order)."""

    def __init__(self, new_order: dict[LaneId, int]) -> None:
        self.new_order = dict(new_order)
        self._old_order: dict[LaneId, int] = {}

    def do(self, grid: Grid) -> None:
        for lane in grid.lanes:
            if lane.id in self.new_order:
                self._old_order[lane.id] = lane.order
                lane.order = self.new_order[lane.id]

    def undo(self, grid: Grid) -> None:
        for lane in grid.lanes:
            if lane.id in self._old_order:
                lane.order = self._old_order[lane.id]


class UpdateParams(Command):
    """Replace a block's params dict."""

    def __init__(self, block_id: BlockId, params: dict[str, Any]) -> None:
        self.block_id = block_id
        self.params = dict(params)
        self._old_params: dict[str, Any] | None = None

    def do(self, grid: Grid) -> None:
        _, _, block = _locate_block(grid, self.block_id)
        self._old_params = block.params
        block.params = dict(self.params)

    def undo(self, grid: Grid) -> None:
        assert self._old_params is not None
        _, _, block = _locate_block(grid, self.block_id)
        block.params = self._old_params


class RemoveLane(Command):
    """Remove one data column from the Grid entirely (prompt7.md タスク2).

    ``do()`` does, in order: (1) pull the ``Lane`` out of whichever grid
    owns it — the root or a ``GroupLane``'s child (INV-7) — (2) strip it
    from every ``Block`` span in that grid's rows, splitting non-contiguous
    remainders exactly like ``ShrinkSpan`` does (``_split_block_span``,
    shared rather than duplicated), (3) drop any Row left with no Blocks
    — **only rows this removal actually emptied**, tracked through
    ``touched``: an empty Row the user made on purpose (``InsertRow``,
    prompt13) is not in that set and survives a column delete —
    (4) re-compact ``Lane.order`` 0..n-1. If
    the lane was the last one in a ``GroupLane``'s child grid, the now-empty
    group is removed from *its* parent too — an empty group bar is not a
    thing the mock shows. A group left with 1 lane is **not** dissolved
    (that is a separate, explicit operation; doing it implicitly here would
    make Undo ambiguous about what it is restoring).

    ``Row.index`` values are never renumbered — INV-1 only requires
    uniqueness, and renumbering would fight ``next_free_row_index``.

    The split uses the lane order **as it was before the lane left the
    grid** (captured up front): a Block spanning three columns where the
    *middle* one is removed splits into two Blocks (the gap at the removed
    lane's old position breaks contiguity), while removing either *end*
    keeps the remainder as one Block — matching what ``ShrinkSpan`` would
    do for the same span if the lane were merely dropped from it rather
    than deleted outright.
    """

    def __init__(self, lane_id: LaneId) -> None:
        self.lane_id = LaneId(str(lane_id))
        self._owning_grid: Grid | None = None
        self._parent_group: GroupLane | None = None
        self._group_holder: Grid | None = None
        self._lane: Lane | None = None
        self._lane_index: int | None = None
        self._block_edits: list[tuple[int, Block, list[Block]]] = []
        self._removed_rows: list[tuple[int, Row]] = []
        self._old_orders: dict[object, int] = {}
        self._removed_group_index: int | None = None
        self._holder_old_orders: dict[object, int] | None = None

    def do(self, grid: Grid) -> None:
        located = _locate_lane_owner(grid, self.lane_id)
        if located is None:
            raise KeyError(f"unknown lane id: {self.lane_id!r}")
        owning_grid, ancestors = located
        self._owning_grid = owning_grid
        self._parent_group = ancestors[-1] if ancestors else None
        self._group_holder = ancestors[-2].child if len(ancestors) >= 2 else grid

        # 分割の判定は「lane がまだ居た頃の」表示順で行う (真ん中を消すと
        # 分割、端を消すと連結のまま、という INV-5 の規則を保つため)。
        lane_order = [lane.id for lane in owning_grid.lanes_by_order()]

        self._lane_index = next(
            i for i, lane in enumerate(owning_grid.lanes) if lane.id == self.lane_id
        )
        self._lane = owning_grid.lanes.pop(self._lane_index)

        self._block_edits = []
        self._removed_rows = []
        for row in list(owning_grid.rows):
            touched = [block for block in row.blocks if self.lane_id in block.span]
            if not touched:
                continue
            for block in touched:
                result_blocks = _split_block_span(
                    row, block, {self.lane_id}, lane_order
                )
                self._block_edits.append((row.index, block, result_blocks))
            if not row.blocks:
                row_position = owning_grid.rows.index(row)
                owning_grid.rows.remove(row)
                self._removed_rows.append((row_position, row))

        self._old_orders = _recompact_orders(owning_grid)

        self._removed_group_index = None
        self._holder_old_orders = None
        if self._parent_group is not None and not owning_grid.lanes:
            holder = self._group_holder
            assert holder is not None
            self._removed_group_index = holder.group_lanes.index(self._parent_group)
            holder.group_lanes.remove(self._parent_group)
            self._holder_old_orders = _recompact_orders(holder)

    def undo(self, grid: Grid) -> None:
        assert self._owning_grid is not None and self._lane is not None
        owning_grid = self._owning_grid

        if self._removed_group_index is not None:
            assert self._parent_group is not None and self._group_holder is not None
            holder = self._group_holder
            holder.group_lanes.insert(self._removed_group_index, self._parent_group)
            if self._holder_old_orders is not None:
                _restore_orders(holder, self._holder_old_orders)

        _restore_orders(owning_grid, self._old_orders)

        for row_position, row in reversed(self._removed_rows):
            owning_grid.rows.insert(row_position, row)

        for row_index, original_block, result_blocks in reversed(self._block_edits):
            row = owning_grid.row(row_index)
            if result_blocks:
                index = row.blocks.index(result_blocks[0])
                for new_block in result_blocks:
                    row.blocks.remove(new_block)
            else:
                index = len(row.blocks)
            row.blocks.insert(index, original_block)

        owning_grid.lanes.insert(self._lane_index, self._lane)


class CompositeCommand(Command):
    """Bundle several Commands into one Undo step (prompt7.md タスク4).

    ``do()`` runs them in order; ``undo()`` runs them in **reverse** order,
    the way nested transactions unwind. Used so a multi-lane keyboard/
    right-click delete is one ``Ctrl+Z`` away from being fully undone,
    instead of one per lane.
    """

    def __init__(self, commands: Iterable[Command]) -> None:
        self.commands: list[Command] = list(commands)

    def do(self, grid: Grid) -> None:
        for command in self.commands:
            command.do(grid)

    def undo(self, grid: Grid) -> None:
        for command in reversed(self.commands):
            command.undo(grid)
