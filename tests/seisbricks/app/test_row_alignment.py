"""R6 行整列 / INV-1 (prompt4.md タスク2).

The mock's own sequence (``Seismo_UI.pdf`` p.16-23) is the specification,
so these walk it step by step: two ``High-pass`` boxes must end up in the
same row, and the ``Gain`` that follows must not.
"""

from __future__ import annotations

from src.seisbricks.app.row_alignment import chain_tip_row, plan_row_for
from src.seisbricks.core.model.grid import Block, Grid, Lane, Row
from src.seisbricks.core.model.ids import BlockId, LaneId

A, B, C = LaneId("A"), LaneId("B"), LaneId("C")


class _FakeShotDataRef:
    def fingerprint(self) -> str:
        return "fake"

    def load(self):
        return None

    @property
    def geometry(self):
        return None


def _grid(*rows: Row) -> Grid:
    lanes = [
        Lane(id=lane_id, data=_FakeShotDataRef(), order=index)
        for index, lane_id in enumerate((A, B, C))
    ]
    return Grid(lanes=lanes, rows=list(rows))


def _block(name: str, *span: LaneId) -> Block:
    return Block(id=BlockId(name), op_id="op", params={}, span=set(span))


def test_first_tool_on_an_empty_grid_creates_row_zero():
    placement = plan_row_for(_grid(), {A})
    assert placement == plan_row_for(_grid(), {A})
    assert placement.row_index == 0
    assert placement.is_new_row and placement.reason == "appended"


def test_second_lane_is_absorbed_into_the_aligned_row():
    """PDF p.16-17: data 2 の High-pass は data 1 と同じ行に並ぶ。"""
    grid = _grid(Row(index=0, blocks=[_block("hp1", A)]))
    placement = plan_row_for(grid, {B})
    assert placement.row_index == 0
    assert placement.absorbed and not placement.is_new_row


def test_a_lanes_own_chain_tip_forces_a_new_row():
    """PDF p.19-21: data 2 に Gain を足すと、その下に新しい行ができる。"""
    grid = _grid(Row(index=0, blocks=[_block("hp", A, B)]))
    placement = plan_row_for(grid, {B})
    assert placement.row_index == 1
    assert placement.is_new_row and placement.reason == "appended"


def test_the_row_after_the_tip_is_reused_by_the_other_lane():
    """PDF p.22-23: data 1 の Gain は data 2 の Gain と同じ行に入る。"""
    grid = _grid(
        Row(index=0, blocks=[_block("hp", A, B)]),
        Row(index=1, blocks=[_block("gain", B)]),
    )
    placement = plan_row_for(grid, {A})
    assert placement.row_index == 1
    assert placement.absorbed


def test_a_new_block_never_lands_before_a_lanes_existing_chain_tip():
    """Sparse/out-of-order rows: 行順 = そのレーンの適用順 (INV-3)。

    A のチェーンは row 0 と row 5 で終わっている。row 1-4 は A を含まない
    ので「衝突しない最初の行」は row 1 だが、そこに入れると A の chain が
    row 5 の手前に割り込み、適用順が入れ替わってしまう。
    """
    grid = _grid(
        Row(index=0, blocks=[_block("r0", A)]),
        Row(index=1, blocks=[_block("r1", B)]),
        Row(index=5, blocks=[_block("r5", A)]),
    )
    assert chain_tip_row(grid, {A}) == 5
    placement = plan_row_for(grid, {A})
    assert placement.row_index == 6
    assert placement.is_new_row


def test_a_multi_lane_span_uses_the_highest_tip_of_its_lanes():
    grid = _grid(
        Row(index=0, blocks=[_block("r0", A)]),
        Row(index=1, blocks=[_block("r1", B)]),
        Row(index=2, blocks=[_block("r2", C)]),
    )
    assert chain_tip_row(grid, {A, B}) == 1
    # row 2 は A も B も含まないので吸収できる
    assert plan_row_for(grid, {A, B}).row_index == 2
    # 3 レーン全部なら tip は row 2、その先は無いので新しい行
    assert plan_row_for(grid, {A, B, C}).row_index == 3


def test_document_delegates_to_the_same_rule():
    from src.seisbricks.app.document import Document

    grid = _grid(
        Row(index=0, blocks=[_block("r0", A)]),
        Row(index=5, blocks=[_block("r5", A)]),
    )
    assert Document(grid).next_free_row_index({A}) == 6


# -- 空 Row (prompt13, v3 p.1 項目1) -----------------------------------------
def test_an_empty_row_after_the_tip_is_the_one_the_new_block_lands_in():
    """v3 p.1 の意図そのもの: 「row の前後にフィルタを置きたい」。

    ``plan_row_for`` は「チェーン先端より後ろにある最初の Row」を返すだけで、
    その Row が空かどうかは見ていない —— つまり ``InsertRow`` で空 Row を
    作れば、次の 設置 はそこに吸い込まれる。項目 1 がモデル側で既に
    満たされていることの確認 (View 側で特別扱いを足さない根拠)。
    """
    grid = _grid(
        Row(index=0, blocks=[_block("b0", A)]),
        Row(index=1, blocks=[]),
    )

    placement = plan_row_for(grid, [A])

    assert placement.row_index == 1
    assert placement.absorbed is True
    assert placement.is_new_row is False


def test_an_empty_row_before_the_tip_is_never_chosen():
    """先端より*前*の空 Row は選ばれない —— 前に置く操作は prompt14 の担当。

    ここで前を選んでしまうと、その lane の op 順が黙って入れ替わる
    (``Row.index`` の大小 = 実行順)。「row 0 の前に置きたい」は
    「先に空 row を作ってから、その row を指名して置く」で叶える。
    """
    grid = _grid(
        Row(index=0, blocks=[]),
        Row(index=1, blocks=[_block("b0", A)]),
    )

    placement = plan_row_for(grid, [A])

    assert placement.row_index == 2
    assert placement.is_new_row is True
    assert chain_tip_row(grid, [A]) == 1


def test_an_empty_row_is_free_for_a_lane_that_has_nothing_yet():
    """空 Row は「まだ何も無い lane」にとっても row 0 の候補になる。"""
    grid = _grid(
        Row(index=0, blocks=[]),
        Row(index=1, blocks=[_block("b0", A)]),
    )

    placement = plan_row_for(grid, [B])

    assert placement.row_index == 0
    assert placement.absorbed is True


# ================ prompt12: child Grid の Row.index は root と独立 =========
def test_a_child_grids_row_numbering_is_independent_of_the_root():
    """root の row が 5 本あっても、child の 1 本目は ``0``。

    ``Document.next_free_row_index`` が root で数えていた頃は、グループの
    中に置く最初のブロックが row 5 に飛んでいた —— ``Row.index`` の大小は
    実行順なので、これは「空の行を 5 本先に作った」のと同じ意味になる。
    """
    from src.seisbricks.app.document import Document
    from src.seisbricks.core.model.group import GroupLane

    child_lane = Lane(id=C, data=_FakeShotDataRef(), order=0)
    child = Grid(lanes=[child_lane], rows=[])
    root = Grid(
        lanes=[
            Lane(id=A, data=_FakeShotDataRef(), order=0),
            Lane(id=B, data=_FakeShotDataRef(), order=1),
        ],
        rows=[Row(index=i, blocks=[]) for i in range(5)],
    )
    root.group_lanes.append(
        GroupLane(id=LaneId("G1"), name="Group1", child=child, order=2)
    )
    document = Document(root)

    assert document.next_free_row_index({C}) == 0
    # root 側は従来どおり「チェーン先端より後ろの最初の Row」
    assert document.next_free_row_index({A}) == 0


def test_a_child_grids_row_numbering_follows_its_own_chain_tip():
    """child の中でも R6 はそのまま働く —— 数える相手が child なだけ。"""
    from src.seisbricks.app.document import Document
    from src.seisbricks.core.model.group import GroupLane

    child_lane = Lane(id=C, data=_FakeShotDataRef(), order=0)
    child = Grid(
        lanes=[child_lane],
        rows=[Row(index=0, blocks=[Block(BlockId("c0"), "op", {}, {C})])],
    )
    root = Grid(
        lanes=[Lane(id=A, data=_FakeShotDataRef(), order=0)],
        rows=[Row(index=i, blocks=[]) for i in range(5)],
    )
    root.group_lanes.append(
        GroupLane(id=LaneId("G1"), name="Group1", child=child, order=1)
    )
    document = Document(root)

    # child の先端は row 0 なので、次は 1 —— root の 5 本には引きずられない
    assert document.next_free_row_index({C}) == 1
