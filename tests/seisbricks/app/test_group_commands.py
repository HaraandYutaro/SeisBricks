"""MakeGroup preconditions and the override commands (prompt6.md タスク1/5)."""

from __future__ import annotations

import pytest

from src.seisbricks.app.document import Document
from src.seisbricks.app.commands import RemoveLane
from src.seisbricks.app.group_commands import (
    ApplyOverride,
    ConnectAnalysis,
    InsertAnalysisBlock,
    MakeGroup,
    RemoveAnalysisBlock,
    UpdateAnalysisParams,
    check_group_precondition,
    resolve_axes,
    resolve_fs,
)
from src.seisbricks.core.model.grid import Grid, Lane
from src.seisbricks.core.model.group import AnalysisBlock, PortBinding, Stage
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.model.invariants import InvariantViolation


class FsRef:
    """A ref exposing ``fs`` directly (no disk read).

    ``y`` is here because ``load()`` returns ``self``, and
    ``check_group_precondition`` now also asks which acquisition axes the
    record has — ``hasattr(data, "y")`` is exactly what
    ``GroupProcesser._check_consistency_axis`` asks of a real
    ``SingleProcesser`` (prompt11.md タスク1). A double with no axis at all
    is not a shot record.
    """

    y = "waveform"

    def __init__(self, name: str, fs: float) -> None:
        self.name = name
        self.fs = fs

    def fingerprint(self) -> str:
        return f"fs:{self.name}:{self.fs}"

    def load(self):
        return self

    @property
    def geometry(self):
        return None


class LoadOnlyFsRef:
    """``fs`` only reachable through ``load()`` — the npz case."""

    def __init__(self, name: str, fs: float) -> None:
        self.name = name
        self._fs = fs

    def fingerprint(self) -> str:
        return f"load:{self.name}"

    def load(self):
        class Loaded:
            fs = self._fs
            y = "waveform"

        return Loaded()

    @property
    def geometry(self):
        return None


class NoFsRef:
    def __init__(self, name: str) -> None:
        self.name = name

    def fingerprint(self) -> str:
        return f"nofs:{self.name}"

    def load(self):
        return object()

    @property
    def geometry(self):
        return None


def _grid(refs) -> Grid:
    return Grid(
        lanes=[
            Lane(id=LaneId(f"L{i}"), data=ref, order=i) for i, ref in enumerate(refs)
        ]
    )


# --------------------------------------------------------- fs precondition
def test_make_group_is_refused_when_fs_differs():
    """既存コード実測メモ: GroupProcesser は全レコードの fs 一致を要求する.

    不一致なら Command を発行せず、理由 (どの列が何 Hz か) を提示する。
    """
    grid = _grid([FsRef("a", 10000.0), FsRef("b", 4000.0)])
    result = check_group_precondition(grid, [LaneId("L0"), LaneId("L1")])
    assert result.ok is False
    assert "サンプリング周波数が一致しない" in result.reason
    assert "a=10000 Hz" in result.reason and "b=4000 Hz" in result.reason


def test_make_group_is_allowed_when_fs_matches():
    grid = _grid([FsRef("a", 10000.0), FsRef("b", 10000.0)])
    assert check_group_precondition(grid, [LaneId("L0"), LaneId("L1")]).ok is True


def test_precondition_reads_fs_through_load_when_the_ref_has_none():
    grid = _grid([LoadOnlyFsRef("a", 8000.0), LoadOnlyFsRef("b", 8000.0)])
    result = check_group_precondition(grid, [LaneId("L0"), LaneId("L1")])
    assert result.ok is True
    assert result.fs_by_lane[LaneId("L0")] == 8000.0


def test_precondition_reports_an_unresolvable_fs_rather_than_guessing():
    grid = _grid([FsRef("a", 10000.0), NoFsRef("b")])
    result = check_group_precondition(grid, [LaneId("L0"), LaneId("L1")])
    assert result.ok is False
    assert "サンプリング周波数を取得できない" in result.reason
    assert "b" in result.reason


def test_precondition_requires_at_least_two_lanes():
    grid = _grid([FsRef("a", 1000.0)])
    assert check_group_precondition(grid, [LaneId("L0")]).ok is False


def test_precondition_rejects_unknown_lanes():
    grid = _grid([FsRef("a", 1000.0), FsRef("b", 1000.0)])
    result = check_group_precondition(grid, [LaneId("L0"), LaneId("nope")])
    assert result.ok is False
    assert "存在しない" in result.reason


# ---------------- order の詰め直し (prompt19: モデルは変えていないこと) ----
def test_make_group_still_compacts_orders_to_a_dense_sequence():
    """prompt19 は**幅**の話であって ``order`` の話ではない。

    v4 p.3 は畳んだ列を「何スロット分の幅で描くか」だけを変える。``order``
    は今までどおり「左から何番目の列か」の 0..n-1 のまま —— ビューの
    スロット計算はその並びの上に載っている。
    """
    grid = _grid([FsRef(name, 10000.0) for name in "abcde"])
    command = MakeGroup([LaneId("L1"), LaneId("L2"), LaneId("L3")], "Group1")

    command.do(grid)

    assert [column.order for column in grid.columns()] == [0, 1, 2]
    assert [type(column).__name__ for column in grid.columns()] == [
        "Lane",
        "GroupLane",
        "Lane",
    ]
    # グループはいちばん左だった列の位置に残る (p.47)
    assert command.group.order == 1
    assert command.group.member_count() == 3
    # 子は 0..n-1 で採番し直される
    assert [lane.order for lane in command.group.child.lanes_by_order()] == [0, 1, 2]


def test_undo_of_make_group_puts_the_columns_back_in_the_same_display_order():
    """畳んで戻したら、元の並びに戻ること。

    ``order`` の**数値**までは戻らない —— ``undo`` は畳む前の ``Lane`` を
    そのまま並べ直すだけで、``_compact_orders`` が書き換えた値は残る ——
    が、詰め直しは相対順を保つ操作なので**表示順**は元どおりになる。
    prompt19 が載っているのはこの表示順の上で、幅の話はここを変えない。
    """
    grid = _grid([FsRef(name, 10000.0) for name in "abcd"])
    before = [lane.id for lane in grid.lanes_by_order()]
    command = MakeGroup([LaneId("L0"), LaneId("L2")], "Group1")

    command.do(grid)
    command.undo(grid)

    assert grid.group_lanes == []
    assert [lane.id for lane in grid.lanes_by_order()] == before
    assert [column.id for column in grid.columns()] == before


# ------------------------------------------------------- 取得軸 precondition
class AxisRef:
    """A ref whose loaded record carries a chosen set of ``x``/``y``/``z``."""

    def __init__(self, name: str, axes: str, fs: float = 10000.0) -> None:
        self.name = name
        self.fs = fs
        self._axes = axes

    def fingerprint(self) -> str:
        return f"axis:{self.name}:{self._axes}"

    def load(self):
        loaded = type("Loaded", (), {})()
        for axis in self._axes:
            setattr(loaded, axis, f"{axis}-waveform")
        return loaded

    @property
    def geometry(self):
        return None


def test_make_group_is_refused_when_no_axis_is_common():
    """v2 p.6 の「データ取得軸の不一致」。理由には各列の軸集合を並べる."""
    grid = _grid([AxisRef("a", "xy"), AxisRef("b", "z")])
    result = check_group_precondition(grid, [LaneId("L0"), LaneId("L1")])

    assert result.ok is False
    assert "共通するデータ取得軸がない" in result.reason
    # どの列が浮いているかが判らないと直しようがない
    assert "a=[x,y]" in result.reason and "b=[z]" in result.reason
    assert result.axes_by_lane[LaneId("L0")] == frozenset({"x", "y"})
    assert result.common_axes == frozenset()


def test_make_group_is_allowed_when_one_axis_is_common():
    grid = _grid([AxisRef("a", "xy"), AxisRef("b", "yz")])
    result = check_group_precondition(grid, [LaneId("L0"), LaneId("L1")])

    assert result.ok is True
    assert result.common_axes == frozenset({"y"})


def test_precondition_reports_an_unresolvable_axis_set_rather_than_guessing():
    grid = _grid([AxisRef("a", "y"), AxisRef("b", "")])
    result = check_group_precondition(grid, [LaneId("L0"), LaneId("L1")])

    assert result.ok is False
    assert "データ取得軸を取得できない" in result.reason
    assert "b" in result.reason


def test_fs_is_judged_before_the_axes():
    """順序の確認: 両方おかしい選択でも fs の文言が出る (既存テストの依存先)."""
    grid = _grid([AxisRef("a", "y", fs=10000.0), AxisRef("b", "z", fs=4000.0)])
    result = check_group_precondition(grid, [LaneId("L0"), LaneId("L1")])

    assert result.ok is False
    assert "サンプリング周波数が一致しない" in result.reason


def test_resolve_axes_prefers_the_ref_over_a_load():
    class Declared:
        axes = ("x", "z")

        def load(self):  # pragma: no cover - must not be called
            raise AssertionError("load() should not be needed when axes are on the ref")

    assert resolve_axes(Declared()) == frozenset({"x", "z"})


def test_resolve_axes_falls_back_to_the_loaded_record():
    assert resolve_axes(AxisRef("a", "yz")) == frozenset({"y", "z"})


def test_resolve_axes_returns_none_for_a_broken_ref():
    class Broken:
        def load(self):
            raise OSError("gone")

    assert resolve_axes(Broken()) is None


def test_resolve_axes_returns_none_when_the_record_has_no_axis_at_all():
    """軸が 1 つも無い = 「軸が空」ではなく「判らない」として報告する."""
    assert resolve_axes(AxisRef("a", "")) is None


def test_resolve_fs_prefers_the_ref_over_a_load():
    class Trap(FsRef):
        def load(self):  # pragma: no cover - must not be called
            raise AssertionError("load() should not be needed when fs is on the ref")

    assert resolve_fs(Trap("a", 1234.0)) == 1234.0


def test_resolve_fs_returns_none_for_a_broken_ref():
    class Broken:
        def load(self):
            raise OSError("gone")

    assert resolve_fs(Broken()) is None


# ------------------------------------------------------------- overrides
def _document_with_analysis() -> tuple[Document, BlockId]:
    document = Document(_grid([FsRef("a", 1000.0), FsRef("b", 1000.0)]))
    command = MakeGroup([LaneId("L0"), LaneId("L1")], "Group1")
    document.apply(command)
    block = AnalysisBlock(
        id=BlockId("A"),
        op_id="group.x",
        stages=[Stage(id="pick", op_id="p", display_name="Picking")],
    )
    document.apply(InsertAnalysisBlock(command.group.id, block))
    return document, block.id


def test_apply_override_writes_and_undoes_one_lane_patch():
    document, block_id = _document_with_analysis()
    command = ApplyOverride(block_id, "pick", LaneId("L0"), {"pick_times": [0.1]})
    document.apply(command)
    stage = document.find_analysis(block_id).stage("pick")
    assert stage.overrides[LaneId("L0")] == {"pick_times": [0.1]}

    document.undo()
    assert LaneId("L0") not in stage.overrides


def test_apply_override_with_none_clears_and_restores():
    document, block_id = _document_with_analysis()
    document.apply(ApplyOverride(block_id, "pick", LaneId("L0"), {"pick_times": [0.1]}))
    document.apply(ApplyOverride(block_id, "pick", LaneId("L0"), None))
    stage = document.find_analysis(block_id).stage("pick")
    assert LaneId("L0") not in stage.overrides
    document.undo()
    assert stage.overrides[LaneId("L0")] == {"pick_times": [0.1]}


# --------------------------------------------------- RemoveLane × GroupLane
def _document_with_group_of_two() -> tuple[Document, MakeGroup]:
    document = Document(
        _grid([FsRef("a", 1000.0), FsRef("b", 1000.0), FsRef("c", 1000.0)])
    )
    command = MakeGroup([LaneId("L0"), LaneId("L1")], "Group1")
    document.apply(command)
    return document, command


def test_remove_lane_leaves_the_group_intact_with_one_member_left():
    """prompt7.md タスク2: 1 本残るなら GroupLane は解体しない。"""
    document, make_group = _document_with_group_of_two()
    group_id = make_group.group.id

    document.apply(RemoveLane(LaneId("L0")))

    assert document.find_group(group_id) is not None
    assert [lane.id for lane in make_group.group.child.lanes] == [LaneId("L1")]
    # ルート側の他 lane はそのまま
    assert LaneId("L2") in {lane.id for lane in document.grid.lanes}


def test_remove_lane_dissolves_an_emptied_group():
    """child grid の lane が 0 本になったら GroupLane 自体も消える。"""
    document, make_group = _document_with_group_of_two()
    group_id = make_group.group.id

    document.apply(RemoveLane(LaneId("L0")))
    document.apply(RemoveLane(LaneId("L1")))

    assert document.find_group(group_id) is None
    assert group_id not in {group.id for group in document.grid.group_lanes}
    # 空になったグループのバー分の order も詰め直る
    assert sorted(lane.order for lane in document.grid.lanes) == [0]


def test_remove_lane_dissolving_a_group_undoes_completely():
    document, make_group = _document_with_group_of_two()
    group_id = make_group.group.id
    before_root_orders = {lane.id: lane.order for lane in document.grid.lanes}
    before_group_order = make_group.group.order

    document.apply(RemoveLane(LaneId("L0")))
    document.apply(RemoveLane(LaneId("L1")))
    assert document.find_group(group_id) is None

    document.undo()
    document.undo()

    restored = document.find_group(group_id)
    assert restored is not None
    assert restored.order == before_group_order
    assert {lane.id for lane in restored.child.lanes} == {LaneId("L0"), LaneId("L1")}
    assert {lane.id: lane.order for lane in document.grid.lanes} == before_root_orders


def test_connect_analysis_accepts_a_wrong_type_but_rejects_a_cycle():
    """p.72: 型不整合は接続を*拒まない* (Run 時に Caution)。循環は INV-8 違反."""
    document, block_id = _document_with_analysis()
    # 型が合っていなくても接続は通る
    document.apply(
        ConnectAnalysis(
            block_id,
            "gather",
            PortBinding("analysis", "other", "reflection_section"),
        )
    )
    assert document.find_analysis(block_id).input_ports["gather"].data_type == (
        "reflection_section"
    )

    # 自分自身を上流にすると INV-8 で弾かれる
    with pytest.raises(InvariantViolation):
        document.apply(
            ConnectAnalysis(
                block_id, "self", PortBinding("analysis", str(block_id), "ground_model")
            )
        )


def test_update_and_remove_analysis_round_trip():
    document, block_id = _document_with_analysis()
    document.apply(UpdateAnalysisParams(block_id, {"nx": 32}))
    assert document.find_analysis(block_id).params == {"nx": 32}
    document.undo()
    assert document.find_analysis(block_id).params == {}

    document.apply(RemoveAnalysisBlock(block_id))
    assert document.find_analysis(block_id) is None
    document.undo()
    assert document.find_analysis(block_id) is not None


def test_grouped_lanes_stay_findable_through_the_document():
    document, _block_id = _document_with_analysis()
    assert document.find_lane(LaneId("L0")) is not None
    assert document.all_lane_ids() == {LaneId("L0"), LaneId("L1")}
    # ルートの lanes からは消えている (INV-7)
    assert document.grid.lanes == []
