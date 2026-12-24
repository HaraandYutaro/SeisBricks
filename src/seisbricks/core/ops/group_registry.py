"""GroupOp protocol + registry (prompt6.md タスク3, p.50-52).

A ``GroupOp`` is the multi-shot counterpart of ``ProcessingOp``. The two are
deliberately separate types rather than one with a flag, because they differ
in every way that matters to the engine:

============  ==============================  ==============================
              ``ProcessingOp``                ``GroupOp``
============  ==============================  ==============================
input         one lane's chain output         *all* the group's shots
run trigger   automatic (debounced re-exec)   an explicit ``Run`` button
                                              (p.51-52, 前提コンテキスト)
cost          ``"light"`` in practice         ``"heavy"`` — subprocess
structure     atomic                          a list of ``Stage``s (p.55)
============  ==============================  ==============================

``stages`` is the *template*: what stages an ``AnalysisBlock`` of this op
gets when it is created. The block owns the live copies (with their
per-lane overrides), so editing one block's picking stage cannot leak into
another block using the same op.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from src.seisbricks.core.model.geometry import SensorGeometry
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.ops.ports import DataType, PortSpec
from src.seisbricks.core.ops.registry import CostHint


@dataclass(frozen=True)
class StageSpec:
    """One step a Group tool declares (p.55 の内部ブロック)."""

    id: str
    op_id: str
    display_name: str
    default_params: dict[str, Any] = field(default_factory=dict)
    accepts_manual_picks: bool = False
    """Whether ``PickDialog`` can write per-lane overrides into this stage.

    Only the picking stage does; ``set manual picking and run analysis``
    uses this to find *which* stage to target without hard-coding a name.
    """


@dataclass(frozen=True)
class ShotInput:
    """One member shot of the group, as the chain handed it over."""

    lane_id: LaneId
    data: Any
    geometry: SensorGeometry | None
    name: str = ""


@dataclass(frozen=True)
class GroupContext:
    """Everything a ``GroupOp.run`` needs beyond its inputs and params."""

    block_id: BlockId
    group_lane_id: LaneId
    shots: tuple[ShotInput, ...]
    upstream: dict[str, Any] = field(default_factory=dict)
    """port name -> the value another AnalysisBlock produced."""

    fallbacks: dict[str, str] = field(default_factory=dict)
    """port name -> ``FallbackSpec.strategy`` the op must use instead
    (p.72: 型が合わなくても kill せず、宣言した fallback で継続する)."""

    stage_overrides: dict[str, dict[LaneId, dict[str, Any]]] = field(
        default_factory=dict
    )
    """stage id -> lane id -> patch (manual picking, p.59-61).

    ``group.rayleigh_inversion`` の ``dispersion_picking`` だけは、キーの
    ``LaneId`` に **グループの** lane id (``ctx.group_lane_id``) を入れる
    (prompt23a 確認事項(2) 案A、ユーザ確認済み)。分散ピックはショット
    lane ではなく target 単位なので、patch の内側が
    ``{"picks": {target: {"f", "c"}}, "source": "manual"}`` という形に
    なる —— lane 単位のピックを target 単位に持ち替える仕組みができる
    までの暫定措置であり、グループ単位でまとめて override を入れ替え
    られることが利点である。
    """

    report_progress: Any = None
    """Optional ``Callable[[int, int, str], None]`` —— ``(done, total, label)``.

    ``done`` は**計算が完了した要素数**、``total`` は全体数、``label`` は
    いま処理している要素の名前 (空文字可)。長いループを持つ op が任意に
    呼ぶ。``None`` (既定) なら何も報告しない。UI 側は ``done/total`` を
    そのまま「計算したデータのインデックス / 全体の数」として出す
    (``ui/main_window.py::_on_analysis_progress``)。

    **同期呼び出しである**: ``run_analysis`` は GUI スレッドで走るので、
    この callback から先は同じスタックで ``QWidget.repaint()`` まで到達する
    (``plan41.md`` §5.3)。重い処理をここに書かないこと。
    """

    report_event: Any = None
    """Optional ``Callable[[RunLogEvent], None]`` (``core/ops/run_events.py``)。

    実行ログ (画面下部のドック) へ送るイベントの受け口 (plan53 D-20)。
    executor が stage の start / cached / done を、op が段階 (``PhaseEvent``)
    を任意に送る。``None`` (既定) なら何も送らない。**同期呼び出し**で、
    ``report_progress`` と同じく重い処理をここに書かないこと。fingerprint
    には入らない。
    """


@runtime_checkable
class GroupOp(Protocol):
    op_id: str
    display_name: str
    param_schema: type[BaseModel]
    cost_hint: CostHint
    input_ports: dict[str, PortSpec]
    output_type: DataType
    stages: tuple[StageSpec, ...]

    def run_stage(
        self,
        stage_id: str,
        params: BaseModel,
        stage_params: dict[str, Any],
        upstream: Any,
        ctx: GroupContext,
    ) -> Any:
        """Run one stage and return what the next stage receives.

        The engine — not the op — drives the sequence, because that is what
        makes "この stage 以降のみ差分再計算" (prompt6.md タスク5) observable:
        each stage's output is fingerprinted and cached separately, so an
        override written into stage *k* leaves stages ``0..k-1`` as cache
        hits and re-runs only ``k..n``. An op with nothing to decompose
        declares a single ``StageSpec`` and does all its work here.
        """
        ...

    # -- optional, read with ``getattr`` (prompt22) ---------------------
    #
    # ``stage_param_scope(stage_id) -> tuple[str, ...] | None``
    #     Which of the block's parameters stage ``stage_id`` actually
    #     reads. ``GroupExecutor`` folds only those into that stage's
    #     fingerprint, so changing a parameter no stage-1 code path touches
    #     leaves stage 1 a cache hit (``group.rayleigh_inversion``:
    #     ``max_depth`` re-runs the picking stage without recomputing the
    #     CMP-CC gathers). ``None``, or not declaring the method, means
    #     "all of them" —— the behaviour every op had before prompt22.
    #
    # It is deliberately *not* part of this Protocol: ``GroupOp`` is
    # ``runtime_checkable``, so adding a method here would make every op
    # (and every test double) have to define it.


@dataclass
class GroupOpRegistry:
    """``op_id`` -> ``GroupOp``. Same shape as ``OpRegistry``, separate table
    so the single-shot ``Tools`` list can never offer a Group tool."""

    _ops: dict[str, GroupOp] = field(default_factory=dict)
    _aliases: dict[str, str] = field(default_factory=dict)
    """旧 ``op_id`` -> 正規 ``op_id``。保存済みプロジェクトの互換性用 (plan40 §9 T1-1)。"""

    def register(self, op: GroupOp, *, aliases: tuple[str, ...] = ()) -> None:
        if op.op_id in self._ops and self._ops[op.op_id] is not op:
            raise ValueError(f"group op_id already registered: {op.op_id!r}")
        self._ops[op.op_id] = op
        for alias in aliases:
            if alias in self._ops:
                raise ValueError(f"alias collides with a real op_id: {alias!r}")
            self._aliases[alias] = op.op_id

    def get(self, op_id: str) -> GroupOp:
        key = self._aliases.get(op_id, op_id)
        try:
            return self._ops[key]
        except KeyError:
            raise KeyError(f"unknown group op_id: {op_id!r}") from None

    def __contains__(self, op_id: str) -> bool:
        return op_id in self._ops or op_id in self._aliases

    def __iter__(self):
        return iter(self._ops.values())

    def __len__(self) -> int:
        return len(self._ops)
