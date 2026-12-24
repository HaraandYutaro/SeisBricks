"""Manual-Run execution of AnalysisBlocks (prompt6.md タスク3/タスク5).

Separate from ``executor.py`` because the trigger is different, not because
the caching is: Group tools run **only** when their ``Run`` button is
pressed (p.51-52, prompt6.md 前提コンテキスト "単ショット処理の自動再実行
とは別系統"), whereas ``Executor`` re-runs on every model change.

The fingerprint chain is the same idea one level up::

    base   = sha1(op_id | shot_fps | upstream_fps | fallbacks)
    fp_k   = sha1(fp_{k-1} | stage.id | stage.op_id | stage.params
                  | stage.overrides | the block params stage k reads)

so the four properties prompt6.md タスク9 and prompt22 ask for fall out of
it rather than needing rules:

* an override written into stage *k* changes ``fp_k`` and every ``fp``
  after it — stages ``0..k-1`` are cache hits, ``k..n`` re-run
  (「当該 stage 以降のみ差分再計算」);
* the override is *in* the fingerprint, so the same picks give the same
  fingerprint and re-running is free (「保存→再読込で再計算が走らない」);
* only the lanes whose overrides changed alter ``stage.overrides``'s
  canonical form, so an unrelated lane's edit is a cache hit;
* the block's parameters are folded in **per stage**, not into ``base``,
  so an op that declares ``stage_param_scope`` keeps the stages that do
  not read a parameter as cache hits when it changes (prompt22: changing
  ``max_depth`` re-runs ``dispersion_picking`` alone, leaving ``cmp_cc``
  —— minutes of cross-correlation —— untouched). Ops that declare nothing
  get every parameter on every stage, which is what they had before.

Nothing here raises on a failed stage: ``AnalysisRun`` carries
``failed_stage`` and ``error`` so the caller can say *where* it stopped
(prompt6.md タスク5: "どの段で止まったかを提示し").
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from src.seisbricks.core.engine.cache import CacheStore
from src.seisbricks.core.engine.executor import _canonical_json
from src.seisbricks.core.model.group import AnalysisBlock, Stage
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.ops.group_registry import GroupContext, GroupOpRegistry
from src.seisbricks.core.ops.run_events import StageEvent
from src.seisbricks.core.ops.ports import (
    Caution,
    ConnectionReport,
    check_connection,
)

SourceResolver = Callable[[str, str], "tuple[str | None, Any]"]
"""``(source_kind, source_id) -> (data_type, geometry)`` for a wired port."""


@dataclass
class StageResult:
    stage_id: str
    value: Any
    fingerprint: str
    from_cache: bool


@dataclass
class AnalysisRun:
    """One press of a Group tool's ``Run`` button."""

    block_id: BlockId
    value: Any = None
    output_type: str = ""
    fingerprint: str = ""
    executed_stages: list[str] = field(default_factory=list)
    """Stages that actually ran (a cache hit is *not* listed)."""

    shot_fingerprints: list[str] = field(default_factory=list)
    """入力ショットの fingerprint —— **この run を作った時点の**もの。

    グループの中身を編集すると child のチェーンが変わり、ここが現在値と
    食い違う。``GroupController.is_stale`` はその突き合わせだけをする
    (prompt12 層2)。自動で走らせないと決めた以上、「古いこと」が画面に
    出ないままになるのを防ぐには、何で走ったかを run 自身が覚えている
    必要がある。
    """

    stage_results: dict[str, StageResult] = field(default_factory=dict)
    cautions: list[Caution] = field(default_factory=list)
    failed_stage: str | None = None
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.failed_stage is None and not self.error

    def caution_texts(self) -> list[str]:
        return [caution.text for caution in self.cautions]


def _overrides_key(stage: Stage) -> Any:
    """Canonical, order-independent form of one stage's per-lane patches.

    Sorted by ``LaneId`` so that the dict's insertion order — which depends
    on the order the user happened to edit lanes in — cannot change the
    fingerprint and force a pointless recompute.
    """
    return [
        [str(lane_id), stage.overrides[lane_id]]
        for lane_id in sorted(stage.overrides, key=str)
    ]


def stage_fingerprint(
    upstream_fp: str, stage: Stage, *, op_params: Any = None
) -> str:
    """One stage's fingerprint, folded onto whatever came before it.

    ``op_params`` は **その stage が実際に読むブロックのパラメータ** で、
    ``None`` なら畳み込まない。base ではなくここに入っているのが要点
    (prompt22 確認事項(1)): base に全パラメータを入れると、``max_depth``
    を 1 つ動かしただけで先頭 stage の fingerprint まで動き、
    ``group.rayleigh_inversion`` の ``cmp_cc`` —— そのパラメータを一切
    使わない段 —— が毎回 miss する。stage ごとに畳めば、分割そのものが
    差分再計算になる。

    宣言しない op では ``run()`` が全パラメータを毎 stage に渡すので、
    従来と同じ「パラメータが変われば全段やり直し」に落ちる。
    """
    payload = "|".join(
        [
            upstream_fp,
            stage.id,
            stage.op_id,
            _canonical_json(stage.params),
            _canonical_json(_overrides_key(stage)),
            _canonical_json(op_params),
        ]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def stage_op_params(op: Any, stage_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """The subset of ``block.params`` that enters ``stage_id``'s fingerprint.

    An op may declare ``stage_param_scope(stage_id) -> tuple[str, ...] | None``
    to narrow it; ``None`` (and not declaring the method at all) means "all
    of them", which is the behaviour every op had before prompt22. The hook
    is read with ``getattr`` rather than added to the ``GroupOp`` protocol
    so that existing ops —— and the test doubles that mimic them —— stay
    valid without changes.
    """
    scope = getattr(op, "stage_param_scope", None)
    if scope is None:
        return params
    names = scope(stage_id)
    if names is None:
        return params
    return {name: params[name] for name in names if name in params}


def base_fingerprint(
    *,
    op_id: str,
    shot_fingerprints: list[str],
    upstream_fingerprints: dict[str, str],
    fallbacks: dict[str, str],
    params: dict[str, Any] | None = None,
) -> str:
    """Everything the whole block depends on **except** its parameters.

    ``params`` moved to :func:`stage_fingerprint` in prompt22 so that a
    stage can be fingerprinted on the parameters it actually reads. The
    argument is kept (defaulting to "not folded in") for callers that want
    the whole-block key in one call.
    """
    payload = "|".join(
        [
            op_id,
            _canonical_json(params),
            _canonical_json(shot_fingerprints),
            _canonical_json(
                {port: upstream_fingerprints[port] for port in sorted(upstream_fingerprints)}
            ),
            _canonical_json({port: fallbacks[port] for port in sorted(fallbacks)}),
        ]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


class GroupExecutor:
    """Runs one ``AnalysisBlock``, stage by stage, through a ``CacheStore``."""

    def __init__(self, registry: GroupOpRegistry, cache: CacheStore) -> None:
        self.registry = registry
        self.cache = cache

    # -- typed connections (p.70-72) -----------------------------------
    def check_ports(
        self,
        block: AnalysisBlock,
        *,
        resolve_source: SourceResolver,
        shot_geometries: list[Any] | None = None,
    ) -> ConnectionReport:
        """Compare every declared port against what is wired into it.

        Returns findings and the fallbacks that will be used — it never
        refuses a connection (p.72: "解析自体は kill しない").
        """
        op = self.registry.get(block.op_id)
        report = ConnectionReport()
        shot_geometries = shot_geometries if shot_geometries is not None else []

        for name, port in op.input_ports.items():
            binding = block.input_ports.get(name)
            if binding is None:
                for caution in check_connection(port, data_type=None):
                    report.add(caution)
                continue

            data_type, geometry = resolve_source(binding.source_kind, binding.source_id)
            if data_type is None:
                data_type = binding.data_type
            label = "グループのショット" if binding.source_kind == "group" else "上流の解析"

            if binding.source_kind == "group" and port.requires_geometry:
                # グループ入力の幾何は「1つでも欠けていれば Caution」。
                # 平均や共通グリッドの構築は全ショットの位置に依存するため、
                # 一部だけ欠けている状態は静かに通してはいけない。
                geometry = _weakest_geometry(shot_geometries)

            for caution in check_connection(
                port, data_type=data_type, geometry=geometry, source_label=label
            ):
                report.add(caution)

        return report

    # -- run ------------------------------------------------------------
    def run(
        self,
        block: AnalysisBlock,
        ctx: GroupContext,
        *,
        report: ConnectionReport | None = None,
        shot_fingerprints: list[str] | None = None,
        upstream_fingerprints: dict[str, str] | None = None,
    ) -> AnalysisRun:
        op = self.registry.get(block.op_id)
        run = AnalysisRun(
            block_id=block.id,
            output_type=op.output_type,
            shot_fingerprints=list(shot_fingerprints or []),
        )

        if report is not None:
            run.cautions = list(report.cautions)
            fallbacks = {port: spec.strategy for port, spec in report.fallbacks.items()}
        else:
            fallbacks = {}

        ctx = replace(
            ctx,
            fallbacks=fallbacks,
            stage_overrides={
                stage.id: {
                    LaneId(str(lane_id)): dict(patch)
                    for lane_id, patch in stage.overrides.items()
                }
                for stage in block.stages
            },
        )

        try:
            params = op.param_schema.model_validate(block.params)
        except Exception as error:  # noqa: BLE001 - reported, not raised
            run.error = f"パラメータが不正です: {type(error).__name__}: {error}"
            run.failed_stage = block.stages[0].id if block.stages else None
            return run

        fingerprint = base_fingerprint(
            op_id=block.op_id,
            shot_fingerprints=list(shot_fingerprints or []),
            upstream_fingerprints=dict(upstream_fingerprints or {}),
            fallbacks=fallbacks,
        )

        value: Any = None
        for stage in block.stages:
            fingerprint = stage_fingerprint(
                fingerprint,
                stage,
                op_params=stage_op_params(op, stage.id, block.params),
            )
            cached = self.cache.get(fingerprint)
            if cached is not None:
                value = cached
                run.stage_results[stage.id] = StageResult(
                    stage_id=stage.id,
                    value=value,
                    fingerprint=fingerprint,
                    from_cache=True,
                )
                if ctx.report_event is not None:
                    ctx.report_event(StageEvent(stage.id, "cached"))
                continue
            if ctx.report_event is not None:
                ctx.report_event(StageEvent(stage.id, "start"))
            try:
                value = op.run_stage(stage.id, params, dict(stage.params), value, ctx)
            except Exception as error:  # noqa: BLE001 - どの段で止まったかを返す
                run.failed_stage = stage.id
                run.error = f"{type(error).__name__}: {error}"
                run.fingerprint = fingerprint
                return run
            self.cache.put(fingerprint, value)
            run.executed_stages.append(stage.id)
            if ctx.report_event is not None:
                ctx.report_event(StageEvent(stage.id, "done"))
            run.stage_results[stage.id] = StageResult(
                stage_id=stage.id,
                value=value,
                fingerprint=fingerprint,
                from_cache=False,
            )

        run.value = value
        run.fingerprint = fingerprint
        return run


def _weakest_geometry(geometries: list[Any]) -> Any:
    """The geometry a group-wide port should be judged on.

    ``None`` if *any* shot lacks one, otherwise the first one flagged
    ``provenance.is_fallback``, otherwise the first. Picking the weakest
    rather than the first is what makes "1 列だけ幾何が無い" produce a
    Caution instead of passing because lane 1 happened to have one.
    """
    if not geometries:
        return None
    if any(geometry is None for geometry in geometries):
        return None
    for geometry in geometries:
        if getattr(getattr(geometry, "provenance", None), "is_fallback", False):
            return geometry
    return geometries[0]
