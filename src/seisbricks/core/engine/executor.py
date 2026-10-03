"""Synchronous differential re-execution engine (prompt2.md タスク3).

The engine walks each lane's chain (root ``ShotDataRef`` -> Block -> Block ->
…) and, at each step, computes a content-addressed fingerprint:

    fingerprint = sha1(op_id | canonical_json(params) | upstream_fp
                        | data_fp | geometry_fp | override_fp)

Dirty propagation is *not* implemented as an explicit rule engine — it falls
out of fingerprints being content-addressed and independent of Block/Lane
identity:

  1. Block 追加/削除/params 変更: changes this node's own fingerprint, which
     cascades into every downstream ``upstream_fp`` in that lane (all rows
     after it recompute; earlier rows are untouched).
  2. 横伸張 (ExtendSpan): only adds this block to the *newly included*
     lane's chain — other lanes already in the span keep the exact same
     chain and fingerprints, so nothing about them changes.
  3. 部分削除/分割 (ShrinkSpan): the fingerprint formula never includes
     Block.id, so a lane whose component kept the same op_id/params/
     upstream chain gets the identical fingerprint even though
     ``invariants.connected_components`` mints it a brand new ``BlockId`` —
     a guaranteed cache hit, i.e. zero recompute. A lane that lost the block
     now passes through as identity (no node for it at that row), which is
     a different fingerprint at that point, i.e. a cache miss.
  4. 並べ替え (ReorderLanes): ``Lane.order`` never enters the fingerprint or
     ``Grid.chains()`` output (INV-6, already proved in prompt1), so nothing
     changes.

So the executor's only real job is: for each node, hash it, check the
cache, and only call ``op.apply()`` on a miss. Whether that happened for a
given block/lane pair is directly observable by tests via a spy
``ProcessingOp`` that records its own call count.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from src.seisbricks.core.dag import NodeKey, compile
from src.seisbricks.core.engine.cache import CacheStore
from src.seisbricks.core.model.geometry import SensorGeometry
from src.seisbricks.core.model.grid import Grid
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.ops.registry import OpContext, OpRegistry

GeometryExtractor = Callable[[Any], "SensorGeometry | None"]

_NO_GEOMETRY = "none"
_NO_OVERRIDE = "none"


def _canonical_json(value: Any) -> str:
    """Deterministic JSON for fingerprinting arbitrary param/override values."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=_json_default
    )


def _json_default(obj: Any) -> Any:
    # numpy scalars/arrays occasionally end up in params (e.g. a UI slider
    # backed by a numpy dtype); make them JSON-serializable rather than
    # letting fingerprinting crash on data that happens to be otherwise
    # perfectly valid Block.params content.
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return tolist()
    raise TypeError(f"not JSON-serializable for fingerprinting: {type(obj)!r}")


def _geometry_fingerprint(geometry: SensorGeometry | None) -> str:
    return geometry.canonical_json() if geometry is not None else _NO_GEOMETRY


def compute_fingerprint(
    *,
    op_id: str,
    params: dict[str, Any],
    upstream_fp: str,
    data_fp: str,
    geometry_fp: str,
    override_fp: str,
) -> str:
    payload = "|".join(
        [op_id, _canonical_json(params), upstream_fp, data_fp, geometry_fp, override_fp]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


@dataclass
class ExecutionResult:
    lane_id: LaneId
    data: Any
    geometry: SensorGeometry | None
    fingerprint: str


@dataclass
class ExecutionRun:
    results: dict[LaneId, ExecutionResult] = field(default_factory=dict)
    # (block_id, lane_id) pairs that were an actual cache miss this run
    # (op.apply() was called), in execution order. Convenience for tests /
    # diagnostics; the authoritative signal for "was this recomputed" is
    # still the op's own call log if the test needs certainty about *which*
    # op instance ran.
    executed: list[NodeKey] = field(default_factory=list)

    fingerprints: set[str] = field(default_factory=set)
    """この run が触れた **すべて**のノード fingerprint (hit も miss も)。

    ``executed`` (= miss だけ) とは別物である。あちらは「何を計算したか」、
    こちらは「実行後の ``CacheStore`` のうち、この Grid から到達できる鍵は
    どれか」を答える。呼び手が連続する run の差を取れば、パラメータ調整で
    参照されなくなった前世代のエントリがそのまま得られる
    (``ui/controller.py::_sweep_cache``)。

    レーン根の ``data_fp`` は**入らない** —— ``ShotDataRef`` の読み込み結果は
    ``CacheStore`` に載らないので、載っていない鍵をここに混ぜると
    ``discard`` の差集合が意味を持たなくなる。
    """


class Executor:
    """Runs a Grid's chains against an OpRegistry, through a CacheStore."""

    def __init__(
        self,
        registry: OpRegistry,
        cache: CacheStore,
        *,
        geometry_extractor: GeometryExtractor | None = None,
    ) -> None:
        self.registry = registry
        self.cache = cache
        self.geometry_extractor = geometry_extractor

    def run(
        self,
        grid: Grid,
        *,
        overrides: dict[BlockId, Any] | None = None,
    ) -> ExecutionRun:
        graph = compile(grid)
        overrides = overrides or {}
        run = ExecutionRun()

        for lane in grid.lanes:
            data_fp = lane.data.fingerprint()
            chain = graph.lane_chains.get(lane.id, [])

            data: Any = None
            loaded = False
            geometry = lane.data.geometry
            upstream_fp = data_fp

            def load_once() -> None:
                nonlocal data, loaded
                if not loaded:
                    data = lane.data.load()
                    loaded = True

            if not chain:
                load_once()

            for key in chain:
                node = graph.nodes[key]
                op = self.registry.get(node.op_id)

                override_value = overrides.get(node.block_id)
                override_fp = (
                    _canonical_json(override_value)
                    if override_value is not None
                    else _NO_OVERRIDE
                )
                geometry_fp = _geometry_fingerprint(geometry)
                fp = compute_fingerprint(
                    op_id=node.op_id,
                    params=node.params,
                    upstream_fp=upstream_fp,
                    data_fp=data_fp,
                    geometry_fp=geometry_fp,
                    override_fp=override_fp,
                )

                # hit/miss を分ける **前に**控える: 「到達できる鍵」であることと
                # 「今回計算したか」は別の問い (ExecutionRun.fingerprints)。
                run.fingerprints.add(fp)

                cached = self.cache.get(fp)
                if cached is not None:
                    data, geometry = cached
                    loaded = True
                else:
                    load_once()
                    params_model = op.param_schema.model_validate(node.params)
                    ctx = OpContext(
                        block_id=node.block_id,
                        lane_id=lane.id,
                        geometry=geometry,
                        override=override_value,
                    )
                    data = op.apply(data, params_model, ctx)
                    if op.mutates_geometry and self.geometry_extractor is not None:
                        geometry = self.geometry_extractor(data)
                    elif op.mutates_geometry:
                        geometry = None
                    self.cache.put(fp, (data, geometry))
                    run.executed.append(key)

                upstream_fp = fp

            run.results[lane.id] = ExecutionResult(
                lane_id=lane.id,
                data=data,
                geometry=geometry,
                fingerprint=upstream_fp,
            )

        # 折り畳まれた列 (prompt6, INV-7) も同じ規則で走らせる。GroupLane に
        # したこと自体は chain を変えないので、子グリッドのノードはすべて
        # cache hit になる — グループ化で再計算が起きないのはこのため。
        for group in grid.group_lanes:
            child_run = self.run(group.child, overrides=overrides)
            run.results.update(child_run.results)
            run.executed.extend(child_run.executed)
            run.fingerprints.update(child_run.fingerprints)

        return run
