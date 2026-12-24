"""ProcessingOp protocol and OpRegistry (prompt2.md タスク1).

An op wraps one existing (or synthetic) analysis function behind a uniform
shape the DAG compiler and executor can drive without knowing anything about
the underlying implementation. Real implementations live in ``adapters/``
(prompt2.md タスク6); this module only defines the shape and the lookup
table.

``ProcessingOp.apply`` must not mutate ``data`` in place — the cache may be
holding the very same object as another lane's upstream result (fingerprints
are content-addressed, not keyed by block/lane identity, so two different
chains can legitimately share a cached object). Implementations are
responsible for copying before calling into any destructive existing
function; see adapters/core_bridge.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel

from src.seisbricks.core.model.geometry import SensorGeometry
from src.seisbricks.core.model.ids import BlockId, LaneId

CostHint = Literal["light", "heavy"]


@dataclass(frozen=True)
class OpContext:
    """Everything an op's ``apply()`` may need beyond ``data``/``params``.

    ``geometry`` is the current upstream ``SensorGeometry`` for this lane at
    this point in the chain (``None`` if unavailable — ops must tolerate
    that; see specs/ui/sensor_geometry_schema.md §2 "どちらも無い" branch).
    ``override`` is a per-block manual override value (prompt6 territory;
    always ``None`` until a later prompt starts populating it) included here
    so its shape doesn't need to change when that lands.
    """

    block_id: BlockId
    lane_id: LaneId
    geometry: SensorGeometry | None
    override: Any = None


@runtime_checkable
class ProcessingOp(Protocol):
    op_id: str
    display_name: str
    param_schema: type[BaseModel]
    cost_hint: CostHint
    input_ports: dict[str, Any]
    mutates_geometry: bool

    def apply(self, data: Any, params: BaseModel, ctx: OpContext) -> Any: ...


@dataclass
class OpRegistry:
    """Lookup table from ``op_id`` to a registered ``ProcessingOp``."""

    _ops: dict[str, ProcessingOp] = field(default_factory=dict)

    def register(self, op: ProcessingOp) -> None:
        if op.op_id in self._ops and self._ops[op.op_id] is not op:
            raise ValueError(f"op_id already registered: {op.op_id!r}")
        self._ops[op.op_id] = op

    def get(self, op_id: str) -> ProcessingOp:
        try:
            return self._ops[op_id]
        except KeyError:
            raise KeyError(f"unknown op_id: {op_id!r}") from None

    def __contains__(self, op_id: str) -> bool:
        return op_id in self._ops

    def __iter__(self):
        return iter(self._ops.values())

    def __len__(self) -> int:
        return len(self._ops)
