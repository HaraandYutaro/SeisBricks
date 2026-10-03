"""Fixtures for the GUI tests (prompt3.md タスク7).

Everything here is offscreen and synthetic on purpose: the workflow tests
must not depend on sample data files, on matplotlib, or on how long a real
filter takes. The registry includes ``adapters/synthetic_ops.py``'s ops
because the synthetic shot has none of ``SingleProcesser``'s methods, so
``core_bridge`` ops cannot run against it.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from src.seisbricks.app.document import Document
from src.seisbricks.app.op_catalog import build_default_registry
from src.seisbricks.core.engine.cache import CacheStore
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.ops.registry import OpContext, OpRegistry
from src.seisbricks.ui.controller import StudioController
from src.seisbricks.ui.recompute import DeferredRunner


@pytest.fixture
def registry():
    return build_default_registry(include_synthetic=True)


class SpyOp:
    """Wraps a ProcessingOp and records every ``apply()`` call.

    prompt4.md's 受け入れ条件 are counting statements — "部分削除で残存側
    lane の再計算が 0 回", "並べ替えで再計算 0 回" — and the only way to
    prove a *zero* is to watch the thing that would have run. Cache stats
    say how many lookups happened; this says which (block, lane) pairs
    actually executed.
    """

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[tuple[BlockId, LaneId]] = []

    def __getattr__(self, name: str) -> Any:
        # op_id / display_name / param_schema / cost_hint / input_ports /
        # mutates_geometry all pass straight through.
        return getattr(self.inner, name)

    def apply(self, data: Any, params: BaseModel, ctx: OpContext) -> Any:
        self.calls.append((ctx.block_id, ctx.lane_id))
        return self.inner.apply(data, params, ctx)


class SpyRegistry(OpRegistry):
    """An OpRegistry whose ops are all ``SpyOp``s, plus ``lanes_executed``."""

    spies: dict[str, SpyOp]

    def reset_calls(self) -> None:
        for spy in self.spies.values():
            spy.calls = []

    def lanes_executed(self) -> list[LaneId]:
        return [lane_id for spy in self.spies.values() for _b, lane_id in spy.calls]

    def call_count(self) -> int:
        return sum(len(spy.calls) for spy in self.spies.values())


@pytest.fixture
def spy_registry() -> SpyRegistry:
    registry = SpyRegistry()
    registry.spies = {}
    for op in build_default_registry(include_synthetic=True):
        spy = SpyOp(op)
        registry.spies[op.op_id] = spy
        registry.register(spy)
    return registry


@pytest.fixture
def cache():
    return CacheStore()


def _closing(controller):
    """Yield a controller and close whatever windows it opened.

    Waveform windows are top-level (their parent is the MainWindow, and
    these fixtures build no MainWindow), so nothing else would ever tear
    them down between tests.
    """
    yield controller
    for _key, handle in controller.window_registry.items():
        handle.close()


@pytest.fixture
def controller(qapp, registry, cache):
    """A controller with a zero debounce and a synchronous runner."""
    yield from _closing(
        StudioController(
            document=Document(), registry=registry, cache=cache, debounce_ms=0
        )
    )


@pytest.fixture
def spy_controller(qapp, spy_registry, cache):
    """A controller whose every op records its calls (prompt4 受け入れ条件)."""
    yield from _closing(
        StudioController(
            document=Document(), registry=spy_registry, cache=cache, debounce_ms=0
        )
    )


@pytest.fixture
def spy_view(qtbot, spy_controller):
    """A ``GridStackView`` wired to ``spy_controller`` exactly as MainWindow
    wires it, so a gesture signal really reaches a Command."""
    from src.seisbricks.ui.grid_view.grid_stack_view import GridStackView

    view = GridStackView()
    qtbot.addWidget(view)
    view.op_registry = spy_controller.registry
    view.set_document(spy_controller.document)
    view.extendSpanRequested.connect(spy_controller.extend_span)
    view.moveBlockRequested.connect(spy_controller.move_block)
    view.reorderLanesRequested.connect(spy_controller.reorder_lanes)
    view.deleteInThisDataRequested.connect(spy_controller.shrink_span)
    view.deleteInAllDataRequested.connect(spy_controller.remove_block)
    view.laneRemoveRequested.connect(spy_controller.remove_lanes)
    return view


@pytest.fixture
def deferred_runner():
    return DeferredRunner()


@pytest.fixture
def deferred_controller(qapp, registry, cache, deferred_runner):
    """A controller whose runs only complete when the test says so."""
    yield from _closing(
        StudioController(
            document=Document(),
            registry=registry,
            cache=cache,
            debounce_ms=0,
            runner=deferred_runner,
        )
    )


@pytest.fixture
def main_window(qtbot, registry, cache):
    from src.seisbricks.ui.main_window import MainWindow

    window = MainWindow(registry=registry, cache=cache, debounce_ms=0)
    qtbot.addWidget(window)
    return window
