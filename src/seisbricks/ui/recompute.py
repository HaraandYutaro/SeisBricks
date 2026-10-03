"""Debounced, generation-tracked re-execution (prompt3.md タスク6, R9).

``engine_flow.svg``'s Scheduler box, minus the threads: debounce 300 ms,
``generation++`` per fired run, results from an older generation dropped,
and stale-while-revalidate around the whole thing (the previously drawn
waveform stays up until a fresh result lands).

Execution is *synchronous* in this prompt — ``core/engine/executor.py`` is
the synchronous engine prompt2 built. The ``Runner`` seam is what keeps
that from being baked in: swapping ``SynchronousRunner`` for a
``QThreadPool``/``QProcess`` runner (engine_flow.svg's ``cost_hint`` split)
changes only which Runner is constructed. It is also what makes the
"古い波形が消えない" behaviour testable: ``DeferredRunner`` lets a test hold
a run mid-flight and inspect the window while it is stale.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol

from PySide6.QtCore import QObject, QTimer, Signal

DEFAULT_DEBOUNCE_MS = 300

Work = Callable[[], Any]
Done = Callable[[int, Any], None]


class Runner(Protocol):
    """How a scheduled unit of work actually gets executed."""

    def submit(self, generation: int, work: Work, done: Done) -> None: ...


class SynchronousRunner:
    """Run inline. The MVP's default (prompt2's engine is synchronous)."""

    def submit(self, generation: int, work: Work, done: Done) -> None:
        done(generation, work())


class DeferredRunner:
    """Queue the work and run it only when the test says so."""

    def __init__(self) -> None:
        self.pending: list[tuple[int, Work, Done]] = []

    def submit(self, generation: int, work: Work, done: Done) -> None:
        self.pending.append((generation, work, done))

    def deliver_next(self) -> bool:
        """Execute and deliver the oldest queued run."""
        if not self.pending:
            return False
        generation, work, done = self.pending.pop(0)
        done(generation, work())
        return True

    def deliver_all(self) -> int:
        count = 0
        while self.deliver_next():
            count += 1
        return count


class RecomputeScheduler(QObject):
    """Coalesce edit bursts into one run and publish only the newest result."""

    started = Signal(int)
    completed = Signal(int, object)
    discarded = Signal(int)

    def __init__(
        self,
        work: Work,
        *,
        debounce_ms: int = DEFAULT_DEBOUNCE_MS,
        runner: Runner | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._work = work
        self.runner: Runner = runner if runner is not None else SynchronousRunner()
        self._generation = 0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(debounce_ms)
        self._timer.timeout.connect(self._fire)

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def debounce_ms(self) -> int:
        return self._timer.interval()

    def set_debounce_ms(self, value: int) -> None:
        self._timer.setInterval(value)

    @property
    def is_pending(self) -> bool:
        return self._timer.isActive()

    def request(self) -> None:
        """(Re)start the debounce window."""
        self._timer.start()

    def cancel(self) -> None:
        self._timer.stop()

    def flush(self) -> None:
        """Fire now, whether or not the debounce window has elapsed."""
        self._timer.stop()
        self._fire()

    def _fire(self) -> None:
        self._generation += 1
        generation = self._generation
        self.started.emit(generation)
        self.runner.submit(generation, self._work, self._deliver)

    def _deliver(self, generation: int, result: Any) -> None:
        if generation != self._generation:
            # 古い generation の結果は破棄 (engine_flow.svg)
            self.discarded.emit(generation)
            return
        self.completed.emit(generation, result)
