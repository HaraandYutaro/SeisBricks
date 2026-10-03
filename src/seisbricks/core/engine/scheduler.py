"""ThreadPoolScheduler: QThreadPool-backed async execution for
``cost_hint="light"`` work (prompt5.md タスク1, engine_flow.svg の
``QThreadPool`` / ``CancelToken`` / ``generation++`` の箱).

Two things live here:

* :class:`CancelToken` — a cooperative cancellation flag. QThreadPool workers
  run as plain Python threads, which cannot be preempted from outside; a long
  job must check ``token.is_cancelled`` at safe points and return/raise
  early. This is the "スレッド= CancelToken 参照" half of prompt5.md's
  cancellation split — the hard, time-bounded guarantee ("1 秒以内に効く")
  belongs to the subprocess half (``subprocess_runner.py``'s
  ``terminate()``/``kill()``), not here.
* :class:`ThreadPoolScheduler` — submits work to a ``QThreadPool`` and
  discards any result/error that arrives after a newer submission has
  superseded it (engine_flow.svg「古い結果は破棄」), tracked via its own
  ``generation`` counter so it works standalone (e.g. pg_toolbar's Save
  actions) as well as through :class:`ThreadPoolRunner`, the adapter that
  makes it usable as ``ui/recompute.py``'s ``Runner``.

``ThreadPoolRunner`` pins its scheduler to a single worker thread on
purpose: ``core/engine/cache.py``'s ``CacheStore`` and
``core/model/grid.py``'s ``Grid`` have no locking (out of scope for this
prompt), so ``Executor.run(document.grid)`` must never execute concurrently
with itself. One background thread still gets the point across — the Qt
main/GUI thread never blocks on a run — without adding synchronization to
model/cache code that was never designed to be shared across threads.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

Work = Callable[["CancelToken"], Any]
PlainWork = Callable[[], Any]
Done = Callable[[int, Any], None]


class CancelToken:
    """A cooperative, thread-safe cancellation flag."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()


@dataclass
class Job:
    """A handle to one unit of work submitted to :class:`ThreadPoolScheduler`."""

    id: str
    generation: int
    token: CancelToken

    def cancel(self) -> None:
        self.token.cancel()

    @property
    def is_cancelled(self) -> bool:
        return self.token.is_cancelled


class _Signals(QObject):
    """Bridges a worker thread back to the Qt (GUI) thread.

    ``QRunnable`` itself cannot emit signals, and the runnable is deleted the
    moment ``run()`` returns (``setAutoDelete(True)``); a small long-lived
    ``QObject`` the runnable holds a reference to is the standard pattern.
    Emitting from a worker thread onto a receiver that lives on another
    thread is automatically delivered as a queued (thread-safe) call by Qt.
    """

    result = Signal(str, object)
    error = Signal(str, object)


class _Runnable(QRunnable):
    def __init__(self, job_id: str, work: Work, token: CancelToken, signals: _Signals) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._job_id = job_id
        self._work = work
        self._token = token
        self._signals = signals

    def run(self) -> None:  # noqa: D102 - QRunnable API
        try:
            value = self._work(self._token)
        except Exception as error:  # noqa: BLE001 - forwarded to on_error, not swallowed
            self._signals.error.emit(self._job_id, error)
        else:
            self._signals.result.emit(self._job_id, value)


class ThreadPoolScheduler(QObject):
    """Runs callables on a ``QThreadPool``, superseding stale results.

    Must be constructed on the Qt (GUI) thread — its internal ``_Signals``
    QObject inherits that thread affinity, which is what makes delivery back
    to callers thread-safe.
    """

    def __init__(
        self, *, max_thread_count: int | None = None, parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self._pool = QThreadPool()
        if max_thread_count is not None:
            self._pool.setMaxThreadCount(max_thread_count)
        self._signals = _Signals()
        self._signals.result.connect(self._on_result)
        self._signals.error.connect(self._on_error)
        self._generation = 0
        self._jobs: dict[str, Job] = {}
        Callbacks = tuple[Callable[[Any], None] | None, Callable[[BaseException], None] | None]
        self._callbacks: dict[str, Callbacks] = {}

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def max_thread_count(self) -> int:
        return self._pool.maxThreadCount()

    def submit(
        self,
        work: Work,
        *,
        on_result: Callable[[Any], None] | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> Job:
        """Submit ``work``; supersedes whatever this scheduler had in flight.

        ``work`` receives the new job's :class:`CancelToken` so it can poll
        for cancellation. A superseded job's ``on_result``/``on_error`` is
        never called, even if it later finishes/raises.
        """
        self._generation += 1
        job = Job(id=uuid.uuid4().hex, generation=self._generation, token=CancelToken())
        self._jobs[job.id] = job
        self._callbacks[job.id] = (on_result, on_error)
        self._pool.start(_Runnable(job.id, work, job.token, self._signals))
        return job

    def cancel_all(self) -> None:
        """Flag every in-flight job's token cancelled (advisory, not a kill)."""
        for job in self._jobs.values():
            job.token.cancel()

    def wait_for_done(self, timeout_ms: int = -1) -> bool:
        """Block until every submitted runnable has returned. Test helper."""
        return self._pool.waitForDone(timeout_ms)

    # -- delivery --------------------------------------------------------
    def _on_result(self, job_id: str, value: Any) -> None:
        self._deliver(job_id, value, error=None)

    def _on_error(self, job_id: str, error: BaseException) -> None:
        self._deliver(job_id, None, error=error)

    def _deliver(self, job_id: str, value: Any, *, error: BaseException | None) -> None:
        job = self._jobs.pop(job_id, None)
        on_result, on_error = self._callbacks.pop(job_id, (None, None))
        if job is None or job.generation != self._generation:
            return  # 古い結果は破棄: a newer submit() has already superseded this one
        if error is not None:
            if on_error is not None:
                on_error(error)
            return
        if on_result is not None:
            on_result(value)


class ThreadPoolRunner:
    """Adapts :class:`ThreadPoolScheduler` to ``ui/recompute.py``'s
    ``Runner`` protocol (``submit(generation, work, done)`` where ``work``
    takes no arguments), so ``RecomputeScheduler`` can run
    ``Executor.run()`` on a background thread instead of the Qt main
    thread (prompt5.md 目的: 実行基盤を同期から非同期へ格上げ).

    A single background worker thread by design — see module docstring.
    """

    def __init__(self, scheduler: ThreadPoolScheduler | None = None) -> None:
        self.scheduler = (
            scheduler if scheduler is not None else ThreadPoolScheduler(max_thread_count=1)
        )

    def submit(self, generation: int, work: PlainWork, done: Done) -> None:
        def _run(_token: CancelToken) -> Any:
            return work()

        def _deliver(value: Any) -> None:
            done(generation, value)

        self.scheduler.submit(_run, on_result=_deliver)
