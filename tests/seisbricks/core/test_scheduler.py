"""core/engine/scheduler.py tests (prompt5.md タスク1/7).

``ThreadPoolScheduler`` delivers results asynchronously via Qt signals under
the hood, so every assertion here goes through ``qtbot.waitUntil`` rather
than reading state immediately after ``submit()`` returns.
"""

from __future__ import annotations

import time

from src.seisbricks.core.engine.scheduler import (
    CancelToken,
    ThreadPoolRunner,
    ThreadPoolScheduler,
)


def test_submit_delivers_result(qtbot):
    scheduler = ThreadPoolScheduler()
    results: list[int] = []

    scheduler.submit(lambda _token: 21 * 2, on_result=results.append)

    qtbot.waitUntil(lambda: results == [42], timeout=2000)


def test_submit_delivers_error(qtbot):
    scheduler = ThreadPoolScheduler()
    errors: list[BaseException] = []

    def _boom(_token: CancelToken) -> None:
        raise ValueError("boom")

    scheduler.submit(_boom, on_error=errors.append)

    qtbot.waitUntil(lambda: len(errors) == 1, timeout=2000)
    assert isinstance(errors[0], ValueError)


def test_stale_generation_is_discarded(qtbot):
    """A slow job superseded by a newer submit() must never deliver."""
    scheduler = ThreadPoolScheduler(max_thread_count=2)
    results: list[str] = []

    def _slow(_token: CancelToken) -> str:
        time.sleep(0.3)
        return "slow"

    def _fast(_token: CancelToken) -> str:
        return "fast"

    scheduler.submit(_slow, on_result=results.append)
    scheduler.submit(_fast, on_result=results.append)

    qtbot.waitUntil(lambda: results == ["fast"], timeout=2000)
    # give the slow job's (discarded) delivery a chance to have landed too
    qtbot.wait(500)
    assert results == ["fast"]


def test_cancel_token_is_observed_cooperatively(qtbot):
    """A job that polls its token stops promptly once cancelled."""
    scheduler = ThreadPoolScheduler()
    results: list[bool] = []

    def _cooperative(token: CancelToken) -> bool:
        for _ in range(200):  # up to ~2s if never cancelled
            if token.is_cancelled:
                return True
            time.sleep(0.01)
        return False

    job = scheduler.submit(_cooperative, on_result=results.append)
    qtbot.wait(50)  # let the job actually start polling
    started = time.monotonic()
    job.cancel()

    qtbot.waitUntil(lambda: results == [True], timeout=2000)
    assert time.monotonic() - started < 1.0
    assert job.is_cancelled


def test_thread_pool_runner_satisfies_runner_protocol(qtbot):
    """``ui/recompute.py``'s ``RecomputeScheduler`` calls
    ``runner.submit(generation, work, done)``; ``done`` must fire
    asynchronously with the same generation and the work's return value."""
    runner = ThreadPoolRunner()
    delivered: list[tuple[int, object]] = []

    runner.submit(7, lambda: "grid-result", lambda gen, value: delivered.append((gen, value)))

    qtbot.waitUntil(lambda: delivered == [(7, "grid-result")], timeout=2000)


def test_thread_pool_runner_defaults_to_a_single_worker_thread():
    """Recompute must be serialized: CacheStore/Grid have no locking."""
    runner = ThreadPoolRunner()
    assert runner.scheduler.max_thread_count == 1
