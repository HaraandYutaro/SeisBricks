"""グループ解析の実行ログ: イベント列から表示行を作る Qt 非依存のモデル (plan53 §5.3・§5.4)。

``RunLog.apply`` はイベントを 1 つ受けて内部の状態を進め、出した行を ``LogOp`` の列で返す。
ドックは返された ``LogOp`` を順に適用するだけでよい。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Literal

from src.seisbricks.app.tqdm_format import format_clock, format_tqdm_line
from src.seisbricks.core.ops.run_events import (
    PhaseEvent,
    PhaseSpec,
    RunBegin,
    RunEnd,
    RunLogEvent,
    StageEvent,
    WarningEvent,
)

_WARNING_MAX_CHARS = 200
_ERROR_MAX_CHARS = 300


@dataclass(frozen=True)
class LogOp:
    kind: Literal["append", "replace_last", "clear"]
    text: str = ""


def _first_line(text: str, limit: int) -> str:
    lines = str(text).splitlines()
    body = lines[0] if lines else ""
    if len(body) > limit:
        body = body[:limit] + "…"
    return body


def _default_wallclock() -> str:
    return datetime.now().strftime("%H:%M:%S")


class RunLog:
    MAX_LINES = 5000
    SEPARATOR = "─" * 60
    INDENT = " " * 11  # "[HH:MM:SS] " と同じ幅

    def __init__(
        self,
        *,
        monotonic: Callable[[], float] = time.monotonic,
        wallclock: Callable[[], str] = _default_wallclock,
    ) -> None:
        self._monotonic = monotonic
        self._wallclock = wallclock
        self._lines: list[str] = []
        self._reset_state()

    # ------------------------------------------------------------------ public

    @property
    def lines(self) -> list[str]:
        return list(self._lines)

    @property
    def text(self) -> str:
        return "\n".join(self._lines)

    def clear(self) -> list[LogOp]:
        self._lines = []
        self._reset_state()
        return [LogOp("clear")]

    def apply(self, event: RunLogEvent) -> list[LogOp]:
        ops: list[LogOp] = []
        if isinstance(event, RunBegin):
            self._begin_run(event, ops)
        elif isinstance(event, WarningEvent):
            self._on_warning(event, ops)
        elif isinstance(event, RunEnd):
            self._end_run(event, ops)
        elif isinstance(event, StageEvent):
            if self._running:
                self._on_stage(event, ops)
        elif isinstance(event, PhaseEvent):
            if self._running:
                self._on_phase(event, ops)
        return ops

    # ------------------------------------------------------------------ state

    def _reset_state(self) -> None:
        self._phases: tuple[PhaseSpec, ...] = ()
        self._titles: list[str] = []
        self._current: int | None = None
        self._started: set[int] = set()
        self._finished: set[int] = set()
        self._live = False
        self._last_event: PhaseEvent | None = None
        self._summary: tuple[str, ...] = ()
        self._pending_warnings: dict[str, int] = {}
        self._phase_t0 = 0.0
        self._run_t0 = 0.0
        self._running = False

    # ------------------------------------------------------------------ lines

    def _append(self, text: str, ops: list[LogOp]) -> None:
        self._lines.append(text)
        ops.append(LogOp("append", text))
        if len(self._lines) > self.MAX_LINES:
            del self._lines[: len(self._lines) - self.MAX_LINES]

    def _replace_last(self, text: str, ops: list[LogOp]) -> None:
        if self._lines:
            self._lines[-1] = text
            ops.append(LogOp("replace_last", text))
        else:
            self._append(text, ops)

    def _stamped(self, body: str) -> str:
        return f"[{self._wallclock()}] {body}"

    def _phase_label(self, idx: int) -> str:
        return f"[{idx + 1}/{len(self._phases)}] {self._titles[idx]}"

    def _tqdm(self, idx: int, done: int, total: int, postfix: str = "") -> str:
        elapsed = self._monotonic() - self._phase_t0
        line = format_tqdm_line(
            done, total, desc=self._phases[idx].desc, elapsed_s=elapsed, postfix=postfix
        )
        return self.INDENT + line

    # ------------------------------------------------------------------ run

    def _begin_run(self, event: RunBegin, ops: list[LogOp]) -> None:
        if self._lines:
            self._append(self.SEPARATOR, ops)
        self._reset_state()
        self._phases = tuple(event.phases)
        self._titles = [p.title for p in self._phases]
        self._running = True
        self._run_t0 = self._monotonic()
        self._append(
            self._stamped(
                f"▶ {event.analysis_name}（{event.group_name}・{event.n_shots} ショット）を開始"
            ),
            ops,
        )

    def _end_run(self, event: RunEnd, ops: list[LogOp]) -> None:
        if not self._running:
            return
        if event.ok:
            if self._current is not None:
                self._finish_phase(ops)
            self._flush_warnings(ops)
            elapsed = format_clock(self._monotonic() - self._run_t0)
            self._append(self._stamped(f"✔ 完了（総時間 {elapsed}）"), ops)
        else:
            stopped = self._current
            if stopped is None and event.failed_stage is not None:
                for idx, phase in enumerate(self._phases):
                    if phase.stage_id == event.failed_stage:
                        stopped = idx
                        break
            self._flush_warnings(ops)
            error = _first_line(event.error, _ERROR_MAX_CHARS)
            if stopped is None:
                self._append(self._stamped(f"✖ 実行前に停止: {error}"), ops)
            else:
                self._append(
                    self._stamped(f"✖ {self._phase_label(stopped)}で停止: {error}"), ops
                )
        self._current = None
        self._running = False

    # ------------------------------------------------------------------ phases

    def _start_phase(self, idx: int, ops: list[LogOp], title: str | None = None) -> None:
        if title is not None:
            self._titles[idx] = title
        self._current = idx
        self._started.add(idx)
        self._append(self._stamped(self._phase_label(idx)), ops)
        self._phase_t0 = self._monotonic()
        self._live = False
        self._last_event = None
        self._summary = ()

    def _finish_phase(self, ops: list[LogOp]) -> None:
        idx = self._current
        if idx is None:
            return
        last = self._last_event
        if not self._live:
            self._append(self._tqdm(idx, 1, 1), ops)
        elif last is not None and last.total <= 0:
            self._replace_last(self._tqdm(idx, 1, 1), ops)
        self._flush_warnings(ops)
        for line in self._summary:
            self._append(self.INDENT + line, ops)
        self._finished.add(idx)
        self._current = None

    def _flush_warnings(self, ops: list[LogOp]) -> None:
        pending, self._pending_warnings = self._pending_warnings, {}
        for body, count in pending.items():
            self._append(self._warning_line(body, count), ops)

    def _warning_line(self, body: str, count: int = 1) -> str:
        suffix = f"（同じ警告 ×{count}）" if count >= 2 else ""
        return f"{self.INDENT}⚠ {body}{suffix}"

    def _stage_phases(self, stage_id: str) -> list[int]:
        return [i for i, p in enumerate(self._phases) if p.stage_id == stage_id]

    # ------------------------------------------------------------------ events

    def _on_stage(self, event: StageEvent, ops: list[LogOp]) -> None:
        indices = self._stage_phases(event.stage_id)
        if event.status == "start":
            todo = [i for i in indices if i not in self._started]
            if todo:
                if self._current is not None:
                    self._finish_phase(ops)
                self._start_phase(todo[0], ops)
        elif event.status == "cached":
            for idx in indices:
                if idx in self._started:
                    continue
                if self._current is not None:
                    self._finish_phase(ops)
                self._append(
                    self._stamped(f"{self._phase_label(idx)} … 前回の結果を再利用（再計算なし）"),
                    ops,
                )
                self._started.add(idx)
                self._finished.add(idx)
        elif event.status == "done":
            if self._current is not None and self._current in indices:
                self._finish_phase(ops)
            for idx in indices:
                if idx in self._started:
                    continue
                if self._current is not None:
                    self._finish_phase(ops)
                self._start_phase(idx, ops)
                self._finish_phase(ops)

    def _on_phase(self, event: PhaseEvent, ops: list[LogOp]) -> None:
        if event.key is None:
            if self._current is None:
                return
        else:
            target = next((i for i, p in enumerate(self._phases) if p.key == event.key), None)
            if target is None:
                return
            if target != self._current:
                if target in self._started:
                    return
                if self._current is not None:
                    self._finish_phase(ops)
                self._start_phase(target, ops, title=event.title)
        idx = self._current
        if idx is None:
            return
        self._last_event = event
        if event.summary:
            self._summary = tuple(event.summary)
        line = self._tqdm(idx, event.done, event.total, event.postfix)
        if self._live:
            self._replace_last(line, ops)
        else:
            self._append(line, ops)
            self._live = True

    def _on_warning(self, event: WarningEvent, ops: list[LogOp]) -> None:
        body = _first_line(event.text, _WARNING_MAX_CHARS)
        if self._running and self._current is not None:
            self._pending_warnings[body] = self._pending_warnings.get(body, 0) + 1
        else:
            self._append(self._warning_line(body), ops)
