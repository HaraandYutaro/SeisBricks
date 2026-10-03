"""SubprocessRunner: QProcess-backed execution for ``cost_hint="heavy"``
work (prompt5.md タスク2, engine_flow.svg の Subprocess (QProcess) 箱).

Launches ``worker.py <job_type> --params-json <json>`` (``worker.py``'s
contract) via ``QProcess`` — never blocks the Qt event loop, since
``QProcess`` is itself signal/event driven. *How* the worker is started
(``python -m src.seisbricks.worker`` from source, the bundled
``seisbricks-worker`` executable in a frozen build) is decided by
:func:`~src.seisbricks.core.engine.worker_command.resolve_worker_command`
(distribution_design_report.md §4.4, R-01). Progress
arrives as JSON-lines on stdout and is re-emitted as :attr:`progressChanged`;
:meth:`cancel` guarantees the child is gone within about half a second via
``terminate()`` escalating to ``kill()`` (prompt5.md: 「terminate(1 秒以内
に効くこと)」), well inside the 1-second budget the accept criteria set.
A worker that cannot be started at all (``QProcess.FailedToStart``) is
reported through :attr:`failed` like any other failure (R-06).
"""

from __future__ import annotations

import json
from typing import Any

from PySide6.QtCore import QObject, QProcess, QTimer, Signal

from src.seisbricks.core.engine.worker_command import (
    WorkerCommand,
    resolve_worker_command,
)

_KILL_ESCALATION_MS = 500
_CREATE_NO_WINDOW = 0x08000000


class SubprocessRunner(QObject):
    """Runs one ``worker.py`` job at a time; call :meth:`start` again to
    replace whatever is currently running (the previous child is cancelled
    first)."""

    progressChanged = Signal(float, str)
    finished = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, *, python: str | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._python = python
        """Explicit interpreter (kept for callers/tests that pass one); ``None``
        lets :func:`resolve_worker_command` pick the right command."""
        self._process: QProcess | None = None
        self._stdout_buffer = ""
        self._stderr_buffer = ""
        self._result: dict[str, Any] | None = None
        self._error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning

    def start(self, job_type: str, params: dict[str, Any] | None = None) -> None:
        if self._process is not None:
            self.cancel()
        self._stdout_buffer = ""
        self._stderr_buffer = ""
        self._result = None
        self._error = None

        command = resolve_worker_command(
            [job_type, "--params-json", json.dumps(params or {})], python=self._python
        )
        process = QProcess(self)
        if command.cwd is not None:
            process.setWorkingDirectory(command.cwd)
        _hide_console_window(process, command)
        process.readyReadStandardOutput.connect(self._on_stdout)
        process.readyReadStandardError.connect(self._on_stderr)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error_occurred)
        self._process = process
        process.start(command.program, list(command.args))

    def cancel(self) -> None:
        """Terminate the running job. Guaranteed dead within ~1 second.

        Detaches ``process`` from this runner's shared (single-job) state
        immediately and reports ``cancelled`` right away, rather than
        waiting for the OS to actually reap it — ``terminate()`` escalating
        to ``kill()`` still runs to completion in the background, on its own
        timer, so a superseded process cannot corrupt whatever job replaces
        it (it no longer feeds ``_on_stdout``/``_on_finished`` at all).
        """
        process = self._process
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            return
        self._process = None
        process.readyReadStandardOutput.disconnect(self._on_stdout)
        process.readyReadStandardError.disconnect(self._on_stderr)
        process.finished.disconnect(self._on_finished)
        process.errorOccurred.disconnect(self._on_error_occurred)
        process.finished.connect(process.deleteLater)
        process.terminate()
        # The escalation timer is the process's child: when a process that
        # obeyed terminate() is deleted (finished -> deleteLater), its pending
        # kill goes with it instead of later touching a deleted QProcess
        # (RuntimeError in the event loop, which diagnostics would report to
        # the user as an unexpected error). kill() on a finished process is a no-op.
        timer = QTimer(process)
        timer.setSingleShot(True)
        timer.timeout.connect(process.kill)
        timer.start(_KILL_ESCALATION_MS)
        self.cancelled.emit()

    # -- stdout/stderr parsing -------------------------------------------
    def _on_stdout(self) -> None:
        process = self._process
        if process is None:
            return
        chunk = bytes(process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._stdout_buffer += chunk
        while "\n" in self._stdout_buffer:
            line, self._stdout_buffer = self._stdout_buffer.split("\n", 1)
            line = line.strip()
            if not line:
                continue
            self._handle_line(line)

    def _on_stderr(self) -> None:
        process = self._process
        if process is None:
            return
        self._stderr_buffer += bytes(process.readAllStandardError()).decode(
            "utf-8", errors="replace"
        )

    def _handle_line(self, line: str) -> None:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return
        if "error" in payload:
            self._error = str(payload["error"])
            return
        if "result" in payload:
            self._result = payload["result"]
        if "progress" in payload:
            self.progressChanged.emit(float(payload["progress"]), str(payload.get("stage", "")))

    # -- completion --------------------------------------------------------
    def _on_error_occurred(self, error: QProcess.ProcessError) -> None:
        """Turn ``FailedToStart`` into :attr:`failed` (it never reaches ``finished``).

        Crashes and kills also raise ``errorOccurred``, but they are followed
        by ``finished``, which already reports them. A bound method plus
        ``sender()`` rather than a lambda holding the process: a slot that
        keeps its own sender alive can crash PySide when ``deleteLater``
        destroys the process.
        """
        process = self._process
        if error != QProcess.ProcessError.FailedToStart:
            return
        if process is None or self.sender() is not process:
            return
        self._process = None
        message = f"worker を起動できませんでした: {process.program()} ({process.errorString()})"
        process.deleteLater()
        self.failed.emit(message)

    def _on_finished(self, exit_code: int, _exit_status: QProcess.ExitStatus) -> None:
        # A cancelled process is detached in cancel() before it can reach
        # here (its ``finished`` signal is disconnected from this method),
        # so this is always the *current* job's natural completion.
        process, self._process = self._process, None
        if process is not None:
            process.deleteLater()

        if exit_code == 0 and self._result is not None:
            self.finished.emit(self._result)
            return
        message = self._error or self._stderr_buffer.strip() or f"worker exited with code {exit_code}"
        self.failed.emit(message)


def _hide_console_window(process: QProcess, command: WorkerCommand) -> None:
    """Windows: the worker executable is a console program; do not flash a window."""
    if not command.hide_console:
        return
    modifier = getattr(process, "setCreateProcessArgumentsModifier", None)
    if modifier is None:
        return

    def _no_window(arguments) -> None:
        arguments.flags |= _CREATE_NO_WINDOW

    modifier(_no_window)
