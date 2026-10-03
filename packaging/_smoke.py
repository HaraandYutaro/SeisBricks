"""Headless self test for a packaged (or source) SeisBricks: ``--smoke``.

Run by ``launch_studio.py --smoke`` *inside* the artifact, so it exercises
exactly what was bundled: Qt platform/image plugins, the main window, the
engine (light op + cache hit), matplotlib's Qt backend and data files,
pyqtgraph's colormaps and exporter, numba/disba with the JIT on (spike S4),
the heavy worker through the real ``SubprocessRunner`` (R-01) including
cancel, and — for a frozen build — that nothing was written into the install
directory (T-20). Test IDs refer to distribution_audit/04_test_release_matrix.md.

The result is a JSON report (``--smoke-report PATH``; also printed when a
stdout exists). Exit code 0 means every required check passed.

Only public ``src/`` entry points are used (``MainWindow``, the controller's
lane/block methods, ``SubprocessRunner``), plus two read-only peeks that are
marked where they happen.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import _launch_common as common

# Modules that must not be pulled in by the UI path. Mirrors the exclude list
# of packaging/pyinstaller/seisbricks.spec: if one of these shows up here in
# a *source* run, excluding it from the bundle would break the app.
MUST_NOT_LOAD = (
    "PyQt6", "PyQt5", "PySide2", "tkinter", "testcodes", "pytest", "hypothesis", "IPython",
)

# Edition expectations the *host* hands in (``SEISBRICKS_SMOKE_EXPECT`` = path to
# a JSON file), so the free tree never has to spell out the paid module names:
#   {"forbidden_modules": ["a.b", ...], "ops": {"single": [...], "group": [...]}}
# ``forbidden_modules`` must be neither in ``sys.modules`` nor importable (in a
# frozen build: not bundled); ``ops`` must equal the registries' op_id sets.
EXPECT_ENV = "SEISBRICKS_SMOKE_EXPECT"

WORKER_TIMEOUT_S = 180.0
CANCEL_BUDGET_S = 1.5


class _Checks:
    def __init__(self) -> None:
        self.results: list[dict[str, Any]] = []

    def run(self, name: str, fn: Callable[[], dict[str, Any]], *, required: bool = True) -> dict[str, Any]:
        started = time.perf_counter()
        entry: dict[str, Any] = {"name": name, "required": required}
        try:
            detail = fn() or {}
            entry["ok"] = bool(detail.pop("ok", True))
            entry["detail"] = detail
        except Exception as error:  # noqa: BLE001 - every failure goes into the report
            entry["ok"] = False
            entry["error"] = f"{type(error).__name__}: {error}"
            entry["traceback"] = traceback.format_exc()
        entry["seconds"] = round(time.perf_counter() - started, 3)
        self.results.append(entry)
        return entry

    @property
    def passed(self) -> bool:
        return all(r["ok"] for r in self.results if r["required"])


def _snapshot(root: Path) -> dict[str, int]:
    files: dict[str, int] = {}
    for path in root.rglob("*"):
        if path.is_file():
            try:
                files[str(path.relative_to(root))] = path.stat().st_size
            except OSError:
                continue
    return files


def _pid_alive(pid: int) -> bool:
    if sys.platform.startswith("win"):
        import ctypes

        synchronize, wait_timeout = 0x00100000, 0x00000102
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        try:
            return kernel32.WaitForSingleObject(handle, 0) == wait_timeout
        finally:
            kernel32.CloseHandle(handle)
    status = Path(f"/proc/{pid}/status")
    if status.exists():
        try:
            state = next(
                (line for line in status.read_text().splitlines() if line.startswith("State:")), ""
            )
        except OSError:
            return False
        return "Z" not in state.split(":", 1)[-1][:3]
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _wait(app: Any, predicate: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return predicate()


def run(report_path: str | None = None, data_path: str | None = None) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    tool = common.frozen_tool()
    install_dir = common.install_dir()
    before = _snapshot(install_dir) if tool is not None else None
    checks = _Checks()
    state: dict[str, Any] = {}
    expect: dict[str, Any] = {}
    expect_path = os.environ.get(EXPECT_ENV)
    if expect_path:
        expect = json.loads(Path(expect_path).read_text(encoding="utf-8"))

    def edition_name() -> str:
        from src.seisbricks.edition import EDITION

        return str(EDITION)

    def environment() -> dict[str, Any]:
        keys = ("QT_API", "PYQTGRAPH_QT_LIB", "MPLCONFIGDIR", "NUMBA_CACHE_DIR", "QT_QPA_PLATFORM")
        env = {key: os.environ.get(key) for key in keys}
        return {
            "ok": env["QT_API"] == "pyside6" and env["PYQTGRAPH_QT_LIB"] == "PySide6",
            "tool": tool or "source",
            "version": common.version_line(),
            "executable": sys.executable,
            "bundle_root": str(common.bundle_root()),
            "install_dir": str(install_dir),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "env": env,
        }

    def qt_start() -> dict[str, Any]:
        from PySide6 import __version__ as pyside_version
        from PySide6.QtCore import qVersion
        from PySide6.QtGui import QImageWriter
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([sys.argv[0]])
        state["app"] = app
        formats = sorted(bytes(f).decode() for f in QImageWriter.supportedImageFormats())
        return {
            "ok": "png" in formats and "jpg" in formats,
            "platform_plugin": app.platformName(),
            "qt": qVersion(),
            "pyside6": pyside_version,
            "image_writer_formats": formats,
            "svg_writer": "svg" in formats,
        }

    def main_window() -> dict[str, Any]:
        from src.seisbricks.app.op_catalog import build_default_registry
        from src.seisbricks.ui import fonts
        from src.seisbricks.ui.main_window import MainWindow

        app = state["app"]
        font_line = fonts.describe(fonts.apply_japanese_font(app), app)
        # settings={} keeps the smoke run away from the user's real QSettings.
        window = MainWindow(registry=build_default_registry(include_synthetic=True), settings={})
        window.show()
        app.processEvents()
        state["window"] = window
        from src.seisbricks import app_info

        # The title is the edition's display name (paid_edition_design.md §11 Q1).
        return {"ok": window.windowTitle() == app_info.DISPLAY_NAME, "title": window.windowTitle(), "font": font_line}

    def light_op_synthetic() -> dict[str, Any]:
        controller = state["window"].controller
        lane = controller.add_synthetic_lane(name="smoke", fs=10000.0, n_channels=6, n_samples=128, noise=0.0)
        block = controller.insert_block("synthetic.gain", {"factor": 2.0}, [lane.id])
        first = controller.recompute_now()
        # T-44: an unchanged grid must be served entirely from the cache.
        second = controller.executor.run(controller.document.grid)
        return {
            "ok": block is not None and first is not None and bool(first.executed) and not second.executed,
            "executed_first": len(first.executed) if first else None,
            "executed_second": len(second.executed),
        }

    def light_op_real() -> dict[str, Any]:
        controller = state["window"].controller
        errors: list[str] = []
        controller.errorRaised.connect(errors.append)
        (lane,) = controller.add_lanes_from_paths([data_path])
        axes = tuple(getattr(lane.data, "valid_axes", ()) or ("y",))
        block = controller.insert_block("core_bridge.gain_agc", {"axis": axes[0]}, [lane.id])
        # A failed run leaves last_run at the previous run, so run the engine
        # directly: an op failure then raises here with its real traceback.
        run_ = controller.executor.run(controller.document.grid)
        executed = [tuple(map(str, key)) for key in run_.executed]
        # T-44: an unchanged grid must be served entirely from the cache.
        again = controller.executor.run(controller.document.grid)
        return {
            "ok": block is not None and (str(block.id), str(lane.id)) in executed and not errors
            and not again.executed,
            "executed_second": len(again.executed),
            "data": data_path,
            "axis": axes[0],
            "executed": len(executed),
            "errors": errors,
        }

    def matplotlib_qtagg() -> dict[str, Any]:
        import matplotlib

        matplotlib.use("qtagg")
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure

        figure = Figure(figsize=(3, 2))
        figure.add_subplot().plot([0, 1, 2], [0, 1, 0])
        canvas = FigureCanvasQTAgg(figure)
        canvas.draw()
        data_path_ = Path(matplotlib.get_data_path())
        return {
            "ok": (data_path_ / "matplotlibrc").is_file(),
            "backend": matplotlib.get_backend(),
            "data_path": str(data_path_),
            "configdir": matplotlib.get_configdir(),
        }

    def pyqtgraph_export() -> dict[str, Any]:
        import pyqtgraph as pg
        import pyqtgraph.exporters

        colormap = pg.colormap.get("CET-L9")
        widget = pg.PlotWidget()
        widget.plot([0, 1, 2, 3], [0, 1, 0, 1])
        state["app"].processEvents()
        with tempfile.TemporaryDirectory(prefix="seisbricks_smoke_") as tmp:
            out = Path(tmp) / "plot.png"
            pyqtgraph.exporters.ImageExporter(widget.plotItem).export(str(out))
            size = out.stat().st_size if out.exists() else 0
        widget.close()
        return {"ok": colormap is not None and size > 0, "png_bytes": size, "pyqtgraph": pg.__version__}

    def numba_disba() -> dict[str, Any]:
        import numba
        import numpy as np
        from disba import PhaseDispersion

        # thickness [km], Vp, Vs [km/s], density [g/cm3]: a 3-layer shallow site.
        model = np.array([[0.005, 0.50, 0.20, 1.8], [0.010, 1.00, 0.35, 1.9], [1.000, 1.60, 0.60, 2.0]])
        periods = np.linspace(0.02, 0.2, 25)
        timings = []
        for _ in range(2):
            started = time.perf_counter()
            curve = PhaseDispersion(*model.T)(periods, mode=0, wave="rayleigh")
            timings.append(round(time.perf_counter() - started, 4))
        # Read-only peek: a jitted kernel is a numba Dispatcher with compiled
        # signatures; with NUMBA_DISABLE_JIT it is a plain Python function.
        import disba._cps._surf96 as surf96

        dispatchers = [v for v in vars(surf96).values() if hasattr(v, "signatures")]
        jit_active = any(d.signatures for d in dispatchers)
        cache_dir = Path(numba.config.CACHE_DIR or "")
        cache_files = sorted(p.name for p in cache_dir.rglob("*.nbi")) if cache_dir.is_dir() else []
        return {
            "ok": jit_active and not numba.config.DISABLE_JIT and len(curve.velocity) > 0,
            "numba": numba.__version__,
            "disable_jit": bool(numba.config.DISABLE_JIT),
            "jit_active": jit_active,
            "first_call_s": timings[0],
            "second_call_s": timings[1],
            "cache_dir": str(cache_dir),
            "cache_index_files": len(cache_files),
            "points": int(len(curve.velocity)),
        }

    def worker_unknown_job() -> dict[str, Any]:
        # The free edition registers no heavy job: the wire protocol is checked
        # with a job name nobody knows, which must come back as ``failed``.
        from src.seisbricks.core.engine.subprocess_runner import SubprocessRunner
        from src.seisbricks.core.engine.worker_command import resolve_worker_command

        command = resolve_worker_command()
        runner = SubprocessRunner()
        outcome: dict[str, Any] = {}
        runner.finished.connect(lambda result: outcome.setdefault("result", result))
        runner.failed.connect(lambda message: outcome.setdefault("failed", message))
        runner.start("no_such_job", {})
        _wait(state["app"], lambda: bool(outcome), WORKER_TIMEOUT_S)
        return {
            "ok": "failed" in outcome and "result" not in outcome and not runner.is_running,
            "worker_command": [command.program, *command.args],
            "failed": outcome.get("failed"),
        }

    def worker_roundtrip() -> dict[str, Any]:
        from src.seisbricks.core.engine.subprocess_runner import SubprocessRunner
        from src.seisbricks.core.engine.worker_command import resolve_worker_command

        command = resolve_worker_command()
        runner = SubprocessRunner()
        progress: list[float] = []
        outcome: dict[str, Any] = {}
        runner.progressChanged.connect(lambda value, _stage: progress.append(value))
        runner.finished.connect(lambda result: outcome.setdefault("result", result))
        runner.failed.connect(lambda message: outcome.setdefault("failed", message))
        started = time.perf_counter()
        runner.start("demo_long", {"duration": 0.6, "steps": 3})
        _wait(state["app"], lambda: bool(outcome), WORKER_TIMEOUT_S)
        return {
            "ok": "result" in outcome and progress == sorted(progress) and len(progress) >= 3,
            "worker_command": [command.program, *command.args],
            "seconds_to_result": round(time.perf_counter() - started, 3),
            "progress": progress,
            "result": outcome.get("result"),
            "failed": outcome.get("failed"),
        }

    def worker_cancel() -> dict[str, Any]:
        from src.seisbricks.core.engine.subprocess_runner import SubprocessRunner

        runner = SubprocessRunner()
        seen: dict[str, Any] = {}
        runner.progressChanged.connect(lambda value, _stage: seen.setdefault("progress", value))
        runner.cancelled.connect(lambda: seen.setdefault("cancelled", True))
        runner.start("demo_long", {"duration": 30.0, "steps": 300})
        if not _wait(state["app"], lambda: "progress" in seen, WORKER_TIMEOUT_S):
            runner.cancel()
            return {"ok": False, "reason": "worker never reported progress"}
        pid = int(runner._process.processId())  # read-only peek at the live child
        started = time.perf_counter()
        runner.cancel()
        gone = _wait(state["app"], lambda: not _pid_alive(pid), CANCEL_BUDGET_S)
        return {
            "ok": gone and seen.get("cancelled", False) and not runner.is_running,
            "pid_gone_s": round(time.perf_counter() - started, 3) if gone else None,
        }

    def module_hygiene() -> dict[str, Any]:
        loaded = sorted({name.split(".", 1)[0] for name in sys.modules})
        leaked = [name for name in MUST_NOT_LOAD if name in sys.modules]
        pyqt6_bundled = tool is not None and importlib.util.find_spec("PyQt6") is not None
        forbidden = list(expect.get("forbidden_modules", ()))
        # Any submodule of a forbidden name counts as loaded, too.
        leaked += sorted(
            name for name in sys.modules
            if any(name == f or name.startswith(f + ".") for f in forbidden)
        )
        present: list[str] = []
        for name in forbidden:
            try:
                if importlib.util.find_spec(name) is not None:
                    present.append(name)
            except (ImportError, ValueError):
                continue
        return {
            "ok": not leaked and not present and not pyqt6_bundled,
            "leaked": leaked,
            "forbidden_importable": present,
            "forbidden_checked": len(forbidden),
            "pyqt6_importable_in_bundle": pyqt6_bundled,
            "loaded_top_level": loaded,
        }

    def edition_registry() -> dict[str, Any]:
        from src.seisbricks.adapters.group_ops import build_group_registry
        from src.seisbricks.app.op_catalog import build_default_registry

        single = sorted(o.op_id for o in build_default_registry())
        group = sorted(o.op_id for o in build_group_registry())
        want = expect.get("ops")
        detail: dict[str, Any] = {"edition": edition_name(), "single": single, "group": group}
        if want is None:
            detail["note"] = f"no expectation given ({EXPECT_ENV} unset): op ids reported only"
            return detail
        detail["missing"] = sorted((set(want["single"]) - set(single)) | (set(want["group"]) - set(group)))
        detail["unexpected"] = sorted((set(single) - set(want["single"])) | (set(group) - set(want["group"])))
        detail["ok"] = not detail["missing"] and not detail["unexpected"]
        return detail

    def edition_identity() -> dict[str, Any]:
        # The edition comes from the code (edition.py); build info only records
        # it. A bundle whose record disagrees was built from another tree
        # (paid_edition_design.md §10.1, S-A).
        from src.seisbricks import app_info

        info = common.build_info()
        detail: dict[str, Any] = {
            "edition": app_info.EDITION,
            "display_name": app_info.DISPLAY_NAME,
            "build_info_edition": info.get("edition"),
            "build_info_display_name": info.get("display_name"),
        }
        detail["ok"] = (
            app_info.EDITION == edition_name() == info.get("edition")
            and app_info.DISPLAY_NAME == info.get("display_name")
        )
        return detail

    checks.run("environment", environment)
    checks.run("edition_identity", edition_identity)
    checks.run("edition_registry", edition_registry)
    if checks.run("qt_start", qt_start)["ok"]:
        if checks.run("main_window", main_window)["ok"]:
            # The free edition has no synthetic ops (and a synthetic shot has no
            # SingleProcesser methods): its engine check is light_op_real only.
            if edition_name() != "free":
                checks.run("light_op_synthetic", light_op_synthetic)
            if data_path:
                checks.run("light_op_real", light_op_real)
        checks.run("matplotlib_qtagg", matplotlib_qtagg)
        checks.run("pyqtgraph_export", pyqtgraph_export)
        checks.run("numba_disba", numba_disba)
        if edition_name() == "free":
            checks.run("worker_unknown_job", worker_unknown_job)
        else:
            checks.run("worker_roundtrip", worker_roundtrip)
            checks.run("worker_cancel", worker_cancel)
    checks.run("module_hygiene", module_hygiene)

    window = state.get("window")
    if window is not None:
        window.close()
    if "app" in state:
        state["app"].processEvents()

    if before is not None:
        after = _snapshot(install_dir)
        added = sorted(set(after) - set(before))
        changed = sorted(k for k in set(after) & set(before) if after[k] != before[k])
        checks.results.append({
            "name": "install_dir_unchanged", "required": True, "ok": not added and not changed,
            "detail": {"added": added[:50], "changed": changed[:50]}, "seconds": 0.0,
        })

    report = {"passed": checks.passed, "checks": checks.results}
    text = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(text + "\n", encoding="utf-8")
    if sys.stdout is not None:
        summary = ", ".join(f"{r['name']}={'ok' if r['ok'] else 'FAIL'}" for r in checks.results)
        print(summary if report_path else text, flush=True)
    return 0 if checks.passed else 1
