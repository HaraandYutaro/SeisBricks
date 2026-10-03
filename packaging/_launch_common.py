"""Start-up helpers shared by the freeze-tool entry scripts.

``launch_studio.py`` (GUI) and ``launch_worker.py`` (heavy worker) are the
scripts handed to PyInstaller / pyside6-deploy (Nuitka). ``python -m`` cannot
be given to a freeze tool, so these thin scripts stand in for
``python -m src.seisbricks`` / ``python -m src.seisbricks.worker``
(distribution_design_report.md §4.5, WP-08).

Everything here is tool-agnostic (design principle P2): the same code runs
from source (``python packaging/launch_studio.py``), from a PyInstaller
onedir, and from a Nuitka standalone build. Nothing in ``src/`` is changed —
the launcher only calls existing public entry points (``main()`` of
``src.seisbricks.__main__`` and ``src.seisbricks.worker``).

What is still here rather than in ``src/``:

* Environment defaults for the matplotlib / numba cache dirs are set here,
  before anything imports matplotlib or numba (§4.3 step 3). PR-5's
  ``app/paths.py`` will become the single source of these paths.
* :func:`worker_args` turns the GUI executable into the worker when
  ``WorkerCommand`` (``src/seisbricks/core/engine/worker_command.py``) starts
  it with ``--seisbricks-worker`` — the fallback for builds without the
  dedicated ``seisbricks-worker`` executable, e.g. Nuitka (§4.4 option A).
  The older ``-m src.seisbricks.worker`` shape is still accepted.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

APP_NAME = "SeisBricks"
ORG_NAME = "SeisBricks"
"""Persisted names, shared by both editions (paid_edition_design.md §4, §5).
Must equal the ``QSettings("SeisBricks", "SeisBricks")`` names in
``src/seisbricks/app/app_settings.py`` — the on-disk locations below follow
Qt's ``<org>/<app>`` layout so that WP-02 can switch to ``QStandardPaths``
without moving anyone's cache."""

WORKER_MODULE = "src.seisbricks.worker"
WORKER_SENTINEL = "--seisbricks-worker"
"""Explicit worker switch for the GUI executable (§4.6: fixed from 1.0 on)."""

BUILD_INFO_NAME = "seisbricks_build_info.json"
"""Written next to the bundled code at build time (``build_info.py``)."""

_REPO_ROOT = Path(__file__).resolve().parents[1]


# -- where am I running ------------------------------------------------------
def frozen_tool() -> str | None:
    """``"pyinstaller"`` / ``"nuitka"`` for a frozen build, ``None`` from source."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return "pyinstaller"
    if "__compiled__" in globals():
        return "nuitka"
    return None


def bundle_root() -> Path:
    """Directory holding the bundled code and data files.

    PyInstaller onedir: ``_internal/`` (``sys._MEIPASS``). Nuitka standalone:
    the ``.dist`` directory. Source: the repository root.
    """
    tool = frozen_tool()
    if tool == "pyinstaller":
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    if tool == "nuitka":
        return Path(__compiled__.containing_dir)  # type: ignore[name-defined]  # noqa: F821
    return _REPO_ROOT


def install_dir() -> Path:
    """Directory holding the executables (what the user installed)."""
    if frozen_tool() is None:
        return _REPO_ROOT
    return Path(sys.executable).resolve().parent


def ensure_repo_on_path() -> None:
    """Make ``import src`` work when a launcher is run from source."""
    if frozen_tool() is None and str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))


# -- per-user locations (install dir stays read-only, P4) --------------------
def user_cache_dir(platform: str | None = None, environ: dict[str, str] | None = None) -> Path:
    """Qt-compatible ``CacheLocation`` for ``SeisBricks/SeisBricks``.

    Computed without Qt on purpose: it is needed before Qt may be imported.
    ``platform`` / ``environ`` exist for tests.
    """
    platform = sys.platform if platform is None else platform
    environ = os.environ if environ is None else environ
    home = Path(environ.get("HOME") or environ.get("USERPROFILE") or Path.home())
    if platform.startswith("win"):
        base = Path(environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
        return base / ORG_NAME / APP_NAME / "cache"
    if platform == "darwin":
        return home / "Library" / "Caches" / ORG_NAME / APP_NAME
    base = Path(environ.get("XDG_CACHE_HOME") or home / ".cache")
    return base / ORG_NAME / APP_NAME


def env_defaults(platform: str | None = None, environ: dict[str, str] | None = None) -> dict[str, str]:
    """Environment variables every entry point sets (only if still unset)."""
    cache = user_cache_dir(platform, environ)
    return {
        # Binding pin: must precede any Qt / pyqtgraph import (T-02).
        "QT_API": "pyside6",
        "PYQTGRAPH_QT_LIB": "PySide6",
        # Read at import time by matplotlib / numba (§4.2).
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
    }


def apply_env_defaults() -> dict[str, str]:
    """``os.environ.setdefault`` for :func:`env_defaults`; returns what is in effect."""
    effective = {}
    defaults = env_defaults()
    if frozen_tool() == "pyinstaller":
        # PyInstaller's pyi_rth_mplconfig runtime hook has already pointed
        # MPLCONFIGDIR at a fresh temp dir (deleted at exit), which rebuilds
        # matplotlib's font cache on every launch. That protects onefile builds,
        # whose bundled font paths change per run; a onedir install keeps stable
        # paths, so use the persistent per-user cache (§4.2) instead.
        os.environ["MPLCONFIGDIR"] = defaults["MPLCONFIGDIR"]
    for key, value in defaults.items():
        effective[key] = os.environ.setdefault(key, value)
    for key in ("MPLCONFIGDIR", "NUMBA_CACHE_DIR"):
        try:
            Path(effective[key]).mkdir(parents=True, exist_ok=True)
        except OSError:
            # matplotlib / numba fall back on their own; the smoke test and
            # the future log header report the directory that failed.
            pass
    return effective


# -- worker dispatch ----------------------------------------------------------
def worker_args(argv: list[str]) -> list[str] | None:
    """Worker arguments if ``argv`` asks for the heavy worker, else ``None``.

    Accepts the shape ``SubprocessRunner`` produces today
    (``<exe> -m src.seisbricks.worker <job_type> ...``) and the explicit
    sentinel (``<exe> --seisbricks-worker <job_type> ...``).
    """
    if len(argv) >= 3 and argv[1] == "-m" and argv[2] == WORKER_MODULE:
        return argv[3:]
    if len(argv) >= 2 and argv[1] == WORKER_SENTINEL:
        return argv[2:]
    return None


def configure_worker_stdio() -> None:
    """Make stdout/stderr usable UTF-8 text streams for the JSON-lines pipe.

    * English-locale Windows pipes default to cp1252, so a Japanese
      ``print()`` in the analysis mixins would raise ``UnicodeEncodeError``
      and kill the job (R-06, T-14).
    * A windowed (GUI-subsystem) executable may start with ``sys.stdout is
      None`` even though ``QProcess`` handed it a pipe; reopen fd 1/2 then.
    """
    for name, fd in (("stdout", 1), ("stderr", 2)):
        stream = getattr(sys, name)
        if stream is None:
            try:
                stream = open(  # noqa: SIM115 - lives for the whole process
                    fd, "w", encoding="utf-8", errors="backslashreplace",
                    buffering=1, closefd=False,
                )
            except OSError:
                continue
            setattr(sys, name, stream)
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, ValueError, OSError):
            pass


def run_worker(args: list[str]) -> int:
    configure_worker_stdio()
    ensure_repo_on_path()
    from src.seisbricks.worker import main as worker_main

    return worker_main(args)


# -- version / build info -----------------------------------------------------
def build_info() -> dict[str, Any]:
    """Build metadata: the bundled JSON when frozen, computed from source otherwise."""
    bundled = bundle_root() / BUILD_INFO_NAME
    if frozen_tool() is not None and bundled.is_file():
        return json.loads(bundled.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from build_info import collect_build_info
    finally:
        sys.path.pop(0)
    return collect_build_info(_REPO_ROOT)


def version_line() -> str:
    info = build_info()
    commit = info.get("commit") or "unknown"
    dirty = "+dirty" if info.get("dirty") else ""
    tool = frozen_tool() or "source"
    name = info.get("display_name") or APP_NAME
    edition = info.get("edition") or "unknown"
    return f"{name} {info.get('version', '0+unknown')} ({edition}; {commit[:12]}{dirty}, {tool})"


def print_version() -> int:
    line = version_line()
    if sys.stdout is not None:
        print(line, flush=True)
    return 0


def option_value(argv: list[str], name: str) -> str | None:
    """Value of ``--name VALUE`` or ``--name=VALUE`` in ``argv``."""
    for index, arg in enumerate(argv):
        if arg == name and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return None
