"""How to launch the heavy worker, in source and in frozen builds (WP-05, R-01).

``SubprocessRunner`` used to run ``[sys.executable, "-m",
"src.seisbricks.worker", ...]``. In a frozen app ``sys.executable`` is the
GUI executable itself, so that command would start a second GUI instead of
the worker. :func:`resolve_worker_command` is the one place that knows the
difference (design principle P1: frozen-only branches live in the paths
module and here):

========================  ===================================================
mode                      command
========================  ===================================================
override (tests)          ``SEISBRICKS_WORKER_CMD`` — a JSON list, e.g.
                          ``["/path/to/python", "-m", "src.seisbricks.worker"]``
explicit interpreter      ``[python, "-m", "src.seisbricks.worker", ...]``
source                    ``[sys.executable, "-m", "src.seisbricks.worker", ...]``,
                          cwd = repository root (the import root)
frozen, worker bundled    ``[<exe dir>/seisbricks-worker(.exe), ...]`` (option B)
frozen, no worker exe     ``[sys.executable, "--seisbricks-worker", ...]``
                          (option A; the launcher dispatches it)
========================  ===================================================

Qt-free on purpose (``core/`` rule): the runner turns the result into a
``QProcess`` call.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

WORKER_MODULE = "src.seisbricks.worker"
WORKER_SENTINEL = "--seisbricks-worker"
"""GUI-executable switch that runs the worker instead (§4.6: fixed from 1.0)."""
WORKER_EXE_STEM = "seisbricks-worker"
OVERRIDE_ENV = "SEISBRICKS_WORKER_CMD"

_REPO_ROOT = Path(__file__).resolve().parents[4]


@dataclass(frozen=True)
class WorkerCommand:
    program: str
    args: tuple[str, ...]
    cwd: str | None = None
    """``None`` = inherit the parent's working directory."""
    hide_console: bool = False
    """Windows: start the (console) worker executable without a console window."""


def is_frozen() -> bool:
    """True inside a PyInstaller or Nuitka build."""
    return bool(getattr(sys, "frozen", False)) or "__compiled__" in globals()


def resolve_worker_command(
    job_args: Sequence[str] = (),
    *,
    python: str | None = None,
    environ: Mapping[str, str] | None = None,
    frozen: bool | None = None,
    executable: str | None = None,
    platform: str | None = None,
) -> WorkerCommand:
    """The command that runs ``worker.py`` with ``job_args``.

    The keyword arguments other than ``python`` exist for tests.
    """
    environ = os.environ if environ is None else environ
    job_args = tuple(job_args)
    repo_root = str(_REPO_ROOT)

    override = environ.get(OVERRIDE_ENV)
    if override:
        prefix = json.loads(override)
        valid = isinstance(prefix, list) and all(isinstance(p, str) for p in prefix)
        if not valid or not prefix:
            raise ValueError(f"{OVERRIDE_ENV} must be a non-empty JSON list of strings")
        return WorkerCommand(prefix[0], (*prefix[1:], *job_args), cwd=repo_root)

    module_args = ("-m", WORKER_MODULE, *job_args)
    if python is not None:
        return WorkerCommand(python, module_args, cwd=repo_root)

    frozen = is_frozen() if frozen is None else frozen
    executable = sys.executable if executable is None else executable
    if not frozen:
        return WorkerCommand(executable, module_args, cwd=repo_root)

    platform = sys.platform if platform is None else platform
    suffix = ".exe" if platform.startswith("win") else ""
    dedicated = Path(executable).resolve().parent / f"{WORKER_EXE_STEM}{suffix}"
    if dedicated.is_file():
        return WorkerCommand(
            str(dedicated), job_args, hide_console=platform.startswith("win")
        )
    return WorkerCommand(executable, (WORKER_SENTINEL, *job_args))
