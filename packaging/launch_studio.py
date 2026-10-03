"""SeisBricks GUI entry script for freeze tools (PyInstaller / pyside6-deploy).

Equivalent to ``python -m src.seisbricks``; see ``_launch_common`` for why a
separate script exists and what it does before the GUI starts.

Options handled here (everything else is passed on to the GUI unchanged):

``--version``
    Print ``SeisBricks <version> (<commit>, <tool>)`` and exit. A windowed
    Windows build has no stdout; use ``seisbricks-worker --version`` there.
``--smoke [--smoke-report PATH] [--smoke-data NPZ]``
    Headless packaged-artifact self test (``_smoke.py``). Exit code 0 = pass.
``--seisbricks-worker ...`` / ``-m src.seisbricks.worker ...``
    Run the heavy worker instead of the GUI. ``WorkerCommand`` uses this in
    frozen builds that have no separate ``seisbricks-worker`` executable.

Everything else goes to ``src.seisbricks.ui.bootstrap.run`` — the same
start-up sequence as ``python -m src.seisbricks``.
"""

from __future__ import annotations

import multiprocessing
import sys

import _launch_common as common


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    # Defensive: a dependency that starts using multiprocessing must not
    # re-launch the GUI endlessly in a frozen build (§4.3 step 1).
    multiprocessing.freeze_support()
    common.apply_env_defaults()

    worker_args = common.worker_args(argv)
    if worker_args is not None:
        return common.run_worker(worker_args)
    if "--version" in argv[1:]:
        return common.print_version()

    common.ensure_repo_on_path()
    if "--smoke" in argv[1:]:
        import _smoke

        return _smoke.run(
            report_path=common.option_value(argv, "--smoke-report"),
            data_path=common.option_value(argv, "--smoke-data"),
        )

    from src.seisbricks.__main__ import main as studio_main

    return studio_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
