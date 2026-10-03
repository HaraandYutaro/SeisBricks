"""SeisBricks heavy-worker entry script for freeze tools.

Equivalent to ``python -m src.seisbricks.worker <job_type> --params-json ...``
and built as the console executable ``seisbricks-worker`` (design option B,
distribution_design_report.md §4.4). Qt is never imported on this path.

``WorkerCommand`` (``src/seisbricks/core/engine/worker_command.py``) starts
this executable whenever it sits next to the GUI executable. ``--version``
here is also the way to query a windowed Windows build from a console.
"""

from __future__ import annotations

import multiprocessing
import sys

import _launch_common as common


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    multiprocessing.freeze_support()
    common.apply_env_defaults()
    if argv[1:2] == ["--version"]:
        return common.print_version()
    args = common.worker_args(argv)
    return common.run_worker(argv[1:] if args is None else args)


if __name__ == "__main__":
    raise SystemExit(main())
