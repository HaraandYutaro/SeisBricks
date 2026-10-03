"""Worker entry point: ``python -m src.seisbricks.worker <job_type> ...``
(prompt5.md タスク2, engine_flow.svg の Subprocess (QProcess) 箱).

Import root is the repository root (same convention as
``src/seisbricks/__main__.py``), so this module is invoked as
``src.seisbricks.worker`` — a plain module run in a separate OS process
via ``QProcess``, never imported by the GUI process itself. That separation
is the point: a heavy (``cost_hint="heavy"``) job gets its own interpreter,
so it can be killed outright (``subprocess_runner.py``'s
``terminate()``/``kill()``) without touching the GUI process, and its
progress/result cross the process boundary as plain text — no shared Qt
objects, no pickling of live application state.

Wire protocol (stdout, one JSON object per line, ``flush=True`` after each)
-----------------------------------------------------------------------
* zero or more progress lines: ``{"progress": <0..1>, "stage": "<str>"}``
* exactly one final line, either:
  - ``{"progress": 1.0, "stage": "done", "result": {...}}`` on success
  - ``{"error": "<message>"}`` on failure (exit code is also non-zero)

Command line
------------
``python -m src.seisbricks.worker <job_type> --params-json '<json>'``

``job_type`` selects a callable from :data:`JOB_TYPES`. ``--params-json``
defaults to ``"{}"``.

job の登録 (seam S-3, split_design.md §4.3 (c))
-----------------------------------------------
この module は job を 1 つも持たない —— :data:`JOB_TYPES` は空の dict で
始まり、``src/seisbricks/edition.py`` が :func:`register_job` 越しに足す。
有料の走時トモグラフィは ``worker_paid.py``、試験用の ``demo_long`` は
``worker_research.py`` にあり、どちらも無料版の tree には入らない。
無料版の job 一覧は空である (台帳 U-26b:「枠のみ無料」)。

登録は **module を読んだ時点**で済ませる —— :func:`main` の argparse も
:func:`run` も、表が埋まっていることを前提にしてよい。frozen の worker
(``packaging/launch_worker.py`` → ``_launch_common.run_worker``) も、
GUI が起こす ``python -m src.seisbricks.worker`` も、同じこの module を
読むので登録経路は 1 本である。
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable

JobFn = Callable[[dict[str, Any], Callable[[float, str], None]], dict[str, Any]]


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload), flush=True)


def _as_list(value: Any) -> Any:
    """numpy -> JSON. The wire protocol is one JSON object per line."""
    tolist = getattr(value, "tolist", None)
    return tolist() if callable(tolist) else value


JOB_TYPES: dict[str, JobFn] = {}
"""job_type -> 実体。**空で始まる** (上の「job の登録」を参照)。"""


def register_job(name: str, job: JobFn) -> None:
    """``name`` で job を登録する (同じ名前なら差し替え)。"""
    JOB_TYPES[str(name)] = job


def _register_edition_jobs() -> None:
    """この edition の job を表に入れる (worker process 側の唯一の入口)。

    無料版の ``edition.py`` は何も登録しないので、表は空のままになる。
    """
    from src.seisbricks.edition import register_extra_jobs

    register_extra_jobs(register_job)


_register_edition_jobs()


def run(job_type: str, params: dict[str, Any]) -> int:
    try:
        job = JOB_TYPES[job_type]
    except KeyError:
        _emit({"error": f"unknown job_type: {job_type!r}"})
        return 1

    def report(progress: float, stage: str) -> None:
        _emit({"progress": progress, "stage": stage})

    try:
        result = job(params, report)
    except Exception as error:  # noqa: BLE001 - reported to the parent, not swallowed
        _emit({"error": f"{type(error).__name__}: {error}"})
        return 1

    _emit({"progress": 1.0, "stage": "done", "result": result})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.seisbricks.worker")
    # ``choices`` は付けない —— job を 1 つも持たない edition では空集合に
    # なり、argparse が usage を stderr に吐いて exit 2 で終わる。呼び手
    # (``SubprocessRunner``) が読むのは stdout の JSON-lines なので、
    # 知らない job は :func:`run` の ``{"error": ...}`` で返す (§8 R-4)。
    parser.add_argument("job_type")
    parser.add_argument("--params-json", default="{}")
    args = parser.parse_args(argv)
    params = json.loads(args.params_json)
    return run(args.job_type, params)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
