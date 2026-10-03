"""Host-side smoke test of a built SeisBricks artifact (WP-11c).

    python tests/packaged/run_smoke.py dist/pyinstaller/SeisBricks \
        [--data sample_data/npz/realdata/776.npz] [--report out.json] [--read-only]

Drives the artifact from outside, the way a user's machine would, with a
clean environment (no PYTHON* variables, no virtualenv) and a fresh
throw-away user profile:

1. structure  - no PyQt6 in the bundle (R-03), notices present, size recorded
2. version    - ``--version`` matches pyproject.toml (T-01 on the artifact)
3. worker     - the worker executable answers a ``demo_long`` job (T-30);
                free edition: an unknown job gives a JSON error
4. gui cold   - ``--smoke`` in a fresh profile (T-26..T-28, T-44, T-20)
5. gui warm   - ``--smoke`` again: numba's on-disk cache must make the first
                disba call faster (spike S4)

``--read-only`` (POSIX) removes write permission from the artifact while the
GUI runs (T-20 / DoD-3). Exit code 0 = all checks passed.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
GUI_NAMES = ("SeisBricks.exe", "SeisBricks", "SeisBricks.bin", "launch_studio.exe", "launch_studio.bin")
WORKER_NAMES = ("seisbricks-worker.exe", "seisbricks-worker")
GUI_TIMEOUT_S = 900


def find_executables(artifact: Path) -> tuple[Path, Path | None]:
    exe_dir = artifact / "Contents" / "MacOS" if artifact.suffix == ".app" else artifact
    gui = next((exe_dir / n for n in GUI_NAMES if (exe_dir / n).is_file()), None)
    if gui is None:
        raise SystemExit(f"no GUI executable found in {exe_dir}")
    worker = next((exe_dir / n for n in WORKER_NAMES if (exe_dir / n).is_file()), None)
    return gui, worker


def clean_env(profile: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and k not in ("VIRTUAL_ENV", "CONDA_PREFIX")}
    env.update(
        QT_QPA_PLATFORM="offscreen",
        HOME=str(profile),
        USERPROFILE=str(profile),
        XDG_CACHE_HOME=str(profile / ".cache"),
        XDG_CONFIG_HOME=str(profile / ".config"),
        XDG_DATA_HOME=str(profile / ".local" / "share"),
        LOCALAPPDATA=str(profile / "AppData" / "Local"),
        APPDATA=str(profile / "AppData" / "Roaming"),
    )
    return env


def _set_writable(root: Path, writable: bool) -> None:
    for path in [root, *root.rglob("*")]:
        if path.is_symlink():
            continue
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IWUSR if writable else mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def check_structure(artifact: Path) -> dict[str, Any]:
    # Exact names: Windows globbing is case-insensitive and "PyQt*" would hit pyqtgraph.
    pyqt = [str(p.relative_to(artifact)) for p in artifact.rglob("*")
            if p.is_dir() and p.name in ("PyQt5", "PyQt6")]
    notices = next(artifact.rglob("THIRD_PARTY_NOTICES.txt"), None)
    license_ = next(artifact.rglob("LICENSE.txt"), None)
    size = sum(p.stat().st_size for p in artifact.rglob("*") if p.is_file() and not p.is_symlink())
    return {
        "ok": not pyqt and notices is not None,
        "pyqt_dirs": pyqt,
        "notices": str(notices) if notices else None,
        "license": str(license_) if license_ else "MISSING (internal evaluation build)",
        "size_mb": round(size / 2**20, 1),
    }


def check_version(exe: Path, env: dict[str, str]) -> dict[str, Any]:
    with open(REPO_ROOT / "pyproject.toml", "rb") as handle:
        expected = tomllib.load(handle)["project"]["version"]
    # The display name is per edition (paid_edition_design.md §11 Q1); the tree
    # that was built says which. Parsed, not imported (as packaging/build_info.py).
    tree = ast.parse((REPO_ROOT / "src" / "seisbricks" / "edition.py").read_text(encoding="utf-8"))
    identity = {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    prefix = f"{identity['DISPLAY_NAME']} {expected} ({identity['EDITION']}; "
    out = subprocess.run([exe, "--version"], env=env, capture_output=True, text=True, timeout=120)
    line = out.stdout.strip()
    return {"ok": out.returncode == 0 and line.startswith(prefix), "stdout": line, "expected": prefix}


def tree_edition() -> str:
    """``EDITION`` of the tree this runner sits in (``free`` or ``paid``)."""
    text = (REPO_ROOT / "src" / "seisbricks" / "edition.py").read_text(encoding="utf-8")
    match = re.search(r'^EDITION\s*=\s*"(\w+)"', text, re.MULTILINE)
    return match.group(1) if match else "paid"


def check_worker_free(worker: Path, env: dict[str, str]) -> dict[str, Any]:
    """The free edition has no heavy job: an unknown job must give a JSON error, exit 1."""
    out = subprocess.run([worker, "no_such_job"], env=env,
                         capture_output=True, text=True, encoding="utf-8", timeout=300)
    errors = []
    for line in out.stdout.splitlines():
        try:
            errors.append(json.loads(line).get("error"))
        except (json.JSONDecodeError, AttributeError):
            continue
    errors = [e for e in errors if e]
    return {"ok": out.returncode == 1 and bool(errors), "errors": errors, "stderr_tail": out.stderr[-2000:]}


def check_worker(worker: Path, env: dict[str, str]) -> dict[str, Any]:
    if tree_edition() == "free":
        return check_worker_free(worker, env)
    params = json.dumps({"duration": 0.3, "steps": 3})
    out = subprocess.run([worker, "demo_long", "--params-json", params], env=env,
                         capture_output=True, text=True, encoding="utf-8", timeout=300)
    frames = []
    for line in out.stdout.splitlines():
        try:
            frames.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    result = next((f["result"] for f in frames if "result" in f), None)
    return {"ok": out.returncode == 0 and result is not None, "frames": len(frames), "result": result,
            "stderr_tail": out.stderr[-2000:]}


def run_gui_smoke(gui: Path, env: dict[str, str], report: Path, data: Path | None) -> dict[str, Any]:
    cmd = [str(gui), "--smoke", "--smoke-report", str(report)]
    if data is not None:
        cmd += ["--smoke-data", str(data.resolve())]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8",
                         errors="replace", timeout=GUI_TIMEOUT_S)
    inner = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None
    failed = [c["name"] for c in (inner or {}).get("checks", []) if c["required"] and not c["ok"]]
    numba = next((c.get("detail", {}) for c in (inner or {}).get("checks", []) if c["name"] == "numba_disba"), {})
    return {
        "ok": out.returncode == 0 and inner is not None and inner.get("passed", False),
        "exit_code": out.returncode,
        "failed_checks": failed,
        "numba_first_call_s": numba.get("first_call_s"),
        "report": str(report),
        "stderr_tail": out.stderr[-3000:],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("artifact", type=Path, help="onedir folder (or SeisBricks.app)")
    parser.add_argument("--data", type=Path, help="npz for the real-data light-op check")
    parser.add_argument("--report", type=Path, help="write the combined JSON report here")
    parser.add_argument("--expect", type=Path,
                        help="JSON of edition expectations (forbidden modules, op ids) handed to the in-artifact smoke")
    parser.add_argument("--read-only", action="store_true", help="make the artifact read-only during the GUI runs (POSIX)")
    args = parser.parse_args(argv)

    artifact = args.artifact.resolve()
    gui, worker = find_executables(artifact)
    results: dict[str, Any] = {"artifact": str(artifact), "gui": str(gui), "worker": str(worker) if worker else None}

    with tempfile.TemporaryDirectory(prefix="seisbricks_profile_") as tmp:
        profile = Path(tmp)
        env = clean_env(profile)
        if args.expect is not None:
            env["SEISBRICKS_SMOKE_EXPECT"] = str(args.expect.resolve())
        results["structure"] = check_structure(artifact)
        # A windowed Windows GUI has no stdout: ask the console worker instead.
        version_exe = worker or gui
        results["version"] = check_version(version_exe, env)
        if worker is not None:
            results["worker"] = check_worker(worker, env)
        read_only = args.read_only and os.name == "posix"
        if read_only:
            _set_writable(artifact, False)
        try:
            results["gui_cold"] = run_gui_smoke(gui, env, profile / "smoke_cold.json", args.data)
            results["gui_warm"] = run_gui_smoke(gui, env, profile / "smoke_warm.json", args.data)
            for key in ("gui_cold", "gui_warm"):
                inner = Path(results[key]["report"])
                results[key]["checks"] = json.loads(inner.read_text(encoding="utf-8"))["checks"] if inner.is_file() else None
        finally:
            if read_only:
                _set_writable(artifact, True)
        cold = results["gui_cold"].get("numba_first_call_s")
        warm = results["gui_warm"].get("numba_first_call_s")
        results["numba_cache"] = {
            "ok": cold is not None and warm is not None and warm < cold,
            "cold_first_call_s": cold,
            "warm_first_call_s": warm,
        }

    checks = [v for v in results.values() if isinstance(v, dict) and "ok" in v]
    results["passed"] = all(c["ok"] for c in checks)
    text = json.dumps(results, indent=2, ensure_ascii=False, default=str)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    for name, value in results.items():
        if isinstance(value, dict) and "ok" in value:
            extra = value.get("failed_checks") or value.get("stdout") or ""
            print(f"{name:12} {'ok' if value['ok'] else 'FAIL'} {extra}")
    print("PASSED" if results["passed"] else "FAILED")
    return 0 if results["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
