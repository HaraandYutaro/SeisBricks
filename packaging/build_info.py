"""Version and build metadata for SeisBricks artifacts.

``pyproject.toml`` is the single version source (distribution_design_report.md
§6.2). A frozen app cannot read it, so the build writes
``seisbricks_build_info.json`` into the bundle and ``--version`` reads that
(``_launch_common.build_info``).

Usable as a script (``python packaging/build_info.py OUT.json``) and as a
module from the PyInstaller spec / ``build.py``.
"""

from __future__ import annotations

import ast
import datetime as _dt
import json
import platform
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def project_version(repo_root: Path = REPO_ROOT) -> str:
    with open(repo_root / "pyproject.toml", "rb") as handle:
        return str(tomllib.load(handle)["project"]["version"])


def edition_identity(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """``EDITION`` / ``DISPLAY_NAME`` of the tree being built.

    ``src/seisbricks/edition.py`` is the one source of the edition
    (paid_edition_design.md §10, S-A): the free tree has the free file under
    that name. It is parsed, not imported, so the build never imports ``src``.
    The build only *records* the value; the smoke checks it matches the code.
    """
    tree = ast.parse((repo_root / "src" / "seisbricks" / "edition.py").read_text(encoding="utf-8"))
    values: dict[str, str] = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            values[node.targets[0].id] = node.value.value
    return {"edition": values["EDITION"], "display_name": values["DISPLAY_NAME"]}


def _git(repo_root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args], cwd=repo_root, capture_output=True, text=True,
            timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def collect_build_info(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    commit = _git(repo_root, "rev-parse", "HEAD")
    # Tracked files only: untracked scratch (testcodes/ etc.) is not part of
    # the build, and scanning it is slow.
    status = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
    return {
        "name": "SeisBricks",
        "version": project_version(repo_root),
        **edition_identity(repo_root),
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "built_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
        "python": platform.python_version(),
        "platform": f"{sys.platform}-{platform.machine().lower()}",
    }


def write_build_info(path: Path, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    info = collect_build_info(repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def artifact_basename(info: dict[str, Any]) -> str:
    """``SeisBricks-<ver>-<os>-<arch>`` (§4.6); the paid edition is
    ``SeisBricks-Pro-<ver>-…`` (from ``display_name``, paid_edition_design.md §3)."""
    os_name = {"win32": "windows", "darwin": "macos"}.get(sys.platform, sys.platform)
    arch = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(arch, arch)
    product = str(info.get("display_name") or "SeisBricks").replace(" ", "-")
    return f"{product}-{info['version']}-{os_name}-{arch}"


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "build" / "seisbricks_build_info.json"
    print(json.dumps(write_build_info(out), indent=2))
