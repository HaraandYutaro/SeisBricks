"""ui/bootstrap.py and app_info.py (PR-1; T-01, T-02 in
docs/distribution_audit/04_test_release_matrix.md)."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _pyproject_version() -> str:
    with open(REPO_ROOT / "pyproject.toml", "rb") as handle:
        return tomllib.load(handle)["project"]["version"]


def _clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("QT_API", "PYQTGRAPH_QT_LIB")}
    env.update(QT_QPA_PLATFORM="offscreen", **extra)
    return env


def test_app_info_is_the_version_source():
    from src.seisbricks import app_info

    assert app_info.APP_NAME == "SeisBricks"
    assert app_info.__version__ == _pyproject_version()


def test_window_title_comes_from_app_info():
    from src.seisbricks import app_info
    from src.seisbricks.ui import main_window

    assert main_window.WINDOW_TITLE == app_info.DISPLAY_NAME


def test_version_flag_answers_without_starting_the_gui():
    # T-01: `python -m src.seisbricks --version` prints and exits 0.
    out = subprocess.run(
        [sys.executable, "-m", "src.seisbricks", "--version"],
        cwd=REPO_ROOT, env=_clean_env(), capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 0, out.stderr
    from src.seisbricks import app_info

    assert out.stdout.strip() == app_info.version_label()
    assert out.stdout.startswith(f"{app_info.DISPLAY_NAME} {_pyproject_version()} (")


def test_binding_is_pinned_before_qt_and_pyqt6_never_loads():
    # T-02: in a fresh interpreter with no binding variables set.
    code = (
        "import os, sys\n"
        "from src.seisbricks.ui import bootstrap\n"
        "bootstrap.pin_qt_binding()\n"
        "import src.seisbricks.ui.main_window\n"
        "print(os.environ['QT_API'], os.environ['PYQTGRAPH_QT_LIB'],"
        " 'PyQt6' in sys.modules, 'PySide6' in sys.modules)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT, env=_clean_env(), capture_output=True, text=True, timeout=180,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-4:] == ["pyside6", "PySide6", "False", "True"]


def test_explicit_binding_choice_is_respected(monkeypatch):
    from src.seisbricks.ui import bootstrap

    monkeypatch.setenv("QT_API", "pyside6")
    monkeypatch.setenv("PYQTGRAPH_QT_LIB", "PySide6")
    bootstrap.pin_qt_binding()
    assert os.environ["PYQTGRAPH_QT_LIB"] == "PySide6"
