"""
conftest.py — project-level pytest configuration.

The production code (src/plotting/backends/matplotlib_backend.py) calls
matplotlib.use("qtagg") at import time, which fails in headless environments
without Qt.  We set the Agg backend first and then replace matplotlib.use with
a no-op so subsequent calls from production code cannot switch away from it.
"""

import os
import pathlib

os.environ["MPLBACKEND"] = "Agg"

# Qt binding pinning for the src/seisbricks GUI tests (prompt3.md
# "Qt バインディングに関する重要事項"). PyQt6 and PySide6 are both
# importable in this venv and must never be loaded into one process, so the
# binding is pinned rather than autodetected. This lives in the *root*
# conftest, not only tests/seisbricks/conftest.py, because pytest-qt
# resolves its API in pytest_configure — which runs before non-initial
# conftests are imported when the whole suite is run as `pytest tests`.
# setdefault(): an explicit environment choice still wins.
os.environ.setdefault("QT_API", "pyside6")
# NOTE: prompt3.md writes ``PYQTGRAPH_QT_LIB="pyside6"``, but pyqtgraph
# does ``__import__(os.getenv("PYQTGRAPH_QT_LIB"))``
# (pyqtgraph/Qt/__init__.py) and raises ModuleNotFoundError on the
# lowercase spelling — the value must be the importable module name,
# ``"PySide6"``. ``QT_API`` stays lowercase: that one is qtpy's, and qtpy
# lower-cases what it reads. Pinning matters because pyqtgraph's
# autodetect order is [PyQt6, PySide6, ...] and PyQt6 is installed here.
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
os.environ.setdefault("PYTEST_QT_API", "pyside6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib  # noqa: E402 (must come after env var is set)

matplotlib.use("Agg")
matplotlib.use = lambda *a, **kw: None  # freeze backend for all subsequent imports

import pytest  # noqa: E402

REALDATA_DIR = (
    pathlib.Path(__file__).parent.parent / "sample_data" / "npz" / "realdata"
)


@pytest.fixture
def sample_npz_path():
    """Path to a single real .npz file."""
    p = REALDATA_DIR / "776.npz"
    if not p.exists():
        pytest.skip(f"sample data not found: {p}")
    return str(p)


@pytest.fixture
def sample_npz_paths():
    """Paths to three real .npz files that share the same sampling frequency."""
    names = ["776.npz", "778.npz", "780.npz"]
    paths = [REALDATA_DIR / n for n in names]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"sample data not found: {missing}")
    return [str(p) for p in paths]
