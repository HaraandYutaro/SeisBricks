"""Fixtures for the src/seisbricks test tree.

The Qt binding is pinned here as prompt3.md タスク/前提コンテキスト requires
(``QT_API`` / ``PYQTGRAPH_QT_LIB`` plus ``QT_QPA_PLATFORM=offscreen``). The
same block also lives in the root ``tests/conftest.py``: pytest-qt resolves
its binding in ``pytest_configure``, which runs before this conftest is
imported when the suite is invoked as ``pytest tests`` rather than
``pytest tests/seisbricks``. Setting it in both places means the pin
holds either way, and ``setdefault`` keeps an explicit environment choice.
"""

from __future__ import annotations

import os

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

from pathlib import Path  # noqa: E402 - after the binding pin, on purpose
from typing import Any  # noqa: E402

import pytest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_NPZ_776 = REPO_ROOT / "sample_data" / "npz" / "realdata" / "776.npz"
SIDECAR_GEO_1021 = REPO_ROOT / "sample_data" / "sg2" / "GEO_1021.json"


@pytest.fixture
def real_npz_776_path() -> str:
    assert REAL_NPZ_776.exists(), f"missing fixture data: {REAL_NPZ_776}"
    return str(REAL_NPZ_776)


@pytest.fixture
def load_sp_776(real_npz_776_path: str):
    """Factory fixture: call to get a *fresh* SingleProcesser each time,
    so tests that mutate one copy never see another test's mutations."""

    def _load() -> Any:
        from src.processor.single_processor import SingleProcesser

        return SingleProcesser(real_npz_776_path)

    return _load


class RealNpzShotDataRef:
    """A minimal ``ShotDataRef`` (core/model/shot_data.py) backed by a real
    npz file, for tests that need a Lane wired to genuine sample data rather
    than a synthetic trace."""

    def __init__(self, npz_path: str) -> None:
        self._npz_path = npz_path

    def fingerprint(self) -> str:
        return f"npz:{self._npz_path}"

    def load(self) -> Any:
        from src.processor.single_processor import SingleProcesser

        return SingleProcesser(self._npz_path)

    @property
    def geometry(self):
        from src.seisbricks.adapters.geometry_bridge import from_single_processer

        return from_single_processer(self.load())


@pytest.fixture
def real_shot_data_ref(real_npz_776_path: str) -> RealNpzShotDataRef:
    return RealNpzShotDataRef(real_npz_776_path)


@pytest.fixture
def sidecar_metadata_1021():
    assert SIDECAR_GEO_1021.exists(), f"missing fixture data: {SIDECAR_GEO_1021}"
    from src.converter.json_sidecar import load_sidecar

    return load_sidecar(str(SIDECAR_GEO_1021))
