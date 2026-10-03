"""``WaveformWindow.set_backend`` + ``PgToolbar``'s backend buttons
(prompt5.md タスク5).

Patches ``MatplotlibPlotter.seismogram`` at the class level rather than
relying on the real ``src/plotting/backends/matplotlib_backend.py`` diff —
these tests prove the *wiring* (toolbar click -> ``set_backend`` ->
``QStackedWidget`` -> ``MplHost.set_frame``), independent of the
approved-but-not-yet-applied backend diff (library/docs/ai_refactor.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.plotting.backends.matplotlib_backend import MatplotlibPlotter
from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.ui.output.mpl_host import MplHost
from src.seisbricks.ui.output.waveform_window import WaveformWindow


@dataclass
class _FakeResult:
    figure: Any


@pytest.fixture(autouse=True)
def _stub_matplotlib_seismogram(monkeypatch):
    calls: list[dict] = []

    def _fake_seismogram(self, data, **kw):
        calls.append(kw)
        return _FakeResult(figure=plt.figure())

    monkeypatch.setattr(MatplotlibPlotter, "seismogram", _fake_seismogram)
    return calls


def _frame() -> WaveformFrame:
    values = np.array([[0.0, 1.0, 0.0]])
    return WaveformFrame(
        values=values,
        t_sec=np.array([0.0, 0.1, 0.2]),
        spacing_array=np.array([0.0]),
        interval=1.0,
        source_x=None,
        horizontal="s",
        title="t",
        name="t",
        axis="y",
        analysis="raw",
    )


@pytest.fixture
def window(qtbot):
    win = WaveformWindow()
    qtbot.addWidget(win)
    win.set_frame(_frame())
    return win


def test_defaults_to_pyqtgraph_and_creates_mpl_host_lazily(window):
    assert window.backend == "pyqtgraph"
    assert window.mpl_host is None


def test_set_backend_matplotlib_switches_the_stack_and_feeds_the_frame(window, _stub_matplotlib_seismogram):
    window.set_backend("matplotlib")

    assert window.backend == "matplotlib"
    assert isinstance(window.mpl_host, MplHost)
    assert window.mpl_host.figure is not None
    assert len(_stub_matplotlib_seismogram) == 1


def test_set_backend_pyqtgraph_switches_back(window):
    window.set_backend("matplotlib")
    window.set_backend("pyqtgraph")
    assert window.backend == "pyqtgraph"


def test_subsequent_set_frame_updates_both_backends_once_switched(window, _stub_matplotlib_seismogram):
    window.set_backend("matplotlib")
    assert len(_stub_matplotlib_seismogram) == 1

    window.set_frame(_frame())

    assert len(_stub_matplotlib_seismogram) == 2
    assert window.view.frame is not None  # WiggleView still kept up to date


def test_toolbar_buttons_drive_set_backend(qtbot, window, _stub_matplotlib_seismogram):
    toolbar = window.pg_toolbar
    assert toolbar.pyqtgraph_backend_button.isChecked()
    assert not toolbar.matplotlib_backend_button.isChecked()

    toolbar.matplotlib_backend_button.click()

    assert window.backend == "matplotlib"
    assert toolbar.matplotlib_backend_button.isChecked()
    assert not toolbar.pyqtgraph_backend_button.isChecked()

    toolbar.pyqtgraph_backend_button.click()

    assert window.backend == "pyqtgraph"
    assert toolbar.pyqtgraph_backend_button.isChecked()
