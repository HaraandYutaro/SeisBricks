"""ui/output/mpl_host.py tests (prompt5.md タスク5).

Uses a stub plotter (not the real ``MatplotlibPlotter``) so these tests are
independent of the approved ``backend_base.py`` / ``matplotlib_backend.py``
diff (library/docs/ai_refactor.md の approval-first rule) — they only prove
``MplHost``'s own contract: call the plotter with
``show=False``/``save_name=None``/``close=False``, embed the returned
Figure, and close whatever Figure it previously embedded before swapping in
a new one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.ui.output.mpl_host import MplHost


@dataclass
class _FakeResult:
    figure: Any


class _StubPlotter:
    """Stands in for ``MatplotlibPlotter`` — records kwargs, returns a real
    (but otherwise empty) ``Figure`` wrapped the way ``BackendResult`` would."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def seismogram(self, data, **kw):
        self.calls.append(kw)
        return _FakeResult(figure=plt.figure())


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


def test_set_frame_calls_the_plotter_with_close_false(qtbot):
    plotter = _StubPlotter()
    host = MplHost(plotter=plotter)
    qtbot.addWidget(host)

    host.set_frame(_frame())

    assert len(plotter.calls) == 1
    kw = plotter.calls[0]
    assert kw["show"] is False
    assert kw["save_name"] is None
    assert kw["close"] is False


def test_set_frame_embeds_the_returned_figure(qtbot):
    plotter = _StubPlotter()
    host = MplHost(plotter=plotter)
    qtbot.addWidget(host)

    host.set_frame(_frame())

    assert host.figure is not None
    assert host._canvas is not None
    assert host._layout.count() == 1


def test_set_frame_closes_the_previous_figure(qtbot):
    plotter = _StubPlotter()
    host = MplHost(plotter=plotter)
    qtbot.addWidget(host)

    host.set_frame(_frame())
    first_figure = host.figure
    assert plt.fignum_exists(first_figure.number)

    host.set_frame(_frame())
    second_figure = host.figure

    assert second_figure is not first_figure
    assert not plt.fignum_exists(first_figure.number)
    assert host._layout.count() == 1  # old canvas removed, not stacked


def test_clear_closes_the_figure_and_removes_the_canvas(qtbot):
    plotter = _StubPlotter()
    host = MplHost(plotter=plotter)
    qtbot.addWidget(host)
    host.set_frame(_frame())
    figure = host.figure

    host.clear()

    assert host.figure is None
    assert not plt.fignum_exists(figure.number)
    assert host._layout.count() == 0
