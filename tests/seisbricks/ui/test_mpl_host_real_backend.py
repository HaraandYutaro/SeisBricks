"""``MplHost`` against the *real* ``MatplotlibPlotter`` (prompt5.md タスク5).

``test_mpl_host.py`` and ``test_waveform_window_backend_switch.py`` prove
``MplHost``'s own contract with a stub/monkeypatched plotter, independent of
the approved diff to ``src/plotting/backend_base.py`` /
``src/plotting/backends/matplotlib_backend.py``. Now that the diff is
applied (``_finalize(..., close=...)``, ``PlotterBase``/``_seismogram_impl``
returning their ``BackendResult``), this file proves the real integration:
an actual ``MatplotlibPlotter().seismogram(...)`` Figure really does survive
embedding and really does get closed on replacement.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.plotting.backends.matplotlib_backend import MatplotlibPlotter
from src.seisbricks.app.plot_settings import AxisSettings, PlotSettings
from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.ui.output.mpl_host import MplHost
from src.seisbricks.ui.output.plot_settings_apply import PlotDefaults
from src.seisbricks.ui.output.waveform_window import WaveformWindow


def _frame() -> WaveformFrame:
    values = np.array([[0.0, 1.0, 0.0, -1.0], [0.0, 0.5, 0.0, -0.5]])
    return WaveformFrame(
        values=values,
        t_sec=np.array([0.0, 0.001, 0.002, 0.003]),
        spacing_array=np.array([0.0, 1.0]),
        interval=1.0,
        source_x=0.5,
        horizontal="s",
        title="real backend",
        name="real",
        axis="y",
        analysis="raw",
    )


def test_real_matplotlib_plotter_figure_survives_embedding(qtbot):
    host = MplHost(plotter=MatplotlibPlotter())
    qtbot.addWidget(host)

    host.set_frame(_frame())

    assert host.figure is not None
    assert plt.fignum_exists(host.figure.number)  # close=False actually held
    host.clear()


def test_real_matplotlib_plotter_old_figure_is_closed_on_replace(qtbot):
    host = MplHost(plotter=MatplotlibPlotter())
    qtbot.addWidget(host)

    host.set_frame(_frame())
    first = host.figure
    host.set_frame(_frame())
    second = host.figure

    assert second is not first
    assert not plt.fignum_exists(first.number)
    assert plt.fignum_exists(second.number)
    host.clear()


def test_apply_settings_sets_the_title_and_labels_on_the_real_axes(qtbot):
    """prompt27 タスク1: 描画パレットの設定が matplotlib.pyplot 側にも
    ``ax.set_title``/``ax.set_xlabel``/``ax.set_ylabel`` 相当で反映される。
    """
    host = MplHost(plotter=MatplotlibPlotter())
    qtbot.addWidget(host)
    host.set_frame(_frame())

    host.apply_settings(
        PlotSettings(
            title="現場 A",
            x=AxisSettings(label="時間（秒）"),
            y=AxisSettings(label="振幅"),
        ),
        defaults=PlotDefaults(x_label="Distance [m]", y_label="Time [s]"),
    )

    ax = host.figure.axes[0]
    assert ax.get_title() == "現場 A"
    assert ax.get_xlabel() == "時間（秒）"
    assert ax.get_ylabel() == "振幅"
    host.clear()


def test_apply_settings_with_defaults_only_leaves_the_frame_labels(qtbot):
    """設定を何も変えずに適用しても既存表示が変化しない (完了条件の 1 つ)。"""
    host = MplHost(plotter=MatplotlibPlotter())
    qtbot.addWidget(host)
    frame = _frame()
    host.set_frame(frame)
    before_title = host.figure.axes[0].get_title()

    host.apply_settings(
        PlotSettings(),
        defaults=PlotDefaults(x_label=frame.x_label, y_label=frame.y_label),
    )

    ax = host.figure.axes[0]
    assert ax.get_title() == before_title
    assert ax.get_xlabel() == frame.x_label
    assert ax.get_ylabel() == frame.y_label
    host.clear()


def test_apply_settings_sets_the_range(qtbot):
    host = MplHost(plotter=MatplotlibPlotter())
    qtbot.addWidget(host)
    host.set_frame(_frame())

    host.apply_settings(
        PlotSettings(x=AxisSettings(lo=0.0, hi=1.0)),
        defaults=PlotDefaults(),
    )

    assert host.figure.axes[0].get_xlim() == (0.0, 1.0)
    host.clear()


def test_apply_settings_is_a_no_op_before_any_frame(qtbot):
    """まだ ``set_frame`` を呼んでいない (Figure が無い) ときは静かに何も
    しない ―― ``MplHost`` は ``toolbar="pg"`` の窓でも backend 切替の
    受け皿として作られるため、フレームが来る前に設定だけ届く経路がある。
    """
    host = MplHost(plotter=MatplotlibPlotter())
    qtbot.addWidget(host)

    host.apply_settings(PlotSettings(title="題"), defaults=PlotDefaults())

    assert host.figure is None


def test_waveform_window_switches_to_the_real_matplotlib_backend(qtbot):
    window = WaveformWindow()
    qtbot.addWidget(window)
    window.set_frame(_frame())

    window.set_backend("matplotlib")

    assert window.backend == "matplotlib"
    assert window.mpl_host.figure is not None
    figure_number = window.mpl_host.figure.number
    assert plt.fignum_exists(figure_number)

    window.close()  # closeEvent must release the embedded Figure
    assert window.mpl_host.figure is None
    assert not plt.fignum_exists(figure_number)
