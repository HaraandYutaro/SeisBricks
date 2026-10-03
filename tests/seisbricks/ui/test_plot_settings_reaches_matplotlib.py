"""描画パレット (``PlotSettings``) が matplotlib backend にも届くこと
(prompt27 タスク1・2・3)。

``toolbar="preview"`` の ``WaveformWindow`` を実際に組み、``描画パレット``
の適用 (``PreviewToolbar.plotSettingsApplied`` 相当の
``_on_plot_settings_applied``) から ``MplHost`` が埋め込む実 ``Axes`` まで
一気通貫で確かめる。``MatplotlibPlotter`` は実物 (``test_mpl_host_real_
backend.py`` と同じ流儀)。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.app.plot_settings import AxisSettings, PlotSettings
from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.ui.output.pg_toolbar import AxisLinkGroup
from src.seisbricks.ui.output.waveform_window import WaveformWindow


def _frame() -> WaveformFrame:
    n_traces, n_samples, fs = 4, 64, 1000.0
    t_sec = np.arange(n_samples) / fs
    values = np.sin(2 * np.pi * 40.0 * t_sec)[None, :] * np.ones((n_traces, 1))
    return WaveformFrame(
        values=values,
        t_sec=t_sec,
        spacing_array=np.arange(1, n_traces + 1) * 2.0,
        interval=2.0,
        source_x=1.0,
        horizontal="x",
        title="題",
        name="shot",
        axis="y",
        analysis="raw",
    )


@pytest.fixture(autouse=True)
def _reset_axis_link_group():
    AxisLinkGroup.reset()
    yield
    AxisLinkGroup.reset()


@pytest.fixture
def window(qtbot):
    win = WaveformWindow(toolbar="preview")
    qtbot.addWidget(win)
    win.set_frame(_frame())
    win.set_backend("matplotlib")
    yield win
    win.close()


def _apply(window: WaveformWindow, settings: PlotSettings) -> None:
    window.preview_toolbar.plot_settings_dialog.set_settings(settings)
    window.preview_toolbar.plot_settings_dialog.apply_button.click()


# --------------------------------------------------------------- タイトル
def test_the_title_reaches_the_matplotlib_axes(window):
    _apply(window, PlotSettings(title="現場 A"))

    assert window.mpl_host.figure.axes[0].get_title() == "現場 A"


# ------------------------------------------------------------- X/Y ラベル
def test_the_labels_reach_the_matplotlib_axes(window):
    _apply(
        window,
        PlotSettings(
            x=AxisSettings(label="オフセット [m]"), y=AxisSettings(label="時刻 [s]")
        ),
    )

    ax = window.mpl_host.figure.axes[0]
    assert ax.get_xlabel() == "オフセット [m]"
    assert ax.get_ylabel() == "時刻 [s]"


def test_japanese_x_and_y_labels_survive_to_matplotlib(window):
    """完了条件: 日本語の X/Y ラベルが保存・再描画後も維持される。"""
    _apply(
        window,
        PlotSettings(x=AxisSettings(label="時間（秒）"), y=AxisSettings(label="振幅")),
    )

    ax = window.mpl_host.figure.axes[0]
    assert ax.get_xlabel() == "時間（秒）"
    assert ax.get_ylabel() == "振幅"

    # 状態管理を経由しても保たれること (project 復元と同じ入口)。
    assert window.plot_settings.x.label == "時間（秒）"
    assert window.plot_settings.y.label == "振幅"

    # 再描画 (別フレーム) を経ても保たれること。
    window.set_frame(_frame())
    ax2 = window.mpl_host.figure.axes[0]
    assert ax2.get_xlabel() == "時間（秒）"
    assert ax2.get_ylabel() == "振幅"


# ----------------------------------------------------------------- レンジ
def test_the_range_reaches_the_matplotlib_axes(window):
    _apply(window, PlotSettings(x=AxisSettings(lo=0.0, hi=6.0)))

    assert window.mpl_host.figure.axes[0].get_xlim() == pytest.approx((0.0, 6.0))


# --------------------------------------------------------- 既存表示の維持
def test_applying_without_changes_does_not_alter_the_display(window):
    """完了条件: 設定を変更せずに適用した場合、既存表示が変化しない。"""
    before_title = window.mpl_host.figure.axes[0].get_title()
    before_xlabel = window.mpl_host.figure.axes[0].get_xlabel()
    before_ylabel = window.mpl_host.figure.axes[0].get_ylabel()

    _apply(window, PlotSettings())

    ax = window.mpl_host.figure.axes[0]
    assert ax.get_title() == before_title
    assert ax.get_xlabel() == before_xlabel
    assert ax.get_ylabel() == before_ylabel


def test_reapplying_the_same_settings_is_idempotent(window):
    settings = PlotSettings(title="現場 A", x=AxisSettings(label="距離 [m]"))
    _apply(window, settings)
    ax_after_first = window.mpl_host.figure.axes[0]
    first = (ax_after_first.get_title(), ax_after_first.get_xlabel())

    _apply(window, settings)

    ax_after_second = window.mpl_host.figure.axes[0]
    assert (ax_after_second.get_title(), ax_after_second.get_xlabel()) == first


def test_existing_pyqtgraph_rendering_is_not_broken(window):
    """完了条件: 既存の英語ラベル・既存バックエンドの描画を壊さない。"""
    _apply(window, PlotSettings(x=AxisSettings(label="Offset [m]")))

    assert "Offset [m]" in window.view.plot_item.getAxis("bottom").labelText


# ---------------------------------------------------- backend 切替の抜け穴
def test_switching_to_matplotlib_after_settings_were_already_touched(qtbot):
    """描画パレットを先に触ってから matplotlib へ切り替えても (遅延生成)
    設定が反映されていること。"""
    win = WaveformWindow(toolbar="preview")
    qtbot.addWidget(win)
    win.set_frame(_frame())
    _apply(win, PlotSettings(title="現場 B"))  # まだ pyqtgraph のまま

    win.set_backend("matplotlib")

    assert win.mpl_host.figure.axes[0].get_title() == "現場 B"
    win.close()


# ---------------------------------------------------------------- 元に戻す
def test_reset_returns_the_matplotlib_axes_to_automatic(window):
    _apply(window, PlotSettings(x=AxisSettings(lo=0.0, hi=6.0)))
    touched_xlim = window.mpl_host.figure.axes[0].get_xlim()

    window.preview_toolbar.plot_settings_dialog.reset_button.click()

    assert window.mpl_host.figure.axes[0].get_xlim() != pytest.approx(touched_xlim)
