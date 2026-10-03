"""ui/output/plot_settings_apply.py (prompt26 タスク3, UImodify_v6.pdf p.3)。

固定するのは 4 つ:

* ラベル / レンジ / 目盛 / ``log`` が ``PlotItem`` に**実際に効く**こと;
* **空欄で自動に戻る**こと —— 特に ``setTickSpacing()`` の戻し方は
  pyqtgraph の実装依存なので実測どおりであることを測る;
* **``invertY`` が変わらない**こと (回帰。触ると軸ラベルの向きまで変わる);
* ``ImageFrameView`` の ``PlotItem`` にも掛かること (確認事項(7)) ——
  この関数を ``WiggleView`` 専用にしないという約束の証明。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.seisbricks.app.plot_settings import AxisSettings, PlotSettings
from src.seisbricks.app.section_frame import SectionFrame
from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.ui.output.image_view import ImageFrameView
from src.seisbricks.ui.output.plot_settings_apply import (
    PlotDefaults,
    apply_plot_settings,
    data_minimums,
)
from src.seisbricks.ui.output.wiggle_view import WiggleView

DEFAULTS = PlotDefaults(x_label="水平距離 x [m]", y_label="時間 [s]")


def _waveform_frame(t0: float = 0.0) -> WaveformFrame:
    n_traces, n_samples, fs = 6, 128, 1000.0
    t_sec = np.arange(n_samples) / fs + t0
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
        analysis="",
    )


@pytest.fixture
def view(qtbot):
    widget = WiggleView()
    qtbot.addWidget(widget)
    widget.set_frame(_waveform_frame())
    return widget


def _tick_levels(plot_item, name: str, low: float, high: float):
    return [
        (level[0], len(level[1]))
        for level in plot_item.getAxis(name).tickValues(low, high, 500)
    ]


# ---------------------------------------------------------------- ラベル
def test_a_label_replaces_the_frames_one(view):
    apply_plot_settings(
        view.plot_item,
        PlotSettings(x=AxisSettings(label="オフセット [m]")),
        defaults=DEFAULTS,
    )

    assert "オフセット [m]" in view.plot_item.getAxis("bottom").labelText


def test_an_empty_label_falls_back_to_the_frames_one(view):
    apply_plot_settings(
        view.plot_item, PlotSettings(x=AxisSettings(label="X")), defaults=DEFAULTS
    )
    apply_plot_settings(view.plot_item, PlotSettings(), defaults=DEFAULTS)

    assert view.plot_item.getAxis("bottom").labelText == DEFAULTS.x_label
    assert view.plot_item.getAxis("left").labelText == DEFAULTS.y_label


# ----------------------------------------------------------------- レンジ
def test_the_bounds_reach_the_view_box(view):
    apply_plot_settings(
        view.plot_item,
        PlotSettings(
            x=AxisSettings(lo=0.0, hi=20.0), y=AxisSettings(lo=0.0, hi=0.05)
        ),
        defaults=DEFAULTS,
    )

    x_range, y_range = view.view_box.viewRange()
    assert x_range == pytest.approx([0.0, 20.0])
    assert y_range == pytest.approx([0.0, 0.05])


def test_a_top_above_a_bottom_still_lands_the_right_way_up(view):
    """時間軸は下向き —— 「上端 0.0 / 下端 0.05」は ``(0.0, 0.05)``。"""
    apply_plot_settings(
        view.plot_item,
        PlotSettings(y=AxisSettings(lo=0.05, hi=0.0)),
        defaults=DEFAULTS,
    )

    assert view.view_box.viewRange()[1] == pytest.approx([0.0, 0.05])


def test_an_empty_bound_goes_back_to_auto_range(view):
    apply_plot_settings(
        view.plot_item,
        PlotSettings(x=AxisSettings(lo=0.0, hi=20.0)),
        defaults=DEFAULTS,
    )
    assert view.view_box.autoRangeEnabled()[0] is False

    apply_plot_settings(view.plot_item, PlotSettings(), defaults=DEFAULTS)

    assert view.view_box.autoRangeEnabled() == [True, True]


def test_one_sided_bounds_are_treated_as_automatic(view):
    apply_plot_settings(
        view.plot_item, PlotSettings(x=AxisSettings(lo=3.0)), defaults=DEFAULTS
    )

    # ``autoRangeEnabled`` は bool ではなく padding 割合 (1.0) を返す
    assert view.view_box.autoRangeEnabled()[0]


# ------------------------------------------------------------------ 目盛
def test_a_major_spacing_alone_is_honoured(view):
    """実測: ``setTickSpacing(major=…)`` 単独は pyqtgraph 0.14.0 で
    ``TypeError`` になる。``levels=[(major, 0.0)]`` で渡すこと。"""
    apply_plot_settings(
        view.plot_item, PlotSettings(x=AxisSettings(major=2.5)), defaults=DEFAULTS
    )

    assert _tick_levels(view.plot_item, "bottom", 0.0, 10.0) == [(2.5, 5)]


def test_a_major_and_a_minor_spacing_are_both_honoured(view):
    apply_plot_settings(
        view.plot_item,
        PlotSettings(x=AxisSettings(major=2.5, minor=0.5)),
        defaults=DEFAULTS,
    )

    assert _tick_levels(view.plot_item, "bottom", 0.0, 10.0) == [(2.5, 5), (0.5, 16)]


def test_an_empty_spacing_goes_back_to_the_automatic_ticks(view):
    """実測: ``setTickSpacing()`` を引数なしで呼ぶと自動に戻る
    (``setTicks(None)`` は要らない)。"""
    automatic = _tick_levels(view.plot_item, "bottom", 0.0, 10.0)
    apply_plot_settings(
        view.plot_item, PlotSettings(x=AxisSettings(major=2.5)), defaults=DEFAULTS
    )
    assert _tick_levels(view.plot_item, "bottom", 0.0, 10.0) != automatic

    apply_plot_settings(view.plot_item, PlotSettings(), defaults=DEFAULTS)

    assert _tick_levels(view.plot_item, "bottom", 0.0, 10.0) == automatic
    assert view.plot_item.getAxis("bottom")._tickSpacing is None


# ------------------------------------------------------------------- log
def test_log_sets_the_log_mode_and_converts_the_range(qtbot):
    """``ImageFrameView`` を使う —— ``WiggleView`` は ``log`` を断る相手
    なので、``log`` が**効く**ことはこちらで測る (確認事項(7))。"""
    view = ImageFrameView()
    qtbot.addWidget(view)
    view.set_frame(
        SectionFrame(
            x=np.array([1.0, 10.0]),
            y=np.array([1.0, 10.0]),
            values=np.array([[1.0, 2.0], [3.0, 4.0]]),
            vmin=1.0,
            vmax=4.0,
        )
    )

    apply_plot_settings(
        view.plot_item,
        PlotSettings(y=AxisSettings(lo=1.0, hi=1000.0, scale="log")),
        defaults=DEFAULTS,
    )

    assert view.plot_item.getAxis("left").logMode is True
    assert view.view_box.viewRange()[1] == pytest.approx([0.0, math.log10(1000.0)])


def test_log_does_not_pass_a_tick_spacing(qtbot):
    """確認事項(3) の実測: ``log`` に間隔を渡すと目盛が消える
    (3 桁の表示に ``major=100`` で目盛 1 本)。渡さず decade 刻みに任せる。"""
    view = ImageFrameView()
    qtbot.addWidget(view)

    apply_plot_settings(
        view.plot_item,
        PlotSettings(y=AxisSettings(lo=1.0, hi=1000.0, major=100.0, scale="log")),
        defaults=DEFAULTS,
    )

    assert view.plot_item.getAxis("left")._tickSpacing is None


def test_leaving_log_puts_the_linear_coordinates_back(qtbot):
    view = ImageFrameView()
    qtbot.addWidget(view)

    apply_plot_settings(
        view.plot_item,
        PlotSettings(y=AxisSettings(lo=1.0, hi=1000.0, scale="log")),
        defaults=DEFAULTS,
    )
    apply_plot_settings(
        view.plot_item, PlotSettings(y=AxisSettings(lo=1.0, hi=1000.0)), defaults=DEFAULTS
    )

    assert view.plot_item.getAxis("left").logMode is False
    assert view.view_box.viewRange()[1] == pytest.approx([1.0, 1000.0])


# ------------------------------------------------------------ 触らないもの
def test_invert_y_is_never_touched(view):
    """回帰: 時間軸が下向きであることは ``WiggleView`` の決めごと。"""
    before = view.view_box.yInverted()

    apply_plot_settings(
        view.plot_item,
        PlotSettings(
            title="題", x=AxisSettings(lo=0.0, hi=1.0), y=AxisSettings(lo=1.0, hi=0.0)
        ),
        defaults=DEFAULTS,
    )

    assert view.view_box.yInverted() is before is True


def test_the_plot_title_is_never_set(view):
    """題はプロットの**外**の ``QLabel`` に出す (確認事項(2))。

    ``plot_item.setTitle`` に書くと題が 2 つ出る。フレーム由来の題
    (``WaveformFrame.title``) にも触らない。
    """
    before = view.plot_item.titleLabel.text

    apply_plot_settings(
        view.plot_item, PlotSettings(title="ユーザの題"), defaults=DEFAULTS
    )

    assert view.plot_item.titleLabel.text == before
    assert "ユーザの題" not in view.plot_item.titleLabel.text


# ------------------------------------------------------------ data_minimums
def test_data_minimums_report_what_is_actually_drawn(view):
    """``log`` の可否は「範囲」だけでなく「データ」も見る (確認事項(3))。"""
    data_min_x, data_min_y = data_minimums(view.plot_item)

    # 時間は ``t=0`` から始まる (``childrenBounds`` は線幅ぶん僅かに
    # はみ出すので厳密な 0 ではない)。0 以下であることが要点 ——
    # これが ``log`` を断る根拠になる。
    assert data_min_y is not None and data_min_y <= 0.0
    assert data_min_y == pytest.approx(0.0, abs=1e-3)
    assert data_min_x is not None


def test_data_minimums_stay_silent_once_the_plot_is_already_log(qtbot):
    view = ImageFrameView()
    qtbot.addWidget(view)
    apply_plot_settings(
        view.plot_item, PlotSettings(y=AxisSettings(scale="log")), defaults=DEFAULTS
    )

    assert data_minimums(view.plot_item) == (None, None)
