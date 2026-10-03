"""ui/output/plot_settings_apply_mpl.py (prompt27 タスク1)。

Qt 不要 —— ``matplotlib.pyplot`` の ``Axes`` に直接測る。pyqtgraph 版
(``test_plot_settings_apply.py``) と対になるが、契約が異なる点 (タイトルを
触る、``log`` は生の値を渡す、Y 軸反転) はそちらとは別に測る。
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from src.seisbricks.app.plot_settings import AxisSettings, PlotSettings
from src.seisbricks.ui.output.plot_settings_apply import PlotDefaults
from src.seisbricks.ui.output.plot_settings_apply_mpl import apply_plot_settings_mpl

DEFAULTS = PlotDefaults(x_label="水平距離 x [m]", y_label="時間 [s]")


@pytest.fixture
def ax():
    fig, axes = plt.subplots()
    # ``_seismogram_impl`` が実際に描くのと同じ「時間軸は下向き」の前提。
    axes.set_ylim(0.2, 0.0)
    yield axes
    plt.close(fig)


# ----------------------------------------------------------------- ラベル
def test_a_label_replaces_the_frames_one(ax):
    apply_plot_settings_mpl(
        ax, PlotSettings(x=AxisSettings(label="オフセット [m]")), defaults=DEFAULTS
    )

    assert ax.get_xlabel() == "オフセット [m]"


def test_an_empty_label_falls_back_to_the_frames_one(ax):
    apply_plot_settings_mpl(
        ax, PlotSettings(x=AxisSettings(label="X")), defaults=DEFAULTS
    )
    apply_plot_settings_mpl(ax, PlotSettings(), defaults=DEFAULTS)

    assert ax.get_xlabel() == DEFAULTS.x_label
    assert ax.get_ylabel() == DEFAULTS.y_label


def test_japanese_labels_survive_untouched(ax):
    apply_plot_settings_mpl(
        ax,
        PlotSettings(
            x=AxisSettings(label="時間（秒）"), y=AxisSettings(label="振幅")
        ),
        defaults=DEFAULTS,
    )

    assert ax.get_xlabel() == "時間（秒）"
    assert ax.get_ylabel() == "振幅"


# ---------------------------------------------------------------- タイトル
def test_a_title_is_set_on_the_axes(ax):
    apply_plot_settings_mpl(ax, PlotSettings(title="現場 A"), defaults=DEFAULTS)

    assert ax.get_title() == "現場 A"


def test_an_empty_title_leaves_the_existing_one_untouched(ax):
    ax.set_title("元の題")

    apply_plot_settings_mpl(ax, PlotSettings(), defaults=DEFAULTS)

    assert ax.get_title() == "元の題"


def test_a_japanese_title_round_trips(ax):
    apply_plot_settings_mpl(ax, PlotSettings(title="速度構造"), defaults=DEFAULTS)

    assert ax.get_title() == "速度構造"


# ----------------------------------------------------------------- レンジ
def test_the_x_bounds_land_in_the_natural_order(ax):
    apply_plot_settings_mpl(
        ax, PlotSettings(x=AxisSettings(lo=0.0, hi=20.0)), defaults=DEFAULTS
    )

    assert ax.get_xlim() == pytest.approx((0.0, 20.0))


def test_the_y_bounds_stay_time_downward(ax):
    """時間軸は下向き —— 「上端 0.0 / 下端 0.05」は bottom=0.05, top=0.0。"""
    apply_plot_settings_mpl(
        ax, PlotSettings(y=AxisSettings(lo=0.0, hi=0.05)), defaults=DEFAULTS
    )

    assert ax.get_ylim() == pytest.approx((0.05, 0.0))


def test_a_top_above_a_bottom_still_lands_the_right_way_up(ax):
    apply_plot_settings_mpl(
        ax, PlotSettings(y=AxisSettings(lo=0.05, hi=0.0)), defaults=DEFAULTS
    )

    assert ax.get_ylim() == pytest.approx((0.05, 0.0))


def test_an_empty_bound_is_left_untouched(ax):
    apply_plot_settings_mpl(
        ax, PlotSettings(x=AxisSettings(lo=0.0, hi=20.0)), defaults=DEFAULTS
    )
    apply_plot_settings_mpl(ax, PlotSettings(), defaults=DEFAULTS)

    # 「触らない」契約なので、直前の (0.0, 20.0) がそのまま残る —— 自動へ
    # 戻す動作そのものは呼び出し側 (WaveformWindow) が set_frame の
    # 作り直しで担保する。
    assert ax.get_xlim() == pytest.approx((0.0, 20.0))


def test_a_one_sided_bound_is_treated_as_untouched(ax):
    ax.set_xlim(-1.0, 1.0)

    apply_plot_settings_mpl(ax, PlotSettings(x=AxisSettings(lo=3.0)), defaults=DEFAULTS)

    assert ax.get_xlim() == pytest.approx((-1.0, 1.0))


# ------------------------------------------------------------------- log
def test_log_sets_the_log_scale_with_raw_values(ax):
    apply_plot_settings_mpl(
        ax,
        PlotSettings(x=AxisSettings(lo=1.0, hi=1000.0, scale="log")),
        defaults=DEFAULTS,
    )

    assert ax.get_xscale() == "log"
    assert ax.get_xlim() == pytest.approx((1.0, 1000.0))


def test_leaving_log_puts_linear_back(ax):
    apply_plot_settings_mpl(
        ax,
        PlotSettings(x=AxisSettings(lo=1.0, hi=1000.0, scale="log")),
        defaults=DEFAULTS,
    )
    apply_plot_settings_mpl(
        ax, PlotSettings(x=AxisSettings(lo=1.0, hi=1000.0)), defaults=DEFAULTS
    )

    assert ax.get_xscale() == "linear"
    assert ax.get_xlim() == pytest.approx((1.0, 1000.0))


# ------------------------------------------------------------------ 目盛
def test_a_major_spacing_alone_is_honoured(ax):
    ax.set_xlim(0.0, 10.0)

    apply_plot_settings_mpl(
        ax, PlotSettings(x=AxisSettings(major=2.5)), defaults=DEFAULTS
    )

    ticks = [t for t in ax.xaxis.get_majorticklocs() if 0.0 <= t <= 10.0]
    assert ticks == pytest.approx([0.0, 2.5, 5.0, 7.5, 10.0])


def test_an_empty_spacing_goes_back_to_the_automatic_locator(ax):
    from matplotlib.ticker import AutoLocator

    apply_plot_settings_mpl(
        ax, PlotSettings(x=AxisSettings(major=2.5)), defaults=DEFAULTS
    )
    apply_plot_settings_mpl(ax, PlotSettings(), defaults=DEFAULTS)

    assert isinstance(ax.xaxis.get_major_locator(), AutoLocator)
