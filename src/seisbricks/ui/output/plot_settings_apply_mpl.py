"""apply_plot_settings_mpl: :class:`PlotSettings` を 1 枚の matplotlib
``Axes`` へ掛ける (prompt27 タスク1)。

``ui/output/plot_settings_apply.py`` の ``apply_plot_settings`` (pyqtgraph 版)
と対になる関数だが、契約は同じではない ―― 以下は pyqtgraph 版との**差分**。

タイトル (pyqtgraph 版には無い操作)
------------------------------------
pyqtgraph 版は ``plot_item.setTitle`` に**触らない** (題は外側の
``QLabel`` (``WaveformWindow.heading_label``) に出すため、掛けると題が
2 つになる)。matplotlib の ``Figure`` はそれ単体で画像として保存・利用
される (``画像を保存`` / スクリプトからの直接利用) ので、``QLabel`` の
無い文脈でも題が読めるよう ``ax.set_title()`` に反映する。**空なら触ら
ない** ―― ``MplHost.set_frame`` が描画時に ``frame.title`` を既に
``ax.set_title`` 済みなので、その自動題をそのまま残す。

レンジ: matplotlib の ``log`` は「生の値」を渡す
---------------------------------------------------
pyqtgraph 版は ``view_range()`` が返す ``log10`` 済みの値を ``setRange``
に渡す (``ViewBox`` の ``log`` モードがそう解釈するため)。matplotlib は
``set_xscale("log")`` の**あとで** ``set_xlim(low, high)`` に生のデータ
単位の値を渡す契約なので、``view_range()`` は使わない。

Y 軸 (時間軸) は下向き
------------------------
``MplHost`` が埋め込む ``Axes`` は常に :func:`MatplotlibPlotter.seismogram`
が描いたもので、``ax.set_ylim(t_sec[-1], t_sec[0])`` によって「下へ行くほど
時間が進む」向きに固定されている (pyqtgraph 版の ``WiggleView.invertY(True)``
に相当)。この関数はその前提を保つため、``settings.y`` の
``lo``/``hi`` (上端/下端) を ``sorted`` したうえで ``bottom=high, top=low``
として掛ける ―― pyqtgraph 版が「上端 < 下端」を強制せず ``sorted`` だけで
正しい向きに落ち着くのと同じ理屈 (``ui/output/plot_settings_apply.py`` の
``test_a_top_above_a_bottom_still_lands_the_right_way_up`` 相当)。

**このモジュールは汎用の Axes 設定関数ではない** ―― ``MplHost`` は
``WaveformFrame`` (地震波形, 時間軸が下向き) しか描かないので、Y 軸反転は
その前提に限定して埋め込んである。

空欄 (= 自動) の扱い
--------------------
* ラベルが空なら ``defaults`` (フレーム由来のラベル) に戻す。
* レンジが片方または両方 ``None`` なら**触らない** ―― pyqtgraph 版の
  ``enableAutoRange`` に相当する「掛け直したら自動に戻る」動作は、
  ``MplHost`` を経由する側 (``WaveformWindow._apply_plot_settings``) が
  ``set_frame`` を先に呼び直して素の Axes を作ることで担保する。この
  関数はその上に**指定された値だけ**を上書きする。
* 目盛間隔は ``major`` が ``None`` か ``scale == "log"`` なら触らない
  (``log`` は ``set_xscale``/``set_yscale`` が既にスケールに適した
  locator を入れているので、それを壊さない)。
"""

from __future__ import annotations

from matplotlib.axes import Axes
from matplotlib.ticker import AutoLocator, MultipleLocator, NullLocator

from src.seisbricks.app.plot_settings import AxisSettings, PlotSettings
from src.seisbricks.ui.output.plot_settings_apply import PlotDefaults

__all__ = ["apply_plot_settings_mpl"]


def apply_plot_settings_mpl(
    ax: Axes, settings: PlotSettings, *, defaults: PlotDefaults
) -> None:
    """``settings`` を ``ax`` に掛ける。

    :param ax: :class:`MatplotlibPlotter.seismogram` が返した ``Axes``
        (``MplHost`` が埋め込んでいるもの)。
    :param defaults: 空欄のときに戻すラベル (フレーム由来)。
    """
    # 1. タイトル (空なら触らない ―― frame 由来の自動題を残す)
    if settings.title:
        ax.set_title(settings.title)

    # 2. スケールを**先に**。座標系そのものが変わるので、レンジより先
    #    (pyqtgraph 版と同じ理由)。
    ax.set_xscale("log" if settings.x.scale == "log" else "linear")
    ax.set_yscale("log" if settings.y.scale == "log" else "linear")

    # 3. ラベル (空欄はフレーム由来へ戻す)
    ax.set_xlabel(settings.x.label or defaults.x_label)
    ax.set_ylabel(settings.y.label or defaults.y_label)

    # 4. レンジ (X は通常向き、Y は時間軸が下向きなので反転させて掛ける)
    if settings.x.lo is not None and settings.x.hi is not None:
        low, high = sorted((settings.x.lo, settings.x.hi))
        ax.set_xlim(low, high)

    if settings.y.lo is not None and settings.y.hi is not None:
        low, high = sorted((settings.y.lo, settings.y.hi))
        ax.set_ylim(bottom=high, top=low)

    # 5. 目盛の間隔
    _apply_tick_spacing(ax.xaxis, settings.x)
    _apply_tick_spacing(ax.yaxis, settings.y)


def _apply_tick_spacing(axis, axis_settings: AxisSettings) -> None:
    if axis_settings.scale == "log":
        # set_xscale/set_yscale が log に適した locator を既に入れている。
        return
    if axis_settings.major is None:
        axis.set_major_locator(AutoLocator())
        axis.set_minor_locator(NullLocator())
        return
    axis.set_major_locator(MultipleLocator(float(axis_settings.major)))
    if axis_settings.minor is None:
        axis.set_minor_locator(NullLocator())
    else:
        axis.set_minor_locator(MultipleLocator(float(axis_settings.minor)))
