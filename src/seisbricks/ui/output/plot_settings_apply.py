"""apply_plot_settings: :class:`PlotSettings` を 1 枚の ``pg.PlotItem`` へ掛ける
(prompt26 タスク3, v6 p.3)。

**``WiggleView`` 専用にしない**のが要点である (確認事項(7)) —— 受けるのは
``pg.PlotItem`` 1 個で、``ImageFrameView`` (prompt21) や ``VsProfileView``
(prompt23) にも後から同じ 1 行で掛けられる。この prompt で配線するのは
``toolbar="preview"`` の ``WaveformWindow`` だけだが、それは配線の話であって
この関数の制限ではない。

触らないもの
------------
* **``invertY``** …… 時間軸が下向きであることは ``WiggleView`` の決めごとで
  あり、触ると軸ラベルの向きまで変わる (確認事項 読み取り 1)
* **``setTitle``** …… 題はプロットの**外**の ``QLabel`` に出す。ここで
  題を書くと 2 つ出る (確認事項(2))

pyqtgraph の実測 (prompt26 着手前, pyqtgraph 0.14.0)
---------------------------------------------------
1. ``setLogMode`` を立てると **``ViewBox`` のレンジは ``log10`` 値**で
   解釈される (``setRange(log10(0.1), log10(100))`` → ``viewRange ==
   [-1.0, 2.0]``)。ゆえに **スケールを先に**掛け、レンジは
   :func:`~src.seisbricks.app.plot_settings.view_range` の換算済みの
   値を渡す。
2. ``AxisItem.setTickSpacing()`` を**引数なし**で呼ぶと ``_tickSpacing``
   が ``None`` に戻り、``tickValues()`` が自動計算の値に一致する
   (実測: ``[(2.0, 6), (1.0, 5), (0.2, 40)]`` に戻った)。``setTicks(None)``
   は要らない。
3. **``setTickSpacing(major=…)`` 単独は使えない。** 0.14.0 の実装は
   ``levels = [(major, 0.), (minor, 0.)]`` を無条件に組むので ``minor`` が
   ``None`` のまま残り、``tickValues()`` が ``TypeError: unsupported
   operand type(s) for /: 'float' and 'NoneType'`` で落ちる。主軸間隔だけ
   のときは **``setTickSpacing(levels=[(major, 0.0)])``** を使う
   (実測でこちらは ``[(2.5, 5)]`` と正しく効いた)。
4. ``log`` のとき ``setTickSpacing`` を渡すと**目盛が消える** ——
   間隔は log 空間で解釈されるので、``major=100`` は 3 桁ぶんの表示に
   目盛 1 本 (``[(100.0, 1), (10.0, 0), ...]``) になる。よって ``log`` の
   軸には**間隔を渡さず**、pyqtgraph の decade 刻みに任せる (確認事項(3))。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.seisbricks.app.plot_settings import PlotSettings, view_range
from src.seisbricks.ui.output.image_view import COLORMAPS

__all__ = ["PlotDefaults", "apply_plot_settings", "data_minimums"]

_AXIS_ITEM = {"x": "bottom", "y": "left"}


@dataclass(frozen=True)
class PlotDefaults:
    """空欄のときに戻す先 —— **フレーム由来**のラベル。

    ``WiggleView.set_frame`` は毎回 ``setLabel("bottom"/"left", …)`` を
    呼ぶので、「空欄 = 何もしない」にすると軸を切り替えた瞬間に
    ユーザのラベルが frame のものへ戻ってしまう。だから空欄でも
    **明示的に**書き戻す先を渡してもらう (確認事項(7))。
    """

    x_label: str = ""
    y_label: str = ""
    colorbar_label: str = ""
    """カラーバーのラベルの戻り先 (``SectionFrame.value_label`` =「振幅」)。

    スペクトル表示のときだけ使う —— 波形にカラーバーは無い (prompt27
    確認事項(4))。
    """
    cmap: str = ""
    """既定カラーマップ (v10 p.7)。空 = 従来どおり ``jet``。

    窓ごとに違う既定を差し込む口 —— ``NMO correction result`` は
    ``gray``、それ以外 (Rayleigh 等) は空のままで ``jet`` に落ちる。
    """


def apply_plot_settings(
    plot_item: Any,
    settings: PlotSettings,
    *,
    defaults: PlotDefaults,
    image_view: Any | None = None,
) -> None:
    """``settings`` を ``plot_item`` に掛ける。

    :param plot_item: ``pg.PlotItem`` (``WiggleView.plot_item`` /
        ``ImageFrameView.plot_item`` のどちらでもよい)。
    :param defaults: 空欄のときに戻すラベル。
    :param image_view: ``ImageFrameView`` (スペクトル表示のときだけ)。
        渡されたときに限り**カラーマップとカラーバー**も掛ける ——
        ``None`` なら ``cmap`` / ``colorbar_*`` は 1 つも読まない。
        波形の ``PlotItem`` にはカラーバーが無く、掛ける先が無いからで、
        「読まない」ことを ``if`` ではなく**引数の有無**で表している
        (prompt27 タスク7 / 確認事項(4))。

    ``log`` が掛けられない相手 (``WiggleView``) に ``log`` の設定が来ても
    ここは**そのまま掛ける** —— 断るのはフォームの側 (``validate``) と、
    保存済みプロジェクトを読むときの
    :func:`~src.seisbricks.app.plot_settings.sanitized` である。
    「掛ける関数」と「断る判断」を混ぜない。
    """
    view_box = plot_item.vb

    # 0. カラーマップとカラーバー (v7 p.2/p.3, スペクトル表示のみ)。
    #    **レンジより先**でなければならない —— ``set_levels`` は絵を描き
    #    直し (``_redraw``)、その中で ``autoRange`` が走るので、あとに置くと
    #    下の 3. で入れた表示レンジを消してしまう (実測: 上端 120 Hz を
    #    指定したのに全帯域に戻った)。
    if image_view is not None:
        _apply_image_settings(image_view, settings, defaults=defaults)

    # 1. スケールを**先に**。座標系そのものが変わるので、レンジより先。
    plot_item.setLogMode(
        x=settings.x.scale == "log", y=settings.y.scale == "log"
    )

    # 2. ラベル (空欄はフレーム由来へ戻す)
    plot_item.setLabel("bottom", settings.x.label or defaults.x_label)
    plot_item.setLabel("left", settings.y.label or defaults.y_label)

    # 3. レンジ (``view_range`` が ``log10`` 換算済みの値を返す)
    for key, kwarg in (("x", "xRange"), ("y", "yRange")):
        axis_settings = settings.axis(key)
        span = view_range(axis_settings)
        if span is None:
            # 片方だけ指定 / 両方空 = 自動。半端なレンジは作らない。
            view_box.enableAutoRange(axis=key)
        else:
            # ``setRange`` が自動レンジを外してくれるので、明示的な
            # ``enableAutoRange(..., False)`` は要らない。
            view_box.setRange(padding=0, **{kwarg: list(span)})

    # 4. 目盛の間隔 (上の実測 2/3/4)
    for key, name in _AXIS_ITEM.items():
        axis_settings = settings.axis(key)
        axis_item = plot_item.getAxis(name)
        major, minor = axis_settings.major, axis_settings.minor
        if axis_settings.scale == "log" or major is None:
            axis_item.setTickSpacing()
        elif minor is None:
            axis_item.setTickSpacing(levels=[(float(major), 0.0)])
        else:
            axis_item.setTickSpacing(major=float(major), minor=float(minor))


def _apply_image_settings(
    image_view: Any, settings: PlotSettings, *, defaults: PlotDefaults
) -> None:
    """``ImageFrameView`` 側 —— 配色・色域・カラーバーのラベル。

    並びに意味がある: :meth:`ImageFrameView.set_levels` は絵を描き直す
    (``_redraw``) ので、**そのあと**にラベルを書く —— ``_redraw`` は
    カラーバーのラベルをフレーム由来の ``value_label`` へ戻すためである。

    ``cmap`` が表に無い名前 (別の環境で保存されたプロジェクト) でも
    落とさない —— 既定の配色で描いておくほうが、窓が開かないより害が少ない
    (フォームには元の名前が残るので、開けば何を指していたかは分かる)。
    """
    cmap = settings.cmap or defaults.cmap or "jet"
    if cmap in COLORMAPS and cmap != image_view.cmap:
        image_view.set_cmap(cmap)
    # **空 = 自動** —— ``SectionFrame`` の 2–98% クリップに戻る。
    image_view.set_levels(settings.colorbar_vmin, settings.colorbar_vmax)
    image_view.set_colorbar_label(settings.colorbar_label or defaults.colorbar_label)


def data_minimums(plot_item: Any) -> tuple[float | None, float | None]:
    """今そのプロットに**描かれている**中身の (X 最小値, Y 最小値)。

    ``log`` は 0 以下と両立しないので、フォームが断るには「範囲」だけで
    なく「データ」も要る (確認事項(3))。``ViewBox.childrenBounds()`` を
    使うのは、``WaveformFrame`` / ``SectionFrame`` のどちらを描いている
    ビューでも同じ 1 本で測れるからである —— ``WiggleView`` の X は
    ``spacing_array`` ではなく**振幅ぶん膨らんだ**位置であり、フレームの
    属性からは出てこない。

    既に ``log`` が掛かっているプロットでは境界も log 空間の値になるが、
    そのときは既に ``log`` が通っているので判断に使う必要がない
    (``None`` を返して黙る)。
    """
    if plot_item.getAxis("bottom").logMode or plot_item.getAxis("left").logMode:
        return (None, None)
    bounds = plot_item.vb.childrenBounds()
    return (
        None if bounds[0] is None else float(bounds[0][0]),
        None if bounds[1] is None else float(bounds[1][0]),
    )
