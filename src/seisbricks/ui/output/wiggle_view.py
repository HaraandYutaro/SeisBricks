"""WiggleView: pyqtgraph wiggle-trace plot as a plain QWidget
(prompt3.md タスク4).

Deliberately a bare ``QWidget`` with no window chrome, no toolbar and no
knowledge of *where* it is shown. ``WaveformWindow`` is only a container
that puts one of these on screen, so swapping that container for a
``QDockWidget`` (or a tab) later must not require touching this file.

Rendering follows the existing matplotlib wiggle
(``src/plotting/backends/matplotlib_backend.py::_seismogram_impl``) so the
two look like the same plot:

* per-trace ``x = spacing_array[i] + data[i] * ratio``, ``y = t_sec``, with
  ``space = spacing * max|data|`` and ``ratio = interval / space``
* positive-lobe fill
* red dashed source line at ``source``
* ``xlim = [min(spacing) - merge, max(spacing) + merge]``,
  ``merge = interval / spacing``
* time increasing downwards

Two departures, both for speed at 96ch × 10k samples (prompt3.md 受け入れ条件):

* the positive fills of *all* traces are one aggregated ``QGraphicsPathItem``
  built with ``pyqtgraph.arrayToQPath`` instead of one fill item per trace —
  same picture, one scene item and one vectorized build instead of ~200.
* both the outlines and the fill are decimated **along the time axis** by
  this module itself, to roughly the number of pixels the viewport has.
  pyqtgraph's own ``setDownsampling(auto=True)`` cannot do this job: it
  decimates along **x**, and here x is the amplitude while the samples run
  along y, so the factor it computes is meaningless (measured: 980, i.e. 32
  points per trace). ``PlotItem.addItem`` also overwrote the per-item
  setting with the PlotItem's own default, so it had never been in effect
  — see ``archive/finished_tasks/ui/plans/plan44.md`` §4.4 for the measurement.
  ``_redecimate`` re-runs on a vertical zoom or a resize, which is what
  actually makes the outlines view-aware.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QPen
from PySide6.QtWidgets import QGraphicsPathItem, QVBoxLayout, QWidget

from src.seisbricks.app.waveform_frame import WaveformFrame

# WSLg 上で不安定になることがあるため OpenGL は既定 OFF
# (prompt3.md 前提コンテキスト)。
pg.setConfigOptions(antialias=False, useOpenGL=False)

_TRACE_PEN = QPen(QColor(20, 20, 20))
_TRACE_PEN.setWidthF(0.8)
_TRACE_PEN.setCosmetic(True)
_FILL_BRUSH = QBrush(QColor(20, 20, 20, 205))
_SOURCE_PEN = pg.mkPen(color=(200, 30, 30), width=1, style=Qt.PenStyle.DashLine)

_STALE_OPACITY = 0.45

_LOOKAHEAD = 0.5
"""再間引きのとき、ビュー窓の外も片側どれだけ余分に読むか(ビュー窓幅に対する割合)。

``covers`` 判定(``_redecimate``)だけを入れた素の形では、**わずかに動かしただけで
窓を外れて再間引きが走る**。片側 0.5 なら読み込み窓はビュー窓の 2 倍幅になり、
ビュー半分ぶん動くまで ``covers`` が真のままなので、ドラッグ中の再間引きが
「ほぼ毎フレーム」から「半画面ごと」に落ちる。

96ch × 16,384 を 1 ステップ = ビュー高さの 5% で 40 回ドラッグした実測:

===================  ==============  ==============
``_LOOKAHEAD``       0.0             0.5
===================  ==============  ==============
再間引きの回数       39 / 40         **3 / 40**
ハンドラのみ         5.20 ms/step    **2.20 ms/step**
再描画まで含む       61.4 ms/step    57.0 ms/step
===================  ==============  ==============

**効くのはハンドラの側だけ**である点に注意 —— パンの実コストは 96 本の再描画
(約 55 ms)が大半で、これは再間引きするかどうかに関わらず掛かる。
ここを削っても体感が劇的に変わるわけではない。

広げるときは ``pairs`` も同率で増やすこと。増やさないと同じ組数で 2 倍幅を潰す
ことになり、**ビュー内の密度が狙いの半分(2 点/画素 → 1 点/画素)に薄まる**
(上の実測はいずれも可視 328 点で、増やしたぶんが効いていることの確認)。
"""


class WiggleView(QWidget):
    """A wiggle-trace seismogram. Feed it :class:`WaveformFrame` snapshots."""

    log_unsupported_axes: dict[str, str] = {
        "x": (
            "この波形図では log スケールを使えません "
            "(塗りが log 座標に付いてこないため)。"
        ),
        "y": (
            "この波形図では log スケールを使えません "
            "(塗りが log 座標に付いてこないため)。"
        ),
    }
    """``log`` を掛けられない軸 → 断る理由 (prompt26 確認事項(3) の実測)。

    ``_fill_item`` は素の ``QGraphicsPathItem`` である。``PlotItem.setLogMode``
    は ``setLogMode`` を持つ子 (``PlotDataItem``) にだけ log10 を掛けるので、
    **曲線だけが動いて塗りが取り残される** —— 実測 (pyqtgraph 0.14.0, 実波形)
    では曲線 y ∈ [-1.00, -0.30] に対して塗り y ∈ [0.10, 0.50] と、まるごと
    ずれて重ならなくなった (X も同様: 曲線 [-0.39, 0.65] / 塗り [2.0, 14.5])。
    さらに時間軸は ``t=0`` から始まるので ``log10(0) = -inf`` も出る。

    描画パレットは**この選択肢を消さない** —— 押せるが断り、理由を
    フォームの中に出す (確認事項(3))。塗りを ``log`` 対応にするなら
    ``_build_fill_path`` の側の仕事であり、それは別プロンプトである。
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        spacing: float = 0.8,
        fill: bool = True,
        fill_max_points: int = 2000,
        use_opengl: bool = False,
    ) -> None:
        super().__init__(parent)
        self.spacing = spacing
        self.fill = fill
        self.fill_max_points = fill_max_points

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._plot_widget = pg.PlotWidget(background="w")
        self._plot_widget.useOpenGL(use_opengl)
        layout.addWidget(self._plot_widget)

        self._plot = self._plot_widget.getPlotItem()
        self._plot.invertY(True)  # 時間軸は下向き
        self._plot.showGrid(x=True, y=True, alpha=0.12)
        self._plot.setLabel("left", "時間 [s]")
        self._plot.setLabel("bottom", "距離 [m]")
        self._plot.setMenuEnabled(False)

        self._curves: list[pg.PlotDataItem] = []
        self._fill_item = QGraphicsPathItem()
        self._fill_item.setBrush(_FILL_BRUSH)
        self._fill_item.setPen(QPen(Qt.PenStyle.NoPen))
        self._fill_item.setVisible(False)
        self._plot.addItem(self._fill_item)

        self._source_line = pg.InfiniteLine(angle=90, pen=_SOURCE_PEN)
        self._source_line.setVisible(False)
        self._plot.addItem(self._source_line)

        self._stale_label = pg.TextItem("再計算中…", color=(180, 90, 0), anchor=(0, 0))
        self._stale_label.setVisible(False)
        self._plot.addItem(self._stale_label, ignoreBounds=True)

        self._frame: WaveformFrame | None = None
        self._stale = False
        self._x: np.ndarray | None = None
        """``offsets + values * ratio`` の結果。縦ズームで間引き直すために持つ。

        元データと同じ大きさの float64 を 1 本だけ抱える(96ch × 16k で 12.6 MB)。
        従来は同じものを**間引かずに 96 個の PlotDataItem へ配っていた**ので、
        1 本持つ代わりに 122 MB 返す取引である(plan44 §6.2)。
        """
        self._t: np.ndarray | None = None
        self._last_points = 0
        """いま 1 トレースに何点渡してあるか。再間引きのヒステリシスに使う。"""
        self._loaded: tuple[int, int] = (0, 0)
        """いま曲線に載っている ``_t`` の**生サンプル範囲** ``[start, stop)``。

        ``_last_points`` だけでは足りない —— ``_redecimate`` は点を間引くのではなく
        **曲線が保持する時間窓そのもの**を差し替えるので、「何点あるか」に加えて
        「どこを覆っているか」を知らないと、ズーム後のパンで窓の外に出たことに
        気づけない(実測で波形が丸ごと消えた。prompt46 指摘 1)。

        ビュー窓**そのものではない** —— ``_LOOKAHEAD`` のぶん外側まで含む。
        """
        self._decimating = False
        """``_redecimate`` の再入防止(plan44 §12 R6)。"""

        self._plot.vb.sigYRangeChanged.connect(self._redecimate)
        self._plot.vb.sigResized.connect(self._redecimate)
        """リサイズも拾う —— ``_pairs_for_viewport`` はビューポート高さで決まるので、
        小さく開いて最大化すると粗いまま据え置かれる(実測: 300×120 で描いた 128 点が
        1600×1000 にしても 128 点のまま。prompt46 指摘 2)。"""
        self._title_enabled = True
        """プロットの**内側**に題を出すか (prompt25 確認事項(6))。

        v6 p.2 の output プレビュー窓は題をプロットの外の ``QLabel`` に
        置くので、内側は消す —— 出しっぱなしだと題が 2 つ出るうえ、
        prompt26 の「描画パレットのタイトル設定」と喧嘩する。"""

    def export_skip_items(self) -> tuple[object, ...]:
        """画像保存 (``figure_capture``) が重ね描きとして写さない自前アイテム。

        曲線と塗りは画面の縦の画素数に合わせて間引いてあるので、保存は
        ``frame`` の全サンプルから描き直す (plan52 D-9)。
        """
        return (*self._curves, self._fill_item, self._source_line, self._stale_label)

    def set_title_enabled(self, enabled: bool) -> None:
        """プロット内の題を出す/消す。消す側は ``setTitle(None)`` なので
        ``titleLabel`` ごと隠れ、縦の場所も取らない。"""
        self._title_enabled = bool(enabled)
        self._plot.setTitle(
            (self._frame.title if self._frame is not None else None)
            if self._title_enabled
            else None
        )

    # -- public API ----------------------------------------------------
    @property
    def frame(self) -> WaveformFrame | None:
        """The frame currently on screen (``None`` before the first paint)."""
        return self._frame

    @property
    def is_stale(self) -> bool:
        return self._stale

    @property
    def plot_widget(self) -> pg.PlotWidget:
        """The underlying ``pg.PlotWidget`` (prompt5.md タスク3 のツールバー
        が Save image/data・zoom・extent を配線する先)."""
        return self._plot_widget

    @property
    def plot_item(self) -> pg.PlotItem:
        return self._plot

    @property
    def view_box(self) -> pg.ViewBox:
        return self._plot.vb

    def set_frame(self, frame: WaveformFrame) -> None:
        """Draw ``frame``, reusing the existing curve items where possible."""
        self._frame = frame
        self._plot.setTitle(frame.title if self._title_enabled else None)
        self._plot.setLabel("bottom", frame.x_label)
        self._plot.setLabel("left", frame.y_label)
        self._redraw(frame)
        self.set_stale(False)

    def set_stale(self, stale: bool) -> None:
        """Dim the plot while a newer result is being computed.

        stale-while-revalidate: this never clears anything — the previous
        waveform stays visible and readable until ``set_frame`` replaces it
        (prompt3.md 前提コンテキスト, p.33-34 の「一度消える」挙動の改善).
        """
        self._stale = stale
        opacity = _STALE_OPACITY if stale else 1.0
        for curve in self._curves:
            curve.setOpacity(opacity)
        self._fill_item.setOpacity(opacity)
        self._stale_label.setVisible(stale and self._frame is not None)
        if stale and self._frame is not None:
            view_range = self._plot.vb.viewRange()
            self._stale_label.setPos(view_range[0][0], view_range[1][0])

    def clear(self) -> None:
        for curve in self._curves:
            self._plot.removeItem(curve)
        self._curves.clear()
        self._fill_item.setVisible(False)
        self._source_line.setVisible(False)
        self._frame = None
        self._x = None
        self._t = None
        self._last_points = 0
        self._loaded = (0, 0)

    # -- drawing -------------------------------------------------------
    def _redraw(self, frame: WaveformFrame) -> None:
        values = np.asarray(frame.values, dtype=float)
        t_sec = np.asarray(frame.t_sec, dtype=float)
        spacing_array = np.asarray(frame.spacing_array, dtype=float)
        n_traces = values.shape[0]

        if n_traces == 0 or t_sec.size == 0:
            self.clear()
            self._frame = frame
            return

        # 振幅スケーリング (_seismogram_impl と同一)
        max_amp = float(np.abs(values).max())
        if max_amp == 0.0:
            max_amp = 1.0
        space = self.spacing * max_amp
        ratio = frame.interval / space if space != 0 else 1.0
        scaled = values * ratio
        offsets = spacing_array[:, None]
        x = scaled + offsets

        # ズームで間引き直すために、間引く前のものを持っておく (plan44 §6.2)
        self._x = x
        self._t = t_sec
        xs, ts = _decimate_minmax(x, t_sec, self._pairs_for_viewport())

        self._sync_curve_count(n_traces)
        for index in range(n_traces):
            self._curves[index].setData(x=xs[index], y=ts)
        # ★ 曲線に載せた**後**に記録する。`_sync_curve_count` の `addItem` は
        # (autoRange がまだ生きている初回など)レンジを動かして `_redecimate` を
        # 呼び得るので、先に書くと再入側の値が残って台帳が実物とずれる。
        self._last_points = int(xs.shape[1])
        self._loaded = (0, int(t_sec.size))

        if self.fill:
            self._fill_item.setPath(self._build_fill_path(x, t_sec, spacing_array))
            self._fill_item.setVisible(True)
        else:
            self._fill_item.setVisible(False)

        if frame.source is not None:
            self._source_line.setPos(frame.source)
            self._source_line.setVisible(True)
        else:
            self._source_line.setVisible(False)

        merge = frame.interval / self.spacing if self.spacing else frame.interval
        self._plot.setXRange(
            float(spacing_array.min()) - merge,
            float(spacing_array.max()) + merge,
            padding=0,
        )
        self._plot.setYRange(float(t_sec[0]), float(t_sec[-1]), padding=0)

    def _pairs_for_viewport(self) -> int:
        """縦に何画素あるか → min/max の対を何組残すか(約 2 点/画素)。

        まだ表示されていない/レイアウトが確定していないウィジェットでは
        ``height()`` が 0 になるので、下限を置く。
        """
        return max(int(self._plot.vb.height() or 0) // 2, 64)

    def _redecimate(self, *_args: object) -> None:
        """縦のレンジかビューポート高さが変わったら、見えている範囲を改めて
        約 2 点/画素で描き直す(view-aware)。

        ヒステリシスは **「いま画面に見えている点の密度」** で測る。
        素朴に「曲線が持つ総点数 ``_last_points``」と「見える範囲の生サンプル数」を
        比べると次元が合わず、実測で 4 通りに破綻した(prompt46 指摘 1):

        * 全体の 2% に拡大 → 生 329 サンプルの区間に**点が 10 個しか無い**まま据え置き
        * 拡大したあと同じ幅で**パン** → 曲線は前の窓しか持たないので**波形が消える**
        * そこからちょうど 2 倍ズームアウト → 閾値の境界に乗って消えたまま
        * ``autoRange()``(ツールバーのリセット)→ 画面のほとんどが空白

        ``setData`` は点を間引くのではなく**曲線が保持する時間窓ごと**差し替えるので、
        「据え置く」は「粗いまま出す」ではなく「**古い窓を出し続ける**」を意味する。
        だから覆えているか(``covers``)を密度とは別に必ず見る。

        ``_decimating`` は ``setData`` がレンジを動かした場合の再入防止
        (plan44 §12 R6)。
        """
        if self._x is None or self._t is None or self._decimating:
            return
        low, high = sorted(self._plot.vb.viewRange()[1])
        start = max(int(np.searchsorted(self._t, low, side="left")) - 1, 0)
        stop = min(int(np.searchsorted(self._t, high, side="right")) + 1, self._t.size)
        if stop - start < 2:
            return
        pairs = self._pairs_for_viewport()
        needed = min(stop - start, pairs * 2)
        loaded_start, loaded_stop = self._loaded
        # いま載っている点のうち、見える範囲に入るのは何点か(比例配分)。
        # 先読みぶんを含む窓で割るので、``_loaded`` がビューより広くても密度は正しく出る
        visible = self._last_points * (stop - start) / max(loaded_stop - loaded_start, 1)
        covers = loaded_start <= start and stop <= loaded_stop
        if covers and visible and 0.5 < needed / visible < 2.0:
            return  # 覆えていて密度も倍半分の内側 → 触らない(ドラッグ中の連打よけ)

        # ビュー窓の外も少し読む。次のパンが ``covers`` で済む確率を上げる (_LOOKAHEAD)
        lookahead = int((stop - start) * _LOOKAHEAD)
        load_start = max(start - lookahead, 0)
        load_stop = min(stop + lookahead, self._t.size)
        # 広い窓を同じ組数で潰すと密度が落ちるので、幅の比だけ組数も増やす
        load_pairs = max(int(round(pairs * (load_stop - load_start) / (stop - start))), pairs)
        self._decimating = True
        try:
            xs, ts = _decimate_minmax(
                self._x[:, load_start:load_stop],
                self._t[load_start:load_stop],
                load_pairs,
            )
            # clear() と再描画の隙間で本数が食い違いうるので、短いほうに合わせる
            for index in range(min(len(self._curves), xs.shape[0])):
                self._curves[index].setData(x=xs[index], y=ts)
            self._last_points = int(xs.shape[1])
            self._loaded = (load_start, load_stop)
        finally:
            self._decimating = False

    def _sync_curve_count(self, n_traces: int) -> None:
        """Add/remove curve items so exactly ``n_traces`` exist.

        Reusing items matters for the in-place window update path: an
        upstream edit that keeps the channel count then costs
        ``setData`` calls only, with no scene teardown.
        """
        while len(self._curves) < n_traces:
            curve = pg.PlotDataItem(pen=_TRACE_PEN, antialias=False)
            self._plot.addItem(curve)
            self._curves.append(curve)
        while len(self._curves) > n_traces:
            curve = self._curves.pop()
            self._plot.removeItem(curve)

    def _build_fill_path(
        self, x: np.ndarray, t_sec: np.ndarray, spacing_array: np.ndarray
    ):
        """One closed subpath per trace covering its positive lobes."""
        # 塗りの点数もビューポート連動にする(約 1 点/画素)。
        # ``_decimate_for_fill`` 自体は**無改変** —— output_items.py も
        # 使っている(plan44 §8.1)ので、渡す max_points を小さくするだけ。
        budget = max(int(self._plot.vb.height() or 0), 64)
        xs, ts, decimated_offsets = _decimate_for_fill(
            x, t_sec, spacing_array, min(self.fill_max_points, budget)
        )
        # 正側のみ: 負の振幅は基準線に貼り付ける
        positive = np.maximum(xs, decimated_offsets)
        n_traces, n_points = positive.shape

        # 往路 = 正側の輪郭、復路 = 基準線。連結して閉じた多角形にする。
        forward_t = np.broadcast_to(ts, (n_traces, n_points))
        # 復路は基準線 —— そのトレースの ``spacing`` に貼り付いた**鉛直な直線**
        # なので、2 点あれば同じ絵になる。従来は往路と同じ点数を並べていた
        # (実測で塗りのパス要素が 349,632 → 49,344 に減る)。
        tail_x = np.broadcast_to(decimated_offsets[:, :1], (n_traces, 2))
        tail_t = np.broadcast_to(
            np.asarray([ts[-1], ts[0]], dtype=ts.dtype), (n_traces, 2)
        )
        loop_x = np.concatenate([positive, tail_x], axis=1)
        loop_t = np.concatenate([forward_t, tail_t], axis=1)

        connect = np.ones(loop_x.shape, dtype=np.uint8)
        connect[:, -1] = 0  # 各トレースの末尾でサブパスを切る
        return pg.arrayToQPath(
            loop_x.reshape(-1), loop_t.reshape(-1), connect=connect.reshape(-1)
        )


def _decimate_minmax(
    x: np.ndarray, t_sec: np.ndarray, n_pairs: int
) -> tuple[np.ndarray, np.ndarray]:
    """時間軸に沿って (min, max) の対に潰す —— pyqtgraph の 'peak' を**正しい軸**で。

    ``_decimate_for_fill`` と別関数にしてあるのは、あちらが「正側の最大だけ」を
    返す**塗り専用**だからで、輪郭には min 側も要る。あちらは
    ``grid_view/output_items.py`` も使っているので触れない(plan44 §8.1)。

    ``n_samples <= n_pairs * 2`` のときは**素通し**する。短いフレームでは
    従来とビット単位で同じ配列が ``setData`` に渡ることが、既存テスト
    (``test_wiggle_view_matches_the_existing_amplitude_scaling``)の条件である。
    """
    n_traces, n_samples = x.shape
    if n_pairs <= 0 or n_samples <= n_pairs * 2:
        return x, t_sec
    block = int(np.ceil(n_samples / n_pairs))
    usable = (n_samples // block) * block
    blocks = usable // block
    reshaped = x[:, :usable].reshape(n_traces, blocks, block)
    out = np.empty((n_traces, blocks * 2), dtype=x.dtype)
    out[:, 0::2] = reshaped.min(axis=2)
    out[:, 1::2] = reshaped.max(axis=2)
    # min と max を同じ時刻に置くと、その区間が鉛直線 1 本に潰れて
    # 波形の向き(立ち上がりか立ち下がりか)が消える。半ブロックずらす。
    times = t_sec[:usable].reshape(blocks, block)
    out_t = np.empty(blocks * 2, dtype=t_sec.dtype)
    out_t[0::2] = times[:, 0]
    out_t[1::2] = times[:, min(block // 2, block - 1)]
    # 最後のサンプルまで線を伸ばす。max をブロック中央に置く都合で ``out_t[-1]`` は
    # ``t_sec[-1]`` より最大 1 ブロック手前にあり、``usable`` の切り捨て分も落ちるので、
    # 足さないと**輪郭だけが塗りより短く終わる**(``_decimate_for_fill`` は tail を残す)。
    out = np.concatenate([out, x[:, -1:]], axis=1)
    out_t = np.concatenate([out_t, t_sec[-1:]])
    return out, out_t


def _decimate_for_fill(
    x: np.ndarray, t_sec: np.ndarray, spacing_array: np.ndarray, max_points: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Peak-decimate ``x`` to at most ``max_points`` columns per trace.

    Peak (max) rather than stride: the fill is the positive lobe, so the
    per-block maximum keeps every peak's height instead of aliasing it
    away, at the cost of slightly widening narrow lobes.
    """
    n_traces, n_samples = x.shape
    offsets = np.broadcast_to(spacing_array[:, None], x.shape)
    if max_points <= 0 or n_samples <= max_points:
        return x, t_sec, offsets

    block = int(np.ceil(n_samples / max_points))
    usable = (n_samples // block) * block
    blocks = usable // block
    peaks = x[:, :usable].reshape(n_traces, blocks, block).max(axis=2)
    times = t_sec[:usable].reshape(blocks, block)[:, 0]
    if usable < n_samples:  # keep the tail so the fill reaches the last sample
        tail = x[:, usable:].max(axis=1, keepdims=True)
        peaks = np.concatenate([peaks, tail], axis=1)
        times = np.concatenate([times, t_sec[-1:]])
    return peaks, times, np.broadcast_to(spacing_array[:, None], peaks.shape)
