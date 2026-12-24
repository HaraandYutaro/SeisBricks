# Step 4a-3 / 4b: Matplotlib backend implementation.
# Imports PlotterBase from src.plotting.backend_base.
"""
描画オプション kwargs 一覧 (Matplotlib backend)
=================================================

このファイルは MatplotlibPlotter クラスを定義し、各プロットメソッドの
描画本体を実装している。大部分のメソッドは **kwargs を受け取り、
`kw.get(key, default)` の形式でオプションを取り出す。

ここに列挙するのは、現状コードが解釈する暗黙 kwargs の事実の一覧である。
コードの挙動は一切変更していない。

どの層で解釈されるか
--------------------

1. **wrapper 層 (PlotterWrapperMixin)** で解釈されるもの:
   - `show` / `save_name` — 描画の即時表示と保存パスの正規化
   - `agc` / `agc_batchsize` / `agc_clip` — seismogram の AGC 前処理
   - `mode` (旧称, cmp で plot_mode へリネーム)
   - `title` (seismogram では _build_title で構築・注入)

2. **plotter 層 (src/plotters/*.py)** でデフォルト値が宣言されるもの:
   - `xlabel` / `ylabel` — SeismogramPlotter, BackscatterPlotter 等
   - `title` — DispersionPlotter, FkPlotter, SpectraPlotter, FftTransfuncPlotter, Fft1dPlotter
   - `colorbar` / `num_ticks` — ReflectionPlotter
   - `color` / `plot_mode` — CmpPlotter
   - `color` / `xscale` / `xlabel` / `ylabel` — FftTransfuncPlotter
   - `xscale` / `time_xlabel` / `time_ylabel` / `freq_xlabel` / `freq_ylabel` — Fft1dPlotter

3. **backend 層 (このファイル)** でのみ解釈されるもの:
   以下の共通 kwargs およびメソッド固有 kwargs を参照。

ここに書いてあるもの以外の kwargs は、基本的に **Matplotlib の API には渡されず**
無視される（一部メソッドを除き、`_default_imshow_kw` 経由で `imshow` に渡されるものを除く）。

共通 kwargs
----------

以下の kwargs は、`_default_imshow_kw` ヘルパーメソッド経由で
imshow 系メソッド共通のデフォルト値として抽出される。
各メソッドはこれに独自のデフォルト cmap を渡す。

- `cmap` (str)
    カラーマップ名。メソッドごとのデフォルト:
    - `_cmap_impl`: "seismic"
    - `_spectra_image_impl`: "jet"
    - `_dispersion_image_impl`: "seismic"
    - `fk_image`: "jet"
    - `_reflection_image_impl`: "gray"

- `interpolation` (str, default: "nearest")
    imshow の補間モード。

- `aspect` (str, default: "auto")
    imshow のアスペクト比設定。

- `figsize` (tuple, default: (10, 6))
    図のサイズ (幅, 高さ) [インチ]。
    imshow 系以外のメソッドでも個別に kw.get("figsize", ...) として
    取り出されることがある（デフォルト値はメソッドごとに異なる）。

メソッド固有 kwargs
-------------------

_signal_impl
    `figsize` (default: (8, 4))
    `color` (default: "k") — 線色
    `xlabel` (default: "x") — x 軸ラベル
    `ylabel` (default: "y") — y 軸ラベル

_cmap_impl
    `_default_imshow_kw(kw, cmap="seismic")` 経由で cmap / interpolation /
    aspect / figsize を解決。
    x/ylabel, colorbar label はハードコード。

_seismogram_impl
    `figsize` (default: (14, 10))
    `xmin` / `xmax` — x 軸範囲。指定なし時は spacing_array から自動計算。
    `xlabel` (default: "Distance [m]")
    `ylabel` (default: "Time [s]")
    `title` — 指定時のみタイトルを設定

_spectra_image_impl
    `_default_imshow_kw(kw, cmap="jet")` 経由で解決。

_dispersion_image_impl
    `_default_imshow_kw(kw, cmap="seismic")` 経由で解決。
    `title` (default: None) — タイトル。None の場合は `suptitle` を試し、
    どちらも None なら "Dispersion curve {name}" を生成。
    `suptitle` — title が None の場合のフォールバック。
    `mode` / `nyquist_k` / `d_maxdiff` — 位置引数として渡される
    （mode は描画分岐、nyquist_k/d_maxdiff は補助線計算に使用）。

_backscatter_image_impl
    `figsize` (default: (8, 4))
    `xlabel` (default: "index (last ch)") — `backscatter()` は
    `window_position` に応じたラベルを明示的に渡す。

_backscatter_distribution_image_impl
    `figsize` (default: (10, 6) または (10, 4))
    count の有無でサブプロット構成が変わる。

fk_image
    Panel 1 (f-k スペクトル) は `_default_imshow_kw(kw, cmap="jet")` 経由で解決。
    `title` — 指定時のみタイトルを設定。指定なし時は
    "f-k imaging {name} {axis} {analysis}" を生成。
    `fs` (default: 1.0) — Panel 2 の時間軸計算に使用。
    `interval` (default: 1.0) — Panel 2 の wiggle 振幅スケーリングと xlim 自動計算に使用。
    Panel 2 (地震波形) は `_seismogram_impl` と同一の wiggle 描画で、
    `spacing` (default: 0.8) / `fill` (default: True) / `xlabel` (default: "Distance [m]") /
    `ylabel` (default: "Time [s]") / `xmin` / `xmax` / `source` (default: None) を
    kwargs 経由で上書き可能 (seismogram と同一の既定値)。

attenuation_energy
    追加 **kwargs なし（show と save_name のみ）。

attenuation_freq
    追加 **kwargs なし（show と save_name のみ）。

attenuation_fit
    `velocity` (default: None) — None の時 xlabel が "distance from source[m]"、
    指定時は "wave number"。
    `dB` (default: False) — True の時 ylabel に "(dB)" を追加しタイトルに "[dB]" を付加。

_reflection_image_impl
    `_default_imshow_kw(kw, cmap="gray")` 経由で解決。
    `plot_x_as_distance` (default: True) — True の時 x 軸に距離、False の時 CMP position。
    `colorbar` (default: True) — カラーバー表示の有無。
    `num_ticks` (default: 8) — x 軸の目盛り数。
    `dense_x` / `hm_dense` — 地表ライン描画用データ。
    `xmin` / `xmax` / `ymin` / `ymax` — 軸範囲の明示指定。
    `xlabel` (default: "distance [m]"、plot_x_as_distance=False なら "CMP position") /
    `ylabel` (default: "Elevation [m]") — kwargs 経由で上書き可能 (None は渡さない前提)。

_cmp_impl
    `color` (default: "black") — トレースの色。
    `plot_mode` (default: "fill") — "fill" / "plot" / "scatter"。
    `mode` — 旧称。kw に含まれる場合 plot_mode を上書き（互換用途）。
    `show` — `kw.get("show", show)` で上書き可能。

_fft_transfunc_image_impl
    `figsize` (default: (8, 4))
    `complex_mode` (default: "abs") — "abs" / "real" / "imag" / "phase"。
    `xlim` / `ylim` — 軸範囲の明示指定。

_fft1d_image_impl
    `figsize` (default: (10, 8))
    `color` (default: "blue") — 線色。
    `t_xlim` — 時系列パネルの x 軸範囲。
    `f_xlim` — 周波数パネルの x 軸範囲。
    `f_ylim` — 周波数パネルの y 軸範囲。
"""
import os

import matplotlib

os.environ["XCURSOR_THEME"] = "Adwaita"
os.environ["XCURSOR_SIZE"] = "24"

matplotlib.use("qtagg")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from .._compat import _renamed_kwarg
from ..backend_base import PlotterBase
from src.io.params import interp_extrap, interp_extrap_array
from ..results import MatplotlibBackendResult

# f-k 図で「振幅算出に採用されなかった領域」を覆う半透明オーバーレイ (fk_image)
# 元データをゼロ埋めせず、暗くするだけで判読性を残す。
_REJECTED_CMAP  = ListedColormap(["black"])
_REJECTED_ALPHA = 0.45

# Topography overlay rendering constants (_traveltime_tomo_impl)
_TOPO_LINE_COLOR     = "white"
_TOPO_LINE_WIDTH     = 1.5
_TOPO_RECEIVER_COLOR = "cyan"
_TOPO_RECEIVER_SIZE  = 20
_TOPO_SOURCE_COLOR   = "yellow"
_TOPO_SOURCE_SIZE    = 60

# Ray path overlay rendering constants (_traveltime_tomo_impl)
_RAY_LINE_COLOR  = "white"
_RAY_LINE_WIDTH  = 0.8
_RAY_LINE_ALPHA  = 0.5
_RAY_LINE_ZORDER = 3     # imshow(1) < ray(3) < topo_line(5) < markers(6,7)

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "font.family": "sans-serif",
    }
)


class MatplotlibPlotter(PlotterBase):
    def _setup_style(self, style: str | None):
        if style:
            plt.style.use(style)

    @staticmethod
    def _default_imshow_kw(kw: dict, *, cmap: str = "jet") -> dict:
        """
        imshow 系メソッド共通のデフォルト設定を返す。
        kw で渡された値があればそちらを優先する。
        cmap のデフォルト値はメソッドごとに異なるため引数で指定する。

        例:
                opts = self._default_imshow_kw(kw, cmap='gray')
                fig, ax = plt.subplots(figsize=opts.pop('figsize'))
                ax.imshow(data, **opts)
        """
        return {
            "cmap": kw.get("cmap", cmap),
            "interpolation": kw.get("interpolation", "nearest"),
            "aspect": kw.get("aspect", "auto"),
            "figsize": kw.get("figsize", (10, 6)),
        }

    def _signal_impl(self, x, y, *, show, save_name, **kw):
        fig, ax = plt.subplots(figsize=kw.get("figsize", (8, 4)))
        line, = ax.plot(x, y, color=kw.get("color", "k"))
        ax.set_xlabel(kw.get("xlabel", "x"))
        ax.set_ylabel(kw.get("ylabel", "y"))
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="signal",
            figure=fig,
            axes=[ax],
            artists=[line],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    def _cmap_impl(self, data, *, extent, show, save_name, **kw):
        opts = self._default_imshow_kw(kw, cmap="seismic")
        fig, ax = plt.subplots(figsize=opts.pop("figsize"))
        im = ax.imshow(data.T, extent=extent, **opts)
        plt.ylabel("time (s)")
        plt.xlabel("channel")
        plt.colorbar(im, ax=ax, label="Amplitude [m/s]")
        plt.subplots_adjust(
            left=0.11, right=0.98, bottom=0.075, top=0.95, hspace=0.023, wspace=0
        )
        cb = [c for c in fig.axes if c is not ax]
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="cmap",
            figure=fig,
            axes=[ax],
            artists=[im],
            colorbars=cb,
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    # --- Seismogram (Wiggle Plot) ---
    def _seismogram_impl(
        self,
        data: np.ndarray,
        *,
        t_sec: np.ndarray,
        interval: float,
        distance: np.ndarray | None,
        source: float | None,
        spacing: float,
        fill: bool,
        show: bool,
        save_name: str | None,
        **kw,
    ):
        """
        data shape: (n_traces, n_samples)、t_sec はスライス済み時間配列
        """
        figsize = kw.get("figsize", (14, 10))
        fig, ax = plt.subplots(figsize=figsize)

        n_traces = data.shape[0]

        # 距離配列の確定
        if distance is None:
            spacing_array = interval * np.arange(n_traces)
        elif len(distance) != n_traces:
            print(
                f"Warning: distance length ({len(distance)}) != channels ({n_traces}). Using index based."
            )
            spacing_array = interval * np.arange(n_traces)
        else:
            spacing_array = distance

        # 振幅スケーリング
        max_x = np.abs(data).max()
        if max_x == 0:
            max_x = 1.0

        space = spacing * max_x
        ratio = interval / space if space != 0 else 1.0

        # ループ描画
        for i in range(n_traces):
            trace = (data[i] * ratio).astype(np.float32)
            offset = spacing_array[i]

            ax.plot(offset + trace, t_sec, color="k", lw=0.8)

            if fill:
                pos_mask = trace > 0
                ax.fill_betweenx(
                    t_sec,
                    offset,
                    offset + trace,
                    where=pos_mask,
                    facecolor="k",
                    alpha=0.8,
                )

        # 起振点ライン
        if source is not None:
            ax.axvline(
                x=source, color="red", linestyle="--", lw=0.8, label="source line"
            )

        # 軸設定
        merge = interval * 1.0 / spacing
        ax.set_ylim(t_sec[-1], t_sec[0])

        # xmax, xminの指定,指定値があればそれを採用する
        xmin = kw.get('xmin', np.min(spacing_array) - merge)
        xmax = kw.get('xmax', np.max(spacing_array) + merge)
        ax.set_xlim(xmin,xmax)

        ax.set_xlabel(kw.get("xlabel", "distance [m]"))
        ax.set_ylabel(kw.get("ylabel", "time [s]"))

        if kw.get("title"):
            ax.set_title(kw.get("title"))

        plt.tight_layout()
        plt.subplots_adjust(
            left=0.08, right=0.98, bottom=0.15, top=0.92, hspace=0.023, wspace=0
        )

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="seismogram",
            figure=fig,
            axes=[ax],
            artists=ax.lines[:3],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    def _spectra_image_impl(
        self,
        data: np.ndarray,
        freq: list,
        title: str | None,
        save_name: str | None,
        show: bool,
        **kw,
    ) -> None:
        # TODO: res / n_sensor が未定義。wrapper 側で log 変換とデータ整形を完結させ、
        #       ここには整形済み配列とセンサー数を明示的に渡す設計へ要修正。
        opts = self._default_imshow_kw(kw, cmap="jet")
        fig, ax = plt.subplots(figsize=opts.pop("figsize"))
        ax.imshow(
            data,
            extent=(1, data.shape[1] + 1, freq[1], freq[0]),
            **opts,
        )
        ax.set_xlabel("sensor position")
        ax.set_ylabel("frequency [Hz]")
        plt.colorbar(ax.images[0], ax=ax, label="Amplitude")
        if title:
            fig.suptitle(title)

        plt.tight_layout()
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="spectra_image",
            figure=fig,
            axes=[ax],
            artists=[ax.images[0]],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    def _dispersion_image_impl(
        self,
        input: np.ndarray,
        ax_x: list[float],
        ax_y: list[float],
        show: bool,
        save_name: str,
        nyquist_k: float,
        d_maxdiff: float,
        mode: str,
        **kw,
    ):
        # Plotting
        xmin, xmax = np.min(ax_x), np.max(ax_x)
        ymin, ymax = np.min(ax_y), np.max(ax_y)

        opts = self._default_imshow_kw(kw, cmap="seismic")
        plt.figure(figsize=opts.pop("figsize"))
        im = plt.imshow(input.T, extent=[xmin, xmax, ymin, ymax], origin="lower", **opts)
        cb = plt.colorbar(label="Amplitude")

        x_line = np.array([xmin, xmax])  # --- ナイキスト境界線の計算と描画 ---
        largest_k = 1 / (2 * d_maxdiff)

        # modeによるラベル, ナイキスト境界線の描写
        if mode == "frequency-velocity":
            plt.ylabel("Phase Velocity (m/s)")
            plt.xlabel("Frequency (Hz)")

            # k = f / c  =>  c = f / k_nyquist
            y_line1 = x_line / nyquist_k
            y_line2 = x_line / largest_k

            # グラフの表示範囲内でのみ描画されるよう、c の範囲でプロット
            plt.plot(
                x_line,
                y_line1,
                color="yellow",
                linestyle="--",
                linewidth=2,
                label="nyquist",
            )
            plt.plot(
                x_line,
                y_line2,
                color="yellow",
                linestyle="--",
                linewidth=2,
                label="largest",
            )

        elif mode == "wavelength-velocity":
            plt.ylabel("Wavelength (m)")
            plt.xlabel("Phase velocity (m/s)")
            plt.hlines(
                y=1 / nyquist_k,
                xmin=xmin,
                xmax=xmax,
                color="yellow",
                linestyle="--",
                linewidth=2,
                label="nyquist",
            )
            plt.hlines(
                y=1 / largest_k,
                xmin=xmin,
                xmax=xmax,
                color="yellow",
                linestyle="--",
                linewidth=2,
                label="largest",
            )

        elif mode == "frequency-wavelength":
            plt.ylabel("Wavelength (m)")
            plt.xlabel("Frequency (Hz)")
            plt.hlines(
                y=1 / nyquist_k,
                xmin=xmin,
                xmax=xmax,
                color="yellow",
                linestyle="--",
                linewidth=2,
                label="nyquist",
            )
            plt.hlines(
                y=1 / largest_k,
                xmin=xmin,
                xmax=xmax,
                color="yellow",
                linestyle="--",
                linewidth=2,
                label="largest",
            )

        else:
            raise ValueError(
                "invalid mode. mode must be either frequency-velocity, wavelength-velocity, or frequency-wavelength"
            )

        # titleの設定
        title = kw.get("title", None)
        title = kw.get("suptitle", None) if title is None else title
        if title == None:
            if hasattr(self, "name"):
                title = f"Dispersion curve {self.name}"
            else:
                title = "Dispersion curve"
        plt.title(title)

        # 描画の大枠の設定
        plt.subplots_adjust(
            left=0.085, right=1.0, bottom=0.085, top=0.945, hspace=0.023, wspace=0
        )
        plt.xlim(xmin, xmax)
        plt.ylim(ymin, ymax)

        fig = plt.gcf()
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="dispersion_image",
            figure=fig,
            axes=fig.axes,
            artists=[im],
            colorbars=[cb],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    def _backscatter_image_impl(
        self,
        ind: np.ndarray,
        amp,
        *,
        title: str | None = None,
        ylabel: str = "amplitude",
        show: bool,
        save_name: str | None = None,
        **kw,
    ):
        """後方散乱振幅の線プロット"""
        fig, ax = plt.subplots(figsize=kw.get("figsize", (8, 4)))
        ax.plot(ind, amp, color='black')
        
        # 主グリッド線
        ax.grid(which="major", color="gray", linestyle="-")

        # 補助グリッド線（補助目盛に対応するグリッド）
        ax.grid(which="minor", color="lightgray", linestyle=":", linewidth=0.8)

        ax.minorticks_on()           # 補助目盛を有効化
        ax.set_xlabel(kw.pop("xlabel", "index (last ch)"))
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        ax.grid(True)
        plt.tight_layout()
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="backscatter_image",
            figure=fig,
            axes=[ax],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    def _backscatter_distribution_image_impl(
        self,
        distance: np.ndarray,
        amp: np.ndarray,
        *,
        count: np.ndarray | None = None,
        title: str | None = None,
        ylabel: str = "averaged amplitude",
        show: bool,
        save_name: str | None = None,
        **kw,
    ):
        """後方散乱分布のプロット (上: 平均振幅, 下: カウント)"""
        distance = np.asarray(distance)
        amp = np.asarray(amp)

        if count is not None and np.any(np.asarray(count) > 0):
            count = np.asarray(count)
            fig, (ax1, ax2) = plt.subplots(
                2,
                1,
                figsize=kw.get("figsize", (10, 6)),
                sharex=True,
                gridspec_kw={"height_ratios": [3, 1]},
            )
            ax1.plot(distance, amp, color="k", lw=1.0, marker=".")
            ax1.set_ylabel(ylabel)
            ax1.grid(True)
            if title:
                ax1.set_title(title)

            if len(distance) > 1:
                width = float(np.median(np.diff(np.sort(distance)))) * 0.8
            else:
                width = 0.5
            ax2.bar(distance, count, width=width, color="gray", edgecolor="k", lw=0.3)
            ax2.set_xlabel("distance [m]")
            ax2.set_ylabel("count")
            ax2.grid(True)
        else:
            fig, ax = plt.subplots(figsize=kw.get("figsize", (10, 4)))
            ax.plot(distance, amp, color="k", lw=1.0, marker=".")
            ax.set_xlabel("distance [m]")
            ax.set_ylabel(ylabel)
            ax.grid(True)
            if title:
                ax.set_title(title)

        plt.tight_layout()
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="backscatter_distribution_image",
            figure=fig,
            axes=fig.axes,
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    def _sh_avo_curve_impl(
        self,
        theta,
        r_hat,
        side,
        used,
        fit_curve,
        true_curve,
        info,
        *,
        title=None,
        theta_max=60.0,
        save_name=None,
        show=False,
        **kw,
    ):
        """Reflection-amplitude estimate vs incidence angle for one (CMP, horizon)."""
        theta = np.asarray(theta, float)
        r_hat = np.asarray(r_hat, float)
        side = np.asarray(side)
        used = np.asarray(used, bool)
        fig, ax = plt.subplots(figsize=kw.get("figsize", (7, 4.8)))

        lim = info.get("max_angle_deg", np.inf)
        if np.isfinite(lim) and lim < theta_max:
            ax.axvspan(lim, theta_max, color="0.88", zorder=0, label="beyond max angle")
        for sd, mk, nm in ((-1, "o", "left branch"), (1, "^", "right branch")):
            sel = side == sd
            if not np.any(sel):
                continue
            ok = sel & used
            out = sel & ~used
            ax.plot(theta[ok], r_hat[ok], mk, color="k", ms=5, ls="none", label=f"{nm} (used)")
            if np.any(out):
                ax.plot(theta[out], r_hat[out], mk, mfc="w", mec="k", ms=5, ls="none",
                        label=f"{nm} (excluded)")
        if fit_curve is not None:
            ax.plot(*fit_curve, "-", color="C3", lw=1.6, label="best fit")
        if true_curve is not None:
            ax.plot(*true_curve, "--", color="C0", lw=1.4, label="true R")
        ax.axhline(0.0, color="0.5", lw=0.6)

        ymin = ax.get_ylim()[0]
        tz = info.get("theta_z_deg", np.nan)
        if tz is not None and np.isfinite(tz) and tz <= theta_max:
            ax.axvline(tz, color="C2", lw=1.0, ls=":")
            ax.text(tz, ymin, f" θz ({info.get('theta_z_method', '')})", color="C2",
                    va="bottom", ha="left", fontsize=8, rotation=90)
        tc = info.get("theta_c_deg", np.nan)
        tc_note = ""
        if tc is not None and np.isfinite(tc):
            if tc <= theta_max:
                ax.axvline(tc, color="C1", lw=1.0, ls="-.")
                ax.text(tc, ymin, " θc", color="C1", va="bottom", ha="left", fontsize=8, rotation=90)
            else:
                tc_note = f"θc = {tc:.1f}° (out of range)"

        br, rr = info.get("beta_ratio"), info.get("rho_ratio")
        lines = [f"type: {info.get('label', '')}"]
        if br is not None:
            lines.append(f"β2/β1 = {br:.3f}")
            lines.append("ρ2/ρ1 = — (unconstrained)" if info.get("rho_unconstrained")
                         else f"ρ2/ρ1 = {rr:.3f}")
        if tc_note:
            lines.append(tc_note)
        ax.text(0.30, 0.78, "\n".join(lines), transform=ax.transAxes, fontsize=9,
                va="top", ha="left", bbox=dict(fc="w", ec="0.6", alpha=0.9))
        if not info.get("amplitude_preserving", True):
            ax.text(0.5, 1.01, "amplitude_preserving = False: amplitudes not reliable",
                    transform=ax.transAxes, color="r", fontsize=9, ha="center", va="bottom")

        ax.set_xlim(0.0, theta_max)
        ax.set_xlabel("incidence angle [deg]")
        ax.set_ylabel("estimated R (signed)")
        ax.grid(True, alpha=0.4)
        if title:
            ax.set_title(title, pad=20 if not info.get("amplitude_preserving", True) else 6)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 1.0))
        plt.tight_layout()
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="sh_avo_curve",
            figure=fig,
            axes=[ax],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    def fk_image(
        self,
        F2d: np.ndarray,
        f_axis: np.ndarray,
        k_axis: np.ndarray,
        data: np.ndarray,
        dist: np.ndarray,
        *,
        fs: float = 1.0,
        interval: float = 1.0,
        title: str | None = None,
        show: bool,
        save_name: str | None = None,
        fk_mask: np.ndarray | None = None,
        v_range: tuple[float, float] | None = None,
        k_sign: int = -1,
        win_extent: tuple[float, float, float, float] | None = None,
        xlabel: str | None = None,
        **kw,
    ):
        """
        f-k スペクトルと地震波形の 2 パネル図。

        Parameters
        ----------
        F2d, f_axis, k_axis : f-k スペクトル (shape=(n_k, n_f)) と各軸
        data       : 下段に描く seismogram, shape=(n_trace, n_sample)
        dist       : ``data`` の各 trace の x 座標

        Other Parameters
        ----------------
        interval   : trace 間隔 [m]。下段の wiggle 振幅スケーリングと
                     xlim 自動計算に使用 (``seismogram()`` と同じ式)。
        fk_mask    : bool 配列 shape=(n_k, n_f)。振幅算出に採用された f-k ビン。
                     指定すると非採用領域だけを半透明の暗色でオーバーレイする
                     (元の振幅分布はゼロ埋めせず判読可能なまま残す)。
        v_range    : (vmin, vmax) [m/s]。指定すると ``|f| = v * |kappa|`` の
                     速度境界線を点線で描く。
        k_sign     : 速度境界線を描く半平面。負なら ``kappa < 0`` 側。
        win_extent : (x0, x1, t0, t1)。下段に取得ウィンドウの点線矩形を描く。
        xlabel     : 下段の x 軸ラベル (既定は "distance [m]"、
                     ``seismogram()`` と同じ既定値)。

        下段 (Panel 2) は ``seismogram()`` (``_seismogram_impl``) と同一の
        wiggle 描画。``**kw`` 経由で以下を上書きできる (既定値も seismogram
        と同一):
            ``spacing`` (既定 0.8), ``fill`` (既定 True),
            ``ylabel`` (既定 "Time [s]"), ``xmin`` / ``xmax``
            (既定は ``dist`` の min/max ± ``interval/spacing``),
            ``source`` (既定 None、指定時のみ震源ラインを描画。旧名 ``source_x`` も可)。

        Notes
        -----
        追加引数はすべて既定 None であり、未指定時の描画は従来と同一。
        """
        opts = self._default_imshow_kw(kw, cmap="jet")
        fig, axes = plt.subplots(2, 1, figsize=opts.pop("figsize"))

        # Panel 1: f-k スペクトル
        fk_extent = [k_axis[0], k_axis[-1], f_axis[0], f_axis[-1]]
        im0 = axes[0].imshow(
            np.abs(F2d.T),
            extent=fk_extent,
            origin="lower",
            **opts,
        )
        plt.colorbar(im0, ax=axes[0], label="Amplitude")
        axes[0].set_ylabel("frequency (Hz)")
        axes[0].set_xlabel("wavenumber (1/m)")
        if title:
            axes[0].set_title(title)
        axes[0].grid(True)

        # 採用領域はそのまま、非採用領域だけを半透明の暗色で覆う
        if fk_mask is not None:
            adopted = np.asarray(fk_mask, dtype=bool).T  # -> (n_f, n_k)
            shade = np.ma.masked_where(adopted, np.ones(adopted.shape, dtype=float))
            axes[0].imshow(
                shade,
                extent=fk_extent,
                origin="lower",
                aspect=opts["aspect"],
                interpolation=opts["interpolation"],
                cmap=_REJECTED_CMAP,
                vmin=0.0,
                vmax=1.0,
                alpha=_REJECTED_ALPHA,
                zorder=2,
            )
            # 採用半平面の境界 (kappa = 0)。暗色オーバーレイだけでは
            # jet の暗い側で境界が読み取りにくいため明示する。
            axes[0].axvline(
                0.0, linestyle=":", color="w", linewidth=1.0, alpha=0.7, zorder=3
            )

        # 速度境界線 f = v * |kappa| (採用側の半平面のみ、描画範囲内の有限部分)
        if v_range is not None:
            self._draw_fk_velocity_lines(axes[0], v_range, k_sign)

        # Panel 2: 地震波形 (seismogram() / _seismogram_impl と同一の wiggle 描画)
        spacing = kw.pop("spacing", 0.8)
        fill = kw.pop("fill", True)
        ylabel = kw.pop("ylabel", "time [s]")
        source = _renamed_kwarg(
            kw.pop("source", None), kw.pop("source_x", None),
            old="source_x", new="source",
        )

        n_traces = data.shape[0]
        t_sec = (
            np.arange(data.shape[1]) / fs
            if fs > 0
            else np.arange(data.shape[1], dtype=float)
        )
        # win_extent の高さ (data.shape[1] / fs, imshow のピクセル境界規約) と
        # 揃えるため、ylim の下端は最終サンプル時刻ではなくこちらを使う。
        t_max = data.shape[1] / fs if fs > 0 else float(data.shape[1])

        max_x = np.abs(data).max()
        if max_x == 0:
            max_x = 1.0
        space = spacing * max_x
        ratio = interval / space if space != 0 else 1.0

        for i in range(n_traces):
            trace = (data[i] * ratio).astype(np.float32)
            offset = dist[i]
            axes[1].plot(offset + trace, t_sec, color="k", lw=0.8)
            if fill:
                pos_mask = trace > 0
                axes[1].fill_betweenx(
                    t_sec,
                    offset,
                    offset + trace,
                    where=pos_mask,
                    facecolor="k",
                    alpha=0.8,
                )

        if source is not None:
            axes[1].axvline(
                x=source, color="red", linestyle="--", lw=0.8, label="source line"
            )

        merge = interval * 1.0 / spacing
        axes[1].set_ylim(t_max, 0.0)
        xmin = kw.pop("xmin", float(np.min(dist)) - merge)
        xmax = kw.pop("xmax", float(np.max(dist)) + merge)
        axes[1].set_xlim(xmin, xmax)
        axes[1].set_xlabel(xlabel if xlabel is not None else "distance [m]")
        axes[1].set_ylabel(ylabel)
        axes[1].grid(True)

        # 実際に振幅を取得した時空間ウィンドウ (データ座標指定なので軸反転に強い)
        if win_extent is not None:
            x0, x1, t0, t1 = (float(v) for v in win_extent)
            axes[1].add_patch(
                Rectangle(
                    (min(x0, x1), min(t0, t1)),
                    abs(x1 - x0),
                    abs(t1 - t0),
                    fill=False,
                    linestyle=":",
                    linewidth=1.8,
                    edgecolor="lime",
                    zorder=3,
                    label="backscatter window",
                )
            )
            axes[1].legend(loc="upper right", fontsize=8, framealpha=0.6)

        plt.tight_layout()
        self._finalize(fig, save_name, show, close=kw.get("close", True))

    @staticmethod
    def _draw_fk_velocity_lines(ax, v_range, k_sign=-1):
        """
        f-k 図に ``|f| = v * |kappa|`` の速度境界線を点線で描く。

        ``kappa = 0`` 近傍で ``f/kappa`` は発散するため、線は現在の軸範囲内に
        入る有限部分だけを描画する。``v = 0`` や ``v = inf`` の縮退線は描かない。
        軸範囲は描画後に元へ戻す (``plot`` による autoscale 拡張を防ぐ)。
        """
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()

        k_lo, k_hi = min(xlim), max(xlim)
        f_lo, f_hi = min(ylim), max(ylim)

        if k_sign >= 0:
            k_line = np.linspace(max(0.0, k_lo), k_hi, 512)
        else:
            k_line = np.linspace(k_lo, min(0.0, k_hi), 512)

        drawn = False
        styles = (("vmin", v_range[0], "w"), ("vmax", v_range[1], "#39ff14"))
        for name, v, color in styles:
            v = float(v)
            if not np.isfinite(v) or v <= 0.0 or k_line.size == 0:
                continue
            f_line = v * np.abs(k_line)
            inside = (f_line >= f_lo) & (f_line <= f_hi)
            if not inside.any():
                continue
            ax.plot(
                k_line[inside],
                f_line[inside],
                linestyle=":",
                color=color,
                linewidth=1.4,
                zorder=3,
                label=f"{name} = {v:g} m/s",
            )
            # drawn = True

        # if drawn:
        #     ax.legend(loc="upper left", fontsize=8, framealpha=0.6)

        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

    def attenuation_energy(
        self,
        distance: np.ndarray,
        energy: np.ndarray,
        noise_mean: float,
        *,
        show: bool,
        save_name: str | None = None,
        **kw,
    ) -> None:
        """全周波数帯エネルギー減衰の散布図 (log-log)"""
        if not show and not save_name:
            return
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(distance, energy, label="attenuation")
        ax.plot(
            distance,
            np.ones_like(energy) * noise_mean,
            label="noise_level",
            color="red",
            linestyle="--",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True)
        ax.set_xlabel("distance from source [m]")
        ax.set_ylabel("attenuation")
        ax.set_title("attenuation S[hc]^2")
        ax.legend()

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="attenuation_energy",
            figure=fig,
            axes=[ax],
            artists=[ax.collections[0], ax.lines[0]],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))

    def attenuation_freq(
        self,
        distance: np.ndarray,
        attenuation: np.ndarray,
        noise_mean: float,
        freq: float,
        *,
        show: bool,
        save_name: str | None = None,
        **kw,
    ) -> None:
        """周波数ごとの減衰散布図 (log-log)"""
        if not show and not save_name:
            return
        freq_t = str(np.round(freq, 3)).replace(".", "_")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(distance, attenuation, label="attenuation")
        ax.plot(
            distance,
            np.ones_like(attenuation) * noise_mean,
            label="noise_level",
            color="red",
            linestyle="--",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("distance from source [m]")
        ax.set_ylabel("attenuation")
        ax.grid(True)
        ax.set_title(f"attenuation analysis at {freq_t}Hz")
        ax.legend()

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="attenuation_freq",
            figure=fig,
            axes=[ax],
            artists=[ax.collections[0], ax.lines[0]],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))

    def attenuation_fit(
        self,
        distance_ax: np.ndarray,
        geo_att: np.ndarray,
        a: float,
        target_freq: float,
        *,
        velocity: float | None = None,
        dB: bool = False,
        show: bool,
        save_name: str | None = None,
        **kw,
    ) -> None:
        """幾何減衰補正済み振幅と近似直線のプロット"""
        if not show and not save_name:
            return
        fig, ax_plot = plt.subplots(figsize=(4, 5))
        ax_plot.plot(
            distance_ax,
            geo_att,
            "o",
            [0, distance_ax.max()],
            [0, a * distance_ax.max()],
            "--",
        )
        title = f"freq={round(target_freq, 1)}Hz damp ratio α:{round(a, 3)}[1/m]"
        ax_plot.set_title(title)
        ax_plot.set_xlabel(
            "wave number" if velocity is not None else "distance from source[m]"
        )
        ax_plot.set_ylabel("amp ratio (dB)" if dB else "amp ratio (log)")
        ax_plot.set_yscale("log")
        ax_plot.grid(True)
        ax_plot.legend(["attenuation", "fitting line"])
        if dB:
            ax_plot.set_title(title + " [dB]")

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="attenuation_fit",
            figure=fig,
            axes=[ax_plot],
            artists=list(ax_plot.lines[:2]),
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))

    def bandpass_response(
        self,
        w: np.ndarray,
        h: np.ndarray,
        fpass: np.ndarray,
        fstop: np.ndarray,
        *,
        show: bool = True,
        save_name: str | None = None,
        **kw,
    ) -> None:
        """Butterworth バンドパスフィルタの周波数応答を表示する。"""
        if not show and not save_name:
            return
        fig, ax1 = plt.subplots(sharex=True)
        ax1.set_title("Digital filter frequency response")
        ax1.plot(w, 20 * np.log10(np.abs(h)), "b")
        ax1.set_ylabel("Amplitude [dB]", color="b")
        ax1.set_xlabel("Frequency [Hz]")
        ax2 = ax1.twinx()
        ax2.plot(w, np.angle(h) / 2 * np.pi * 360, "r")
        ax2.set_ylabel("Angles (degree)", color="r")
        ax2.grid()
        ax2.axis("tight")
        fmax = max(fstop) * 10
        fmin = min(fstop) * 0.1
        ax1.set_xlim([fmin, fmax])
        ax2.set_xlim([fmin, fmax])
        ax1.set_xscale("log")
        ax2.set_xscale("log")
        ax1.set_ylim([-100, 10])
        ax2.set_ylim([-360, 360])
        ax1.axvspan(fpass[0], fpass[1], color="orange", alpha=0.5)
        ax1.axvspan(fmin, fstop[0], color="purple", alpha=0.5)
        ax1.axvspan(fstop[1], fmax, color="purple", alpha=0.5)

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="bandpass_response",
            figure=fig,
            axes=[ax1, ax2],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))

    def _reflection_image_impl(
        self,
        stack_horiz: np.ndarray,
        cmp_pos: np.ndarray,
        elev_axis: np.ndarray,
        targets_sorted: np.ndarray,
        *,
        plot_x_as_distance: bool = True,
        title: str = "",
        colorbar: bool = True,
        num_ticks: int = 8,
        dense_x: np.ndarray | None = None,
        hm_dense: np.ndarray | None = None,
        xmin: float | None = None,
        xmax: float | None = None,
        ymin: float | None = None,
        ymax: float | None = None,
        show: bool,
        save_name: str | None = None,
        **kw,
    ):
        """反射断面の imshow プロット"""
        x_range = targets_sorted if plot_x_as_distance else cmp_pos

        opts = self._default_imshow_kw(kw, cmap="gray")
        fig, ax = plt.subplots(figsize=opts.pop("figsize"))
        vmax = (
            np.nanmax(np.abs(stack_horiz)) * 0.6
            if np.any(~np.isnan(stack_horiz))
            else 1.0
        )
        im = ax.imshow(
            stack_horiz.T,
            extent=[x_range.min(), x_range.max(), elev_axis.min(), elev_axis.max()],
            vmin=-vmax,
            vmax=vmax,
            **opts,
        )
        ax.invert_yaxis()

        ax.set_xlabel(
            kw.get(
                "xlabel", "distance [m]" if plot_x_as_distance else "CMP position"
            )
        )
        _xmin = x_range.min() if xmin is None else xmin
        _xmax = x_range.max() if xmax is None else xmax
        xticks = np.linspace(_xmin, _xmax, num_ticks)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{x:.1f}" for x in xticks])

        ax.set_ylabel(kw.get("ylabel", "Elevation [m]"))
        # ymin/ymax が両方指定されたときは、その範囲を目盛り計算の基準にする
        if ymin is not None and ymax is not None:
            y_lo, y_hi = min(ymin, ymax), max(ymin, ymax)
        else:
            y_lo, y_hi = elev_axis.min(), elev_axis.max()
        y_area = y_hi - y_lo
        base = (
            0.0005 if y_area < 0.01
            else 0.005
            if y_area < 0.1
            else 0.05 
            if y_area < 1
            else 1.0
            if y_area < 10
            else 2.0
            if y_area < 30
            else 5.0
            if y_area < 100
            else 10.0
        )
        y_min = np.floor(y_lo / base) * base
        y_max = np.ceil(y_hi / base) * base
        yticks = np.arange(y_min, y_max + base, base)
        ax.set_ylim([y_min, y_max])
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{y:.1f}" for y in yticks])

        if title:
            ax.set_title(title)
        cb = None
        if colorbar:
            cb = fig.colorbar(im, ax=ax, label="Amplitude")
        if dense_x is not None and hm_dense is not None:
            ax.plot(dense_x, hm_dense, "r-", lw=1.0, label="Surface")

        if ymin is not None and ymax is not None:
            ax.set_ylim([ymin, ymax])
        if xmin is not None and xmax is not None:
            ax.set_xlim([xmin, xmax])

        plt.tight_layout()
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="reflection_image",
            figure=fig,
            axes=[ax],
            artists=[im],
            colorbars=[cb] if cb is not None else [],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return fig, ax, im

    # ---------------GrounpProcesser---------------------
    def _cmp_impl(
        self,
        show,
        fs,
        data,
        off,
        target_cmp,
        t,
        *,
        save_name: str | None = None,
        color: str = "black",
        plot_mode: str = "fill",
        **kw,
    ) -> None:
        """
        Plot CMP gather as a single wiggle plot:
        x = offset [m], y = time [s].
        plot_mode: 'fill', 'plot', or 'scatter'

        save_name は呼び出し元 (mixin_wrapper.cmp_image) で
        target ごとのサフィックス付与済みのフルパスとして渡される。
        """
        if "mode" in kw:
            plot_mode = kw.pop("mode")

        n_tr, n_samp = data.shape

        # 時間範囲に合わせてトレースを切り出し
        t_from_step = int(max(0.0, min(t)) * fs)
        t_to_step = min(int(max(t) * fs), n_samp)
        t_axis = np.arange(t_from_step, t_to_step) / fs

        # 振幅スケーリング
        max_x = np.abs(data[:, t_from_step:t_to_step]).max()
        if max_x == 0:
            max_x = 1.0

        # spacing: オフセット間隔（適宜チューニング）
        # interval: 各トレースの「横幅」をどの程度にするかのスケール
        spacing_array = np.asarray(off, dtype=float)
        # spacing = np.median(np.diff(np.sort(spacing_array)))  # 必要ならこう推定
        spacing = 0.8
        interval = spacing  # シンプルに同じにしておく
        space = spacing * max_x
        ratio = interval / space if space != 0 else 1.0

        fig, ax = plt.subplots(figsize=(10, 8))

        for i in range(n_tr):
            trace = (data[i, t_from_step:t_to_step] * ratio).astype(np.float32)
            offset = float(spacing_array[i])

            if plot_mode == "plot":
                # x = offset + trace, y = t_axis
                ax.plot(offset + trace, t_axis, color=color, lw=0.8)

            elif plot_mode == "fill":
                ax.plot(offset + trace, t_axis, color=color, lw=0.8)
                pos_mask = trace > 0
                ax.fill_betweenx(
                    t_axis,
                    offset,
                    offset + trace,
                    where=pos_mask,
                    facecolor=color,
                    alpha=0.8,
                )

            elif plot_mode == "scatter":
                ax.scatter(offset + trace, t_axis, color=color, s=2.0)
            else:
                raise ValueError("Invalid plot_mode. select plot, fill or scatter.")

        ax.set_xlabel("Offset (m)")
        ax.set_ylabel("Time (s)")
        ax.invert_yaxis()  # seismic っぽく上を浅くしたい場合
        ax.set_title(f"CMP target={target_cmp:.4f}")

        # 余白調整
        fig.tight_layout()

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="cmp",
            figure=fig,
            axes=[ax],
            artists=ax.lines[:3],
        )
        self._finalize(fig, save_name, kw.get("show", show), close=kw.get("close", True))
        return _result

    def fk_image_impl(
        self,
        axis,
        res,
        kxmin,
        kxmax,
        fmin,
        fmax,
        analysis,
        name,
        show,
        save_name,
        **kw,
    ):

        opts = self._default_imshow_kw(kw, cmap="jet")
        extent = [kxmin, kxmax, fmin, fmax]

        fig = plt.figure(figsize=opts.pop("figsize"))
        amp = np.abs(res)
        plt.imshow(amp, extent=extent, **opts)
        plt.ylabel("Frequency [Hz]")
        plt.xlabel("Wavenumber [1/m]")
        plt.xlim(kxmin, kxmax)
        plt.ylim(fmin, fmax)
        plt.colorbar()
        plt.tight_layout()
        
        title = kw.get('title', None)
        if title is None:
            plt.title(f"f-k imaging {name} {axis} {analysis}")
        else:
            plt.title(title)
        plt.subplots_adjust(
            left=0.103, right=1.0, bottom=0.084, top=0.95, hspace=0.02, wspace=0.02
        )

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="fk_image",
            figure=fig,
            axes=fig.axes,
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    def cmp_old(
        self,
        show,
        fs,
        data,
        off,
        target_cmp,
        time_range,
        *,
        save_name: str | None = None,
        color: str = "black",
        mode: str = "fill",
        **kw,
    ) -> None:
        """
        Helper to plot one CMP gather.
        mode: 'fill', 'plot', or 'scatter'"""

        n_tr, n_samp = data.shape

        # time_rangeに合わせて整形
        t_from_step = int(max(0, min(time_range)) * fs)
        t_to_step = min(int(max(time_range) * fs), n_samp)
        t_axis = np.arange(t_from_step, t_to_step, 1) / fs

        fig, axes = plt.subplots(1, n_tr, figsize=(10, 8), sharey=True)
        for i, ax in enumerate(np.atleast_1d(axes)):
            datus = data[i, t_from_step:t_to_step]
            if mode == "fill":
                ax.fill_betweenx(t_axis, 0, datus, color=color)
            elif mode == "plot":
                ax.plot(datus, t_axis, color=color)
            elif mode == "scatter":
                ax.scatter(datus, t_axis, color=color)
            else:
                raise ValueError("Invalid plot_mode. select plot, fill or scatter.")
            ax.set_title(f"d={off[i]:.2f}m", fontsize="x-small")
        plt.subplots_adjust(
            left=0.08, right=0.98, bottom=0.15, top=0.92, hspace=0.023, wspace=0
        )

        self._finalize(fig, save_name, kw.get("show", show), close=kw.get("close", True))

    def _fft_transfunc_image_impl(
        self,
        freq: np.ndarray,
        transfunc: np.ndarray,
        *,
        show: bool,
        save_name: str | None = None,
        title: str | None = None,
        color: str = "blue",
        xscale: str = "log",
        xlabel: str = "Frequency [Hz]",
        ylabel: str = "Transfunc",
        **kw,
    ) -> None:
        figsize = kw.get("figsize", (8, 4))
        fig, ax = plt.subplots(figsize=figsize)

        y = transfunc
        if np.iscomplexobj(y):
            mode = kw.get("complex_mode", "abs")
            if mode == "real":
                y = np.real(y)
            elif mode == "imag":
                y = np.imag(y)
            elif mode == "phase":
                y = np.angle(y)
            else:
                y = np.abs(y)

        ax.plot(freq, y, color=color)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(True)

        if xscale == "log":
            ax.set_xscale("log")
        if kw.get("xlim") is not None:
            ax.set_xlim(kw["xlim"])
        if kw.get("ylim") is not None:
            ax.set_ylim(kw["ylim"])
        if title is not None:
            ax.set_title(title)

        plt.tight_layout()
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="fft_transfunc_image",
            figure=fig,
            axes=[ax],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))

    def _fft1d_image_impl(
        self,
        t: np.ndarray,
        signal: np.ndarray,
        freq: np.ndarray,
        spec: np.ndarray,
        *,
        show: bool,
        save_name: str | None = None,
        title: str | None = None,
        xscale: str = "log",
        time_xlabel: str = "Time [s]",
        time_ylabel: str = "Signal",
        freq_xlabel: str = "Frequency [Hz]",
        freq_ylabel: str = "Amplitude",
        **kw,
    ) -> None:
        figsize = kw.get("figsize", (10, 8))
        color = kw.get("color", "blue")

        fig = plt.figure(figsize=figsize)
        ax1 = fig.add_subplot(211)
        ax2 = fig.add_subplot(212)

        if title is not None:
            fig.suptitle(title)

        ax1.plot(t, signal, color=color)
        ax1.set_xlabel(time_xlabel)
        ax1.set_ylabel(time_ylabel)
        ax1.grid(True)

        ax2.plot(freq, spec, color=color)
        ax2.set_xlabel(freq_xlabel)
        ax2.set_ylabel(freq_ylabel)
        ax2.grid(True)
        if xscale == "log":
            ax2.set_xscale("log")

        if "t_xlim" in kw:
            ax1.set_xlim(kw["t_xlim"])
        if "f_xlim" in kw:
            ax2.set_xlim(kw["f_xlim"])
        if "f_ylim" in kw:
            ax2.set_ylim(kw["f_ylim"])

        plt.tight_layout()
        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="fft1d_image",
            figure=fig,
            axes=[ax1, ax2],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))

    def _traveltime_tomo_impl(
        self,
        initial_velocity,
        final_velocity,
        rms,
        seis_data,
        dt,
        synthetic_tt,
        picks,
        grid_nx,
        grid_nz,
        grid_dx,
        grid_dz,
        *,
        show,
        save_name,
        velocity_xlabel,
        velocity_ylabel,
        rms_xlabel,
        rms_ylabel,
        seis_xlabel,
        seis_ylabel,
        **kw,
    ):
        """走時トモグラフィ結果の 2x2 描画 (初期速度 / 最終速度 / RMS 履歴 / セイモグラム)."""
        figsize = kw.get("figsize", (12, 9))
        cmap_velocity = kw.get("cmap", "viridis")
        cmap_seis = kw.get("seis_cmap", "gray_r")
        init_title = kw.get("init_title", "initial velocity model [m/s]")
        final_title = kw.get("final_title", "final velocity model [m/s]")
        rms_title = kw.get("rms_title", "RMS misfit history")
        seis_title = kw.get("seis_title", "seismogram and synthetic first-break times")
        suptitle = kw.get("suptitle", "traveltime tomography")

        extent_x = [0, grid_nx * grid_dx]
        _elev_info = kw.get("elevation_correction_info", None)
        _z_dist = kw.get("z_distance", None)
        if _elev_info is not None:
            # case 1: elevation_correction existing path (unchanged)
            _datum = float(_elev_info["datum"])
            extent_z = [_datum - grid_nz * grid_dz, _datum]  # absolute elevation [m]
        elif _z_dist is not None:
            # case 2: topography overlay — use z_distance.max() as datum
            _datum = float(_z_dist.max())
            extent_z = [_datum - grid_nz * grid_dz, _datum]  # absolute elevation [m]
        else:
            # case 3: depth display (existing behavior)
            _datum = None
            extent_z = [grid_nz * grid_dz, 0]

        # --- NaN mask for above-surface cells (topography overlay only) ---
        if _z_dist is not None:
            _dist     = kw.get("distance")
            _source = kw.get("source_x")
            _grid_x0  = float(kw.get("grid_x0", 0.0))

            row_z    = _datum - (np.arange(grid_nz) + 0.5) * grid_dz   # (nz,)
            col_dist = _grid_x0 + (np.arange(grid_nx) + 0.5) * grid_dx  # (nx,)
            # K7-a: 震源マーカー (src_z_plot) と同じ規則でそろえる ——
            # 片方だけクランプだと、受振器列外の震源が masked 領域の
            # 外に浮いて見える。
            surf_z   = interp_extrap_array(col_dist, _dist, _z_dist)               # (nx,)
            above    = row_z[:, np.newaxis] > surf_z[np.newaxis, :]      # (nz, nx)

            init_vel_masked  = initial_velocity.astype(float).copy()
            final_vel_masked = final_velocity.astype(float).copy()
            init_vel_masked[above]  = np.nan
            final_vel_masked[above] = np.nan

            cmap_masked = plt.get_cmap(cmap_velocity).copy()
            cmap_masked.set_bad(alpha=0.0)
            _cmap_vel = cmap_masked
        else:
            _dist = _source = _grid_x0 = None
            init_vel_masked  = initial_velocity
            final_vel_masked = final_velocity
            _cmap_vel = cmap_velocity

        fig, axes = plt.subplots(2, 2, figsize=figsize)

        # --- initial velocity model ---
        ax_init = axes[0, 0]
        im_init = ax_init.imshow(
            init_vel_masked,
            aspect="auto",
            extent=[extent_x[0], extent_x[1], extent_z[0], extent_z[1]],
            cmap=_cmap_vel,
        )
        ax_init.set_xlabel(velocity_xlabel)
        ax_init.set_ylabel(velocity_ylabel)
        ax_init.set_title(init_title)
        fig.colorbar(im_init, ax=ax_init)

        # --- final velocity model ---
        ax_final = axes[0, 1]
        im_final = ax_final.imshow(
            final_vel_masked,
            aspect="auto",
            extent=[extent_x[0], extent_x[1], extent_z[0], extent_z[1]],
            cmap=_cmap_vel,
        )
        ax_final.set_xlabel(velocity_xlabel)
        ax_final.set_ylabel(velocity_ylabel)
        ax_final.set_title(final_title)
        fig.colorbar(im_final, ax=ax_final)

        # --- ray paths overlay (velocity panels only; zorder=3 < topo line/markers) ---
        # Slice A 座標系: x は grid 内部座標(左端0起点)[m]、z は depth(表面0,下正)[m]
        # _datum が None(case 3: depth 表示)なら z_plot = z_ray、
        # _datum が float(case 1/2: 絶対標高表示)なら z_plot = _datum - z_ray。
        _ray_paths = kw.get("ray_paths")
        if _ray_paths is not None:
            _ray_label = kw.get("ray_line_label", "ray paths")
            for ax in (ax_init, ax_final):
                _drawn = False
                for ray in _ray_paths:
                    if ray.size == 0:
                        continue
                    x_plot = ray[:, 0]
                    z_plot = (_datum - ray[:, 1]) if _datum is not None else ray[:, 1]
                    ax.plot(
                        x_plot, z_plot,
                        color=_RAY_LINE_COLOR,
                        linewidth=_RAY_LINE_WIDTH,
                        alpha=_RAY_LINE_ALPHA,
                        zorder=_RAY_LINE_ZORDER,
                        label=_ray_label if not _drawn else "_nolegend_",
                    )
                    _drawn = True

        # --- topography overlay (velocity panels only) ---
        if _z_dist is not None:
            # _dist / _source / _grid_x0 already resolved in NaN mask block above

            dist_plot  = _dist - _grid_x0
            src_x_plot = float(_source) - _grid_x0
            # K7-a: 受振器列外は端勾配で外挿する (00_vocabulary.md §3.2)。
            src_z_plot = interp_extrap(float(_source), _dist, _z_dist)

            x_dense = np.linspace(_dist.min(), _dist.max(), 300)
            z_dense = np.interp(x_dense, _dist, _z_dist)
            x_dense_plot = x_dense - _grid_x0

            surface_line_label  = kw.get("surface_line_label",  "ground surface")
            sensor_marker_label = kw.get("sensor_marker_label", "receivers")
            source_marker_label = kw.get("source_marker_label", "source")

            for ax in (ax_init, ax_final):
                ax.plot(
                    x_dense_plot, z_dense,
                    color=_TOPO_LINE_COLOR, linewidth=_TOPO_LINE_WIDTH,
                    linestyle="-", label=surface_line_label, zorder=5,
                )
                ax.scatter(
                    dist_plot, _z_dist,
                    marker="v", s=_TOPO_RECEIVER_SIZE, color=_TOPO_RECEIVER_COLOR,
                    zorder=6, label=sensor_marker_label,
                )
                ax.scatter(
                    src_x_plot, src_z_plot,
                    marker="*", s=_TOPO_SOURCE_SIZE, color=_TOPO_SOURCE_COLOR,
                    zorder=7, label=source_marker_label,
                )
                ax.legend(fontsize=7, loc="lower right")

        # --- RMS misfit history ---
        ax_rms = axes[1, 0]
        if len(rms) > 0:
            ax_rms.plot(range(len(rms)), rms, "o-", linewidth=1.5, markersize=4)
        ax_rms.set_xlabel(rms_xlabel)
        ax_rms.set_ylabel(rms_ylabel)
        ax_rms.set_title(rms_title)
        ax_rms.grid(True, linestyle="--", alpha=0.6)

        # --- seismogram + synthetic/picked traveltimes ---
        ax_seis = axes[1, 1]
        n_traces, n_samples = seis_data.shape
        t_max = n_samples * dt

        ax_seis.imshow(
            seis_data.T,
            aspect="auto",
            extent=[0, n_traces, t_max, 0.0],
            cmap=cmap_seis,
            vmin=np.percentile(seis_data, 2),
            vmax=np.percentile(seis_data, 98),
        )

        if synthetic_tt is not None:
            for itrace in range(len(synthetic_tt)):
                t = synthetic_tt[itrace]
                if np.isfinite(t) and t > 0:
                    ax_seis.plot(itrace + 0.5, t, "r.", markersize=3)

        if picks is not None:
            for itrace in range(len(picks)):
                t = picks[itrace]
                if np.isfinite(t) and t > 0:
                    ax_seis.plot(itrace + 0.5, t, "b.", markersize=2)

        ax_seis.set_xlabel(seis_xlabel)
        ax_seis.set_ylabel(seis_ylabel)
        ax_seis.set_title(seis_title)
        ax_seis.legend(
            handles=[
                plt.Line2D([0], [0], marker="o", color="red", linestyle="None", label="Synthetic travel times", markersize=5),
                plt.Line2D([0], [0], marker="o", color="blue", linestyle="None", label="Picked travel times", markersize=5),
            ],
            loc="upper right",
            fontsize=8,
        )

        fig.suptitle(suptitle, fontsize=14)
        plt.tight_layout()

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="traveltime_tomo",
            figure=fig,
            axes=[ax_init, ax_final, ax_rms, ax_seis],
        )
        self._finalize(fig, save_name, show, close=kw.get("close", True))
        return _result

    def _rayleigh_dispersion_fit_image_impl(
        self,
        res,
        f_mesh,
        c_mesh,
        qc_result,
        theory_c,
        theory_f,
        *,
        target,
        show,
        save_name,
        **kwargs,
    ):
        """per-CMP 分散エネルギーマップ + 観測ピーク + 理論曲線の重畳描画."""
        figsize = kwargs.get("figsize", (8, 5))
        cmap = kwargs.get("cmap", "jet")

        fig, ax = plt.subplots(1, 1, figsize=figsize)

        f_arr = np.asarray(f_mesh, dtype=float)
        c_arr = np.asarray(c_mesh, dtype=float)
        f_vec = f_arr[:, 0] if f_arr.ndim == 2 else f_arr.ravel()
        c_vec = c_arr[0, :] if c_arr.ndim == 2 else c_arr.ravel()
        n_f = f_vec.size
        n_c = c_vec.size

        res_arr = np.asarray(res, dtype=float)
        res_max = float(res_arr.max()) if res_arr.size else 0.0
        res_norm = res_arr / res_max if res_max > 0 else res_arr

        if res_norm.shape == (n_f, n_c):
            grid = res_norm.T
        elif res_norm.shape == (n_c, n_f):
            grid = res_norm
        else:
            grid = res_norm

        im = ax.pcolormesh(
            f_vec,
            c_vec,
            grid,
            cmap=cmap,
            shading="auto",
            vmin=0,
            vmax=1 if res_max > 0 else None,
        )
        cb = fig.colorbar(im, ax=ax, label="Normalized energy")

        has_overlay = False
        if qc_result is not None:
            picked = getattr(qc_result, "picked", None)
            if picked is not None:
                f_valid = np.asarray(picked.f, dtype=float)
                c_valid = np.asarray(picked.c, dtype=float)
                fin_mask = np.isfinite(f_valid) & np.isfinite(c_valid)
                if np.any(fin_mask):
                    ax.scatter(
                        f_valid[fin_mask],
                        c_valid[fin_mask],
                        marker="o",
                        s=20,
                        color="white",
                        edgecolor="black",
                        linewidths=0.4,
                        label="Observed picks",
                        zorder=5,
                    )
                    has_overlay = True

        if theory_c is not None and theory_f is not None:
            tf = np.asarray(theory_f, dtype=float)
            tc = np.asarray(theory_c, dtype=float)
            fin = np.isfinite(tf) & np.isfinite(tc)
            if np.any(fin):
                ax.plot(
                    tf[fin],
                    tc[fin],
                    "w--",
                    lw=1.5,
                    label="Theoretical (mode 0)",
                    zorder=6,
                )
                has_overlay = True

        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Phase velocity (m/s)")
        if target is not None:
            ax.set_title(f"CMP: {target}")
        else:
            ax.set_title("Dispersion fit")

        if has_overlay:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.7)

        plt.tight_layout()

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="rayleigh_dispersion_fit_image",
            figure=fig,
            axes=[ax],
            artists=[im],
            colorbars=[cb],
        )
        self._finalize(fig, save_name, show, close=kwargs.get("close", True))
        return _result

    def _vs_section_impl(
        self,
        section,
        *,
        show,
        save_name,
        **kwargs,
    ):
        """Pseudo-2D Vs section の pcolormesh 描画."""
        figsize = kwargs.get("figsize", (10, 4))
        cmap_name = kwargs.get("cmap", "jet_r")

        fig, ax = plt.subplots(1, 1, figsize=figsize)

        vsgrid = np.asarray(section.vsgrid, dtype=float).copy()
        vsgrid[vsgrid == 0] = np.nan

        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color="white", alpha=0.0)

        im = ax.pcolormesh(
            section.cmpx,
            section.depthz,
            vsgrid,
            cmap=cmap,
            shading="auto",
        )
        ax.invert_yaxis()
        ax.set_xlabel("CMP position (m)")
        ax.set_ylabel("Depth (m)")
        ax.set_title("Pseudo-2D Vs Section")
        cb = fig.colorbar(im, ax=ax, label="Vs (m/s)")

        confidence_grid = getattr(section, "confidence_grid", None)
        if confidence_grid is not None:
            mask = np.asarray(confidence_grid, dtype=float) < 0.1
            ax.pcolormesh(
                section.cmpx,
                section.depthz,
                np.where(mask, 1.0, np.nan),
                cmap="Greys",
                alpha=0.5,
                shading="auto",
            )

        plt.tight_layout()

        _result = MatplotlibBackendResult(
            backend_name="matplotlib",
            plot_type="vs_section",
            figure=fig,
            axes=[ax],
            artists=[im],
            colorbars=[cb],
        )
        self._finalize(fig, save_name, show, close=kwargs.get("close", True))
        return _result

    def _finalize(self, fig, save_name, show, *, close: bool = True):
        if save_name:
            fp = Path(save_name)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(fp, dpi=self.dpi, bbox_inches="tight")
        if show:
            plt.show()
        if close:
            plt.close(fig)

    # --- Rayleigh dispersion manual picking GUI (interactive) ---
    def _dispersion_manual_pick_impl(
        self,
        res,
        f_mesh,
        c_mesh,
        initial_f,
        initial_c,
        *,
        data_index=None,
        n_data=None,
        tgt=None,
        min_valid_points: int = 8,
        **kw,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rayleigh 波分散曲線の手動ピッキング GUI。

        分散エネルギー像 (x=frequency, y=phase-velocity) を ``imshow`` で
        背景表示し、その上に ``initial_f`` / ``initial_c`` を黄色破線 +
        黄色 ● で描く。ユーザーは左クリックで最近傍グリッド点へスナップした
        ピック点を追加/移動し、右クリックで最近傍点を削除する。

        ``go`` 押下で GUI を閉じ、(f_sorted, c_sorted) を返す。
        ``go`` の有効化条件は ``n_points >= 2``。``min_valid_points`` 未満でも
        ``go`` 自体は有効だが、status 行に warning を表示する
        (downstream は 2 点で形式上成立するため cleanup 自由度を妨げない)。

        ``Undo`` は直前の編集を取り消し、``Clear all`` は全消去、``Cancel`` は
        ``ValueError`` を送出する。

        ``c_min_valid`` / ``c_max_valid`` (``f_mesh`` 整列、既定 ``None``) が
        与えられた場合、Nyquist 帯 (空間波数有効域) の境界を破線で描き、帯外を
        淡くシェードする。さらに現在のアンカーから区分線形補間 + 端 2 点による
        線形補外で作った曲線をプレビュー表示し、帯外に出た区間は描画しない
        (= 後段で ``NaN`` として捨てられる区間を画面上で示す)。
        ``None`` の場合、帯に関する描画は一切行われず従来と同一の見た目になる。

        非対話的 matplotlib backend (agg 等) では GUI を起動できないため
        ``RuntimeError`` を送出する。

        Returns
        -------
        (f, c) : tuple of ndarray
            編集後の分散曲線。周波数昇順 sort + 重複除去 + f>0/c>0 guard 済み。
            ``Cancel`` 押下時は ``ValueError`` を送出する。
        """
        import matplotlib
        from matplotlib.widgets import Button

        # 補間ロジックは plotter 層の純関数を再利用する (backend 非依存)
        from src.plotters.manual_pick_plotter import piecewise_linear_extrapolate

        # 非対話的 backend 弾き (既存 _manual_pick_impl と同一判定)
        _non_interactive = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
        try:
            from matplotlib.backends import BackendFilter, backend_registry

            _non_interactive = {
                b.lower()
                for b in backend_registry.list_builtin(BackendFilter.NON_INTERACTIVE)
            }
        except Exception:  # pragma: no cover
            pass
        if matplotlib.get_backend().lower() in _non_interactive:
            raise RuntimeError(
                "Rayleigh manual picking GUI requires an interactive "
                f"matplotlib backend (current: {matplotlib.get_backend()}). "
                "Use an interactive backend (e.g. QtAgg)."
            )

        res_arr = np.asarray(res, dtype=float)
        f_arr = np.asarray(f_mesh, dtype=float).ravel()
        c_arr = np.asarray(c_mesh, dtype=float).ravel()
        if res_arr.ndim != 2:
            raise ValueError(f"res must be 2D, got shape {res_arr.shape}")
        if f_arr.ndim != 1 or c_arr.ndim != 1:
            raise ValueError("f_mesh and c_mesh must be 1D")

        # extent: imshow は (left, right, bottom, top)。origin="lower" で下方向に c 増加
        f0, f1 = float(f_arr[0]), float(f_arr[-1])
        c0, c1 = float(c_arr[0]), float(c_arr[-1])

        # 初期点の正規化 (sort + dedup + f>0/c>0 guard)
        init_f = np.asarray(initial_f, dtype=float).ravel()
        init_c = np.asarray(initial_c, dtype=float).ravel()
        ok = np.isfinite(init_f) & np.isfinite(init_c) & (init_f > 0) & (init_c > 0)
        init_f = init_f[ok]
        init_c = init_c[ok]
        if init_f.size >= 2:
            order = np.argsort(init_f)
            init_f = init_f[order]
            init_c = init_c[order]
            uniq = np.diff(init_f, prepend=-np.inf) > 0
            init_f = init_f[uniq]
            init_c = init_c[uniq]

        # ピック点 (編集可能)。初期曲線を copy して保持。
        points_f: list[float] = list(init_f)
        points_c: list[float] = list(init_c)
        # undo 用履歴 stack (deep-copy snapshots)
        history: list[tuple[list[float], list[float]]] = []
        state = {"cancelled": False}

        figsize = kw.get("figsize", (10.0, 7.0))
        fig = plt.figure(figsize=figsize)
        ax_img = fig.add_axes([0.09, 0.16, 0.86, 0.74])

        opts = self._default_imshow_kw(kw, cmap="seismic")
        opts.pop("figsize", None)
        ax_img.imshow(
            res_arr.T,
            extent=(f0, f1, c0, c1),
            origin="lower",
            **opts,
        )
        ax_img.set_xlabel("Frequency (Hz)")
        ax_img.set_ylabel("Phase velocity (m/s)")

        # --- Nyquist 帯 (空間波数有効域) の境界と帯外シェード ---
        # f_mesh 整列の配列のみ受け付ける。None / shape 不一致なら描画しない。
        def _as_band(arr):
            if arr is None:
                return None
            band = np.asarray(arr, dtype=float).ravel()
            return band if band.shape == f_arr.shape else None

        band_lo = _as_band(kw.get("c_min_valid"))
        band_hi = _as_band(kw.get("c_max_valid"))
        has_band = band_lo is not None or band_hi is not None

        if has_band:
            band_color = kw.get("band_color", "cyan")
            band_ls = kw.get("band_linestyle", "--")
            band_lw = kw.get("band_line_width", 1.0)
            shade_color = kw.get("band_shade_color", "black")
            shade_alpha = kw.get("band_shade_alpha", 0.35)
            if band_lo is not None:
                ax_img.plot(
                    f_arr, band_lo, color=band_color, linestyle=band_ls,
                    lw=band_lw, zorder=3, label="c_min (Nyquist)",
                )
                ax_img.fill_between(
                    f_arr, c0, np.clip(band_lo, c0, c1),
                    color=shade_color, alpha=shade_alpha, lw=0, zorder=2,
                )
            if band_hi is not None:
                ax_img.plot(
                    f_arr, band_hi, color=band_color, linestyle=band_ls,
                    lw=band_lw, zorder=3, label="c_max (resolution)",
                )
                ax_img.fill_between(
                    f_arr, np.clip(band_hi, c0, c1), c1,
                    color=shade_color, alpha=shade_alpha, lw=0, zorder=2,
                )
            ax_img.set_xlim(f0, f1)
            ax_img.set_ylim(c0, c1)

        # アンカーから作る補間 / 補外プレビュー (帯外は NaN で描画されない)
        preview_line, = ax_img.plot(
            [], [],
            linestyle=kw.get("preview_linestyle", "-"),
            color=kw.get("preview_color", "orange"),
            lw=kw.get("preview_line_width", 1.6),
            zorder=3.5,
        )

        pick_line, = ax_img.plot(
            [], [],
            linestyle=kw.get("pick_linestyle", "--"),
            color=kw.get("pick_color", "yellow"),
            lw=kw.get("pick_line_width", 1.3),
            zorder=4,
        )
        pick_marks = ax_img.scatter(
            [],
            [],
            marker=kw.get("pick_marker", "o"),
            color=kw.get("pick_color", "yellow"),
            s=kw.get("pick_size", 30),
            edgecolor=kw.get("pick_edgecolor", "black"),
            linewidths=0.4,
            zorder=5,
        )

        go_ax = fig.add_axes([0.83, 0.04, 0.12, 0.06])
        go_button = Button(go_ax, "Go")
        undo_ax = fig.add_axes([0.69, 0.04, 0.12, 0.06])
        undo_button = Button(undo_ax, "Undo")
        clear_ax = fig.add_axes([0.53, 0.04, 0.14, 0.06])
        clear_button = Button(clear_ax, "Clear all")
        cancel_ax = fig.add_axes([0.39, 0.04, 0.12, 0.06])
        cancel_button = Button(cancel_ax, "Cancel")

        def _set_go_enabled(enabled: bool) -> None:
            go_button.set_active(enabled)
            col = "#9be29b" if enabled else "#d9d9d9"
            go_button.color = col
            go_ax.set_facecolor(col)

        def _redraw_preview(arr_f: np.ndarray, arr_c: np.ndarray) -> None:
            """アンカーを f_mesh 上へ densify し、帯外を NaN にして描画する。

            downstream (``_collect_picks_with_qc``) が行う densify + 帯マスクと
            同じ手順を画面上で先取りして見せるためのプレビュー。
            """
            if arr_f.size < 2:
                preview_line.set_data([], [])
                return
            try:
                c_dense = piecewise_linear_extrapolate(arr_f, arr_c, f_arr)
            except ValueError:
                preview_line.set_data([], [])
                return
            with np.errstate(invalid="ignore"):
                if band_lo is not None:
                    c_dense[c_dense < band_lo] = np.nan
                if band_hi is not None:
                    c_dense[c_dense > band_hi] = np.nan
                c_dense[(c_dense < c0) | (c_dense > c1)] = np.nan
            preview_line.set_data(f_arr, c_dense)

        def _redraw_picks() -> None:
            if points_f:
                arr_f = np.asarray(points_f, dtype=float)
                arr_c = np.asarray(points_c, dtype=float)
                order = np.argsort(arr_f)
                arr_f = arr_f[order]
                arr_c = arr_c[order]
                pick_line.set_data(arr_f, arr_c)
                pick_marks.set_offsets(np.column_stack([arr_f, arr_c]))
                _redraw_preview(arr_f, arr_c)
            else:
                pick_line.set_data([], [])
                pick_marks.set_offsets(np.empty((0, 2), dtype=float))
                preview_line.set_data([], [])

        def _update_status() -> None:
            _redraw_picks()
            n_points = len(points_f)
            ready = n_points >= 2
            if data_index is not None and n_data is not None:
                progress = f"[{int(data_index)}/{int(n_data)}]"
            elif data_index is not None:
                progress = f"[{int(data_index)}]"
            else:
                progress = "[1/1]"
            tgt_str = f"  |  tgt={float(tgt):.2f} m" if tgt is not None else ""
            if n_points < min_valid_points:
                notice = (
                    f"  [WARNING: only {n_points} points, "
                    f"min_valid_points={min_valid_points}]"
                )
            else:
                notice = ""
            hint = (
                f"go enabled (n_points={n_points})"
                if ready
                else f"need >=2 points (now {n_points})"
            )
            fig.suptitle(
                f"Dispersion picking {progress}{tgt_str}  |  points: {n_points}{notice}\n"
                "left-click: add/move (snap to grid) / "
                "right-click: delete nearest\n"
                f"{hint}",
                fontsize=9,
                x=0.40,
            )
            _set_go_enabled(ready)
            fig.canvas.draw_idle()

        def _snap_to_grid(x: float, y: float) -> tuple[float, float]:
            fi = int(np.clip(np.argmin(np.abs(f_arr - x)), 0, f_arr.size - 1))
            ci = int(np.clip(np.argmin(np.abs(c_arr - y)), 0, c_arr.size - 1))
            return float(f_arr[fi]), float(c_arr[ci])

        def _on_click(event):
            if event.inaxes is not ax_img:
                return
            if event.xdata is None or event.ydata is None:
                return
            if event.button == 3:  # 右クリック: 最近傍点を削除
                if not points_f:
                    return
                xs = np.asarray(points_f, dtype=float)
                ys = np.asarray(points_c, dtype=float)
                d2 = (xs - event.xdata) ** 2 + (ys - event.ydata) ** 2
                k = int(np.argmin(d2))
                history.append((list(points_f), list(points_c)))
                points_f.pop(k)
                points_c.pop(k)
                _update_status()
                return
            if event.button != 1:
                return
            # 左クリック: 最近傍グリッド点へスナップ
            fx, cy = _snap_to_grid(float(event.xdata), float(event.ydata))
            # 既存点の最近傍を探し、十分近ければ移動、そうでなければ追加
            if points_f:
                xs = np.asarray(points_f, dtype=float)
                ys = np.asarray(points_c, dtype=float)
                d2 = (xs - fx) ** 2 + (ys - cy) ** 2
                k = int(np.argmin(d2))
                # 移動判定: 同じ f グリッド点なら上書き、または距離が 0 のとき
                if xs[k] == fx:
                    history.append((list(points_f), list(points_c)))
                    points_c[k] = cy
                    _update_status()
                    return
            history.append((list(points_f), list(points_c)))
            points_f.append(fx)
            points_c.append(cy)
            _update_status()

        def _on_go(_event):
            if len(points_f) < 2:
                return
            plt.close(fig)

        def _on_undo(_event):
            if not history:
                return
            prev_f, prev_c = history.pop()
            points_f.clear()
            points_c.clear()
            points_f.extend(prev_f)
            points_c.extend(prev_c)
            _update_status()

        def _on_clear(_event):
            history.append((list(points_f), list(points_c)))
            points_f.clear()
            points_c.clear()
            _update_status()

        def _on_cancel(_event):
            state["cancelled"] = True
            plt.close(fig)

        go_button.on_clicked(_on_go)
        undo_button.on_clicked(_on_undo)
        clear_button.on_clicked(_on_clear)
        cancel_button.on_clicked(_on_cancel)
        cid = fig.canvas.mpl_connect("button_press_event", _on_click)

        _update_status()
        plt.show(block=True)
        fig.canvas.mpl_disconnect(cid)

        if state["cancelled"]:
            raise ValueError("Rayleigh manual dispersion picking was cancelled.")
        if len(points_f) < 2:
            raise ValueError(
                "Rayleigh manual picking ended with fewer than 2 points. "
                "At least 2 points are required to form a dispersion curve."
            )

        # 最終正規化: sort + dedup + f>0/c>0 finite guard
        f_out = np.asarray(points_f, dtype=float)
        c_out = np.asarray(points_c, dtype=float)
        ok = np.isfinite(f_out) & np.isfinite(c_out) & (f_out > 0) & (c_out > 0)
        f_out = f_out[ok]
        c_out = c_out[ok]
        order = np.argsort(f_out)
        f_out = f_out[order]
        c_out = c_out[order]
        uniq = np.diff(f_out, prepend=-np.inf) > 0
        f_out = f_out[uniq]
        c_out = c_out[uniq]
        if f_out.size < 2:
            raise ValueError(
                "Rayleigh manual picking: after cleanup fewer than 2 valid "
                "points remained (non-positive / non-finite / duplicate f)."
            )
        return f_out, c_out

    # --- Manual first-break picking GUI (interactive) ---
    def _manual_pick_impl(
        self,
        *,
        traces: np.ndarray,
        t_sec: np.ndarray,
        distance=None,
        x_distance=None,
        z_distance=None,
        source_x=None,
        data_index=None,
        n_data=None,
        time_ylabel: str = "Time [s]",
        ch_xlabel: str = "channel",
        amp_xlabel: str = "Amplitude",
        marker_linestyle: str = "-",
        marker_color: str = "red",
        **kw,
    ) -> np.ndarray:
        """
        手動初動ピッキング GUI (少数アンカー + 線形補間方式)。

        波形は「x=ch 方向、y=time step 方向」の 2D 画像として ``imshow`` で表示
        する (``cmap='gray'`` / ``interpolation='nearest'``、時間は下方向に進む)。
        表示前に ch ごとに振幅を正規化 (各行を最大振幅 ±1 へ) するため、遠方 ch も
        同じコントラストで見える。**この正規化は表示専用のコピーに対して行い、
        呼び出し側の配列は変更しない** (``trace_amp_regularize`` を事前に呼んで
        あっても結果は同じ)。

        画像上をクリックすると、最も近い ch と time_step の格子点に **スナップ**
        した pick 点 (アンカー) が記録される:

        - x: クリック位置が含まれる ch (各 ch はセル ``[i, i+1)`` を占め、代表 x
          座標はセル中央 ``i+0.5``)
        - y: クリック位置に最も近い time_step

        同じ ch を再度クリックするとその ch のアンカーを上書きする。アンカーが
        2 点以上あると、``piecewise_linear_extrapolate`` によって **全 ch 分の
        初動走時線** が生成され、クリックごとにリアルタイムに更新表示される
        (アンカー間は区分線形補間、アンカー列の外側は端の傾きによる線形外挿)。
        したがって全 ch を手で pick する必要はない。

        アンカーが 2 点未満のときは走時線を作れないため "go" は無効に保たれる。
        "go" 押下で GUI を閉じ、補間済みの全 ch 分の pick_times [s] を返す。
        "Undo" は直前のアンカーを 1 つ取り消し、"Clear all" は全消去、
        "Cancel" は ``ValueError`` を送出する。右クリックでも最近傍アンカーを
        削除できる。

        図の右上には測線断面 inset を表示する (受振器 ``[x, z]`` を直線で結び、
        列の外側も線形補完して延長し、震源をその線上に置く)。z は既存描画流儀に
        合わせて **標高・上向き正** で描く。

        Returns
        -------
        pick_times : ndarray, shape=(n_traces,), float
            補間・外挿済みの全 ch 分の初動時刻 [s]。
            "Cancel" 押下時は ``ValueError`` を送出する。

        Notes
        -----
        対話的でない matplotlib backend (agg 等) では GUI を起動できないため、
        ``RuntimeError`` を送出する。その場合は manual_pick_* 引数を指定するか、
        対話的 backend (例: QtAgg) を使用すること。

        ``amp_xlabel`` は imshow 表示への移行で振幅軸が無くなったため未使用。
        後方互換のためだけに受け付ける。

        主な kwargs: ``cmap`` (default 'gray'), ``interpolation`` (default
        'nearest'), ``aspect``, ``figsize``, ``amp_clip`` (正規化振幅の表示
        飽和レベル。1.0 未満にすると弱い初動が見やすくなる)。
        """
        import matplotlib
        from matplotlib.widgets import Button

        from src.plotters.manual_pick_plotter import piecewise_linear_extrapolate

        # 非対話的 backend (agg 等) では GUI を起動できない。本モジュールは import 時に
        # matplotlib.use("qtagg") を行うため通常は qtagg だが、qt が利用できず agg に
        # フォールバックした場合の保険として明示的に弾く。
        _non_interactive = {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}
        try:  # 非推奨 API を避け、利用可能なら registry から取得する
            from matplotlib.backends import BackendFilter, backend_registry

            _non_interactive = {
                b.lower()
                for b in backend_registry.list_builtin(BackendFilter.NON_INTERACTIVE)
            }
        except Exception:  # pragma: no cover - version 差異の保険
            pass
        if matplotlib.get_backend().lower() in _non_interactive:
            raise RuntimeError(
                "manual picking GUI には対話的な matplotlib backend が必要です "
                f"(現在: {matplotlib.get_backend()})。"
                "manual_pick_indices / manual_pick_times / manual_picks のいずれかを"
                "指定するか、対話的 backend (例: QtAgg) を使用してください。"
            )

        traces = np.asarray(traces, dtype=float)
        if traces.ndim != 2:
            raise ValueError(f"traces は 2D を期待 (got ndim={traces.ndim})")
        n_traces, n_t = traces.shape
        if n_traces == 0 or n_t == 0:
            raise ValueError(f"traces が空です (shape={traces.shape})")
        t_sec = np.asarray(t_sec, dtype=float)
        if t_sec.shape[0] != n_t:
            raise ValueError(
                f"t_sec 長 {t_sec.shape[0]} が sample 数 {n_t} と不一致"
            )

        # --- 表示専用の振幅正規化 (各 ch の最大振幅を ±1 へ揃える) ---
        # 呼び出し側の配列は変更しない (trace_amp_regularize と違い破壊的でない)。
        # 全ゼロ ch (mute_initial 後の遠方 ch 等) は 0 除算を避けて 0 のまま残す。
        peak = np.max(np.abs(traces), axis=1, keepdims=True)
        disp = np.divide(traces, peak, out=np.zeros_like(traces), where=peak > 0.0)
        # imshow 用に転置して x=ch 方向、y=time step 方向の画像にする。
        # NOTE: ここで distance 順に並べ替えてはいけない。pick の index は
        #       呼び出し側の trace index と 1:1 で対応する必要がある
        #       (wrapper.cmap は表示専用なので argsort(distance) しているが、
        #        picking GUI では同じことをしてはならない)。
        img = disp.T

        # --- 座標系: x は ch セル [i, i+1) (代表 x = セル中央 i+0.5) ---
        ch_centers = np.arange(n_traces, dtype=float) + 0.5
        # y はピクセル境界基準の秒。クリックしたピクセルと最近傍 sample が一致する。
        dt = float(np.median(np.diff(t_sec))) if t_sec.size >= 2 else 1.0
        t_top = float(t_sec[0]) - dt / 2.0
        t_bottom = float(t_sec[-1]) + dt / 2.0

        anchors: dict[int, int] = {}   # ch index -> sample index
        order: list[int] = []          # クリック順 (Undo 用)
        state = {"cancelled": False, "line_idx": None, "n_clipped": 0}

        figsize = kw.get("figsize", (11.0, 8.0))
        fig = plt.figure(figsize=figsize)
        # 上部は suptitle と幾何 inset のために空けておく
        ax_img = fig.add_axes([0.09, 0.16, 0.86, 0.58])

        opts = self._default_imshow_kw(kw, cmap="gray")
        opts.pop("figsize", None)
        # 正規化後の振幅は ±1。amp_clip<1 を与えると飽和表示になり弱い初動が見やすい。
        clip = abs(float(kw.get("amp_clip", 1.0))) or 1.0
        ax_img.imshow(
            img,
            extent=(0.0, float(n_traces), t_bottom, t_top),
            vmin=-clip,
            vmax=clip,
            **opts,
        )
        ax_img.set_xlabel(ch_xlabel)
        ax_img.set_ylabel(time_ylabel)

        pick_line, = ax_img.plot(
            [], [],
            linestyle=marker_linestyle,
            color=marker_color,
            lw=kw.get("pick_line_width", 1.2),
            zorder=4,
        )
        anchor_marks = ax_img.scatter(
            [], [],
            marker=kw.get("anchor_marker", "+"),
            color=kw.get("anchor_color", "lime"),
            s=kw.get("anchor_size", 70),
            zorder=5,
        )

        # --- 右上 inset: 測線断面 (受振器列 + 震源) ---
        self._manual_pick_geometry_inset(
            fig,
            distance=distance,
            x_distance=x_distance,
            z_distance=z_distance,
            source_x=source_x,
            interpolate=piecewise_linear_extrapolate,
            **kw,
        )

        go_ax = fig.add_axes([0.83, 0.04, 0.12, 0.06])
        go_button = Button(go_ax, "go")
        undo_ax = fig.add_axes([0.69, 0.04, 0.12, 0.06])
        undo_button = Button(undo_ax, "Undo")
        clear_ax = fig.add_axes([0.53, 0.04, 0.14, 0.06])
        clear_button = Button(clear_ax, "Clear all")
        cancel_ax = fig.add_axes([0.39, 0.04, 0.12, 0.06])
        cancel_button = Button(cancel_ax, "Cancel")

        def _set_go_enabled(enabled: bool) -> None:
            go_button.set_active(enabled)
            col = "#9be29b" if enabled else "#d9d9d9"
            go_button.color = col
            go_ax.set_facecolor(col)

        def _rebuild_line() -> None:
            """アンカーから全 ch 分の初動走時線を作り直し、描画を更新する。"""
            if len(anchors) < 2:
                state["line_idx"] = None
                state["n_clipped"] = 0
                pick_line.set_data([], [])
            else:
                chs = np.fromiter(anchors.keys(), dtype=float, count=len(anchors))
                samps = np.fromiter(anchors.values(), dtype=float, count=len(anchors))
                raw = piecewise_linear_extrapolate(
                    chs, samps, np.arange(n_traces, dtype=float)
                )
                idx = np.rint(raw)
                # 外挿が記録長を外れる場合は端へクリップする (件数は status に出す)
                state["n_clipped"] = int(np.sum((idx < 0) | (idx > n_t - 1)))
                idx = np.clip(idx, 0, n_t - 1).astype(int)
                state["line_idx"] = idx
                pick_line.set_data(ch_centers, t_sec[idx])

            if anchors:
                chs_i = np.fromiter(anchors.keys(), dtype=int, count=len(anchors))
                samps_i = np.fromiter(anchors.values(), dtype=int, count=len(anchors))
                anchor_marks.set_offsets(
                    np.column_stack([chs_i + 0.5, t_sec[samps_i]])
                )
            else:
                anchor_marks.set_offsets(np.empty((0, 2), dtype=float))

        def _update_status() -> None:
            _rebuild_line()
            ready = state["line_idx"] is not None
            if data_index is not None and n_data is not None:
                progress = f"data {int(data_index)}/{int(n_data)}"
            elif data_index is not None:
                progress = f"data {int(data_index)}"
            else:
                progress = "data 1/1"
            clipped = (
                f"  [端で {state['n_clipped']} ch をクリップ]"
                if state["n_clipped"]
                else ""
            )
            hint = (
                "全 ch の走時線を補間表示中 — go で確定"
                if ready
                else "あと 2 点以上の pick が必要です (go は無効)"
            )
            fig.suptitle(
                f"manual picking — {progress}  |  anchors: {len(anchors)} "
                f"/ {n_traces} ch{clipped}\n"
                "画像上を左クリックで pick (最近傍 ch / time step へスナップ、"
                "同じ ch は上書き) / 右クリックで削除\n"
                f"{hint}",
                fontsize=9,
                x=0.40,
            )
            _set_go_enabled(ready)
            fig.canvas.draw_idle()

        def _on_click(event):
            # inset / ボタン軸のクリックを pick として拾わないための軸ガード
            if event.inaxes is not ax_img:
                return
            if event.xdata is None or event.ydata is None:
                return
            ch = int(np.clip(np.floor(event.xdata), 0, n_traces - 1))
            if event.button == 3:  # 右クリック: そのアンカーを削除
                if ch in anchors:
                    del anchors[ch]
                    while ch in order:
                        order.remove(ch)
                    _update_status()
                return
            if event.button != 1:
                return
            # 最も近い time_step へスナップ
            k = int(np.argmin(np.abs(t_sec - float(event.ydata))))
            if ch in order:  # 同じ ch の再 pick は上書き (クリック順も更新)
                order.remove(ch)
            anchors[ch] = k
            order.append(ch)
            _update_status()

        def _on_go(_event):
            if state["line_idx"] is None:
                return
            plt.close(fig)

        def _on_undo(_event):
            if not order:
                return
            anchors.pop(order.pop(), None)
            _update_status()

        def _on_clear(_event):
            anchors.clear()
            order.clear()
            _update_status()

        def _on_cancel(_event):
            state["cancelled"] = True
            plt.close(fig)

        go_button.on_clicked(_on_go)
        undo_button.on_clicked(_on_undo)
        clear_button.on_clicked(_on_clear)
        cancel_button.on_clicked(_on_cancel)
        cid = fig.canvas.mpl_connect("button_press_event", _on_click)

        _update_status()  # 初期状態: アンカー 0 点なので go 無効
        plt.show(block=True)
        fig.canvas.mpl_disconnect(cid)

        if state["cancelled"]:
            raise ValueError("manual picking がキャンセルされました。")
        if state["line_idx"] is None:
            raise ValueError(
                "manual picking が 2 点未満で終了しました。初動走時線を作るには "
                "2 点以上の pick が必要です。"
            )
        return t_sec[state["line_idx"]]

    @staticmethod
    def _manual_pick_geometry_inset(
        fig,
        *,
        distance=None,
        x_distance=None,
        z_distance=None,
        source_x=None,
        interpolate=None,
        **kw,
    ):
        """manual picking GUI の右上へ測線断面 inset を描く。

        受振器 ``[x, z]`` を線形補間線で結び、列の外側も端の傾きで延長して
        探査測線の断面イメージを示す。震源はその補間線上の z へ置く。
        z は既存描画流儀 (``_traveltime_tomo_image_impl`` の topography overlay)
        に合わせて **標高・上向き正** で描く。

        受振器座標が解決できない場合は inset を描かずに ``None`` を返す
        (picking 自体は継続できるため、ここでの失敗は致命的ではない)。
        """
        x_src = x_distance if x_distance is not None else distance
        if x_src is None:
            return None
        x_geo = np.asarray(x_src, dtype=float).ravel()
        if x_geo.size == 0:
            return None
        z_geo = (
            np.zeros_like(x_geo)
            if z_distance is None
            else np.asarray(z_distance, dtype=float).ravel()
        )
        if z_geo.shape != x_geo.shape:  # 長さ不一致は平坦面へ退避
            z_geo = np.zeros_like(x_geo)

        ax_geo = fig.add_axes([0.74, 0.78, 0.21, 0.13])
        span = float(np.ptp(x_geo))
        margin = 0.1 * span if span > 0.0 else 1.0

        if x_geo.size >= 2 and interpolate is not None:
            x_dense = np.linspace(x_geo.min() - margin, x_geo.max() + margin, 200)
            try:
                z_dense = interpolate(x_geo, z_geo, x_dense)
            except ValueError:  # 全受振器が同一 x 等
                x_dense, z_dense = x_geo, z_geo
            ax_geo.plot(
                x_dense, z_dense,
                color=kw.get("geom_line_color", "k"), lw=1.0, zorder=2,
            )
        ax_geo.scatter(
            x_geo, z_geo,
            marker="v",
            s=kw.get("geom_receiver_size", 14),
            color=kw.get("geom_receiver_color", "tab:blue"),
            zorder=3,
        )

        if source_x is not None and np.isfinite(float(source_x)):
            sx = float(source_x)
            if x_geo.size >= 2 and interpolate is not None:
                try:
                    sz = float(interpolate(x_geo, z_geo, np.array([sx]))[0])
                except ValueError:
                    sz = float(z_geo[0])
            else:
                sz = float(z_geo[0])
            ax_geo.scatter(
                sx, sz,
                marker="*",
                s=kw.get("geom_source_size", 70),
                color=kw.get("geom_source_color", "red"),
                zorder=4,
            )

        ax_geo.set_title(kw.get("geom_title", "geometry"), fontsize=8)
        ax_geo.set_xlabel(kw.get("geom_xlabel", "x [m]"), fontsize=7)
        ax_geo.set_ylabel(kw.get("geom_ylabel", "z [m]"), fontsize=7)
        ax_geo.tick_params(labelsize=6)
        ax_geo.locator_params(nbins=4)
        ax_geo.grid(True, linestyle="--", alpha=0.4)
        return ax_geo