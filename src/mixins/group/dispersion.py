"""
Group用 分散曲線計算モジュール

SingleProcesser 側の Dispersion mixin (src.mixins.single.dispersion) に概念的に対応。
Single 側は単一トレースデータ (self.axis, self.distance 等) を用いるのに対し、
Group 側は CMP gather 構築済みのデータ (self.cmp, self.offsets 等) を前提とする。

前提属性 (GroupProcesser.__init__ または CmpGathering.cmp_gather で設定):
  - self.cmp      : dict[float, ndarray]  — 各 CMP target → (n_traces, n_samples) 波形
  - self.offsets  : dict[float, ndarray]  — 各 CMP target → (n_traces,) ハーフオフセット
  - self.fs       : float                 — サンプリング周波数
  - self.interval : float                 — レシーバ間隔
  - self.axis     : str                   — 解析軸 ('x', 'y', 'z')
  - self.name     : str (optional)        — データ名 (プロットタイトル用)
"""

from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np

from src.mixins.group.cmp_cc import (
    _cc_trace_rejection_reason,
    filter_invalid_cc_traces,
)
from src.plotting.wrapper import PlotterWrapperMixin


class GroupDispersion(PlotterWrapperMixin):
    """
    Mixin for computing and plotting dispersion curves on CMP-gathered data.

    Corresponds to the single-side Dispersion mixin (src.mixins.single.dispersion),
    but operates on CMP gather dictionaries (self.cmp, self.offsets) rather than
    a single-sensor axis array.

    Design note:
        Single 側 Dispersion は self.axis (2D ndarray), self.distance, self.fs 等を用い、
        method='fft'/'cc'/'nsc' の切替や bandpass filter を持つ多機能クラス。
        Group 側 GroupDispersion は CMP gather (self.cmp, self.offsets) を入力とし、
        method='fft' のみに対応する簡易版。将来の拡張で cc/nsc 法を追加する場合、
        この mixin 内に _calc_cc_core / _calc_nsc_core を追加することが想定される。
    """

    def dispersion_curve(
        self,
        target,
        t=[0, 1.7],
        freq=[1, 200],
        c: list[float] = [1, 500],
        save_name=None,
        df=0.5,
        dc=1.0,
        debug=False,
        rawtrace_normalize=False,
        cut_nyquist=False,
        zeropadding=0,
        title: str | None = None,
        show: bool = True,
        return_amplitude: bool = False,
        gather: str = "cmp",
        *,
        cc_filter_invalid: bool = True,
        cc_absolute_threshold: float = 0.0,
        cc_relative_threshold: float = 1e-12,
        **kw,
    ):
        """
        Compute the dispersion spectrum for a single CMP target using the FFT method.

        Requires :meth:`GroupProcesser.cmp_gathering` to have been called
        first so that ``self.cmp``, ``self.offsets``, ``self.fs``,
        ``self.interval``, and ``self.axis`` are set.

        Parameters
        ----------
        target : float
            CMP midpoint position key in ``self.cmp`` / ``self.offsets``.
        t : list of float, default [0, 1.7]
            Time window [t_start, t_end] in seconds to extract from the CMP
            gather before analysis.
        freq : list of float, default [1, 200]
            Frequency range [fmin, fmax] in Hz.  If *fmax* exceeds the
            Nyquist frequency it is silently clipped.
        c : list of float, default [1, 500]
            Phase-velocity range [cmin, cmax] in m/s.
        save_name : str or None, optional
            File path used to save the figure.  If None, the figure is not
            saved.
        df : float, default 0.5
            Requested frequency step in Hz.  The effective step is
            ``max(df, fs / n_samples)``: the FFT cannot resolve a finer step
            than ``1/T`` where ``T`` is the (zero-padded) record length, so a
            finer request is clamped and a warning is emitted.  A coarser
            request is honoured.
        dc : float, default 1.0
            Phase-velocity sampling interval in m/s.
        debug : bool, default False
            If True, display intermediate waveform plots.
        rawtrace_normalize : bool, default False
            If True, normalise each trace to its maximum absolute amplitude
            before analysis.
        cut_nyquist : bool, default False
            If True, zero out spectral components beyond the spatial Nyquist
            wavenumber and below the minimum resolvable wavenumber.
        zeropadding : int, default 0
            Number of zero samples appended to each trace along the time
            axis before the FFT.
        title : str or None, optional
            Plot title.  Defaults to ``"Dispersion curve <name>"`` when
            None.
        show : bool, default True
            If True, display the dispersion image after computation.
        return_amplitude : bool, default False
            If True, append a sixth element to the returned tuple holding the
            **pre-normalisation** mean ``|FFT|`` at each frequency of
            ``f_mesh``.  The phase-shift stack normalises every frequency to
            unit amplitude, so the stack itself carries no information about
            which frequencies actually contain source energy; this array does.
            It is consumed by ``quality_control_dispersion_pick`` to gate
            noise-only frequencies.  Default False keeps the historical
            5-tuple return.
        gather : str, default "cmp"
            Gather type to use:
            - "cmp": existing CMP gather (self.cmp, self.offsets).
              Half-offsets, scale=2.0.
            - "cc":  CMP-CC pseudo gather (self.cmp_cc_gathers,
              self.cmp_cc_offsets). Full offsets, scale=1.0.
            Requires the corresponding gathering method to have been called
            first.
        cc_filter_invalid : bool, default True
            **``gather="cc"`` のときのみ意味を持つ。**
            CMP-CC pseudo gather に混入したゼロ / 定値 / 非有限トレースを、
            FFT・位相正規化に投入する**前**に除外する。前処理で故障チャネルを
            削除した結果、特定 offset の CC トレースが全時刻ゼロ、あるいは
            実質定値になることがあり、これらは丸め誤差由来のランダム位相を
            持つ単位フェーザとして正常トレースと同じ重みでスタックに入り、
            分散画像のピークを潰す。判定基準は
            ``src.mixins.group.cmp_cc._cc_trace_rejection_reason`` を参照。
            除外結果は ``self.cmp_cc_qc[target]`` に QC として記録され、
            raw の ``self.cmp_cc_gathers`` などは書き換えられない。
            ``gather="cmp"`` の経路は本フラグの値に関わらず一切変化しない。
        cc_absolute_threshold : float, default 0.0
            ``gather="cc"`` 専用。ピーク振幅がこの値以下のトレースを
            ゼロ信号として除外する。既定 0.0 は「厳密に全ゼロ」のみ。
        cc_relative_threshold : float, default 1e-12
            ``gather="cc"`` 専用。振幅レンジがピークのこの比率以下の
            トレースを定値信号として除外する。
            **既定値は「厳密な定値」しか捕捉しない。** float32 の 1 ulp 分
            だけ揺れる dead trace は相対レンジが ``~8e-8`` あるため既定では
            残る。``cmp_cc()`` は既定で float32 を出力するので、定値付近の
            trace が残っていると疑われる場合は ``1e-6`` 程度まで緩めること。
            効果は ``self.cmp_cc_qc[target]["n_rejected"]`` で確認できる。

        Returns
        -------
        res : numpy.ndarray or None
            Dispersion spectrum with shape ``(len(f_mesh), len(c_mesh))``.
            Returns ``None`` if the CMP gather contains three or fewer
            traces.
        f_mesh : numpy.ndarray or None
            Frequency axis in Hz.  ``None`` on early return.
        c_mesh : numpy.ndarray or None
            Phase-velocity axis in m/s.  ``None`` on early return.
        interval : float
            Offset increment ``mean(diff(2*d))`` in m, or NaN on early return.
        num_sensor : int
            Number of traces in the CMP gather (fold), or 0 on early return.
        amplitude : numpy.ndarray or None
            Only present when ``return_amplitude=True``.  Mean pre-normalisation
            ``|FFT|`` per frequency, shape ``(len(f_mesh),)``.  ``None`` on
            early return.
        """

        # tの選択範囲でデータを取得
        # gather="cmp": (cmp, d_half, axis, scale=2.0)
        # gather="cc":  (cc, d_full, axis, scale=1.0)
        cmp, d, axis, scale = self._get_data(target, t, gather=gather)

        # CMP-CC 専用: ゼロ / 定値 / 非有限トレースを解析対象から除外する。
        # maxdiff / num_sensor / interval を計算する **前** に行う必要がある。
        # 除外後にトレースが 0 本になると max(d) が ValueError、1 本以下だと
        # np.average(np.diff(...)) が空配列を平均して失敗し、manual picking の
        # ループ全体を止めてしまうため。gather="cmp" はこの分岐に入らない。
        if gather == "cc" and cc_filter_invalid:
            cmp, d = self._apply_cc_trace_filter(
                target,
                cmp,
                d,
                absolute_threshold=cc_absolute_threshold,
                relative_threshold=cc_relative_threshold,
            )
            if cmp.shape[0] <= 3:
                warnings.warn(
                    f"CMP-CC target {target}: only {cmp.shape[0]} valid traces "
                    "remain after removing zero/constant/non-finite traces "
                    "(need >= 4); dispersion image not computed for this "
                    "target. See self.cmp_cc_qc[target] for the rejection "
                    "breakdown.",
                    stacklevel=2,
                )
                early = (None, None, None, float("nan"), 0)
                return early + (None,) if return_amplitude else early

        # 描画時に必要な引数の取得
        # scale は half-offset→full distance (cmp) or full offset→full (cc)
        maxdiff = max(d) * scale
        num_sensor = cmp.shape[0]
        interval = np.average(np.diff(scale * d))

        # cmpのサイズが1の時、失敗メッセージを出しreturn None
        if num_sensor <= 3:
            print(f"cmp.shape:{cmp.shape}. cannot calc dispersion curve in only 1ax.")
            early = (None, None, None, float("nan"), 0)
            return early + (None,) if return_amplitude else early

        # ナイキスト周波数の確認
        freq = self._check_nyquist(freq)

        # 正規化コマンドがTrueの場合、データの正規化
        if rawtrace_normalize:
            cmp = self._normalize_trace(cmp)

        # 必要に応じてゼロパディングして、周波数成分を補正
        if zeropadding != 0:
            cmp = self._zero_padding(cmp, zeropadding)

        # デバック用: 正規化後のデータを表示
        if debug:
            self._show_fordebug(
                cmp, f"Normalized data rawtrace_normalize = {rawtrace_normalize}"
            )

        # Create meshgrid
        f_mesh, c_mesh, res = self._initialize_meshgrid(cmp, freq, c, df, dc)
        _fft_at_fi_normalized, amplitude_at_fi = self._compute_fft(cmp, f_mesh)

        # Compute omega and phy
        omega, phy = self._compute_omega_phy(f_mesh, c_mesh)

        # Compute k and nyquist_k
        k, nyquist_k = self._compute_k_nyquist(f_mesh, c_mesh, interval)

        # Compute res
        res = self._calc_res_dc(phy, d, _fft_at_fi_normalized)

        # optionally cut nyquist components:
        if cut_nyquist:
            res = self._cut_nyquist(res, k, nyquist_k, d)

        
        # Plotting and saving
        if show or save_name:
            self._plot_dispersion_curve(
                res,
                f_mesh,
                c_mesh,
                maxdiff,
                num_sensor,
                interval,
                save_name,
                title,
                show,
                **kw,
            )

        # return result array
        out = (res, f_mesh, c_mesh, interval, num_sensor)
        return out + (amplitude_at_fi,) if return_amplitude else out

    # ------------------------------------------------------------------
    # dispersion_curve の内部メソッド
    # ------------------------------------------------------------------

    def _show_fordebug(self, cmp, suptitle):
        n_d, m_d = cmp.shape
        fig, axes = plt.subplots(1, n_d, figsize=(16, 10), sharex=True)
        fig.suptitle(suptitle)
        Y = np.arange(0, m_d)
        for i in range(n_d):
            axes[i].fill_betweenx(
                Y / self.fs, 0, cmp[i, Y], color="black", label=str(i + 1)
            )
            max_x = np.max(np.abs(cmp[i]))
            axes[i].set_xlim([-1.1 * max_x, +1.1 * max_x])
            axes[i].set_ylim(m_d / self.fs, 0)
            axes[i].set_xticklabels([])
            axes[i].set_yticklabels([])
            if i == 0:
                axes[i].set_ylabel("time [s]")
        plt.show()

    def _get_data(self, target, t, gather: str = "cmp"):
        """
        Extract and time-clip the gather for a given target.

        Parameters
        ----------
        target : float
            CMP / CMP-CC midpoint position key.
        t : list of float
            Time window [t_start, t_end] in seconds.  Converted to sample
            indices via ``self.fs``; indices are clamped to valid bounds.
        gather : str, default "cmp"
            - "cmp": use ``self.cmp[target]`` and ``self.offsets[target]``
              (half-offsets). Returns scale=2.0.
            - "cc":  use ``self.cmp_cc_gathers[target]`` and
              ``self.cmp_cc_offsets[target]`` (full offsets). Returns
              scale=1.0.

        Returns
        -------
        cmp : numpy.ndarray
            Waveform array of shape ``(n_traces, n_samples)`` clipped to
            the requested time window.
        d : numpy.ndarray
            Offset array of shape ``(n_traces,)``.  For ``gather="cmp"``
            these are **half-offsets**; for ``gather="cc"`` they are
            **full offsets**.
        axis : str
            Analysis axis string.
        scale : float
            Multiplicative factor to convert ``d`` to the full
            source-receiver distance used by the dispersion imaging.
            ``2.0`` for half-offsets (CMP), ``1.0`` for full offsets
            (CMP-CC).
        """
        if gather == "cmp":
            cmp = self.cmp[target]
            d = self.offsets[target]
            axis = self.axis
            scale = 2.0
        elif gather == "cc":
            cmp = self.cmp_cc_gathers[target]
            d = self.cmp_cc_offsets[target]
            axis = self.cmp_cc_meta.get("axis", "z")
            scale = 1.0
        else:
            raise ValueError(f"Unknown gather type: {gather!r}")

        # tの値でaxデータを切り取る（秒 → サンプル数変換は self.fs を使用）
        cmp = cmp[
            :, max(int(t[0] * self.fs), 0) : min(cmp.shape[1], int(t[1] * self.fs))
        ]
        return cmp, d, axis, scale

    def _apply_cc_trace_filter(
        self,
        target,
        cmp,
        d,
        *,
        absolute_threshold: float,
        relative_threshold: float,
    ):
        """CMP-CC gather から無効トレースを除き、QC を記録して返す。

        判定は :func:`src.mixins.group.cmp_cc._cc_trace_rejection_reason` に
        一元化されている (nonfinite / zero / constant)。

        raw データ (``self.cmp_cc_gathers`` / ``self.cmp_cc_offsets`` /
        ``self.cmp_cc_fold``) は書き換えない。boolean mask 索引は常に新しい
        配列を返すため、除外は解析用の一時配列に対してのみ作用する。
        これにより raw gather の可視化・原因調査・fold QC は維持される。

        QC は ``self.cmp_cc_qc[target]`` に以下の形で記録する::

            {"n_raw", "n_valid", "n_rejected",
             "rejected_offsets", "rejection_reasons"}

        Returns
        -------
        (cmp, d) : tuple of ndarray
            有効トレースのみの gather と offset。全数有効の場合は入力を
            そのまま返す (不要なコピーを作らず、既存挙動と完全に一致させる)。
        """
        fold_dict = getattr(self, "cmp_cc_fold", None)
        fold = fold_dict.get(target) if isinstance(fold_dict, dict) else None

        cmp_valid, d_valid, _fold_valid, valid_mask = filter_invalid_cc_traces(
            cmp,
            d,
            fold,
            absolute_threshold=absolute_threshold,
            relative_threshold=relative_threshold,
        )

        n_raw = int(valid_mask.size)
        n_valid = int(np.count_nonzero(valid_mask))
        n_rejected = n_raw - n_valid

        # 理由の集計は棄却されたトレースのみ再判定する。
        # 全数有効なら追加コストはゼロ。
        d_arr = np.asarray(d)
        rejected_offsets: list[float] = []
        rejection_reasons: dict[str, int] = {}
        for i in np.flatnonzero(~valid_mask):
            reason = (
                _cc_trace_rejection_reason(
                    cmp[i],
                    absolute_threshold=absolute_threshold,
                    relative_threshold=relative_threshold,
                )
                or "unknown"
            )
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
            rejected_offsets.append(float(d_arr[i]))

        if getattr(self, "cmp_cc_qc", None) is None:
            self.cmp_cc_qc = {}
        self.cmp_cc_qc[target] = {
            "n_raw": n_raw,
            "n_valid": n_valid,
            "n_rejected": n_rejected,
            "rejected_offsets": rejected_offsets,
            "rejection_reasons": rejection_reasons,
        }

        if n_rejected == 0:
            return cmp, d

        warnings.warn(
            f"CMP-CC target {target}: removed {n_rejected}/{n_raw} invalid "
            f"traces before dispersion imaging "
            f"(reasons={rejection_reasons}, offsets={rejected_offsets}). "
            "Raw gathers are unchanged; see self.cmp_cc_qc[target].",
            stacklevel=3,
        )
        return cmp_valid, d_valid

    def _check_nyquist(self, freq):
        # fmaxがナイキスト周波数より大きい場合、修正する
        if 2.0 * freq[1] > self.fs / 2:
            freq[1] = int(self.fs / 2.0 * 100) / 100
            print(
                "fmax is over Nyquist frequency. fmax is set to Nyquist frequency:"
                + str(freq[1])
            )
        return freq

    @staticmethod
    def _normalize_trace(cmp):
        temp = np.zeros_like(cmp)
        for i in range(cmp.shape[0]):
            temp[i] = np.float64(cmp[i] / np.max(np.abs(cmp[i])))
        return temp

    @staticmethod
    def _zero_padding(cmp, zeropadding):
        """ゼロパディングして、fft時の周波数分解能を向上させる"""
        padding = np.zeros((len(cmp), zeropadding))
        return np.concatenate([cmp, padding], axis=1)

    def _initialize_meshgrid(self, cmp, freq, c, df, dc):
        """周波数・位相速度グリッドを作る。

        周波数刻みは FFT の達成可能分解能 ``df_fft = fs / n_samples = 1/T`` で
        下から律速される。以前はユーザー指定の ``df`` を無条件に ``df_fft`` で
        上書きしていたため、「``df=0.5`` を指定したのに実際は 9.77 Hz 刻みで
        17 本しか列が無い」という状態が黙って発生していた。

        現在は ``df_eff = max(df, df_fft)`` とし、要求が達成可能分解能より
        細かくてクランプが起きた場合にのみ警告する。ユーザーが ``df_fft`` より
        粗い刻みを要求した場合はその要求が尊重される。
        """
        fmin, fmax = freq[0], freq[1]
        cmin, cmax = c[0], c[1]

        # FFT 周波数分解能 Δf = fs / n_samples = 1 / T [Hz]
        df_fft = self.fs / cmp.shape[1]
        df_req = float(df) if df is not None and float(df) > 0.0 else 0.0
        df_eff = max(df_req, df_fft)
        if df_req > 0.0 and df_eff > df_req:
            warnings.warn(
                f"requested df={df_req:g} Hz is finer than the achievable FFT "
                f"resolution df={df_fft:g} Hz (record length "
                f"{cmp.shape[1] / self.fs:.4g} s incl. zero padding); "
                f"using df={df_eff:g} Hz. Lengthen the time window or increase "
                "zeropadding to pick on a finer frequency axis.",
                stacklevel=3,
            )

        f_mesh = np.arange(fmin, fmax, df_eff)
        c_mesh = np.arange(cmin, cmax, dc)
        res = np.zeros((len(f_mesh), len(c_mesh)))
        return f_mesh, c_mesh, res

    def _compute_fft(self, cmp, f_mesh):
        """位相のみを保持した単位振幅スペクトルと、正規化前の振幅を返す。

        Returns
        -------
        _fft_at_fi_normalized : ndarray, shape=(n_f, n_traces), complex
            位相シフト法のスタックに用いる単位振幅スペクトル。
        amplitude_at_fi : ndarray, shape=(n_f,)
            **正規化前** の |FFT| をトレース平均した振幅。周波数ごとに
            「その周波数に実際にエネルギーがあるか」を判定するために使う。
            正規化後のスタックは全周波数が同一スケールになるため、
            エネルギー判定には使えない。
        """
        _fft = np.fft.fft(cmp, axis=1)
        N = cmp.shape[1]
        dt = 1 / self.fs
        freqs = np.fft.fftfreq(N, d=dt)

        pos_mask = freqs >= 0
        pos_freqs = freqs[pos_mask]
        _fft_pos = _fft[:, pos_mask]

        fi_indices = np.array([np.argmin(np.abs(pos_freqs - fi)) for fi in f_mesh])
        _fft_at_fi = _fft_pos[:, fi_indices].T

        _fft_at_fi_abs = np.abs(_fft_at_fi)
        eps = max(np.max(_fft_at_fi_abs), 1)*1e-12
        _fft_at_fi_abs = np.where(_fft_at_fi_abs < eps, eps, _fft_at_fi_abs)

        amplitude_at_fi = np.abs(_fft_at_fi).mean(axis=1)
        _fft_at_fi_normalized = _fft_at_fi / _fft_at_fi_abs
        return _fft_at_fi_normalized, amplitude_at_fi

    @staticmethod
    def _compute_omega_phy(f_mesh, c_mesh):
        omega = 2 * np.pi * f_mesh
        phy = omega[:, np.newaxis] / c_mesh[np.newaxis, :]
        return omega, phy

    def _compute_k_nyquist(self, f_mesh, c_mesh, interval):
        k = f_mesh[:, np.newaxis] / c_mesh[np.newaxis, :]
        nyquist_k = 1 / (2 * interval)
        return k, nyquist_k

    @staticmethod
    def _calc_res_dc(phy, d, fft_at_fi_normalized):
        exp_term = np.exp(1j * phy[:, :, np.newaxis] * d[np.newaxis, np.newaxis, :])
        product = exp_term * fft_at_fi_normalized[:, np.newaxis, :]
        res = np.abs(np.sum(product, axis=2))
        return res

    @staticmethod
    def _cut_nyquist(res, k, nyquist_k, d):
        """
        ナイキスト波数外・空間波長以内の成分をゼロ埋めする。

        NOTE: 元の CmpGathering 内部関数では res, k, nyquist_k を
        クロージャーから参照していたが、明示的な引数として受け取るよう修正。
        """
        d_maxdiff = np.max(d) - np.min(d)
        res[np.abs(k) >= nyquist_k] = 0
        res[np.abs(k) <= 1 / (2 * d_maxdiff)] = 0
        return res

    def _plot_dispersion_curve(self, res, f_mesh, c_mesh, maxdiff, num_sensor, interval, save_name, title, show, **kw):
        """
        分散曲線を描画する。3層構造 (wrapper → base → impl) に乗せるため、
        PlotterWrapperMixin.dispersion_image() に委譲する。

        source_x / sensor1_x は定義できない。d_maxdiff は 最大オフセットとする。
        nyquist / *max-wavelength 補助線を正確に描くには別途設定が必要
        """
        self._ensure_plotter()

        if title is None:
            title = (
                f"Dispersion curve {self.name}"
                if hasattr(self, "name")
                else "Dispersion curve"
            )

        self.dispersion_image(
            input=res,
            ax_x=[float(f_mesh[0]), float(f_mesh[-1])],
            ax_y=[float(c_mesh[0]), float(c_mesh[-1])],
            axis = self.axis,
            show=show,
            interval=interval,
            Num_sensor=num_sensor,
            source_x=None,
            sensor1_x=None,
            d_maxdiff=maxdiff,
            mode="frequency-velocity",
            title=title,
            save_name=save_name,
            **kw,
        )

if __name__ == "__main__":
    pass
