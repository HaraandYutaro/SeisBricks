
import warnings

import numpy as np

from src.plotting.wrapper import PlotterWrapperMixin


class FFT2D(PlotterWrapperMixin):
    """
    2D FFTの基底クラス
    """

    def fk(
        self,
        axis,
        freq=[0, 200],
        show=True,
        save_name: str | None = None,
        **kw,
    ):
        """
        f-k imaging by fft2d

        Parameters
        ----------
        save_name : str | Path | None
            保存先パス。None / '' のとき保存しない。
        """
        res, kxmin, kxmax, fmin, fmax, analysis = self._fk_core(axis, freq)

        if show or save_name:
            self.fk_image(
                axis,
                res,
                kxmin,
                kxmax,
                fmin,
                fmax,
                analysis,
                show=show,
                save_name=save_name,
                **kw,
            )

    def _fk_core(self, axis, freq):
        """
        fk() の純粋計算部 (描画なし)。

        Returns
        -------
        res     : np.ndarray, f-k 切り出し後の振幅 (周波数 x 波数)
        kxmin   : float, 表示用波数下限
        kxmax   : float, 表示用波数上限
        fmin    : float, クリップ後の周波数下限
        fmax    : float, クリップ後の周波数上限
        analysis: str, 解析履歴文字列
        """
        ax, analysis = self.getax_analysis(axis)
        freq = np.sort(freq)
        fmin, fmax = max(freq[0], 0), min(freq[1], self.fs / 2)
        kxmax, kxmin = 1 / self.interval / 2, -1 / self.interval / 2
        fxt = np.fft.fft2(ax)
        fxt = np.fft.fftshift(fxt)
        res = fxt.T  # 結果を転置
        freq = np.fft.fftfreq(ax.shape[1], d=1 / self.fs)
        kx = np.fft.fftfreq(ax.shape[0], d=self.interval)
        freq = np.fft.fftshift(freq)
        kx = np.fft.fftshift(kx)

        # resのf<0の部分を切り取る
        freq_indices = np.where((freq >= fmin) & (freq <= fmax))[0]
        freq_indices = freq_indices[::-1]
        freq = freq[freq_indices]
        kx_indices = np.where(
            (kx >= -1 / self.interval / 2) & (kx <= 1 / self.interval / 2)
        )[0]
        res = res[np.ix_(freq_indices, kx_indices)]

        return res, kxmin, kxmax, fmin, fmax, analysis

    def velocity(
        self,
        axis,
        freq=[5, 100],
        v_range=[10, 1000],
        dv=1.0,
        direction="both",
        pad_x=4,
        normalize=True,
        return_spectrum=False,
    ):
        """
        2D FFT (f-k) から、周波数レンジ全体で高振幅帯がそろう見かけ速度を返す。

        各周波数 f について k = f/v 上の |U(k, f)| を拾って f-v 面に写し、
        f ごとに最大値で正規化してから f 方向に平均した S(v) の最大位置を返す。

        Parameters
        ----------
        axis : {"x", "y", "z"}
            解析軸。
        freq : list of float, default [5, 100]
            使う周波数レンジ [fmin, fmax] [Hz]。fmax はナイキストでクリップ。
        v_range : list of float, default [10, 1000]
            探索する速度レンジ [vmin, vmax] [m/s]。
        dv : float, default 1.0
            速度の刻み [m/s]。
        direction : {"both", "+x", "-x"}, default "both"
            波の進行方向。"+x" は ch 番号が増える向き。"both" は k の正負
            両側のうち大きい方を使う。
        pad_x : int, default 4
            空間方向のゼロパディング倍率 (k 分解能を細かくする)。
        normalize : bool, default True
            True なら各周波数を最大値で正規化してからスタックする
            (周波数方向のそろい具合を見る)。False なら振幅の大きい周波数が
            支配する。
        return_spectrum : bool, default False
            True なら dict (velocity, v_axis, stack, freq, fv) を返す。

        Returns
        -------
        float or dict
            推定速度 [m/s]。return_spectrum=True のときは dict。
        """
        res = self._velocity_core(
            axis, freq, v_range, dv, direction, pad_x, normalize
        )
        return res if return_spectrum else res["velocity"]

    def _velocity_core(self, axis, freq, v_range, dv, direction, pad_x, normalize):
        """
        velocity() の純粋計算部 (描画なし)。

        Returns
        -------
        dict
            velocity : float, S(v) 最大の速度 [m/s]
            v_axis   : np.ndarray, 速度軸
            stack    : np.ndarray, S(v)
            freq     : np.ndarray, 使った周波数
            fv       : np.ndarray, f-v 面の振幅 (周波数 x 速度)
        """
        if direction not in ("both", "+x", "-x"):
            raise ValueError("direction は 'both', '+x', '-x' のいずれかです。")
        ax, _ = self.getax_analysis(axis)
        ax = np.asarray(ax, dtype=float)
        nch, nt = ax.shape
        dx = self.interval

        # 空間方向にゼロパディングして f-k 振幅を作る (行: k, 列: f>=0)
        nk = int(2 ** np.ceil(np.log2(max(nch * pad_x, nch))))
        spec = np.abs(np.fft.fft2(ax, s=(nk, nt)))
        k = np.fft.fftfreq(nk, d=dx)
        f = np.fft.rfftfreq(nt, d=1 / self.fs)
        spec = spec[:, : len(f)]
        order = np.argsort(k)
        k, spec = k[order], spec[order]

        fmin, fmax = max(min(freq), 0.0), min(max(freq), self.fs / 2)
        fsel = (f >= fmin) & (f <= fmax) & (f > 0)
        if not np.any(fsel):
            raise ValueError(f"周波数レンジ {freq} に FFT の周波数点がありません。")
        f, spec = f[fsel], spec[:, fsel]

        vmin, vmax = sorted(v_range)
        v_axis = np.arange(vmin, vmax + dv / 2, dv)
        k_nyq = 1 / (2 * dx)

        # f-v 面へ写す。numpy の規約では +x 進行波は k<0 側に出る
        fv = np.full((len(f), len(v_axis)), np.nan)
        for i, fi in enumerate(f):
            kk = fi / v_axis
            amp_pos = np.interp(kk, k, spec[:, i])
            amp_neg = np.interp(-kk, k, spec[:, i])
            if direction == "+x":
                amp = amp_neg
            elif direction == "-x":
                amp = amp_pos
            else:
                amp = np.maximum(amp_pos, amp_neg)
            amp[kk > k_nyq] = np.nan  # 空間エイリアシング域は使わない
            valid = np.isfinite(amp)
            if not np.any(valid):
                continue
            peak = np.max(amp[valid])
            if normalize:
                if peak <= 0:
                    continue
                amp = amp / peak
            fv[i] = amp

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            stack = np.nanmean(fv, axis=0)
        if not np.any(np.isfinite(stack)):
            raise ValueError(
                "全速度がエイリアシング域です。vmin を上げるか fmax を下げてください。"
            )
        ibest = int(np.nanargmax(stack))
        if ibest in (0, len(v_axis) - 1):
            warnings.warn(
                f"S(v) の最大が速度レンジの端 ({v_axis[ibest]:.1f} m/s) です。"
                " v_range の範囲か direction を見直してください。"
            )
        return {
            "velocity": float(v_axis[ibest]),
            "v_axis": v_axis,
            "stack": stack,
            "freq": f,
            "fv": fv,
        }
