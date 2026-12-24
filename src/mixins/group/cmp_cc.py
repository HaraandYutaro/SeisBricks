"""
CMP-CC (Cross-Correlation Common Midpoint) モジュール

GroupProcesser に継承させるための Mixin。
既存の CmpGathering (震源-受振器 midpoint + half-offset) とは独立して、
受振器ペアのみの相互相関から pseudo common-shot gather を構築する。

Phase 1 スコープ:
    - orient="away_from_source" のみ
    - lag_side="causal" のみ
    - stack="linear" のみ
    - 分散画像計算への最小統合 (GroupDispersion.dispersion_curve(gather="cc"))
    - rayleigh_inversion には統合しない

主なデータ構造:
    self.cmp_cc_gathers  : dict[float, np.ndarray]  — midpoint -> (n_tr, n_lag)
    self.cmp_cc_offsets  : dict[float, np.ndarray]  — midpoint -> (n_tr,) full offset
    self.cmp_cc_targets  : np.ndarray               — sorted midpoints
    self.cmp_cc_fold     : dict[float, np.ndarray]  — midpoint -> (n_tr,) int fold
    self.cmp_cc_interval : float                    — median offset spacing
    self.cmp_cc_meta     : dict                    — parameters / metadata
    self.cmp_cc_qc       : dict[float, dict]        — midpoint -> 無効トレース除外 QC
                                                      (dispersion_curve(gather="cc") が記録)

既存 self.cmp / self.offsets / self.targets は上書きしない
(promote_to_cmp=True のみ明示的に書き換え)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.fft import next_fast_len, rfft, irfft

from src.mixins.group.progress import ProgressCallback, notify
from src.plotting.wrapper import PlotterWrapperMixin


# =====================================================================
# Result dataclass
# =====================================================================

@dataclass(frozen=True)
class CmpCcResult:
    """
    cmp_cc() の戻り値。軽量な不変データクラス。

    Attributes
    ----------
    targets : np.ndarray
        ソート済み midpoint 配列 (float)。
    gathers : dict[float, np.ndarray]
        midpoint -> (n_tr, n_lag) スタック済み CC トレース。
    offsets : dict[float, np.ndarray]
        midpoint -> (n_tr,) full offset [m]。
    fold : dict[float, np.ndarray]
        midpoint -> (n_tr,) int fold。
    interval : float
        pseudo gather の offset 間隔の中央値 (dx 代用)。
    meta : dict
        axis, fs, lag_side, normalize, およびパラメータ群。
    """

    targets: np.ndarray
    gathers: Dict[float, np.ndarray]
    offsets: Dict[float, np.ndarray]
    fold: Dict[float, np.ndarray]
    interval: float
    meta: dict


# =====================================================================
# Trace validity (CMP-CC only)
# =====================================================================

#: 無効トレース判定の既定閾値。
#: absolute は「ピーク振幅がこれ以下ならゼロ信号」、relative は
#: 「振幅レンジがピークのこの比率以下なら定値」を意味する。
_CC_ABSOLUTE_THRESHOLD = 0.0
_CC_RELATIVE_THRESHOLD = 1e-12


def _cc_trace_rejection_reason(
    trace: np.ndarray,
    *,
    absolute_threshold: float = _CC_ABSOLUTE_THRESHOLD,
    relative_threshold: float = _CC_RELATIVE_THRESHOLD,
) -> str | None:
    """CMP-CC トレース 1 本の有効性を判定する。有効なら None。

    判定順 (最初に一致した理由を返す):

    ``"nonfinite"``
        NaN / Inf を含む、または空トレース。**最初に判定する**ことで、
        後続の ``np.max`` が NaN 混じりの配列を見ることがない。
    ``"zero"``
        ピーク振幅 ``max|x|`` が ``absolute_threshold`` 以下。
        既定 (0.0) では「全要素が厳密に 0」のみが該当する。
    ``"constant"``
        振幅レンジ ``max(x) - min(x)`` が
        ``max(absolute_threshold, relative_threshold * peak)`` 以下。
        トレース自身のスケールで相対判定するため、絶対閾値と違って
        データのスケールに依存しない。

    除算を一切行わないため ``peak == 0`` でもゼロ除算は起きない
    (その場合は先に ``"zero"`` で確定している)。

    Warnings
    --------
    既定の ``relative_threshold=1e-12`` が捕捉するのは **厳密な定値**
    (float64 精度で振幅レンジがほぼ 0) までである。float32 の 1 ulp 分だけ
    揺れる dead trace は相対レンジが float32 eps 相当の ``~8e-8`` あり、
    **既定値では除外されない**。CC トレースが float32 で保存されている
    (``cmp_cc(dtype=np.float32)`` が既定) 環境で、定値付近の trace が
    残っていると疑われる場合は ``relative_threshold=1e-6`` 程度まで
    緩めること。``self.cmp_cc_qc[target]`` の ``n_rejected`` で効果を確認できる。

    Notes
    -----
    位相シフト法は周波数ごとに振幅を単位化するため、**振幅が小さいだけの
    トレースは無効ではない**。ここで落とすのは「位相情報を持たない」
    トレースのみであり、微小振幅の正常トレースは意図的に残す。

    この判定が必要な理由は「ゼロ除算の回避」ではない。
    ``GroupDispersion._compute_fft`` は既に大域 eps でクランプしており、
    厳密なゼロトレースは正規化後 0 になり NaN を生まない。問題になるのは
    **定値に近いが厳密には定値でない**トレースで、対象周波数帯の ``|F|`` が
    その eps を上回るため、**丸め誤差由来のランダム位相を持つ単位フェーザ**
    として正常トレースと同じ重みでスタックに加算されてしまう。これが
    分散画像のピークを潰す主要因であり、本判定はそれを取り除く。
    """
    arr = np.asarray(trace)
    if arr.size == 0 or not np.isfinite(arr).all():
        return "nonfinite"

    peak = float(np.max(np.abs(arr)))
    if peak <= absolute_threshold:
        return "zero"

    trace_range = float(np.max(arr) - np.min(arr))
    if trace_range <= max(absolute_threshold, relative_threshold * peak):
        return "constant"

    return None


def filter_invalid_cc_traces(
    gather: np.ndarray,
    offsets: np.ndarray,
    fold: np.ndarray | None = None,
    *,
    absolute_threshold: float = _CC_ABSOLUTE_THRESHOLD,
    relative_threshold: float = _CC_RELATIVE_THRESHOLD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """CMP-CC pseudo gather から無効トレースを除いた配列を返す。

    無効判定は :func:`_cc_trace_rejection_reason` に一元化されている
    (nonfinite / zero / constant)。

    Parameters
    ----------
    gather : np.ndarray, shape (n_tr, n_lag)
        CMP-CC pseudo gather。
    offsets : np.ndarray, shape (n_tr,)
        full offset [m]。
    fold : np.ndarray or None, shape (n_tr,)
        fold 配列。None なら戻り値の fold も None。
    absolute_threshold, relative_threshold : float
        :func:`_cc_trace_rejection_reason` に転送。

    Returns
    -------
    gather : np.ndarray, shape (n_valid, n_lag)
    offsets : np.ndarray, shape (n_valid,)
    fold : np.ndarray or None, shape (n_valid,)
    valid_mask : np.ndarray, shape (n_tr,), bool

    Notes
    -----
    入力配列は一切変更しない。boolean mask 索引は常に新しい配列を返すため、
    ``self.cmp_cc_gathers`` などの raw データを渡しても破壊されない。
    呼び出し側は戻り値のみを解析に用いること。
    """
    g = np.asarray(gather)
    o = np.asarray(offsets)

    if g.ndim != 2:
        raise ValueError(
            f"gather must be 2D (n_traces, n_samples); got shape {g.shape}"
        )
    if o.ndim != 1 or o.shape[0] != g.shape[0]:
        raise ValueError(
            f"offsets shape {o.shape} is not aligned with gather shape {g.shape}"
        )

    valid_mask = np.array(
        [
            _cc_trace_rejection_reason(
                g[i],
                absolute_threshold=absolute_threshold,
                relative_threshold=relative_threshold,
            )
            is None
            for i in range(g.shape[0])
        ],
        dtype=bool,
    )

    if fold is None:
        fold_out = None
    else:
        f = np.asarray(fold)
        if f.ndim != 1 or f.shape[0] != g.shape[0]:
            raise ValueError(
                f"fold shape {f.shape} is not aligned with gather shape {g.shape}"
            )
        fold_out = f[valid_mask]

    return g[valid_mask], o[valid_mask], fold_out, valid_mask


def _row_l2_norm_scaled(spectra: np.ndarray) -> np.ndarray:
    """
    行ごとの L2 ノルム ``sqrt(Σ_f |S_f|²)`` を、入力の精度 (complex64 なら
    float32) のままオーバーフロー / アンダーフローなしに計算する。

    各行をその行の最大振幅 m で割ってから二乗和を取り、``m * sqrt(Σ (|S|/m)²)``
    とする (LAPACK nrm2 と同じスケーリング)。二乗和の各項は 1 以下なので
    float32 でも溢れない。作業配列は ``|S|`` の 1 枚だけで (in-place で二乗)、
    float64 のコピーは作らない。

    Parameters
    ----------
    spectra : np.ndarray, shape (n_rows, n_freq), complex

    Returns
    -------
    np.ndarray, shape (n_rows, 1)
        行ごとのノルム。全要素ゼロの行は 0。
    """
    amp = np.abs(spectra)
    scale = amp.max(axis=1, keepdims=True)
    safe = np.where(scale > 0, scale, 1).astype(amp.dtype)
    amp /= safe
    np.square(amp, out=amp)
    norms = safe * np.sqrt(amp.sum(axis=1, keepdims=True))
    return np.where(scale > 0, norms, 0).astype(amp.dtype)


# =====================================================================
# Internal accumulator (frequency-domain)
# =====================================================================

class _CcAccumulator:
    """
    (midpoint_bin, offset_bin) ごとに cross-spectrum を累積する。

    全ショット処理後、各 bin に対して irfft を 1 回だけ実行して
    スタック済み CC トレースを得る。

    Phase 1 では linear stack (単純和) のみ対応。
    """

    def __init__(self) -> None:
        self.sum: Dict[tuple, np.ndarray] = {}     # key -> (n_freq,) complex64
        self.count: Dict[tuple, int] = {}           # key -> int fold

    def add(self, key: tuple, spectra_chunk: np.ndarray) -> None:
        """
        スペクトラ (shape (chunk_size, n_freq), complex64) を bin key に加算。

        normalize="trace" の場合、各スペクトラ事前に L2 正規化をしてから
        和を取る (呼び出し側で正規化済みのスペクトラを渡す想定)。
        ここでは純粋な加算のみを行う。
        """
        n = spectra_chunk.shape[0]
        chunk_sum = spectra_chunk.sum(axis=0)
        if key in self.sum:
            self.sum[key] = self.sum[key] + chunk_sum
            self.count[key] += n
        else:
            self.sum[key] = chunk_sum.astype(np.complex64)
            self.count[key] = n

    def finalize(
        self,
        *,
        nfft: int,
        n_lag_samples: int,
        lag_side: str,
        normalize: str,
        dtype: type,
    ) -> Dict[tuple, np.ndarray]:
        """
        各 bin の累積スペクトラから time-domain CC トレースを復元。

        Parameters
        ----------
        nfft : int
            rfft/irfft に用いる FFT 長。
        n_lag_samples : int
            保持するラグサンプル数。
        lag_side : str
            "causal" のみ対応。非負ラグを保持。
        normalize : str
            "trace" の場合、復元した CC トレースを unit L2 norm に正規化。
        dtype : type
            出力 CC トレースの dtype (default np.float32)。

        Returns
        -------
        dict[tuple, np.ndarray]
            bin key -> (n_lag_samples,) CC トレース。
        """
        if lag_side != "causal":
            raise NotImplementedError(
                f"lag_side={lag_side!r} is not supported in Phase 1. "
                "Use 'causal'."
            )

        traces: Dict[tuple, np.ndarray] = {}

        for key, spec_sum in self.sum.items():
            spec_sum_f64 = spec_sum.astype(np.complex128)
            full_cc = irfft(spec_sum_f64, n=nfft).real

            # causal: 非負ラグのみ (lag=0 を含む)
            causal = full_cc[: min(n_lag_samples, full_cc.shape[0])]

            if normalize == "trace":
                norm = np.linalg.norm(causal)
                if norm > 0:
                    causal = causal / norm
            elif normalize == "whiten":
                # whitening は _cc_shot_spectra 側で処理済み。
                # ここではトレース正規化はしない。
                pass
            elif normalize == "none":
                pass
            else:
                raise NotImplementedError(
                    f"normalize={normalize!r} finalize not supported in Phase 1."
                )

            traces[key] = causal.astype(dtype)

        return traces


# =====================================================================
# Mixin
# =====================================================================

class CmpCrossCorrelation(PlotterWrapperMixin):
    """
    CMP-CC (受振器ペア相互相関による pseudo CMP gather) Mixin。

    GroupProcesser に多重継承させることで group.cmp_cc(...) が使えるようになる。
    既存の CmpGathering (self.cmp / self.offsets / self.targets) とは独立し、
    self.cmp_cc_* 名前空間に結果を格納する。
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def cmp_cc(
        self,
        axis: str = "z",
        *,
        # time window and lag
        t: list[float] = [0.0, 99.0],
        max_lag: float | None = None,
        lag_side: str = "causal",
        # pair selection and orientation
        orient: str = "away_from_source",
        offset_range: tuple[float, float] | None = None,
        max_pairs_per_shot: int | None = None,
        # binning
        round_midpoint: int | None = 2,
        round_offset: int | None = 4,
        offset_tol: float | None = None,
        # stacking thresholds
        stack: str = "linear",
        min_fold: int = 1,
        min_traces: int = 4,
        # normalization
        normalize: str = "trace",
        whiten_water_level: float = 1e-3,
        # output / integration
        dtype: type = np.float32,
        promote_to_cmp: bool = False,
        show: bool = False,
        save_name: str | None = None,
        plot_mode: str = "fill",
        progress: Optional[ProgressCallback] = None,
        **kw,
    ) -> "CmpCcResult":
        """
        受振器ペアの相互相関から CMP-CC pseudo common-shot gather を構築する。

        進捗通知: ``progress(phase, done, total, **info)`` を呼ぶ（既定 ``None`` では呼ばない）。
        phase は ``"cmp_cc"``。ショットのループ先頭で ``(done=それまでに終えたショット数, total=ショット数)``、
        ループ後に ``(n, n)``、ターゲット確定後に ``(n, n, n_targets=…)`` を通知する。


        Phase 1 では以下のみ対応:
            - orient="away_from_source"
            - lag_side="causal"
            - stack="linear"

        Parameters
        ----------
        axis : str, default "z"
            解析軸 (Phase 1 では "z" のみ検証)。
        t : list[float], default [0.0, 99.0]
            入力トレースの時間窓 [t_min, t_max] (秒)。
        max_lag : float | None, default None
            CC トレースの最大ラグ長 (秒)。None のとき元レコード長。
        lag_side : str, default "causal"
            ラグ側 ("causal" のみ)。
        orient : str, default "away_from_source"
            ペア向き ("away_from_source" のみ)。
        offset_range : tuple[float, float] | None
            オフセット範囲 (min, max) [m]。None のとき全て使用。
        max_pairs_per_shot : int | None
            1 ショットあたりの最大ペア数。None のとき全て使用。
            ペアはオフセット順にトリムされる。
        round_midpoint : int | None, default 2
            midpoint 丸め桁数。None で無効化。
        round_offset : int | None, default 4
            offset 丸め桁数。None で無効化。
        offset_tol : float | None
            指定時、±offset_tol 以内の offset を同一 bin に統合
            (微小な幾何偏差吸収のみ)。
        stack : str, default "linear"
            スタック法 ("linear" のみ)。
        min_fold : int, default 1
            (midpoint, offset) bin の最小 fold。未満の bin は破棄。
        min_traces : int, default 4
            midpoint ごとの最小トレース数。未満の midpoint は破棄。
        normalize : str, default "trace"
            CC トレース正規化法。"trace" (unit L2), "none", "whiten"。
        whiten_water_level : float, default 1e-3
            normalize="whiten" 時の水位。
        dtype : type, default np.float32
            CC トレースの dtype。
        promote_to_cmp : bool, default False
            True のとき self.cmp / self.offsets / self.targets に CMP-CC 結果を
            半オフセット変換して上書きする。
        show : bool, default False
            True のとき CMP-CC gather を描画。
        save_name : str | None
            図の保存パス。
        plot_mode : str, default "fill"
            描画モード (cmp_image に委譲)。

        Returns
        -------
        CmpCcResult
            targets, gathers, offsets, fold, interval, meta。

        Sets
        -----
        self.cmp_cc_gathers, self.cmp_cc_offsets, self.cmp_cc_targets,
        self.cmp_cc_fold, self.cmp_cc_interval, self.cmp_cc_meta
        """

        # --- Phase 1 バリデーション ---
        if lag_side != "causal":
            raise NotImplementedError(
                f"lag_side={lag_side!r} is not supported in Phase 1. "
                "Use 'causal'."
            )
        if orient != "away_from_source":
            raise NotImplementedError(
                f"orient={orient!r} is not supported in Phase 1. "
                "Use 'away_from_source'."
            )
        if stack != "linear":
            raise NotImplementedError(
                f"stack={stack!r} is not supported in Phase 1. "
                "Use 'linear'."
            )
        if normalize not in ("trace", "none", "whiten"):
            raise NotImplementedError(
                f"normalize={normalize!r} is not supported in Phase 1. "
                "Use 'trace', 'none', or 'whiten'."
            )

        if axis != "z":
            if not self.axis_bool.get(axis, False):
                raise ValueError(
                    f"Error. some of your data don't have axis{axis} component."
                )

        # --- パラメータ準備 ---
        fs = self.fs
        dt = 1.0 / fs
        datalist = self.datalist

        # 時間窓 (サンプル数)
        ref_traces, _ = datalist[0].getax_analysis(axis)
        n_t_full = ref_traces.shape[1]

        i0 = max(int(t[0] * fs), 0)
        i1 = min(int(t[1] * fs), n_t_full)
        if i1 <= i0:
            raise ValueError(
                f"Time window t={t} yields empty slice [{i0}:{i1}]."
            )
        n_t_win = i1 - i0

        # 最大ラグ (サンプル数)
        if max_lag is None:
            max_lag_samples = n_t_win
        else:
            max_lag_samples = min(int(max_lag * fs), n_t_win)
        if max_lag_samples < 1:
            raise ValueError(
                f"max_lag={max_lag} yields {max_lag_samples} samples (< 1)."
            )

        n_lag_samples = max_lag_samples

        # FFT 長
        nfft = next_fast_len(n_t_win + max_lag_samples)
        n_freq = nfft // 2 + 1

        # --- 震源座標警告 (source なしショットが混在する場合) ---
        self._cc_notify_source_fallback(datalist)

        # --- 全ショットを累積 ---
        acc = _CcAccumulator()

        for shot_idx, sp in enumerate(datalist):
            notify(progress, "cmp_cc", shot_idx, len(datalist))
            # トレース取得
            traces_raw, _ = sp.getax_analysis(axis)
            z_win = traces_raw[:, i0:i1].astype(np.float32)
            n_ch = z_win.shape[0]

            if n_ch < 2:
                continue

            # 震源位置の解決
            source_val = self._cc_resolve_source(sp)

            # レシーバ位置
            distance = np.asarray(sp.distance, dtype=np.float64).ravel()[:n_ch]

            # ペアインデックス構築
            i_idx, j_idx, midpoints, offsets = self.build_pair_index(
                distance,
                source_val,
                offset_range=offset_range,
                orient=orient,
                max_pairs_per_shot=max_pairs_per_shot,
            )

            if len(i_idx) == 0:
                continue

            # ショットスペクトラ計算 (1 回)
            Z = self._cc_shot_spectra(
                z_win,
                nfft,
                normalize=normalize,
                whiten_water_level=whiten_water_level,
                dtype=np.float32,
            )  # shape (n_ch, n_freq) complex64

            # ビンキー計算
            keys = self.bin_keys(
                midpoints,
                offsets,
                round_midpoint=round_midpoint,
                round_offset=round_offset,
                offset_tol=offset_tol,
            )

            # ペアスペクトラをチャンクごとに処理して累積
            pair_chunk = kw.pop("pair_chunk", 1024)
            for chunk_slice, spectra_chunk in self._cc_pair_spectra(
                Z, i_idx, j_idx, pair_chunk
            ):
                # spectra_chunk: shape (chunk_size, n_freq) complex64
                chunk_keys = keys[chunk_slice]

                # normalize="trace" の場合、各ペアスペクトラを unit L2 正規化
                if normalize == "trace":
                    # float32 のまま Σ|S|² を取ると、振幅の大きい入力 (24 bit
                    # カウントの生データなど) で 3.4e38 を超えて inf になり、
                    # そのペアがゼロとして黙ってスタックされていた。
                    # 行ごとの最大値で割ってから二乗和を取り、float64 の
                    # 一時配列を作らずにオーバーフロー / アンダーフローを避ける。
                    norms = _row_l2_norm_scaled(spectra_chunk)
                    norms = np.where(norms > 0, norms, 1.0)
                    spectra_chunk = (spectra_chunk / norms).astype(np.complex64)

                # 同一キーごとにグループ化して累積
                unique_keys, inv = np.unique(
                    chunk_keys, return_inverse=True, axis=0
                )
                for k_idx, uk in enumerate(unique_keys):
                    mask = inv == k_idx
                    sub = spectra_chunk[mask]
                    key_tuple = (float(uk[0]), float(uk[1]))
                    acc.add(key_tuple, sub)

        notify(progress, "cmp_cc", len(datalist), len(datalist))

        # --- スタック済み CC トレースを復元 ---
        acc_traces = acc.finalize(
            nfft=nfft,
            n_lag_samples=n_lag_samples,
            lag_side=lag_side,
            normalize=normalize,
            dtype=dtype,
        )

        # acc_counts は acc.count から
        acc_counts = acc.count

        # --- pseudo gather 構築 ---
        gathers, offsets_dict, fold_dict = self._cc_build_gathers(
            acc_traces,
            acc_counts,
            min_fold=min_fold,
            min_traces=min_traces,
        )

        # targets
        targets = np.array(sorted(gathers.keys()), dtype=float)

        # interval (median offset spacing)
        interval = self._cc_compute_interval(offsets_dict)

        # 補助線用: CMP-CC では offset は full offset なので
        # interval はそのまま offset spacing の中央値。

        # --- 属性格納 ---
        meta = {
            "axis": axis,
            "fs": fs,
            "t": t,
            "max_lag": max_lag,
            "max_lag_samples": max_lag_samples,
            "n_lag_samples": n_lag_samples,
            "nfft": nfft,
            "lag_side": lag_side,
            "orient": orient,
            "offset_range": offset_range,
            "round_midpoint": round_midpoint,
            "round_offset": round_offset,
            "offset_tol": offset_tol,
            "stack": stack,
            "min_fold": min_fold,
            "min_traces": min_traces,
            "normalize": normalize,
            "dtype": dtype,
            "n_shots": len(datalist),
        }

        self._cc_store(
            gathers=gathers,
            offsets=offsets_dict,
            targets=targets,
            fold=fold_dict,
            interval=interval,
            meta=meta,
        )
        notify(
            progress,
            "cmp_cc",
            len(datalist),
            len(datalist),
            n_targets=len(self.cmp_cc_targets),
        )

        # --- (オプション) promote_to_cmp ---
        if promote_to_cmp:
            self._cc_promote_to_cmp(
                gathers, offsets_dict, targets, fold_dict, interval
            )

        # --- (オプション) 描画 ---
        if show or save_name:
            self._cc_plot(
                gathers,
                offsets_dict,
                targets,
                fs,
                t_lag=[0.0, n_lag_samples / fs],
                show=show,
                save_name=save_name,
                plot_mode=plot_mode,
                **kw,
            )

        result = CmpCcResult(
            targets=targets,
            gathers=gathers,
            offsets=offsets_dict,
            fold=fold_dict,
            interval=interval,
            meta=meta,
        )

        return result

    # ------------------------------------------------------------------
    # 1. Pair index and geometry helpers
    # ------------------------------------------------------------------

    def build_pair_index(
        self,
        distance: np.ndarray,
        source: float,
        *,
        offset_range: tuple[float, float] | None,
        orient: str,
        max_pairs_per_shot: int | None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        受振器ペアのインデックス、midpoint、offset を構築する。

        i < j (元のインデックス順) で全ペアを生成し、
        orient="away_from_source" により仮想震源/仮想受振器を決定して
        i_idx, j_idx を入れ替える。

        Parameters
        ----------
        distance : np.ndarray, shape (n_ch,)
            受振器位置。
        source : float
            震源位置 (測線座標)。
        offset_range : tuple or None
            (min_offset, max_offset) の制約。
        orient : str
            "away_from_source" のみ。
        max_pairs_per_shot : int or None
            ペア数上限。オフセット順にトリムされる。

        Returns
        -------
        i_idx : np.ndarray  — 仮想震源インデックス (shape (n_pairs,))
        j_idx : np.ndarray  — 仮想受振器インデックス (shape (n_pairs,))
        midpoints : np.ndarray  — mid_ij = 0.5*(x_i + x_j) (shape (n_pairs,))
        offsets : np.ndarray  — |x_j - x_i| (shape (n_pairs,))
        """
        n_ch = len(distance)
        if n_ch < 2:
            return (
                np.array([], dtype=int),
                np.array([], dtype=int),
                np.array([], dtype=float),
                np.array([], dtype=float),
            )

        # 全ペア (i_orig < j_orig)
        i_orig, j_orig = np.triu_indices(n_ch, k=1)

        xi = distance[i_orig]
        xj = distance[j_orig]

        midpoints = 0.5 * (xi + xj)
        offsets = np.abs(xj - xi)

        # offset_range フィルタ
        if offset_range is not None:
            min_off, max_off = float(offset_range[0]), float(offset_range[1])
            mask = (offsets >= min_off) & (offsets <= max_off)
            i_orig = i_orig[mask]
            j_orig = j_orig[mask]
            xi = xi[mask]
            xj = xj[mask]
            midpoints = midpoints[mask]
            offsets = offsets[mask]

        if len(i_orig) == 0:
            return (
                np.array([], dtype=int),
                np.array([], dtype=int),
                np.array([], dtype=float),
                np.array([], dtype=float),
            )

        # max_pairs_per_shot: オフセットの小さい順に残す
        if max_pairs_per_shot is not None and len(i_orig) > max_pairs_per_shot:
            order = np.argsort(offsets)[:max_pairs_per_shot]
            i_orig = i_orig[order]
            j_orig = j_orig[order]
            xi = xi[order]
            xj = xj[order]
            midpoints = midpoints[order]
            offsets = offsets[order]

        # orient="away_from_source":
        #   震源に近い方を仮想震源 (i_idx), 遠い方を仮想受振器 (j_idx)
        #   元の i_orig / j_orig とは限らない (i > j の可能性もある)
        di = np.abs(xi - source)
        dj = np.abs(xj - source)

        # di <= dj なら i が仮想震源、そうでなければ j が仮想震源
        swap = di > dj

        i_idx = i_orig.copy()
        j_idx = j_orig.copy()

        if np.any(swap):
            tmp = i_idx[swap]
            i_idx[swap] = j_idx[swap]
            j_idx[swap] = tmp

        return i_idx, j_idx, midpoints, offsets

    def bin_keys(
        self,
        midpoints: np.ndarray,
        offsets: np.ndarray,
        *,
        round_midpoint: int | None,
        round_offset: int | None,
        offset_tol: float | None,
    ) -> np.ndarray:
        """
        midpoint と offset を丸めてビンキー (mid_bin, off_bin) を生成する。

        offset_tol が指定された場合、offset を丸める前に
        最近接の代表値にスナップすることで微小偏差を吸収する。
        """
        if round_midpoint is not None:
            mid_bin = np.round(midpoints, round_midpoint)
        else:
            mid_bin = midpoints.astype(np.float64)

        if offset_tol is not None and offset_tol > 0:
            # offset_tol の倍数に丸めることで微小偏差を統合
            snapped = np.round(offsets / offset_tol) * offset_tol
            if round_offset is not None:
                off_bin = np.round(snapped, round_offset)
            else:
                off_bin = snapped
        elif round_offset is not None:
            off_bin = np.round(offsets, round_offset)
        else:
            off_bin = offsets.astype(np.float64)

        keys = np.stack([mid_bin, off_bin], axis=0).T  # (n_pairs, 2)
        return keys

    def _group_by_key(
        self, keys: np.ndarray
    ) -> Dict[tuple, np.ndarray]:
        """
        ビンキー -> ペアインデックス配列 のマッピングを返す。
        (参考用; 実累積ループ内では np.unique 直接使用)
        """
        unique_keys, inv = np.unique(keys, return_inverse=True, axis=0)
        mapping: Dict[tuple, np.ndarray] = {}
        for k_idx, uk in enumerate(unique_keys):
            mask = np.where(inv == k_idx)[0]
            mapping[(float(uk[0]), float(uk[1]))] = mask
        return mapping

    # ------------------------------------------------------------------
    # 2. Cross-correlation kernel
    # ------------------------------------------------------------------

    def _cc_nfft(self, n_t: int, max_lag_samples: int) -> int:
        """線形相関に十分な FFT 長を返す。"""
        return next_fast_len(n_t + max_lag_samples)

    def _cc_shot_spectra(
        self,
        z: np.ndarray,
        nfft: int,
        normalize: str,
        whiten_water_level: float,
        dtype: type,
    ) -> np.ndarray:
        """
        1 ショットの全トレースの rFFT スペクトラを計算する。

        Parameters
        ----------
        z : np.ndarray, shape (n_ch, n_t_win)
            時間窓済みのトレース (float32)。
        nfft : int
            FFT 長。
        normalize : str
            "whiten" の場合、スペクトラを振幅で割る (水位付き)。
            "trace" / "none" の場合はそのまま。
        whiten_water_level : float
            whitening 時の水位。
        dtype : type
            入力の dtype (float32 想定)。

        Returns
        -------
        Z : np.ndarray, shape (n_ch, n_freq), complex64
        """
        z_f32 = z.astype(np.float32)
        Z = rfft(z_f32, n=nfft, axis=1).astype(np.complex64)

        if normalize == "whiten":
            amp = np.abs(Z).astype(np.float64)
            amp_safe = np.maximum(amp, whiten_water_level)
            Z = (Z / amp_safe).astype(np.complex64)

        return Z

    def _cc_pair_spectra(
        self,
        Z: np.ndarray,
        i_idx: np.ndarray,
        j_idx: np.ndarray,
        pair_chunk: int,
    ):
        """
        ペアごとの cross-spectrum S_ij = conj(Z_i) * Z_j を
        チャンク単位で生成するジェネレータ。

        Parameters
        ----------
        Z : np.ndarray, shape (n_ch, n_freq), complex64
            ショットの全トレーススペクトラ。
        i_idx : np.ndarray  — 仮想震源インデックス
        j_idx : np.ndarray  — 仮想受振器インデックス
        pair_chunk : int
            1 チャンクのペア数。

        Yields
        ------
        (slice, spectra_chunk) : tuple
            spectra_chunk: shape (chunk_size, n_freq), complex64
            S_ij(omega) = conj(Z[i]) * Z[j]
            仮想震源トレースが先行 (causal lag に対応)
        """
        n_pairs = len(i_idx)
        n_freq = Z.shape[1]

        for start in range(0, n_pairs, pair_chunk):
            end = min(start + pair_chunk, n_pairs)
            ii = i_idx[start:end]
            jj = j_idx[start:end]
            # conj(Z_virtual_source) * Z_virtual_receiver
            spectra_chunk = (
                np.conj(Z[ii].astype(np.complex64))
                * Z[jj].astype(np.complex64)
            )
            yield slice(start, end), spectra_chunk

    # ------------------------------------------------------------------
    # 3. Frequency-domain accumulator
    #    (クラス _CcAccumulator として定義済み)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 4. Pseudo gather construction
    # ------------------------------------------------------------------

    def _cc_build_gathers(
        self,
        acc_traces: Dict[tuple, np.ndarray],
        acc_counts: Dict[tuple, int],
        *,
        min_fold: int,
        min_traces: int,
    ) -> Tuple[Dict[float, np.ndarray], Dict[float, np.ndarray], Dict[float, np.ndarray]]:
        """
        bin key (mid, off) の CC トレースを midpoint でグループ化し、
        offset 順にソートして pseudo gather を構築する。

        Parameters
        ----------
        acc_traces : dict[tuple, np.ndarray]
            bin key -> (n_lag,) CC トレース。
        acc_counts : dict[tuple, int]
            bin key -> fold。
        min_fold : int
            bin の最小 fold。
        min_traces : int
            midpoint ごとの最小トレース数。

        Returns
        -------
        gathers : dict[float, np.ndarray]  — midpoint -> (n_tr, n_lag)
        offsets : dict[float, np.ndarray]  — midpoint -> (n_tr,)
        fold : dict[float, np.ndarray]      — midpoint -> (n_tr,)
        """
        # midpoint ごとに (offset, trace, count) を集約
        mid_data: Dict[float, List[Tuple[float, np.ndarray, int]]] = {}

        for (mid, off), trace in acc_traces.items():
            count = acc_counts.get((mid, off), 0)
            if count < min_fold:
                continue
            mid_data.setdefault(mid, []).append((off, trace, count))

        gathers: Dict[float, np.ndarray] = {}
        offsets: Dict[float, np.ndarray] = {}
        fold: Dict[float, np.ndarray] = {}

        for mid, items in mid_data.items():
            if len(items) < min_traces:
                continue

            items.sort(key=lambda x: x[0])  # offset 順

            traces_arr = np.stack([it[1] for it in items], axis=0)
            off_arr = np.array([it[0] for it in items], dtype=float)
            fold_arr = np.array([it[2] for it in items], dtype=int)

            gathers[mid] = traces_arr
            offsets[mid] = off_arr
            fold[mid] = fold_arr

        return gathers, offsets, fold

    def _cc_compute_interval(self, offsets_dict: Dict[float, np.ndarray]) -> float:
        """
        全 pseudo gather の offset spacing の中央値を interval として返す。
        dispersion_curve では d を full offset として scale=1.0 で用いるため、
        interval = median(diff(offsets)) が dx に相当する。
        """
        spacings: list[float] = []
        for off_arr in offsets_dict.values():
            if len(off_arr) >= 2:
                diffs = np.diff(off_arr)
                spacings.extend(diffs[diffs > 0].tolist())

        if len(spacings) == 0:
            warn_val = 0.0
            try:
                # 既定 interval からのフォールバック
                warn_val = float(self.datalist[0].interval) if hasattr(self, "datalist") else 0.0
            except Exception:
                warn_val = 0.0
            print(
                "CMP-CC: offset spacing を計算できませんでした"
                f"(散在 offset が不足)。フォールバック interval={warn_val}"
            )
            return warn_val

        return float(np.median(spacings))

    # ------------------------------------------------------------------
    # 5. Storage and promotion
    # ------------------------------------------------------------------

    def _cc_store(
        self,
        *,
        gathers: Dict[float, np.ndarray],
        offsets: Dict[float, np.ndarray],
        targets: np.ndarray,
        fold: Dict[float, np.ndarray],
        interval: float,
        meta: dict,
    ) -> None:
        """CMP-CC 結果を self.cmp_cc_* 属性に格納する。"""
        self.cmp_cc_gathers = gathers
        self.cmp_cc_offsets = offsets
        self.cmp_cc_targets = targets
        self.cmp_cc_fold = fold
        self.cmp_cc_interval = interval
        self.cmp_cc_meta = meta
        # 無効トレース除外の QC 記録用コンテナ。
        # 実際の中身は dispersion_curve(gather="cc") が target ごとに書き込む
        # (GroupDispersion._apply_cc_trace_filter)。新しい cmp_cc() 実行は
        # 過去の QC を無効化するため、ここで空に戻す。
        self.cmp_cc_qc: Dict[float, dict] = {}

    def _cc_promote_to_cmp(
        self,
        gathers: Dict[float, np.ndarray],
        offsets: Dict[float, np.ndarray],
        targets: np.ndarray,
        fold: Dict[float, np.ndarray],
        interval: float,
    ) -> None:
        """
        CMP-CC 結果を self.cmp / self.offsets / self.targets に
        半オフセット変換 (offsets → /2) して上書きする。

        注意: dispersion_curve(gather="cmp") は half-offset + scale=2.0 を
        仮定しているため、half-offset = full_offset / 2 に変換する必要がある。
        """
        self.cmp = {mid: arr.copy() for mid, arr in gathers.items()}
        self.offsets = {mid: off / 2.0 for mid, off in offsets.items()}
        self.targets = targets.copy()
        # interval は full offset spacing → half-offset spacing は interval/2
        self.interval = interval / 2.0
        print(
            "CMP-CC: promote_to_cmp=True により self.cmp / self.offsets / "
            "self.targets を上書きしました (full offset → half offset ÷2)。"
        )

    # ------------------------------------------------------------------
    # 6. Plotting
    # ------------------------------------------------------------------

    def _cc_plot(
        self,
        gathers: Dict[float, np.ndarray],
        offsets: Dict[float, np.ndarray],
        targets: np.ndarray,
        fs: float,
        t_lag: list[float],
        *,
        show: bool,
        save_name: str | None,
        plot_mode: str,
        **kw,
    ) -> None:
        """既存 cmp_image を使って CMP-CC gather を描画する。"""
        self._ensure_plotter()
        color = kw.pop("color", "black")
        self.cmp_image(
            gathers,
            offsets,
            fs,
            targets.tolist(),
            t_lag,
            show=show,
            save_name=save_name,
            color=color,
            plot_mode=plot_mode,
            **kw,
        )

    # ------------------------------------------------------------------
    # 7. Source coordinate resolution helpers
    # ------------------------------------------------------------------

    def _cc_notify_source_fallback(self, datalist: list) -> None:
        """
        datalist 内で self.source (測線座標) が未設定のショットがあり、
        self.source_x を代用する場合に警告を出す。
        CmpGathering._notify_hitpoint_coordinate_mix と同様の PATTERNS。
        """
        from src.mixins.single.cmp_params import _is_unset

        without = [
            str(getattr(sp, "name", f"index{i}"))
            for i, sp in enumerate(datalist)
            if _is_unset(getattr(sp, "source", None))
        ]

        # 全件保持 / 全件未設定なら座標系は揃っているので通知不要
        if not without or len(without) == len(datalist):
            return

        n_with = len(datalist) - len(without)
        print(
            "CMP-CC: datalist 内で震源位置の座標系が混在しています "
            f"({n_with}/{len(datalist)} 件が self.source を保持)。"
        )
        print(
            "  self.source を持たない以下のデータは self.source_x を代用して"
            "続行します: " + ", ".join(without)
        )
        print(
            "  orient 決定には相対位置のみが必要なため、座標系の違いが"
            "向き反転を起こすことはありませんが、配置の局所歪が生じる場合があります。"
        )

    def _cc_resolve_source(self, sp) -> float:
        """
        SingleProcesser から震源位置を取得する。
        self.source を優先し、未設定なら self.source_x を代用 (警告は1回のみ)。
        """
        from src.io.params import resolve_source

        # 代用の規則 (source が無ければ source_x を弧長として読む) は
        # ``src/io/params.resolve_source`` が持つ (00_vocabulary.md §3)。
        return resolve_source(sp)