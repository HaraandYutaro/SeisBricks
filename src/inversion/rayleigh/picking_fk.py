"""Rayleigh 分散の固定 k の稜線追跡（P-K）。

責務:
  - AGC を掛けた写しの振幅スペクトルの和 ΣA(f) から「エネルギーのある周波数」を決める（step 1）
  - 波数 k–周波数 f の像 P(f, k) を作る（step 2。``dispersion_curve`` の像を別の格子で見たもの）
  - 各 k で f 方向に最小 f の極大を探し、起点から k の両側へ群速度の上下限つきでたどる（step 3〜5）
  - 採用点を ``f_mesh`` の格子に寄せて ``RidgeBranch`` にまとめる（step 6）

出典と設計方針:
  - 仕様は ``archive/finished_tasks/rayleigh_recommended_picking/plan.md`` §8.8（D-35〜D-39）。step 1〜3・5 と
    低波数側の近似は試作（``_shared/reflection_migration`` の ``fk_picking/fk_picking.py``）を元にし、起点（step 4）と
    群速度の上下限 ``0.1·c ≤ U ≤ 1.5·c``・幅比の上限 0.7 は plan.md v1.3 の値にした。
  - 基本モードは各周波数で最も遅いので、固定 k では最小 f の極大を取る。低周波で c が急に下がる枝は
    f-k 面で k 軸にほぼ平行に走り、固定 k で横切ると鋭い極大になる。定 k（U＝∞）の偽の線は
    走査の向きと平行なので極大にならない。
  - AGC は ``TraceEditor.gain_AGC`` と同じ式を純関数で持つ（TraceEditor は使わない）。AGC の写しは
    帯判定だけに使い、像には AGC を掛けない元の波形を使う。
  - スペクトルの bin の選び方と単位振幅化は ``GroupDispersion._compute_fft`` と同じで、
    ``N·P(f, 2πf/c)`` は ``dispersion_curve`` の ``res(f, c)`` と一致する。
  - numpy と scipy（``scipy.signal.find_peaks``・``peak_widths``）だけで実装する。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.signal import find_peaks, peak_widths

from src.inversion.rayleigh.picking_ridge import RIDGE_MIN_LENGTH, RidgeBranch

#: step 1：ΣA(f) がその最大値のこの比以上の周波数を「エネルギーあり」とする。
FK_ENERGY_RATIO: float = 0.1
#: step 1：AGC の窓（サンプル数）と最大増幅率（研究側の前処理と同じ）。
FK_AGC_BATCHSIZE: int = 128
FK_AGC_CLIP: float = 10.0
#: step 2：波数格子の下端と刻み [rad/m]。上端は π/dx。
FK_K_MIN: float = 0.02
FK_K_STEP: float = 0.005
#: step 3：極大と認めるコヒーレンス（0〜1）の下限。
FK_MIN_COH: float = 0.3
#: step 3：その k の帯内断面の最大値に対する極大の高さの下限。
FK_REL_HEIGHT: float = 0.5
#: step 3：極大の prominence の下限。
FK_MIN_PROMINENCE: float = 0.05
#: step 4・5：半値幅 / f（幅比）の上限。これを超えた極大は「つぶれた」と見なす。
FK_MAX_WIDTH_REL: float = 0.7
#: step 5：群速度の上下限（U / c）。
FK_U_MIN_REL: float = 0.1
FK_U_MAX_REL: float = 1.5
#: step 5：群速度の傾きを測る採用点までの最小の k の幅（2π/L を単位とする）。
FK_U_SPAN_KRES: float = 0.25
#: step 5：隣の k へ移るときの |Δf| / f の上限（取れない k が続いたら (gap+1) 倍）。
FK_MAX_DF_STEP_REL: float = 0.15
#: step 5：取れない k が続いてよい幅（2π/L を単位とする）。
FK_MAX_GAP_KRES: float = 0.5
#: step 4：起点の f の許容差（主要周波数に対する比）と、k_s の近くで見る格子の数。
FK_SEED_TOL: float = 0.10
FK_SEED_SEARCH: int = 3
#: 受振器がこれ未満なら P-K を使わない（主ローブが k の有効域ほぼ全体に広がる）。
FK_MIN_RECEIVERS: int = 6
#: 近似（既定で切る）：最後の鋭い点から延ばしてよい k の幅（2π/L を単位とする）と、
#: 「像の高い帯」と見なす断面最大値に対する比。
FK_APPROX_MAX_KRES: float = 0.35
FK_PLATEAU_REL: float = 0.8


@dataclass
class FixedKPicks:
    """固定 k の追跡の生の点（k の昇順）。"""

    f: np.ndarray
    k: np.ndarray
    c: np.ndarray
    coh: np.ndarray
    approx: np.ndarray                     # 低波数側で近似した点
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.f.size)


def _empty_picks(**meta) -> FixedKPicks:
    e = np.empty(0)
    return FixedKPicks(f=e, k=e.copy(), c=e.copy(), coh=e.copy(),
                       approx=np.empty(0, dtype=bool), meta=dict(meta))


def agc_batch(traces: np.ndarray, batchsize: int = FK_AGC_BATCHSIZE,
              clip: float = FK_AGC_CLIP) -> np.ndarray:
    """``TraceEditor.gain_AGC`` と同じ式の AGC を掛けた写しを返す（入力は書き換えない）。

    batch ごとの最大振幅 ``bm`` と全体の最大振幅 ``mx`` から
    ``g = clip(mx / (bm + 1e-3·mx), 1, clip)`` を掛ける。
    """
    x = np.asarray(traces, dtype=float)
    n, m = x.shape
    mx = float(np.max(np.abs(x))) if x.size else 0.0
    if mx <= 0:
        return x.copy()
    pad = (-m) % batchsize
    a = np.pad(np.abs(x), ((0, 0), (0, pad)), "constant")
    bm = a.reshape(n, -1, batchsize).max(axis=2)
    g = np.clip(mx / (bm + 1e-3 * mx), 1.0, clip)
    return x * np.repeat(g[:, :, None], batchsize, axis=2).reshape(n, -1)[:, :m]


def _spectra_at(traces: np.ndarray, fs: float, f_mesh: np.ndarray, n_fft: int) -> np.ndarray:
    """``_compute_fft`` と同じく、``f_mesh`` に最も近い bin の複素スペクトル ``(n_f, n_traces)``。"""
    spec = np.fft.rfft(np.asarray(traces, dtype=float), n=int(n_fft), axis=1)
    freqs = np.fft.rfftfreq(int(n_fft), 1.0 / float(fs))
    idx = np.array([int(np.argmin(np.abs(freqs - f))) for f in np.asarray(f_mesh, dtype=float)])
    return spec[:, idx].T


def spectral_energy_mask(
    traces: np.ndarray, fs: float, f_mesh: np.ndarray, *, n_fft: int,
    ratio: float = FK_ENERGY_RATIO, agc: bool = True,
    batchsize: int = FK_AGC_BATCHSIZE, clip: float = FK_AGC_CLIP,
) -> Tuple[np.ndarray, np.ndarray]:
    """step 1：``ΣA(f) = Σ_n |S_n(f)|``（AGC を掛けた写し）と ``ΣA ≥ ratio·max ΣA`` のマスクを返す。"""
    x = agc_batch(traces, batchsize, clip) if agc else np.asarray(traces, dtype=float)
    sa = np.abs(_spectra_at(x, fs, f_mesh, n_fft)).sum(axis=1)
    smax = float(np.max(sa)) if sa.size else 0.0
    if smax <= 0:
        return np.zeros(sa.shape, dtype=bool), sa
    return sa >= ratio * smax, sa


def fk_image(
    traces: np.ndarray, offsets: Sequence[float], fs: float,
    f_mesh: np.ndarray, k_mesh: np.ndarray, *, n_fft: int,
) -> np.ndarray:
    """step 2：``P(f, k) = |Σ_n W_n(f)·exp(+i k d_n)| / N``（0〜1 のコヒーレンス）、形は ``(n_f, n_k)``。

    ``W`` は ``_compute_fft`` と同じ単位振幅化（``max(|S|, max(max|S|, 1)·1e-12)`` で割る）。
    """
    sp = _spectra_at(traces, fs, f_mesh, n_fft)
    a = np.abs(sp)
    w = sp / np.maximum(a, max(float(a.max()) if a.size else 0.0, 1.0) * 1e-12)
    d = np.asarray(offsets, dtype=float)
    ph = np.exp(1j * np.outer(np.asarray(k_mesh, dtype=float), d))      # (n_k, N)
    return np.abs(w @ ph.T) / d.size


def _refine(prof: np.ndarray, i: int, f_mesh: np.ndarray) -> float:
    """放物線補間で極大の f を bin 以下に詰める。"""
    if 0 < i < prof.size - 1:
        y0, y1, y2 = prof[i - 1], prof[i], prof[i + 1]
        den = y0 - 2.0 * y1 + y2
        if den < 0:
            return float(f_mesh[i] + 0.5 * (y0 - y2) / den * (f_mesh[1] - f_mesh[0]))
    return float(f_mesh[i])


def _candidates(P, f_mesh, k_mesh, f_ok, c_range, *, min_coh, rel_height, min_prom):
    """step 3：k ごとの候補 (f, 高さ, 幅比, 帯内の断面)。f は昇順。"""
    df = float(f_mesh[1] - f_mesh[0])
    empty = np.empty(0)
    out = []
    for j in range(k_mesh.size):
        raw = P[:, j]
        c_of_f = 2.0 * np.pi * f_mesh / k_mesh[j]
        use = f_ok & (c_of_f >= c_range[0]) & (c_of_f <= c_range[1])
        prof = np.where(use, raw, 0.0)
        pmax = float(prof.max())
        if pmax < min_coh:
            out.append((empty, empty, empty, prof))
            continue
        # 埋める前の raw で探し、帯外の極大を捨てる（埋めると帯の端が偽の極大になる）
        idx, _ = find_peaks(raw, height=max(min_coh, rel_height * pmax), prominence=min_prom)
        idx = idx[use[idx]]
        if idx.size == 0:
            out.append((empty, empty, empty, prof))
            continue
        wid = peak_widths(raw, idx, rel_height=0.5)[0] * df
        ff = np.array([_refine(raw, int(i), f_mesh) for i in idx])
        out.append((ff, raw[idx], wid / np.maximum(ff, 1e-9), prof))
    return out


def track_fixed_k(
    P: np.ndarray, f_mesh: np.ndarray, k_mesh: np.ndarray, f_ok: np.ndarray, *,
    c_range: Tuple[float, float], L: float,
    seed_f: Optional[float] = None, seed_c: Optional[float] = None,
    min_coh: float = FK_MIN_COH, rel_height: float = FK_REL_HEIGHT,
    min_prominence: float = FK_MIN_PROMINENCE, max_width_rel: float = FK_MAX_WIDTH_REL,
    u_min_rel: float = FK_U_MIN_REL, u_max_rel: float = FK_U_MAX_REL,
    u_span_kres: float = FK_U_SPAN_KRES, max_df_step_rel: float = FK_MAX_DF_STEP_REL,
    max_gap_kres: float = FK_MAX_GAP_KRES, seed_tol: float = FK_SEED_TOL,
    seed_search: int = FK_SEED_SEARCH, approx: bool = False,
    approx_max_kres: float = FK_APPROX_MAX_KRES, plateau_rel: float = FK_PLATEAU_REL,
) -> FixedKPicks:
    """step 3〜5：固定 k ごとに最小 f の極大を取り、起点から k の両側へたどる。

    起点（step 4）：``seed_f``・``seed_c``（主要周波数と、その行の最大振幅の c）があれば
    ``k_s = 2π·seed_f/seed_c`` に近い k の格子を ±``seed_search`` 個まで近い順に見て、
    ``|f − seed_f| ≤ seed_tol·seed_f`` かつ幅比 ≤ ``max_width_rel`` の候補が最初に見つかった k で、
    seed_f に最も近いものを起点にする（``meta["seed"]="dominant"``）。無ければ ``k ≥ 2π/L`` の
    各 k の最小 f の候補のうち幅比 ≤ ``max_width_rel`` で高さ最大のもの（``"sharpest"``）。

    追跡（step 5）：各 k で、f が逆向きに動かない・群速度の上下限・連続・鋭さを満たす候補のうち
    最小 f を取る。群速度は、同じ向きの追跡で採用済みの点（起点を含む）のうち今の k から
    ``u_span_kres·2π/L`` 以上離れた最も近い点との傾き ``U = 2π(f − f_a)/(k − k_a)`` で測り、
    ``u_min_rel·c ≤ U ≤ u_max_rel·c``。そのような点がまだ無ければ直前の点との ``U ≤ u_max_rel·c``
    だけを課す。k の小さい側は ``k < 2π/L`` で打ち切る。

    ``approx=True`` のときだけ、低波数側で鋭い候補が無ければ像の高い帯のうち直前の f に最も近い点で
    近似する（``approx`` の印つき。plan.md D-37。既定で切る）。

    Returns
    -------
    FixedKPicks（k の昇順）。起点が無ければ空で、``meta["skipped"] = "no_seed"``。
    """
    P = np.asarray(P, dtype=float)
    f_mesh = np.asarray(f_mesh, dtype=float)
    k_mesh = np.asarray(k_mesh, dtype=float)
    f_ok = np.asarray(f_ok, dtype=bool)
    if P.shape != (f_mesh.size, k_mesh.size):
        raise ValueError(f"P.shape {P.shape} != (f_mesh.size, k_mesh.size) "
                         f"{(f_mesh.size, k_mesh.size)}")
    nk = k_mesh.size
    k_res = 2.0 * np.pi / float(L)
    dk = float(k_mesh[1] - k_mesh[0])
    max_gap = int(round(max_gap_kres * k_res / dk))
    span = u_span_kres * k_res
    ap_dk = approx_max_kres * k_res
    cand = _candidates(P, f_mesh, k_mesh, f_ok, c_range, min_coh=min_coh,
                       rel_height=rel_height, min_prom=min_prominence)

    # ---------------- step 4 起点 ----------------
    j0, i0, seed = None, None, None
    if seed_f is not None and seed_c is not None and seed_c > 0:
        k_s = 2.0 * np.pi * float(seed_f) / float(seed_c)
        jn = int(np.argmin(np.abs(k_mesh - k_s)))
        near = [j for j in range(jn - seed_search, jn + seed_search + 1) if 0 <= j < nk]
        near.sort(key=lambda j: abs(k_mesh[j] - k_s))
        for j in near:
            ff, _hh, wr, _p = cand[j]
            ok = np.flatnonzero((np.abs(ff - seed_f) <= seed_tol * seed_f) & (wr <= max_width_rel))
            if ok.size:
                j0, i0 = j, int(ok[np.argmin(np.abs(ff[ok] - seed_f))])
                seed = "dominant"
                break
    if j0 is None:
        best = -1.0
        for j, (ff, hh, wr, _p) in enumerate(cand):
            if ff.size and wr[0] <= max_width_rel and k_mesh[j] >= k_res and hh[0] > best:
                best, j0, i0 = float(hh[0]), j, 0
        if j0 is not None:
            seed = "sharpest"
    if j0 is None:
        return _empty_picks(skipped="no_seed", k_res=k_res)

    # ---------------- step 5 追跡 ----------------
    pts = {j0: (float(cand[j0][0][i0]), float(cand[j0][1][i0]), False)}
    for step in (-1, +1):                       # -1：低波数側、+1：高波数側
        chain = [(float(k_mesh[j0]), pts[j0][0])]
        f_prev, j_prev, gap = pts[j0][0], j0, 0
        k_sharp = float(k_mesh[j0])
        j = j0 + step
        while 0 <= j < nk:
            k = float(k_mesh[j])
            if step < 0 and k < k_res:
                break
            ff, hh, wr, prof = cand[j]
            take = None
            if ff.size:
                c_here = 2.0 * np.pi * ff / k
                ok = (ff - f_prev) * step >= -1e-9
                ok &= np.abs(ff - f_prev) <= max_df_step_rel * f_prev * (gap + 1)
                ok &= wr <= max_width_rel
                anchor = None
                for ka, fa in reversed(chain):  # 今の k に近い順
                    if abs(k - ka) >= span:
                        anchor = (ka, fa)
                        break
                if anchor is not None:
                    u = 2.0 * np.pi * (ff - anchor[1]) / (k - anchor[0])
                    ok &= (u >= u_min_rel * c_here) & (u <= u_max_rel * c_here)
                else:
                    u = 2.0 * np.pi * np.abs(ff - f_prev) / abs(k - float(k_mesh[j_prev]))
                    ok &= u <= u_max_rel * c_here
                if np.any(ok):
                    sel = np.flatnonzero(ok)
                    i = int(sel[np.argmin(ff[sel])])     # 最小 f（＝その k で最小 c）
                    take = (float(ff[i]), float(hh[i]), False)
            if (take is None and approx and step < 0 and k_sharp - k <= ap_dk
                    and float(prof.max()) >= min_coh):
                hi = np.flatnonzero((prof >= plateau_rel * prof.max()) & (f_mesh <= f_prev + 1e-9))
                if hi.size:
                    i = int(hi[np.argmin(f_prev - f_mesh[hi])])
                    fa = float(f_mesh[i])
                    if abs(fa - f_prev) <= max_df_step_rel * f_prev * (gap + 1):
                        take = (fa, float(prof[i]), True)
            if take is None:
                gap += 1
                if gap > max_gap:
                    break
            else:
                pts[j] = take
                chain.append((k, take[0]))
                f_prev, j_prev, gap = take[0], j, 0
                if not take[2]:
                    k_sharp = k
            j += step

    js = np.array(sorted(pts))
    f = np.array([pts[j][0] for j in js])
    k = k_mesh[js]
    return FixedKPicks(
        f=f, k=k, c=2.0 * np.pi * f / k,
        coh=np.array([pts[j][1] for j in js]),
        approx=np.array([pts[j][2] for j in js], dtype=bool),
        meta={"seed": seed, "k_res": k_res, "j_seed": int(j0), "k_seed": float(k_mesh[j0])},
    )


def fixed_k_to_branch(
    picks: FixedKPicks, f_mesh: np.ndarray, *, energy_band_hz=None,
) -> RidgeBranch:
    """step 6：近似でない点を ``f_mesh`` の格子に寄せて ``RidgeBranch`` にする。

    ``|f − f_mesh[i]| ≤ Δf/2`` の点の c の中央値を c、コヒーレンスの中央値を ``amp`` にする。
    ``meta["f_index"]`` は入れない（R3n の走査が P-C の帯内の index として読むキー。D-34）。
    """
    f_mesh = np.asarray(f_mesh, dtype=float)
    keep = ~np.asarray(picks.approx, dtype=bool)
    f_raw, c_raw = picks.f[keep], picks.c[keep]
    coh_raw, k_raw = picks.coh[keep], picks.k[keep]
    half = 0.5 * float(f_mesh[1] - f_mesh[0])
    fi, cc, aa, kk = [], [], [], []
    for i, fm in enumerate(f_mesh):
        sel = np.abs(f_raw - fm) <= half
        if np.any(sel):
            fi.append(i)
            cc.append(float(np.median(c_raw[sel])))
            aa.append(float(np.median(coh_raw[sel])))
            kk.append(float(np.median(k_raw[sel])))
    fi_arr = np.array(fi, dtype=int)
    return RidgeBranch(
        f=f_mesh[fi_arr], c=np.array(cc, dtype=float), amp=np.array(aa, dtype=float),
        label="B1",
        meta={"method": "fixed_k", "seed": picks.meta.get("seed"),
              "f_mesh_index": fi_arr.tolist(), "k": kk, "n_raw": int(f_raw.size),
              "energy_band_hz": energy_band_hz},
    )


def fixed_k_ridge(
    traces: np.ndarray, offsets: Sequence[float], fs: float,
    f_mesh: np.ndarray, c_mesh: np.ndarray, *,
    dx: float, n_receivers: int, n_fft: int,
    amp: Optional[np.ndarray] = None, res_fc: Optional[np.ndarray] = None,
    band: Optional[Tuple[int, int]] = None,
) -> Tuple[Optional[RidgeBranch], dict]:
    """step 1〜6 をまとめた P-K。mixin はこれだけを呼ぶ。

    Parameters
    ----------
    traces, offsets : 分散像を作ったのと同じ波形と、位相に使う距離（``dispersion_curve`` の ``d``）。
    f_mesh, c_mesh : 分散像の格子。
    dx, n_receivers : mixin の ``dx_arg``・``nr_arg``。``L = (n_receivers − 1)·dx``。
    n_fft : ``dispersion_curve`` のゼロ詰め後の長さ（``traces.shape[1] + zeropadding``）。
    amp, res_fc, band : 起点用。正規化前の振幅、``(n_f, n_c)`` の分散像、P-C のエネルギー帯 ``[i0, i1)``。
        どれかが無ければ起点は "sharpest" だけを探す。

    Returns
    -------
    (branch, meta)。branch は採れなければ None で、``meta["fallback"]`` に理由
    （``"n_receivers"`` / ``"no_seed"`` / ``"too_short"``）を入れる。meta のキーは
    ``seed``、``fallback``、``energy_band_hz``、``n_raw``。
    """
    meta = {"seed": None, "fallback": None, "energy_band_hz": None, "n_raw": 0}
    if n_receivers is None or int(n_receivers) < FK_MIN_RECEIVERS:
        meta["fallback"] = "n_receivers"
        return None, meta
    f_mesh = np.asarray(f_mesh, dtype=float)
    c_mesh = np.asarray(c_mesh, dtype=float)
    L = (int(n_receivers) - 1) * float(dx)

    f_ok, _sa = spectral_energy_mask(traces, fs, f_mesh, n_fft=n_fft)
    if np.any(f_ok):
        meta["energy_band_hz"] = [float(f_mesh[f_ok].min()), float(f_mesh[f_ok].max())]
    k_mesh = np.arange(FK_K_MIN, np.pi / float(dx), FK_K_STEP)
    P = fk_image(traces, offsets, fs, f_mesh, k_mesh, n_fft=n_fft)

    seed_f = seed_c = None
    if amp is not None and res_fc is not None and band is not None:
        i0, i1 = band
        amp = np.asarray(amp, dtype=float)
        if i1 > i0 and amp.shape == f_mesh.shape:
            i_s = int(i0) + int(np.argmax(amp[i0:i1]))
            seed_f = float(f_mesh[i_s])
            seed_c = float(c_mesh[int(np.argmax(np.asarray(res_fc)[i_s, :]))])

    picks = track_fixed_k(P, f_mesh, k_mesh, f_ok,
                          c_range=(float(c_mesh[0]), float(c_mesh[-1])), L=L,
                          seed_f=seed_f, seed_c=seed_c)
    meta["seed"] = picks.meta.get("seed")
    if picks.n == 0:
        meta["fallback"] = "no_seed"
        return None, meta
    branch = fixed_k_to_branch(picks, f_mesh, energy_band_hz=meta["energy_band_hz"])
    meta["n_raw"] = int(branch.meta["n_raw"])
    if branch.n < RIDGE_MIN_LENGTH:
        meta["fallback"] = "too_short"
        return None, meta
    return branch, meta
