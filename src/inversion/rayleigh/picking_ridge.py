"""Rayleigh 分散像のリッジ追跡（P-C）と CMP 間整合（P-E）。

責務:
  - 分散像 ``res[i, j]``（i＝周波数、j＝位相速度）から基本モードの稜線を追う（P-C）
  - 全 CMP の稜線を CMP 方向に照合し、横方向に外れた点を落とす（P-E）
  - 震源エネルギー帯 ``[i0, i1)`` を求める
  - 稜線の両端から、波長がほぼ一定の偽の線と急な跳びを除く（``trim_steep_ends``。研究側には無い）
  - 硬い表層の地盤で、稜線が基本モードを外れているとき、最も遅い区間に切り替える
    （``slowest_segment``・``prefer_slowest_segment``。研究側には無い）

出典と設計方針:
  - 研究側 ``research_rayleigh2d/scripts/picking.py`` の ``Branch``・``slice_peaks``・
    ``track_fundamental``・``enforce_cmp_consistency`` と ``find_highc_cmp.py`` の
    ``energetic_range`` を、名前・定数・処理順を変えずに移したもの。レポート表 4.2（p.26）の
    P-C・P-E の手続きに対応する。研究側の ``picks.npz`` と完全一致することを確かめてある。
  - ``nyquist_band_limits`` は ``picking_qc`` のものを import して使い、式を写さない。
  - numpy と scipy（``scipy.signal.find_peaks``）だけで実装する。
  - 分散像の向きは ``res.shape == (f_mesh.size, c_mesh.size)`` を要求し、違えば ``ValueError``。
    向きをそろえるのは呼び出し側の責務。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy.signal import find_peaks

from src.inversion.rayleigh.picking_qc import nyquist_band_limits

#: 周波数スライス内で極大を極大と認める振幅比（そのスライスの最大値に対して）。
PEAK_MIN_REL_HEIGHT: float = 0.35
#: 隣接する極大を同じ分枝と見なす相対速度差（``|dc|/c <= この値``）。
RIDGE_LINK_REL_JUMP: float = 0.18
#: 分枝として採用する最低連結長（周波数点数）。
RIDGE_MIN_LENGTH: int = 5
#: 稜線が ``c_min(f) = 2 f dx`` の この倍以下に貼り付いたら打ち切る。
ALIAS_STOP_FACTOR: float = 1.02
#: 両端の除去：``d ln c / d ln f`` がこの値を超えたら、そこで打ち切る（波長一定の線は 1）。
TRIM_SLOPE_MAX: float = 0.7
#: 両端の除去：傾きを回帰で求める窓の半幅（``ln f``。前後 約 12 %）。
TRIM_HALF_WINDOW: float = 0.12
#: 両端の除去：残った点がこれより少なければ除去しない。
TRIM_MIN_POINTS: int = 8
#: 両端の除去：残った点の周波数の比（最高 / 最低）がこれより小さければ除去しない。
TRIM_MIN_F_RATIO: float = 1.15
#: 最も遅い区間：隣の周波数との速度の跳び（``|Δ ln c|``）がこれを超えたら区間を分ける。
SEGMENT_REL_JUMP: float = 0.08
#: 最も遅い区間：区間内の震源振幅の最大が、全体の最大のこの割合に満たなければ使わない。
SEGMENT_MIN_AMP: float = 0.3
#: P-E：CMP 方向の移動中央値からの相対ずれの上限。
PE_REL_TOL: float = 0.25
#: P-E：CMP 方向の移動中央値の窓（CMP 本数）。
PE_WINDOW: int = 5
#: 震源エネルギー帯の判定（QC の ``min_energy_ratio`` と同じ値）。
ENERGY_RATIO: float = 0.05


@dataclass
class RidgeBranch:
    """1 本の分枝（研究側 ``Branch`` の ``f``・``c``・``amp``・``label``・``meta`` と ``n`` だけ）。"""

    f: np.ndarray
    c: np.ndarray
    amp: np.ndarray                        # 各点のリッジ振幅（スライス最大との比）
    label: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.f.size)


def _check_shape(res: np.ndarray, f_mesh: np.ndarray, c_mesh: np.ndarray) -> None:
    if res.ndim != 2 or res.shape != (f_mesh.size, c_mesh.size):
        raise ValueError(
            f"res.shape must be (len(f_mesh), len(c_mesh)) = "
            f"({f_mesh.size}, {c_mesh.size}), got {res.shape}")


def energetic_band(amp: np.ndarray, ratio: float = ENERGY_RATIO) -> tuple[int, int]:
    """``amp >= ratio * max(amp)`` の最長の連続区間 ``[i0, i1)``。

    該当が無い・全 NaN・最大が 0 以下のときは全帯域 ``(0, len(amp))`` を返す。
    """
    a = np.asarray(amp, dtype=float)
    if not np.any(np.isfinite(a)) or np.nanmax(a) <= 0:
        return 0, int(a.size)
    with np.errstate(invalid="ignore"):
        ok = a >= ratio * float(np.nanmax(a))
    best, i = (0, 0), 0
    while i < ok.size:
        if ok[i]:
            j = i
            while j < ok.size and ok[j]:
                j += 1
            if j - i > best[1] - best[0]:
                best = (i, j)
            i = j
        else:
            i += 1
    return best if best[1] > best[0] else (0, int(a.size))


def slice_peaks(
    res: np.ndarray, f_mesh: np.ndarray, c_mesh: np.ndarray, *,
    dx: float, n_receivers: int,
    min_rel_height: float = PEAK_MIN_REL_HEIGHT,
    c_max_limit: Optional[float] = None,
) -> list[np.ndarray]:
    """各周波数スライスの極大点の速度 index を返す（Nyquist 有効域内のみ）。

    研究側 ``picking.py: slice_peaks``。極大は、有効域内の最大値の ``min_rel_height`` 倍以上のものだけ。
    """
    res = np.asarray(res, dtype=float)
    f_mesh = np.asarray(f_mesh, dtype=float)
    c_mesh = np.asarray(c_mesh, dtype=float)
    _check_shape(res, f_mesh, c_mesh)
    cmin_arr, cmax_arr = nyquist_band_limits(f_mesh, dx, n_receivers)
    out: list[np.ndarray] = []
    for i in range(f_mesh.size):
        sl = res[i, :]
        if not np.any(np.isfinite(sl)) or np.nanmax(sl) <= 0:
            out.append(np.empty(0, dtype=int))
            continue
        ok = (c_mesh >= cmin_arr[i]) & (c_mesh <= cmax_arr[i])
        if c_max_limit is not None:
            ok &= c_mesh <= c_max_limit
        if not np.any(ok):
            out.append(np.empty(0, dtype=int))
            continue
        masked = np.where(ok, sl, -np.inf)
        thr = min_rel_height * float(np.max(masked[np.isfinite(masked)]))
        idx, _ = find_peaks(np.where(np.isfinite(masked), masked, -1e30), height=thr)
        out.append(np.asarray(idx, dtype=int))
    return out


def track_fundamental(
    res: np.ndarray, f_mesh: np.ndarray, c_mesh: np.ndarray, *,
    dx: float, n_receivers: int,
    min_rel_height: float = PEAK_MIN_REL_HEIGHT,
    link_rel_jump: float = RIDGE_LINK_REL_JUMP,
    c_max_limit: Optional[float] = None,
    start_index: Optional[int] = None,
) -> RidgeBranch:
    """P-C（基本モード版）：震源スペクトルのピーク周波数から双方向に辿る。

    研究側 ``picking.py: track_fundamental``。

    1. ``start_index``（省略時は帯の中央）の極大のうち振幅最大を起点にする。
       起点に極大が無ければ近傍へ広げる。
    2. 低周波側と高周波側へ、直前の c に最も近い極大を選んで伸ばす。
    3. ``|dc|/c > link_rel_jump``、または ``c <= ALIAS_STOP_FACTOR * c_min(f)`` で打ち切る。

    戻り値の ``meta["f_index"]`` は、渡した ``res`` の行 index（帯で切って渡したなら帯内の index）。
    極大がどこにも無ければ空の分枝を返す。
    """
    res = np.asarray(res, dtype=float)
    f_mesh = np.asarray(f_mesh, dtype=float)
    c_mesh = np.asarray(c_mesh, dtype=float)
    _check_shape(res, f_mesh, c_mesh)
    peaks = slice_peaks(res, f_mesh, c_mesh, dx=dx, n_receivers=n_receivers,
                        min_rel_height=min_rel_height, c_max_limit=c_max_limit)
    cmin_arr, _ = nyquist_band_limits(f_mesh, dx, n_receivers)
    i_start = (int(start_index) if start_index is not None
               else int(f_mesh.size // 2))
    start = None
    for off in range(f_mesh.size):                 # 起点に極大が無ければ近傍へ
        for i in (i_start - off, i_start + off):
            if 0 <= i < f_mesh.size and peaks[i].size:
                j = int(peaks[i][int(np.argmax(res[i, peaks[i]]))])
                start = (i, j)
                break
        if start is not None:
            break
    if start is None:
        return RidgeBranch(f=np.empty(0), c=np.empty(0), amp=np.empty(0), label="B1")
    path = [start]
    for rng in (range(start[0] - 1, -1, -1), range(start[0] + 1, f_mesh.size)):
        c_prev = c_mesh[start[1]]
        for i in rng:
            cand = peaks[i]
            if cand.size == 0:
                break
            d = np.abs(c_mesh[cand] - c_prev) / max(c_prev, 1e-9)
            k = int(np.argmin(d))
            if d[k] > link_rel_jump:
                break
            c_new = float(c_mesh[int(cand[k])])
            # エイリアシング下限に貼り付いたら打ち切る（下限に沿った稜線は
            # エイリアシング境界そのもので、追い続けると高次分枝へ乗り移る）。
            if c_new <= cmin_arr[i] * ALIAS_STOP_FACTOR:
                break
            path.append((i, int(cand[k])))
            c_prev = c_new
    path = sorted(path, key=lambda t: t[0])
    fi = np.array([t[0] for t in path], dtype=int)
    ci = np.array([t[1] for t in path], dtype=int)
    smax = np.array([max(float(np.max(res[i])), 1e-30) for i in fi])
    amp = res[fi, ci] / smax
    return RidgeBranch(f=f_mesh[fi], c=c_mesh[ci], amp=amp, label="B1",
                       meta={"method": "track_fundamental", "f_index": fi.tolist()})


def _log_slope(f: np.ndarray, c: np.ndarray, half_window: float) -> np.ndarray:
    """各点の ``d ln c / d ln f``。``ln f`` の前後 ``half_window`` の直線回帰で求める。

    周波数の刻みが粗く窓が 5 点に満たなければ、近くの 5 点まで広げる。曲線全体が
    5 点未満なら 0 を返す（打ち切りの理由にしない）。
    """
    if f.size < 5:
        return np.zeros(f.size)
    lf, lc = np.log(f), np.log(c)
    a = np.searchsorted(lf, lf - half_window, side="left")
    b = np.searchsorted(lf, lf + half_window, side="right")
    first = np.clip(np.arange(f.size) - 2, 0, f.size - 5)
    a, b = np.minimum(a, first), np.maximum(b, first + 5)
    lf = lf - lf.mean()
    n = b - a

    def mean(v: np.ndarray) -> np.ndarray:
        s = np.concatenate(([0.0], np.cumsum(v)))
        return (s[b] - s[a]) / n

    mx, my = mean(lf), mean(lc)
    var = mean(lf * lf) - mx * mx
    cov = mean(lf * lc) - mx * my
    ok = var > 1e-8
    return np.where(ok, cov / np.where(ok, var, 1.0), 0.0)


def trim_steep_ends(
    f: np.ndarray, c: np.ndarray, *, f_start: float,
    slope_max: float = TRIM_SLOPE_MAX, half_window: float = TRIM_HALF_WINDOW,
    min_points: int = TRIM_MIN_POINTS, min_f_ratio: float = TRIM_MIN_F_RATIO,
) -> tuple[np.ndarray, bool]:
    """分散曲線の両端から、位相速度が周波数とともに急に上がる部分を除く。

    受振器が少ない CMP では、低周波側の稜線が波長 ``c/f`` のほぼ一定な線に乗ることがある。
    この線は ``d ln c / d ln f = 1`` で、群速度 ``c / (1 - d ln c / d ln f)`` が無限大になり、
    地盤の表面波ではありえない。``f_start``（震源の振幅が最大の周波数）から低周波側と
    高周波側へたどり、傾きが ``slope_max`` を超えた点で打ち切る。舗装などの板を伝わる
    曲げ波の傾きは約 0.5 なので、既定の 0.7 では残る。

    ``f_start`` 自体が急な部分にあれば、そこを抜けるまで高周波側へ起点を移す。

    Parameters
    ----------
    f, c : 昇順の周波数 [Hz] と位相速度 [m/s]。すべて有限で正。
    f_start : たどり始める周波数 [Hz]。

    Returns
    -------
    keep : bool 配列（1 つの連続区間）。
    fell_back : 残りが ``min_points`` 点未満か、周波数の比が ``min_f_ratio`` 未満になるため、
        除去をやめたら True。このとき ``keep`` はすべて True。
    """
    f = np.asarray(f, dtype=float)
    c = np.asarray(c, dtype=float)
    if f.shape != c.shape or f.ndim != 1:
        raise ValueError("f と c は同じ長さの 1 次元配列にしてください")
    if f.size == 0:
        return np.zeros(0, dtype=bool), False
    steep = _log_slope(f, c, half_window) > slope_max
    if not steep.any():
        return np.ones(f.size, dtype=bool), False

    start = int(np.argmin(np.abs(f - float(f_start))))
    while start < f.size and steep[start]:
        start += 1
    below = np.flatnonzero(steep[:start])
    above = np.flatnonzero(steep[start:])
    lo = int(below[-1]) + 1 if below.size else 0
    hi = start + int(above[0]) if above.size else f.size
    if hi - lo < min_points or f[hi - 1] / f[lo] < min_f_ratio:
        return np.ones(f.size, dtype=bool), True
    keep = np.zeros(f.size, dtype=bool)
    keep[lo:hi] = True
    return keep, False


def slowest_segment(
    res: np.ndarray, f_mesh: np.ndarray, c_mesh: np.ndarray, amp: np.ndarray, *,
    dx: float, n_receivers: int, energy_ratio: float = ENERGY_RATIO,
) -> Optional[RidgeBranch]:
    """分散像の最大点の列を跳びで区切り、位相速度が最も遅い区間を返す（無ければ None）。

    舗装のような硬い表層があると、高い周波数ほど高次モードの振幅が大きくなり、最大点の列は
    周波数とともに速い側へ跳ぶ。基本モードはどの周波数でも最も遅いので、最も遅い区間を取る。
    1 つの周波数からたどる ``track_fundamental`` と違い、起点の選び方に左右されない。軟らかい
    地盤では、振幅が最大の周波数が空間エイリアシングの下限より上に出て、起点にならないことがある。

    波長がほぼ一定の線（``trim_steep_ends`` を参照）、``TRIM_MIN_POINTS`` 点未満か周波数の比が
    ``TRIM_MIN_F_RATIO`` 未満の短い区間、震源の振幅が小さい区間は使わない。
    """
    res = np.asarray(res, dtype=float)
    f = np.asarray(f_mesh, dtype=float)
    c = np.asarray(c_mesh, dtype=float)
    amp = np.asarray(amp, dtype=float)
    _check_shape(res, f, c)
    lo, hi = nyquist_band_limits(f, dx, n_receivers)
    inside = (c >= ALIAS_STOP_FACTOR * lo[:, None]) & (c <= hi[:, None])
    masked = np.where(inside & np.isfinite(res), res, -np.inf)
    peak = np.argmax(masked, axis=1)
    top = c[peak]
    # 有効域の端に張り付いた最大点は、極大ではないので使わない
    padded = np.pad(masked, ((0, 0), (1, 1)), constant_values=-np.inf)
    rows = np.arange(f.size)
    inner = np.isfinite(padded[rows, peak]) & np.isfinite(padded[rows, peak + 2])
    a_max = float(np.nanmax(amp)) if np.isfinite(amp).any() else 0.0
    ok = inner & (f > 0) & (amp >= energy_ratio * a_max)
    cut = np.flatnonzero(
        (np.abs(np.diff(np.log(top))) > SEGMENT_REL_JUMP) | ~ok[1:] | ~ok[:-1]) + 1
    best: Optional[np.ndarray] = None
    for q in np.split(np.arange(f.size), cut):
        if q.size < TRIM_MIN_POINTS or not ok[q].all():
            continue
        flat = np.flatnonzero(_log_slope(f[q], top[q], TRIM_HALF_WINDOW) <= TRIM_SLOPE_MAX)
        if flat.size == 0:
            continue
        q = q[max(np.split(flat, np.flatnonzero(np.diff(flat) > 1) + 1), key=len)]
        if (q.size < TRIM_MIN_POINTS or f[q[-1]] / f[q[0]] < TRIM_MIN_F_RATIO
                or amp[q].max() < SEGMENT_MIN_AMP * a_max):
            continue
        if best is None or np.median(top[q]) < np.median(top[best]):
            best = q
    if best is None:
        return None
    return RidgeBranch(f=f[best], c=top[best], amp=np.ones(best.size), label="B1",
                       meta={"method": "slowest_segment", "f_index": best.tolist()})


def follows_segment(ridge: RidgeBranch, segment: RidgeBranch) -> bool:
    """``ridge`` が ``segment``（``slowest_segment``）の半分以上の周波数で、同じ速度を通るなら True。

    同じ速度とは、差が ``SEGMENT_REL_JUMP`` 以下のこと。False なら、振幅が最大の周波数から
    たどった稜線は基本モードを外れているか、途中で止まっている。
    """
    if ridge.n == 0 or segment.n == 0:
        return False
    order = np.argsort(ridge.f)
    c = np.interp(segment.f, ridge.f[order], ridge.c[order], left=np.nan, right=np.nan)
    with np.errstate(invalid="ignore"):
        same = np.abs(np.log(c / segment.c)) <= SEGMENT_REL_JUMP
    return bool(np.mean(same) >= 0.5)


def slower_below(ridge: RidgeBranch, segment: RidgeBranch, *, f_start: float) -> bool:
    """``ridge`` が ``segment`` より低周波側にあり、しかも遅いなら True（``segment`` は高次モード）。

    受振器の少ない CMP では、基本モードの最大点の列が短く切れて ``slowest_segment`` の候補から
    落ち、その上の周波数の高次モードだけが残ることがある。``ridge`` は両端を除いてから比べ、
    波長のほぼ一定な線に乗っているとき（``trim_steep_ends`` が除去をやめるとき）は使わない。
    """
    if ridge.n == 0 or segment.n == 0:
        return False
    keep, fell_back = trim_steep_ends(ridge.f, ridge.c, f_start=f_start)
    return bool(
        not fell_back
        and np.median(ridge.f[keep]) < segment.f[0]
        and np.median(ridge.c[keep]) < np.median(segment.c)
    )


def enforce_cmp_consistency(
    branches: Sequence[Optional[RidgeBranch]], cmp_x: Sequence[float], *,
    rel_tol: float = PE_REL_TOL, window: int = PE_WINDOW,
    min_length: int = RIDGE_MIN_LENGTH,
) -> tuple[list[Optional[RidgeBranch]], dict]:
    """P-E：CMP ごとの分枝を CMP 方向に照合し、横方向に外れた点を落とす。

    研究側 ``picking.py: enforce_cmp_consistency(..., which=0)`` と同じ結果を返す。
    共通周波数ごとに CMP 方向の移動中央値（``window``）を作り、相対 ``rel_tol`` を超えて
    外れた点を落とす。落ちた結果 ``min_length`` 点を割る CMP は None にする。

    Parameters
    ----------
    branches : CMP ごとに 1 本（``RidgeBranch`` か None。空の分枝も可）。
    cmp_x : CMP の位置 [m]。``branches`` と同じ長さ（照合の順序は ``branches`` の並び）。
    """
    if len(branches) != len(cmp_x):
        raise ValueError("branches と cmp_x の長さが違います")
    picked = list(branches)
    all_f = sorted({float(v) for b in picked if b is not None for v in b.f})
    f_axis = np.asarray(all_f, dtype=float)
    K = len(picked)
    grid = np.full((f_axis.size, K), np.nan)
    for k, b in enumerate(picked):
        if b is None:
            continue
        grid[np.searchsorted(f_axis, b.f), k] = b.c

    half = window // 2
    med = np.full_like(grid, np.nan)
    for k in range(K):
        lo, hi = max(0, k - half), min(K, k + half + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)     # 全 NaN の行は NaN のまま
            med[:, k] = np.nanmedian(grid[:, lo:hi], axis=1)

    with np.errstate(invalid="ignore"):
        bad = np.abs(grid - med) > rel_tol * np.abs(med)
    out: list[Optional[RidgeBranch]] = []
    n_dropped = 0
    for k, b in enumerate(picked):
        if b is None:
            out.append(None)
            continue
        idx = np.searchsorted(f_axis, b.f)
        keep = ~bad[idx, k] & np.isfinite(grid[idx, k])
        n_dropped += int((~keep).sum())
        if int(keep.sum()) < min_length:
            out.append(None)
            continue
        out.append(RidgeBranch(f=b.f[keep], c=b.c[keep], amp=b.amp[keep],
                               label=b.label, meta=dict(b.meta)))
    stats = {
        "rel_tol": rel_tol, "window": window, "min_length": min_length,
        "n_cmp": K, "n_cmp_none_before": int(sum(b is None for b in picked)),
        "n_cmp_none_after": int(sum(b is None for b in out)),
        "n_points_dropped": n_dropped,
    }
    return out, stats
