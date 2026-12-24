"""Rayleigh 分散像のリッジ追跡（P-C）と CMP 間整合（P-E）。

責務:
  - 分散像 ``res[i, j]``（i＝周波数、j＝位相速度）から基本モードの稜線を追う（P-C）
  - 全 CMP の稜線を CMP 方向に照合し、横方向に外れた点を落とす（P-E）
  - 震源エネルギー帯 ``[i0, i1)`` を求める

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
