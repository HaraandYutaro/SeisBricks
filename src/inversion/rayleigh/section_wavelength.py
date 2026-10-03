"""Wavelength-depth transform: forward-solver-free pseudo-2D Vs section.

位置づけ
--------
``Pseudo2DSectionBuilder`` が「1D 逆解析の結果を並べる」のに対し、本モジュールは
**逆解析を一切行わず**、分散曲線の各点を直接 (深さ, Vs) に写像して断面を作る。

    z_i  = (c_i / f_i) / depth_factor = lambda_i / depth_factor
    Vs_i = c_i / vs_ratio

この経験則は、周波数 f のレイリー波の変位が概ね深さ ~lambda/2〜lambda/3 まで
及ぶという性質と、Poisson 比 0.25 の半無限媒質で c_R / Vs ≈ 0.9194 であることに
基づく。``build_default_init_model`` が初期モデルの感度深度を
``lambda_max / 2.5`` で見積もっているのと同じ考え方であり、係数も既定で揃えてある。

なぜこれを持つのか
------------------
Thomson-Haskell 経路 (disba + damped LSQ) は、

  - 分散曲線が水平成層弾性モデルで説明できる形でない
  - ピック点数が層数に対して少なすぎる (cond(J) が 1e6〜1e7)
  - 感度マスク / 有効探査深度マスクが断面をほぼ全て NaN にする

といった条件下で「意味のある値が 1 セルも残らない」状態に陥りうる。本モジュールは

  - 反復・行列解・根探索を一切含まない
  - ``f > 0`` かつ ``c > 0`` である限り NaN を **原理的に生成しない**
  - 点ごとに独立なので、非単調な曲線・穴あきの曲線でも破綻しない

ため、そのような場合の **参照断面 / 健全性チェック** として機能する。
分解能は逆解析に劣る (真の Vs 構造を低域通過フィルタしたものに相当し、
層境界はぼける) が、「NaN だらけで読めない断面」より情報量は多い。

限界 (明示)
-----------
  - 層境界の位置・コントラストは再現しない。急峻な速度不連続は平滑化される。
  - 絶対値には系統誤差が乗る (``depth_factor`` / ``vs_ratio`` の選び方に依存)。
  - 高次モードが混入したピックは、そのまま誤った Vs に写像される
    (逆解析と違い、モデルとの不整合として検出されない)。
  - 外挿は行わない。各 CMP の観測波長が張る深度範囲の外は NaN のままとする。

References
----------
係数 lambda/2 〜 lambda/3 の由来は Rix & Leipski (1991) / Tokimatsu (1995) と
されるが、``library/refs`` に一次文献が未収録である
(``src/inversion/rayleigh/section.py`` の出典注記と同じ扱い)。
c_R / Vs ≈ 0.92 は Poisson 比 0.25 の半無限弾性体の Rayleigh 方程式の解。
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.inversion.rayleigh.model import (
    LayeredEarthModel,
    PickedDispersionCurve,
    Pseudo2DVsSection,
    RayleighInversionResult,
)

_RAYLEIGH_VS_RATIO = 0.92


def wavelength_depth_profile(
    picked: PickedDispersionCurve,
    *,
    depth_factor: float = 2.5,
    vs_ratio: float = _RAYLEIGH_VS_RATIO,
) -> Tuple[np.ndarray, np.ndarray]:
    """1 本の分散曲線を (深さ, Vs) の 1D プロファイルへ写像する。

    Parameters
    ----------
    picked : PickedDispersionCurve
        観測分散曲線。``f > 0`` かつ ``c > 0`` の点のみが使われる。
    depth_factor : float
        ``z = lambda / depth_factor``。既定 2.5 (= lambda * 0.4)。
        Tokimatsu 系の保守的な見積もりに寄せるなら 3.0。
    vs_ratio : float
        ``Vs = c / vs_ratio``。既定 0.92 (Poisson 比 0.25)。

    Returns
    -------
    (z, vs) : tuple of ndarray
        深さ昇順にソートされた深度 [m] と S 波速度 [m/s]。
        有効点が無い場合は長さ 0 の配列を返す (例外は投げない)。
    """
    if depth_factor <= 0.0:
        raise ValueError(f"depth_factor must be > 0, got {depth_factor}")
    if vs_ratio <= 0.0:
        raise ValueError(f"vs_ratio must be > 0, got {vs_ratio}")

    f = np.asarray(picked.f, dtype=float)
    c = np.asarray(picked.c, dtype=float)
    ok = np.isfinite(f) & np.isfinite(c) & (f > 0.0) & (c > 0.0)
    if not np.any(ok):
        return np.empty(0, dtype=float), np.empty(0, dtype=float)

    z = (c[ok] / f[ok]) / float(depth_factor)
    vs = c[ok] / float(vs_ratio)

    order = np.argsort(z)
    z, vs = z[order], vs[order]

    # 同一深度が複数あると内挿が破綻するため、重複を平均で潰す。
    uniq, inverse = np.unique(z, return_inverse=True)
    if uniq.size != z.size:
        vs = np.bincount(inverse, weights=vs) / np.bincount(inverse)
        z = uniq
    return z, vs


class WavelengthDepthSectionBuilder:
    """分散曲線を直接 (深さ, Vs) に写像して pseudo-2D 断面を作る builder。

    ``Pseudo2DSectionBuilder`` と同じ ``Pseudo2DVsSection`` を返すため、
    既存の ``vs_section`` 描画経路をそのまま使える。
    ``percmpresults`` には dataclass の契約 (長さ K) を満たすための
    合成 ``RayleighInversionResult`` を格納する
    (``metadata["synthetic"] = True`` で識別可能)。
    """

    @staticmethod
    def build(
        cmpx: np.ndarray,
        picked_curves: Sequence[Optional[PickedDispersionCurve]],
        *,
        depth_factor: float = 2.5,
        vs_ratio: float = _RAYLEIGH_VS_RATIO,
        n_depth: int = 20,
        depth_grid: Optional[np.ndarray] = None,
        depth_range: Optional[np.ndarray] = None,
        vp_vs_ratio: float = float(np.sqrt(3.0)),
        rho: float = 2000.0,
    ) -> Pseudo2DVsSection:
        """波長-深度変換で ``Pseudo2DVsSection`` を構築する。

        Parameters
        ----------
        cmpx : ndarray, shape=(K,)
            CMP x 位置 [m]。
        picked_curves : sequence of PickedDispersionCurve or None, length K
            各 CMP の分散曲線。``None`` の CMP は列全体が NaN になる。
        depth_factor, vs_ratio : float
            ``wavelength_depth_profile`` に転送。
        n_depth : int
            自動生成する深度グリッドのセル数 (``depth_grid`` 指定時は無視)。
        depth_grid : ndarray or None
            深度グリッドの **セル境界** [m]、shape=(Z+1,)、昇順・正値。
            指定するとそのまま使う。None なら、CMP ごとの深度範囲
            ``(z_min, z_max)`` の **中央値** が張る区間を対数等分して生成する
            (浅部が細かく、深部が粗くなる)。中央値を使うのは、1 本だけ
            長波長を拾った CMP がグリッドを引き伸ばし、他の全 CMP が
            そこで NaN になるのを防ぐため (本 builder は外挿しない)。
        depth_range : ndarray or None
            [z_min, z_max] [m]。自動グリッド生成時、生成範囲をこのレンジと
            交差させる。``Pseudo2DSectionBuilder`` と異なり本 builder は
            逆解析を行わないため、グリッドを変えても「Vs を推定した深さ」と
            「描画される深さ」がずれる問題は生じない。ただし **外挿はしない**
            ため、データが張る範囲より深い部分は NaN のままである。
        vp_vs_ratio, rho : float
            合成 ``LayeredEarthModel`` に入れる Vp/Vs 比と密度。断面の値には
            影響しない (下流が model.vp / model.rho を参照した場合の整合用)。

        Returns
        -------
        Pseudo2DVsSection
            ``metadata["builder"] = "WavelengthDepthSectionBuilder"``。

        Raises
        ------
        ValueError
            cmpx と picked_curves の長さ不一致、係数が非正、
            有効な分散曲線が 1 本も無い、など。
        """
        cmpx = np.asarray(cmpx, dtype=float).ravel()
        K = cmpx.shape[0]
        if K == 0:
            raise ValueError("cmpx must contain at least one element")
        if len(picked_curves) != K:
            raise ValueError(
                f"picked_curves length ({len(picked_curves)}) != cmpx length ({K})"
            )
        if n_depth < 1:
            raise ValueError(f"n_depth must be >= 1, got {n_depth}")

        profiles: List[Tuple[np.ndarray, np.ndarray]] = [
            (
                wavelength_depth_profile(
                    pc, depth_factor=depth_factor, vs_ratio=vs_ratio
                )
                if pc is not None
                else (np.empty(0), np.empty(0))
            )
            for pc in picked_curves
        ]

        z_all = np.concatenate([z for z, _ in profiles if z.size > 0]) if any(
            z.size > 0 for z, _ in profiles
        ) else np.empty(0)
        if z_all.size == 0:
            raise ValueError(
                "no usable dispersion points (need f > 0 and c > 0 in at least "
                "one picked curve)"
            )

        # --- 深度グリッド (セル境界) ---
        if depth_grid is not None:
            edges = np.asarray(depth_grid, dtype=float).ravel()
            if edges.size < 2 or np.any(np.diff(edges) <= 0) or edges[0] <= 0.0:
                raise ValueError(
                    "depth_grid must be strictly increasing, positive cell edges "
                    "of shape (Z+1,)"
                )
        else:
            # 共通グリッドの範囲は CMP ごとの (z_min, z_max) の **中央値** で決める。
            # 全 CMP を通した min/max を使うと、1 本だけ長波長を拾った CMP が
            # グリッドを引き伸ばし、他の CMP はそこで NaN になる (外挿しないため)。
            # 中央値なら「半数の CMP はグリッド全体をカバーできる」深さになる。
            per_lo = [float(z[0]) for z, _ in profiles if z.size > 0]
            per_hi = [float(z[-1]) for z, _ in profiles if z.size > 0]
            z_lo, z_hi = float(np.median(per_lo)), float(np.median(per_hi))
            if depth_range is not None:
                dr = np.asarray(depth_range, dtype=float).ravel()
                if dr.size != 2 or dr[0] > dr[1]:
                    raise ValueError(
                        f"depth_range must be [z_min, z_max] (shape=(2,)) with "
                        f"z_min <= z_max; got {depth_range!r}"
                    )
                # データが張る範囲との交差 (外挿はしない)
                z_lo = max(z_lo, float(dr[0])) if dr[0] > 0.0 else z_lo
                z_hi = min(z_hi, float(dr[1])) if dr[1] > 0.0 else z_hi
                if not (z_hi > z_lo):
                    raise ValueError(
                        f"depth_range {list(dr)} does not overlap the depth range "
                        f"supported by the data "
                        f"[{float(np.min(z_all)):.4g}, {float(np.max(z_all)):.4g}] m"
                    )
            if z_hi <= z_lo:
                # 全ピックが同一波長 (退化) の場合の保険
                z_hi = z_lo * 1.01 + 1e-9
            edges = np.geomspace(z_lo, z_hi, int(n_depth) + 1)

        depthz = 0.5 * (edges[:-1] + edges[1:])
        h = np.diff(edges)
        Z = depthz.size

        # --- vsgrid / confidencegrid ---
        vsgrid = np.full((Z, K), np.nan, dtype=float)
        confidencegrid = np.zeros((Z, K), dtype=float)

        log_depthz = np.log(depthz)
        for k, (z, vs) in enumerate(profiles):
            if z.size == 0:
                continue
            if z.size == 1:
                # 1 点しかない場合、その点を含むセルにだけ値を置く
                j = int(np.clip(np.searchsorted(edges, z[0]) - 1, 0, Z - 1))
                vsgrid[j, k] = vs[0]
                confidencegrid[j, k] = 1.0
                continue

            inside = (depthz >= z[0]) & (depthz <= z[-1])
            if not np.any(inside):
                continue
            vsgrid[inside, k] = np.interp(depthz[inside], z, vs)

            # 信頼度: セル中心から最寄りピックまでの log 深度距離を、
            # そのCMPのピック間隔 (log 深度の中央値) で正規化した減衰。
            # ピックの真上で 1、ピック間隔だけ離れると 0.5 になる。
            log_z = np.log(z)
            spacing = float(np.median(np.diff(log_z)))
            if not np.isfinite(spacing) or spacing <= 0.0:
                spacing = 1.0
            dist = np.min(
                np.abs(log_depthz[inside, None] - log_z[None, :]), axis=1
            )
            confidencegrid[inside, k] = 1.0 / (1.0 + dist / spacing)

        # --- depth_range による表示クリップ ---
        if depth_range is not None:
            dr = np.asarray(depth_range, dtype=float).ravel()
            outside = (depthz < float(dr[0])) | (depthz > float(dr[1]))
            if np.any(outside):
                vsgrid[outside, :] = np.nan
                confidencegrid[outside, :] = 0.0

        # --- 合成 per-CMP 結果 (Pseudo2DVsSection の契約を満たすため) ---
        results: List[RayleighInversionResult] = []
        for k, pc in enumerate(picked_curves):
            col = vsgrid[:, k]
            vs_model = np.where(np.isfinite(col), col, 0.0)
            model = LayeredEarthModel(
                vs=col.copy(),
                vp=vp_vs_ratio * vs_model,
                rho=np.full(Z, float(rho)),
                h=h.copy(),
            )
            n_obs = int(pc.n_points) if pc is not None else 0
            results.append(
                RayleighInversionResult(
                    model=model,
                    predicted_c=(
                        np.asarray(pc.c, dtype=float).copy()
                        if pc is not None
                        else np.empty(0)
                    ),
                    residuals=np.zeros(n_obs, dtype=float),
                    rms=0.0,
                    n_iter=0,
                    converged=bool(np.any(np.isfinite(col))),
                    jacobian=None,
                    posterior_cov=None,
                    metadata=dict(
                        engine="wavelength_depth_transform",
                        synthetic=True,
                        note=(
                            "no inversion was performed; predicted_c is the "
                            "observed curve by construction and rms is 0 by "
                            "definition, not by fit quality"
                        ),
                        n_obs=n_obs,
                    ),
                )
            )

        return Pseudo2DVsSection(
            cmpx=cmpx,
            depthz=depthz,
            vsgrid=vsgrid,
            confidencegrid=confidencegrid,
            percmpresults=results,
            metadata=dict(
                builder="WavelengthDepthSectionBuilder",
                depth_factor=depth_factor,
                vs_ratio=vs_ratio,
                depth_edges=edges,
                depthz_source="wavelength_transform",
                depth_range=depth_range,
                n_points_per_cmp=[int(z.size) for z, _ in profiles],
                forward_solver=None,
                confidence_normalization="per_cmp_pick_distance",
            ),
        )
