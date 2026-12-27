"""Pseudo-2D section builder for Rayleigh-wave Vs inversion.

Step ?-3 の責務:
  - Pseudo2DSectionBuilder: per-CMP 1D inversion 結果を深度グリッドに写像して
    pseudo-2D section を組み立てる。
  - MVP では nearest 写像のみ実装。linear 写像は将来スライスで拡張。

設計方針:
  - 全 CMP が同一層構造 (n_layers, h[:-1]) を共有することを前提とする。
    異なる層構造の CMP が混在する場合はエラーとする (将来のスライスで拡張)。
  - confidencegrid は Jacobian 列ノルム比。正規化の基準は
    ``confidence_normalization`` で選ぶ:
      "per_cmp" (既定) — CMP ごとにその CMP の最大列ノルムで正規化する。
        各 CMP の「どの深さが相対的に最もよく拘束されているか」を表す。
      "global"         — 全 CMP の最大列ノルム 1 個で正規化する (旧既定)。
        CMP 間の横断比較はできるが、感度の絶対値が CMP 間で桁違いに異なる
        場合、感度の低い CMP が丸ごと閾値未満に沈む。
    Jacobian が1つでも利用不可の場合は全体を None とする。
  - sensitivitycutoff は vsgrid の低信頼セルを NaN マスクする閾値。
    正規化済みの confidencegrid に対して適用される。
    confidencegrid 自体はマスク対象の値を保持する
    (ユーザーが異なる閾値で再マスクできるよう)。

深度グリッドに関する不変条件 (重要):
  - ``depthz`` は ``results[0].model.h`` **のみ** から決まる。逆解析が終わった
    あとに層厚をスケールして depthz を伸ばすことはしない。伸ばしてしまうと
    「Vs が推定された深さ」と「Vs が描画される深さ」がずれるため。
  - ``depth_range`` は **描画レンジのクリップ専用**であり、層厚には影響しない。
    レンジ外のセルは NaN 化されるだけで、モデルは深くならない。
    目標深度までモデルを深くしたい場合は初期モデル側 (``build_default_init_model``
    の ``target_depth``) で指定すること。
  - depth_fraction マスク: 各 CMP の有効探査深度 Z_max = lambda_max * depth_fraction
    を超えるセルを NaN にマスクする（Rix & Leipski 1991 標準: 0.5, Tokimatsu 1995: 0.33）。

出典に関する注意 (Plan.md P2-D / P2-G):
  - depth_fraction の係数 (0.5 = lambda/2, 0.33 = lambda/3) の原典 Rix & Leipski (1991)
    / Tokimatsu (1995) は文献集（refs）に未収録であり、Research.md でも「lambda/2」係数を
    本文確認できていない (Research.md 後続申し送り参照)。係数値は出典確保まで変更しない (保留)。
  - 関連して init_model.build_default_init_model は感度深度に lambda_max / 2.5
    (= lambda*0.4, Boiero 2010 の 1/2.5 で裏付け可) を用いる。本 builder の表示マスク
    (lambda*0.5) とは役割が異なる (初期モデル設計 vs 結果マスク) ため係数が一致しないが、
    これは意図的な区別である。
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple

import numpy as np

from src.inversion.rayleigh.model import (
    PickedDispersionCurve,
    Pseudo2DVsSection,
    RayleighInversionResult,
)


def _compute_zmax(
    picked: Optional[PickedDispersionCurve],
    depth_fraction: float = 0.5,
) -> Tuple[Optional[float], Optional[float]]:
    """有効探査深度 Z_max を計算する。

    Z_max = lambda_max * depth_fraction
    lambda_max = max(c_obs[i] / f[i])

    Parameters
    ----------
    picked : PickedDispersionCurve or None
        QC 後の分散曲線。None または有効点が 0 の場合は (None, None) を返す。
    depth_fraction : float
        lambda_max に乗じる係数。0.5 → lambda/2 (Rix & Leipski 1991 標準)。

    Returns
    -------
    (lambda_max, z_max) : (float, float) or (None, None)
    """
    if picked is None:
        return None, None
    c = np.asarray(picked.c, dtype=float)
    f = np.asarray(picked.f, dtype=float)
    if c.size == 0 or f.size == 0:
        return None, None
    valid = np.isfinite(c) & np.isfinite(f) & (f > 0.0)
    if not np.any(valid):
        return None, None
    lambda_max = float(np.max(c[valid] / f[valid]))
    z_max = lambda_max * depth_fraction
    return lambda_max, z_max


class Pseudo2DSectionBuilder:
    """Per-CMP 1D inversion 結果を深度グリッドに写像して pseudo-2D section を構築する。"""

    @staticmethod
    def build(
        cmpx: np.ndarray,
        results: List[RayleighInversionResult],
        sensitivitycutoff: Optional[float] = None,
        maxdepthfactor: float = 2.5,
        interpolation: str = "nearest",
        picked_curves: Optional[List[Optional[PickedDispersionCurve]]] = None,
        depth_fraction: float = 0.5,
        depth_range: Optional[np.ndarray] = None,
        confidence_normalization: str = "per_cmp",
        cell_bottom: Optional[float] = None,
    ) -> Pseudo2DVsSection:
        """per-CMP 1D inversion 結果から Pseudo2DVsSection を構築する。

        Parameters
        ----------
        cmpx : ndarray, shape=(K,)
            CMP x 位置 [m]。昇順を想定。
        results : list[RayleighInversionResult], length K
            各 CMP の 1D inversion 結果。
            全結果の model.n_layers および model.h[:-1] が一致している必要がある。
        sensitivitycutoff : float or None
            confidencegrid の閾値 (0 < cutoff <= 1)。
            正規化済み confidencegrid (``confidence_normalization`` 参照) に
            対して適用される。
            指定時、confidencegrid < cutoff の vsgrid セルを NaN にマスクする。
            None の場合はマスクしない。
            Jacobian が1つでも利用不可の場合は警告を出力しマスクをスキップする。
        maxdepthfactor : float
            半空間の **表示上の** 深さ推定に用いる係数。既定 2.5。
            半空間の表示層厚を maxdepthfactor * mean(h_finite) で見積もる。
            逆解析そのものには影響しない (h[-1] = inf は forward 側で扱われる)。
        interpolation : str
            深度写像モード。'nearest' のみ実装済み。
            'linear' は将来のスライスで拡張予定。
        picked_curves : list[PickedDispersionCurve or None] or None
            各 CMP の QC 後分散曲線。長さ K。None の場合は深度マスクをスキップする。
            有効探査深度マスクを適用するために必要。
        depth_fraction : float
            有効探査深度係数。Z_max = lambda_max * depth_fraction。
            0.5 → lambda/2（Rix & Leipski 1991 標準）。
            0.33 → lambda/3（Tokimatsu 1995 保守的）。既定 0.5。
        depth_range : ndarray or None
            **描画レンジのクリップ専用** の深度レンジ [z_min, z_max] [m]。
            shape=(2,) の 1D ndarray。既定 None でクリップしない。
            指定時は ``depthz < z_min`` または ``depthz > z_max`` のセルを
            vsgrid で NaN 化するだけであり、**層厚 h には一切影響しない**。
            したがって ``z_max`` にモデル最深部より深い値を与えても depthz は
            深くならない (その場合は警告を出す)。目標深度までモデルを深くしたい
            場合は ``build_default_init_model(..., target_depth=...)`` で
            初期モデル側に指定すること。
        confidence_normalization : str
            confidencegrid の正規化基準。``"per_cmp"`` (既定) は CMP ごとの
            最大列ノルムで、``"global"`` は全 CMP 通しの最大列ノルム 1 個で
            正規化する。``"global"`` は感度の絶対値が CMP 間で桁違いのとき、
            感度の低い CMP を丸ごと ``sensitivitycutoff`` 未満に沈めるため、
            既定は ``"per_cmp"``。
        cell_bottom : float or None
            None (既定) なら断面の 1 行は 1 層。深さ [m] を渡すと、地表からその深さまでを、
            層の境目で区切ったまま約 200 行に分ける。層が数枚しかないモデルで、境目を正しい
            深さに描き、有効探査深度のマスクを層の途中で切るために使う。値は層のもので、
            モデル (``percmpresults``) は変わらない。

        Returns
        -------
        Pseudo2DVsSection
            cmpx, depthz, vsgrid, confidencegrid, percmpresults, metadata を含む。
            metadata に z_max_per_cmp, lambda_max_per_cmp, depth_fraction を格納。

        Raises
        ------
        ValueError
            cmpx と results の長さが不一致。
            全 CMP の n_layers が一致しない。
            全 CMP の層厚 h[:-1] が一致しない。
            sensitivitycutoff が (0, 1] の範囲外。
        NotImplementedError
            interpolation が 'linear' の場合。
        """
        if interpolation not in ("nearest", "linear"):
            raise ValueError(
                f"interpolation must be 'nearest' or 'linear', "
                f"got {interpolation!r}"
            )
        if interpolation == "linear":
            raise NotImplementedError(
                "linear interpolation is not yet implemented; "
                "use interpolation='nearest' for now"
            )

        cmpx = np.asarray(cmpx, dtype=float)

        if len(results) == 0:
            raise ValueError(
                "results must contain at least one RayleighInversionResult"
            )
        if cmpx.shape[0] != len(results):
            raise ValueError(
                f"cmpx length ({cmpx.shape[0]}) != results length ({len(results)})"
            )

        if sensitivitycutoff is not None:
            if not (0.0 < sensitivitycutoff <= 1.0):
                raise ValueError(
                    f"sensitivitycutoff must be in (0, 1], "
                    f"got {sensitivitycutoff}"
                )

        if confidence_normalization not in ("per_cmp", "global"):
            raise ValueError(
                f"confidence_normalization must be 'per_cmp' or 'global', "
                f"got {confidence_normalization!r}"
            )

        first_model = results[0].model
        n_layers = first_model.n_layers

        for k, r in enumerate(results):
            if r.model.n_layers != n_layers:
                raise ValueError(
                    f"result at index {k} has {r.model.n_layers} layers, "
                    f"expected {n_layers}. "
                    f"Different layer structures are not yet supported."
                )

        for k, r in enumerate(results):
            if k == 0:
                continue
            if not np.allclose(r.model.h[:-1], first_model.h[:-1]):
                raise ValueError(
                    f"result at index {k} has different finite layer thicknesses "
                    f"than result 0. All CMPs must share the same depth structure "
                    f"for Pseudo2DSectionBuilder. "
                    f"Consider providing a common initial model."
                )
            first_is_halfspace = bool(np.isinf(first_model.h[-1]))
            k_is_halfspace = bool(np.isinf(r.model.h[-1]))
            if first_is_halfspace != k_is_halfspace:
                raise ValueError(
                    f"result at index {k} has inconsistent half-space indicator "
                    f"(h[-1]={r.model.h[-1]}) compared to result 0 "
                    f"(h[-1]={first_model.h[-1]}). "
                    f"All CMPs must have consistent half-space convention."
                )

        # --- depth grid ---
        # depthz は results[0].model.h のみから決まる。逆解析後に h をスケール
        # して depthz を伸ばすことはしない (伸ばすと「Vs を推定した深さ」と
        # 「Vs を描画する深さ」がずれるため)。
        h_display = first_model.h.copy()
        is_halfspace = bool(np.isinf(h_display[-1]))
        if is_halfspace:
            mean_finite_h = float(np.mean(h_display[:-1]))
            # [BUG-1 FIX] maxdepthfactor を参照する (ハードコード 2.0 は使用しない)
            h_display[-1] = maxdepthfactor * mean_finite_h

        z_top = np.concatenate([[0.0], np.cumsum(h_display[:-1])])
        depthz = z_top + h_display / 2.0
        depthz_source = "model_h"
        model_bottom = float(depthz[-1])
        row_layer = np.arange(n_layers)
        row_height = h_display
        if cell_bottom is not None:
            tops = np.cumsum(first_model.h[:-1])
            model_bottom = float(cell_bottom)
            if not (np.isfinite(model_bottom) and model_bottom > tops[-1]):
                raise ValueError(
                    "cell_bottom must be deeper than the last layer boundary "
                    f"({tops[-1]:g} m); got {cell_bottom!r}"
                )
            marks = np.concatenate([[0.0], tops, [model_bottom]])
            counts = np.ceil(np.diff(marks) / model_bottom * 200.0).astype(int)
            depthz = np.concatenate(
                [
                    a + (np.arange(n) + 0.5) * (b - a) / n
                    for a, b, n in zip(marks[:-1], marks[1:], counts)
                ]
            )
            row_height = np.repeat(np.diff(marks) / counts, counts)
            row_layer = np.repeat(row_layer, counts)
            depthz_source = "cells"

        # --- depth_range は描画クリップ専用 (層厚には影響しない) ---
        z_lo = z_hi = None
        if depth_range is not None:
            dr = np.asarray(depth_range, dtype=float).ravel()
            if dr.size != 2 or dr[0] > dr[1]:
                raise ValueError(
                    f"depth_range must be [z_min, z_max] (shape=(2,)) "
                    f"with z_min <= z_max; got {depth_range!r}"
                )
            z_lo, z_hi = float(dr[0]), float(dr[1])
            if z_hi > model_bottom:
                warnings.warn(
                    f"depth_range upper bound ({z_hi:.3f} m) is deeper than the "
                    f"model's deepest layer centre ({model_bottom:.3f} m). "
                    "depth_range only clips the display range; it does not deepen "
                    "the model. Pass target_depth to build_default_init_model "
                    "(or rayleigh_inversion) to invert on a deeper layer grid.",
                    UserWarning,
                    stacklevel=2,
                )

        # --- vsgrid ---
        K = cmpx.shape[0]
        vsgrid = np.empty((depthz.size, K), dtype=float)
        for k, r in enumerate(results):
            vsgrid[:, k] = r.model.vs[row_layer]

        # depth_range 明示時の描画クリップ: レンジ外のセルを NaN 化
        if depth_range is not None:
            outside = (depthz < z_lo) | (depthz > z_hi)
            if np.any(outside):
                vsgrid[outside, :] = np.nan

        # --- confidencegrid from Jacobian column norms ---
        # [DESIGN-1 revised] 既定は per-CMP 正規化。グローバル正規化は感度の
        # 絶対値が CMP 間で桁違いのとき、感度の低い CMP を丸ごと閾値未満に
        # 沈めてしまうため (実データで最良層すら cutoff の 1/27 になる例あり)。
        # confidence_normalization="global" で旧挙動を復元できる。
        all_have_jac = all(r.jacobian is not None for r in results)
        if all_have_jac:
            all_col_norms = np.stack(
                [
                    np.linalg.norm(np.asarray(r.jacobian, dtype=float), axis=0)
                    for r in results
                ],
                axis=1,
            )  # shape: (n_layers, K)
            if confidence_normalization == "per_cmp":
                denom = np.max(all_col_norms, axis=0, keepdims=True)  # (1, K)
            else:
                denom = np.full((1, 1), float(np.max(all_col_norms)))
            confidencegrid = np.divide(
                all_col_norms,
                denom,
                out=np.zeros_like(all_col_norms),
                where=denom > 0.0,
            )[row_layer]
        else:
            confidencegrid = None

        # [DESIGN-2] Jacobian が無い場合に sensitivitycutoff が無視されることを警告
        if sensitivitycutoff is not None and confidencegrid is None:
            warnings.warn(
                "sensitivitycutoff is specified but confidencegrid could not be built "
                "(some results have jacobian=None). "
                "The cutoff mask will not be applied.",
                UserWarning,
                stacklevel=2,
            )

        # --- sensitivity cutoff mask ---
        if sensitivitycutoff is not None and confidencegrid is not None:
            mask = confidencegrid < sensitivitycutoff
            vsgrid[mask] = np.nan

        # --- 有効探査深度マスク (Rix & Leipski 1991 / Tokimatsu 1995) ---
        # Z_max = lambda_max * depth_fraction, lambda_max = max(c/f)
        z_max_per_cmp = np.full(K, np.nan, dtype=float)
        lambda_max_per_cmp = np.full(K, np.nan, dtype=float)

        if picked_curves is not None:
            if len(picked_curves) != K:
                warnings.warn(
                    f"picked_curves length ({len(picked_curves)}) != K ({K}). "
                    "Depth masking will be skipped.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                for k, picked in enumerate(picked_curves):
                    lm, zm = _compute_zmax(picked, depth_fraction)
                    if lm is None or zm is None:
                        # picked が None → 全層 NaN
                        vsgrid[:, k] = np.nan
                        continue
                    lambda_max_per_cmp[k] = lm
                    z_max_per_cmp[k] = zm
                    # depth > Z_max のセルを NaN にマスク
                    for j, depth_mid in enumerate(depthz):
                        if depth_mid > zm:
                            vsgrid[j, k] = np.nan

                # サマリー出力
                valid_zm = z_max_per_cmp[np.isfinite(z_max_per_cmp)]
                if valid_zm.size > 0:
                    print(
                        f"  有効探査深度 (depth_fraction={depth_fraction:.2f}): "
                        f"min={valid_zm.min():.1f}m, "
                        f"max={valid_zm.max():.1f}m, "
                        f"mean={np.nanmean(valid_zm):.1f}m"
                    )

        return Pseudo2DVsSection(
            cmpx=cmpx,
            depthz=depthz,
            vsgrid=vsgrid,
            confidencegrid=confidencegrid,
            percmpresults=list(results),
            metadata=dict(
                maxdepthfactor=maxdepthfactor,
                sensitivitycutoff=sensitivitycutoff,
                is_halfspace=is_halfspace,
                n_layers=n_layers,
                interpolation=interpolation,
                builder="Pseudo2DSectionBuilder",
                # [DESIGN-1 revised] 実際に用いた正規化基準を記録
                confidence_normalization=confidence_normalization,
                # 有効探査深度マスク関連
                depth_fraction=depth_fraction,
                z_max_per_cmp=z_max_per_cmp,
                lambda_max_per_cmp=lambda_max_per_cmp,
                # depth_range 適用記録 (Step 4 — Vs section depth-range coverage fix)
                depth_range=depth_range,
                depthz_source=depthz_source,
                # 断面の行の境目 [m] (len(depthz) + 1)。depthz は行の中心
                depth_edges=np.concatenate([[0.0], np.cumsum(row_height)]),
            ),
        )
