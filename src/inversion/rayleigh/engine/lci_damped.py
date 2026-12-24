"""DampedLCIEngine — Marquardt 減衰つきの LCI（`LCIEngine` の派生クラス）。

研究側 `research_rayleigh2d/scripts/lci_damped.py` の `DampedLCIEngine` を 1 対 1 で
移植したもの（plan.md D-19、G-2）。差分は正規化残差 NR を metadata に足した 1 点だけで、
NR は反復・受理・停止には使わない。

なぜ必要か（レポート §4.3 の欠陥）
----------------------------------
`LCIEngine.run_profile` は減衰なしのガウス-ニュートンで、ステップの受理を
データ項だけ（joint RMS）で判定する。このため

  - 正則化が効いている限り、正則化込みの最小点へ向かうステップはデータ項を悪化させ、
    1 歩目から棄却されて `n_iter = 0` で初期モデルを返す、
  - 拘束を弱めると減衰なしの全ステップになり、順解析が破綻する、

となり、使える正則化の窓が無い。重み付きヤコビアンの成分（約 0.004–0.04）と差分作用素の
成分（1）の桁が 2–3 違うことも原因である。

本クラスが変える点（親クラスの差分作用素・重み付きヤコビアン・境界の射影・RMS・返り値の型は
そのまま使う）
--------------------------------------------------------------------------------
1. 受理を正則化込みの Φ で判定する。

   Φ(m) = ‖√W (c_obs − c(m))‖² + λv‖D_v m‖² + λh‖D_h m‖²

2. λv・λh をヤコビアンのスケールで無次元化する。

   λv = alpha_v · ‖J_w‖_F² / ‖D_v‖_F²,  λh = lambda_h_ratio · λv

3. augmented 系に Marquardt 減衰 √λm·I を足し、内側ループで λm を調整する
   （棄却で lambda_m_inc 倍、受理で lambda_m_dec 倍。1 反復あたり最大 max_inner 回）。
   λm の初期値は lambda_m0 · ‖J_w‖_F² / (K·N)。

   [ J_w ; √λv D_v ; √λh D_h ; √λm I ] dm = [ r_w ; −√λv D_v m ; −√λh D_h m ; 0 ]

   これは Boiero & Socco (2010) の式 (1)（p.983）の Marquardt 項 λI に相当し、
   Auken & Christiansen (2004) の Appendix B の (B-2)(B-3)（p.760）のステップ制御に対応する。

出典と、研究側が決めた設定
--------------------------
文献に式が無く研究側で決めて検証した設定（文献の根拠ではない）：受理の判定量 Φ（L-1）、
λ の無次元化（L-2）、λm の更新規則（L-3）、停止条件（L-7）、順解析の失敗の扱い。
詳しくは `research/rayleigh_inversion/lci_research.md` §5–7。

入れていないもの：林ら (2001) の深さ依存の横方向の重み、層厚の推定（Vs のみ更新）、
対数化（線形更新＋clip）、不確実性の出力。

正規化残差 NR（Boiero & Socco 2010 式 (2)、p.985）
  CMP ごと：nr = sqrt(Σ r_w² / l_k)、全体：nr = sqrt(Σ_k Σ r_w² / Σ_k l_k)
  r_w は `misfit.residual`（weighted_l2 では (c_obs − c)/c_std）、l_k はその CMP の点数。
  最終モデルの残差から計算して metadata の "nr" に入れる。残差に非有限値がある、
  点数が 0、または初期の順解析が失敗したときは None。

停止条件：n_iter >= max_iter、joint RMS <= rms_tol、‖dm‖/‖m‖ <= step_tol、
内側ループで受理されない場合（警告なしで終了）、ヤコビアンの失敗（警告して終了）。
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence

import numpy as np
import scipy.sparse as sp

from src.inversion.rayleigh.engine.lci import LCIEngine
from src.inversion.rayleigh.model import (
    LayeredEarthModel,
    LCIProfileResult,
    PickedDispersionCurve,
    RayleighInversionResult,
)

try:
    from disba import DispersionError as _DisbaError

    _FORWARD_ERRORS = (_DisbaError, ValueError, RuntimeError, ZeroDivisionError)
except ImportError:  # pragma: no cover
    _FORWARD_ERRORS = (ValueError, RuntimeError, ZeroDivisionError)


class DampedLCIEngine(LCIEngine):
    """`LCIEngine` ＋ Marquardt 減衰（Φ による受理判定、λ の無次元化）。

    追加の引数
    ----------
    alpha_v : 鉛直ラフネス拘束の無次元強度（既定 1e-2）
    lambda_h_ratio : λh / λv（既定 1.0。I-C の比較軸）
    lambda_m0 : Marquardt 減衰の初期値（ヤコビアンのスケールで無次元化。既定 1e-2）
    lambda_m_inc / lambda_m_dec : 棄却時 / 受理時の倍率（既定 4.0 / 0.5）
    lambda_m_min / lambda_m_max : λm の下限 / 上限
    max_inner : 1 外側反復あたりのステップ探索回数（既定 12）
    step_tol : ‖dm‖/‖m‖ がこれ以下で収束（既定 1e-4。clip 前のステップで測る）

    親の lambda_v・lambda_h は使わない（alpha_v・lambda_h_ratio から決める）。
    max_iter・rms_tol・use_sparse は親へ渡る。
    """

    def __init__(
        self,
        forward,
        misfit,
        *,
        alpha_v: float = 1e-2,
        lambda_h_ratio: float = 1.0,
        lambda_m0: float = 1e-2,
        lambda_m_inc: float = 4.0,
        lambda_m_dec: float = 0.5,
        lambda_m_min: float = 1e-14,
        lambda_m_max: float = 1e10,
        max_inner: int = 12,
        step_tol: float = 1e-4,
        **opts,
    ) -> None:
        super().__init__(forward, misfit, **opts)
        self.opts.update(
            dict(
                alpha_v=float(alpha_v),
                lambda_h_ratio=float(lambda_h_ratio),
                lambda_m0=float(lambda_m0),
                lambda_m_inc=float(lambda_m_inc),
                lambda_m_dec=float(lambda_m_dec),
                lambda_m_min=float(lambda_m_min),
                lambda_m_max=float(lambda_m_max),
                max_inner=int(max_inner),
                step_tol=float(step_tol),
            )
        )

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def run_profile(
        self,
        cmp_x: Sequence[float],
        picks: List[PickedDispersionCurve],
        init_models: List[LayeredEarthModel],
    ) -> LCIProfileResult:
        opts = self.opts
        K = len(picks)
        if K == 0:
            raise ValueError("picks must contain at least one curve")
        N = int(init_models[0].n_layers)
        lam_v = lam_h = None  # 1 回目のヤコビアンから無次元化して決める
        max_iter = int(opts["max_iter"])
        rms_tol = float(opts["rms_tol"])
        use_sparse = bool(opts["use_sparse"])
        max_inner = int(opts["max_inner"])
        step_tol = float(opts["step_tol"])
        lam_m = float(opts["lambda_m0"])

        bounds = [self._extract_bounds(m, N) for m in init_models]
        models = [
            im.copy_with_vs(np.clip(im.vs, *bd))
            for im, bd in zip(init_models, bounds)
        ]

        # 親クラスと同じ差分作用素（写さずに継承したメソッドを呼ぶ）
        D_v = self._build_vertical_diff(N, K)
        D_h = self._build_lateral_diff(N, K)

        sw_per_cmp = []
        for k in range(K):
            sw = self.misfit.sqrt_weights(picks[k])
            if sw is None:
                raise TypeError("DampedLCIEngine requires an LSQ-compatible misfit")
            sw_per_cmp.append(np.asarray(sw, dtype=float))

        def forward_all(ms):
            return [
                self.forward.forward(ms[k], picks[k].f, mode=picks[k].mode)
                for k in range(K)
            ]

        try:
            predicted = forward_all(models)
        except _FORWARD_ERRORS as e:
            warnings.warn(
                f"DampedLCI: 初期 forward が失敗 ({type(e).__name__}: {e})",
                stacklevel=2,
            )
            return self._wrap(
                cmp_x,
                picks,
                models,
                [np.full_like(p.c, np.nan) for p in picks],
                [float("inf")] * K,
                [float("inf")],
                0.0,
                0.0,
                False,
                0,
                {"forward_failed": True},
            )

        joint = self._joint_rms(picks, predicted)
        history = [joint]
        converged = joint <= rms_tol
        n_outer = 0
        lam_hist = [lam_m]

        for it in range(1, max_iter + 1):
            if converged:
                break
            try:
                jac_blocks, r_w_blocks = [], []
                for k in range(K):
                    jac_raw = self.forward.jacobian(
                        models[k], picks[k].f, mode=picks[k].mode
                    )
                    jac_blocks.append(sp.csr_matrix(sw_per_cmp[k][:, None] * jac_raw))
                    r_w_blocks.append(self.misfit.residual(picks[k], predicted[k]))
            except _FORWARD_ERRORS as e:
                warnings.warn(
                    f"DampedLCI iter {it}: jacobian 失敗 ({type(e).__name__}: {e})",
                    stacklevel=2,
                )
                break

            J_full = sp.block_diag(jac_blocks, format="csr")
            r_w_full = np.concatenate(r_w_blocks)
            m_curr = np.concatenate([models[k].vs for k in range(K)])

            if lam_v is None:
                # ヤコビアンのスケールで無次元化（モジュール docstring 2.）
                jf2 = float(sum(float(np.sum(b.toarray() ** 2)) for b in jac_blocks))
                dv2 = float(D_v.multiply(D_v).sum()) if D_v.shape[0] else 1.0
                lam_v = float(opts["alpha_v"]) * jf2 / max(dv2, 1e-30)
                lam_h = float(opts["lambda_h_ratio"]) * lam_v
                lam_m = float(opts["lambda_m0"]) * jf2 / max(K * N, 1)

            def phi(ms, preds):
                """正則化込みの目的関数 Φ（受理判定に使う）。"""
                v = 0.0
                for kk in range(K):
                    rw = self.misfit.residual(picks[kk], preds[kk])
                    v += float(np.dot(rw, rw))
                mm = np.concatenate([ms[kk].vs for kk in range(K)])
                if D_v.shape[0]:
                    dv = D_v @ mm
                    v += lam_v * float(np.dot(dv, dv))
                if D_h.shape[0]:
                    dh = D_h @ mm
                    v += lam_h * float(np.dot(dh, dh))
                return v

            phi_curr = phi(models, predicted)
            accepted = False
            for _ in range(max_inner):
                blocks = [J_full]
                rhs = [r_w_full]
                if D_v.shape[0] > 0 and lam_v > 0.0:
                    s = float(np.sqrt(lam_v))
                    blocks.append(s * D_v)
                    rhs.append(-s * (D_v @ m_curr))
                if D_h.shape[0] > 0 and lam_h > 0.0:
                    s = float(np.sqrt(lam_h))
                    blocks.append(s * D_h)
                    rhs.append(-s * (D_h @ m_curr))
                # 親クラスに無い唯一の項: Marquardt 減衰
                blocks.append(np.sqrt(lam_m) * sp.identity(K * N, format="csr"))
                rhs.append(np.zeros(K * N))

                A = sp.vstack(blocks, format="csr")
                b = np.concatenate(rhs)
                step = self._solve_least_squares(A, b, use_sparse=use_sparse)

                trial = [
                    models[k].copy_with_vs(
                        np.clip(models[k].vs + step[k * N : (k + 1) * N], *bounds[k])
                    )
                    for k in range(K)
                ]
                try:
                    trial_pred = forward_all(trial)
                    trial_joint = self._joint_rms(picks, trial_pred)
                    trial_phi = phi(trial, trial_pred)
                except _FORWARD_ERRORS:
                    trial_joint = trial_phi = float("inf")
                    trial_pred = None

                if trial_phi < phi_curr:
                    rel_step = float(
                        np.linalg.norm(step) / max(np.linalg.norm(m_curr), 1e-30)
                    )
                    models, predicted, joint = trial, trial_pred, trial_joint
                    lam_m = max(
                        lam_m * float(opts["lambda_m_dec"]),
                        float(opts["lambda_m_min"]),
                    )
                    accepted = True
                    n_outer = it
                    history.append(joint)
                    lam_hist.append(lam_m)
                    if joint <= rms_tol or rel_step <= step_tol:
                        converged = True
                    break
                lam_m = min(
                    lam_m * float(opts["lambda_m_inc"]), float(opts["lambda_m_max"])
                )
                lam_hist.append(lam_m)
            if not accepted:
                break

        per_rms = [self._unweighted_rms(picks[k].c, predicted[k]) for k in range(K)]
        return self._wrap(
            cmp_x,
            picks,
            models,
            predicted,
            per_rms,
            history,
            float(lam_v or 0.0),
            float(lam_h or 0.0),
            converged,
            n_outer,
            {
                "lambda_m_history": lam_hist[-40:],
                "lambda_m_final": lam_m,
                "alpha_v": float(opts["alpha_v"]),
                "lambda_h_ratio": float(opts["lambda_h_ratio"]),
                "lambda_v_auto": float(lam_v or 0.0),
                "lambda_h_auto": float(lam_h or 0.0),
            },
        )

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _normalized_residuals(self, picks, predicted):
        """CMP ごとと全体の NR。計算できないときは None（結果は変えない）。"""
        sq, cnt = [], []
        for p, pred in zip(picks, predicted):
            try:
                rw = np.asarray(self.misfit.residual(p, pred), dtype=float)
            except _FORWARD_ERRORS:
                rw = np.array([np.nan])
            ok = rw.size > 0 and bool(np.all(np.isfinite(rw)))
            sq.append(float(np.dot(rw, rw)) if ok else None)
            cnt.append(int(rw.size) if ok else 0)
        per_cmp: List[Optional[float]] = [
            float(np.sqrt(s / n)) if s is not None and n > 0 else None
            for s, n in zip(sq, cnt)
        ]
        if all(s is not None for s in sq) and sum(cnt) > 0:
            total: Optional[float] = float(np.sqrt(sum(sq) / sum(cnt)))
        else:
            total = None
        return per_cmp, total

    def _wrap(
        self,
        cmp_x,
        picks,
        models,
        predicted,
        per_rms,
        history,
        lam_v,
        lam_h,
        converged,
        n_iter,
        extra,
    ) -> LCIProfileResult:
        """親クラスと同じ形の `LCIProfileResult` を組む（NR を metadata に足す）。"""
        nr_cmp, nr_all = self._normalized_residuals(picks, predicted)
        results = []
        for k in range(len(picks)):
            try:
                jac = self.forward.jacobian(models[k], picks[k].f, mode=picks[k].mode)
            except _FORWARD_ERRORS:
                jac = None
            results.append(
                RayleighInversionResult(
                    model=models[k],
                    predicted_c=predicted[k],
                    residuals=picks[k].c - predicted[k],
                    rms=per_rms[k],
                    n_iter=n_iter,
                    converged=converged,
                    jacobian=jac,
                    posterior_cov=None,
                    metadata=dict(
                        engine="lci_damped",
                        cmp_index=k,
                        cmp_x=float(cmp_x[k]),
                        lambda_v=lam_v,
                        lambda_h=lam_h,
                        nr=nr_cmp[k],
                        **extra,
                    ),
                )
            )
        return LCIProfileResult(
            per_cmp_results=results,
            joint_rms_history=[float(v) for v in history],
            lambda_v=lam_v,
            lambda_h=lam_h,
            converged=converged,
            n_iter=n_iter,
            metadata=dict(
                engine="lci_damped",
                K=len(picks),
                n_layers=int(models[0].n_layers),
                nr=nr_all,
                **extra,
            ),
        )
