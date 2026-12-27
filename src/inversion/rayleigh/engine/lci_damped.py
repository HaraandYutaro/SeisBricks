"""DampedLCIEngine — Marquardt 減衰つきの LCI（`LCIEngine` の派生クラス）。

研究側 `research_rayleigh2d/scripts/lci_damped.py` の `DampedLCIEngine` を 1 対 1 で
移植したもの（plan.md D-19、G-2）。既定の設定での差分は正規化残差 NR を metadata に
足した 1 点だけで、NR は反復・受理・停止には使わない。``lambda_v`` / ``lambda_h`` の
明示指定は旧 ``mode="lci"`` を統合したときに足した口で、None（既定）なら計算は変わらない。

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

   ``lambda_v`` / ``lambda_h`` を数値で渡したときは、その重みだけ物理単位のまま使う。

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

初期の順解析に失敗した CMP（ピックの外れ値などで基本モードが存在しない初期モデル）は、
近くの CMP の初期モデルに替えて解く。それでも失敗する CMP は逆解析から除き、
``metadata["excluded"]`` を True にして返す。どちらも CMP の位置を警告に出す。
全 CMP で失敗したときだけ、初期モデルを返して ``forward_failed`` を付ける。

停止条件：n_iter >= max_iter、joint RMS <= rms_tol、‖dm‖/‖m‖ <= step_tol、
内側ループで受理されない場合（警告なしで終了）、ヤコビアンの失敗（警告して終了）。
"""

from __future__ import annotations

import warnings
from typing import Callable, List, Optional, Sequence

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


#: 明示された λv・λh が自動の λv の何倍を超えたら警告するか。
#: λh/λv は 10 まで正規の設定 (full_line) なので、それより 1 桁大きく取る。
_LAMBDA_WARN_FACTOR = 100.0

#: 初期の順解析に失敗した CMP に、近い順に何個の CMP の初期モデルを試すか。
_MAX_DONORS = 5


def _format_x(cmp_x, index) -> str:
    """警告文に出す CMP の位置 (多いときは先頭だけ)。"""
    shown = ", ".join(f"{float(cmp_x[k]):g}" for k in index[:8])
    more = " ほか" if len(index) > 8 else ""
    return f"x = {shown}{more} m の {len(index)} CMP"


def _with_bounds(model: LayeredEarthModel, bounds) -> LayeredEarthModel:
    """``vs_bounds`` だけを替えた複製 (Vp・密度の規則は引き継ぐ)。"""
    out = model.copy_with_vs(model.vs.copy())
    out.vs_bounds = tuple(np.array(b, dtype=float) for b in bounds)
    return out


class DampedLCIEngine(LCIEngine):
    """`LCIEngine` ＋ Marquardt 減衰（Φ による受理判定、λ の無次元化）。

    追加の引数
    ----------
    alpha_v : 鉛直ラフネス拘束の無次元強度（既定 0.1）
    lambda_h_ratio : λh / λv（既定 1.0。I-C の比較軸）
    lambda_m0 : Marquardt 減衰の初期値（ヤコビアンのスケールで無次元化。既定 1e-2）
    lambda_m_inc / lambda_m_dec : 棄却時 / 受理時の倍率（既定 4.0 / 0.5）
    lambda_m_min / lambda_m_max : λm の下限 / 上限
    max_inner : 1 外側反復あたりのステップ探索回数（既定 12）
    step_tol : ‖dm‖/‖m‖ がこれ以下で収束（既定 1e-4。clip 前のステップで測る）

    lambda_v / lambda_h : 物理単位の重み。None（既定）なら alpha_v・lambda_h_ratio から
        自動で決める。片方だけの指定もでき、残りは自動値のまま。自動の λv の 100 倍を
        超える値は、平滑化が観測データに勝って合わなくなるため警告する。

    max_iter・rms_tol・use_sparse は親へ渡る。
    """

    def __init__(
        self,
        forward,
        misfit,
        *,
        alpha_v: float = 0.1,
        lambda_h_ratio: float = 1.0,
        lambda_m0: float = 1e-2,
        lambda_m_inc: float = 4.0,
        lambda_m_dec: float = 0.5,
        lambda_m_min: float = 1e-14,
        lambda_m_max: float = 1e10,
        max_inner: int = 12,
        step_tol: float = 1e-4,
        lambda_v: Optional[float] = None,
        lambda_h: Optional[float] = None,
        **opts,
    ) -> None:
        super().__init__(forward, misfit, **opts)
        for name, value in (("lambda_v", lambda_v), ("lambda_h", lambda_h)):
            if value is not None and not (np.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be None or a non-negative number")
        self.opts.update(
            dict(
                lambda_v=None if lambda_v is None else float(lambda_v),
                lambda_h=None if lambda_h is None else float(lambda_h),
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
        *,
        on_iter: Optional[Callable[..., None]] = None,
        exclude: Sequence[int] = (),
    ) -> LCIProfileResult:
        """全 K CMP を減衰 LCI で同時逆解析する。

        ``on_iter`` を渡すと、外側反復が受理された直後に
        ``on_iter(it, max_iter, joint_rms=<受理後の joint RMS>)`` を 1 回呼ぶ
        (``it`` は 1 から ``n_iter`` まで連続)。棄却された反復では呼ばない。
        計算結果は変えず、callback の例外は握りつぶさない。

        ``exclude`` は、解かずに除く CMP の番号 (ピックが誤っていると分かっている CMP)。
        順解析に失敗した CMP と同じく、``metadata["excluded"]`` を付けて元の並びに戻す。
        全 CMP を除くことはできない。
        """
        opts = self.opts
        K = len(picks)
        if K == 0:
            raise ValueError("picks must contain at least one curve")
        exclude = sorted({int(k) for k in exclude})
        if exclude and not (0 <= exclude[0] and exclude[-1] < K and len(exclude) < K):
            raise ValueError(
                f"exclude must be CMP indices leaving at least one CMP; got {exclude}"
            )
        N = int(init_models[0].n_layers)
        if any(int(m.n_layers) != N for m in init_models):
            raise ValueError("LCI requires all CMPs share n_layers")
        lam_v = lam_h = None  # 1 回目のヤコビアンから無次元化して決める
        lam_v_auto = lam_h_auto = 0.0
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

        predicted, replaced, excluded, error = self._initial_forward(
            cmp_x, picks, models, bounds, exclude
        )
        if (excluded or exclude) and len(excluded) + len(exclude) < K:
            return self._run_without(
                cmp_x, picks, models, bounds, excluded, exclude, replaced, on_iter
            )
        if excluded:
            warnings.warn(
                "DampedLCI: 初期 forward がすべての CMP で失敗したため、逆解析していません"
                f" ({type(error).__name__}: {error})。返すのは初期モデルです",
                RuntimeWarning,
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
                lam_v_auto = float(opts["alpha_v"]) * jf2 / max(dv2, 1e-30)
                lam_h_auto = float(opts["lambda_h_ratio"]) * lam_v_auto
                lam_v, lam_h = self._apply_explicit_lambdas(lam_v_auto, lam_h_auto)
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
                    if on_iter is not None:
                        on_iter(it, max_iter, joint_rms=float(joint))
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
                "lambda_v_auto": float(lam_v_auto),
                "lambda_h_auto": float(lam_h_auto),
            },
            replaced=replaced,
        )

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _initial_forward(self, cmp_x, picks, models, bounds, skip=()):
        """CMP ごとに初期の順解析を行う。失敗した CMP は近くの初期モデルに替える。

        1 つの CMP の失敗で測線全体の逆解析を止めないための処理。``models`` と
        ``bounds`` は、替えた CMP の分だけ書き換える。``skip`` の CMP は計算せず、
        ほかの CMP の初期モデルにも使わない。

        Returns: (predicted, 替えた CMP の番号, 替えても失敗した CMP の番号, 最後の例外)
        """
        K = len(picks)
        predicted: List[Optional[np.ndarray]] = [None] * K
        error = None
        todo = [k for k in range(K) if k not in set(skip)]
        for k in todo:
            try:
                predicted[k] = self.forward.forward(
                    models[k], picks[k].f, mode=picks[k].mode
                )
            except _FORWARD_ERRORS as e:
                error = e
        failed = [k for k in todo if predicted[k] is None]
        donors = [k for k in todo if predicted[k] is not None]
        replaced = []
        for k in failed:
            near = sorted(donors, key=lambda j: abs(float(cmp_x[j]) - float(cmp_x[k])))
            for j in near[:_MAX_DONORS]:
                try:
                    predicted[k] = self.forward.forward(
                        models[j], picks[k].f, mode=picks[k].mode
                    )
                except _FORWARD_ERRORS as e:
                    error = e
                    continue
                models[k] = models[j].copy_with_vs(models[j].vs.copy())
                bounds[k] = bounds[j]
                replaced.append(k)
                break
        excluded = [k for k in failed if predicted[k] is None]
        if replaced:
            warnings.warn(
                f"DampedLCI: {_format_x(cmp_x, replaced)} の初期モデルでは理論分散曲線を"
                "計算できないため、近くの CMP の初期モデルに替えて解きます",
                RuntimeWarning,
                stacklevel=3,
            )
        return predicted, replaced, excluded, error

    def _run_without(
        self, cmp_x, picks, models, bounds, failed, requested, replaced, on_iter
    ) -> LCIProfileResult:
        """``failed`` と ``requested`` の CMP を除いて解き、印つきで元の並びに戻す。

        ``failed`` は初期の順解析に失敗した CMP、``requested`` は呼び手が指定した CMP
        (理由は呼び手が知らせるので、ここでは警告しない)。
        """
        if failed:
            warnings.warn(
                f"DampedLCI: {_format_x(cmp_x, failed)} は、近くの初期モデルに替えても理論分散"
                "曲線を計算できないため、逆解析から除きます",
                RuntimeWarning,
                stacklevel=3,
            )
        excluded = sorted([*failed, *requested])
        keep = [k for k in range(len(picks)) if k not in set(excluded)]
        # 差し替えた初期モデルと範囲を引き継ぐ (解き直しでは失敗しない)
        res = self.run_profile(
            [cmp_x[k] for k in keep],
            [picks[k] for k in keep],
            [_with_bounds(models[k], bounds[k]) for k in keep],
            on_iter=on_iter,
        )
        results: List[Optional[RayleighInversionResult]] = [None] * len(picks)
        for k, r in zip(keep, res.per_cmp_results):
            r.metadata["cmp_index"] = k
            r.metadata["replaced_init"] = k in replaced
            results[k] = r
        for k in excluded:
            nan = np.full_like(picks[k].c, np.nan)
            results[k] = RayleighInversionResult(
                model=models[k],
                predicted_c=nan,
                residuals=nan.copy(),
                rms=float("inf"),
                n_iter=0,
                converged=False,
                # 0 列なら信頼度 0 になる。None だと断面全体の信頼度が作れない
                jacobian=np.zeros((picks[k].f.size, models[k].n_layers)),
                posterior_cov=None,
                metadata=dict(
                    engine="lci_damped",
                    cmp_index=k,
                    cmp_x=float(cmp_x[k]),
                    lambda_v=res.lambda_v,
                    lambda_h=res.lambda_h,
                    nr=None,
                    excluded=True,
                ),
            )
        res.per_cmp_results = results
        res.metadata.update(
            K=len(picks),
            replaced_init_cmp_x=[float(cmp_x[k]) for k in replaced],
            excluded_cmp_x=[float(cmp_x[k]) for k in excluded],
        )
        return res

    def _apply_explicit_lambdas(self, lam_v_auto, lam_h_auto):
        """明示された λv・λh で自動値を置き換える。大きすぎる値は警告する。"""
        out = []
        for name, auto in (("lambda_v", lam_v_auto), ("lambda_h", lam_h_auto)):
            value = self.opts[name]
            if value is None:
                out.append(auto)
                continue
            if lam_v_auto > 0.0 and value > _LAMBDA_WARN_FACTOR * lam_v_auto:
                warnings.warn(
                    f"{name}={value:g} は自動で決まる重み (lambda_v={lam_v_auto:.2g}) の "
                    f"{value / lam_v_auto:.0f} 倍です。平滑化が観測データに勝ち、"
                    "分散曲線に合わないモデルになるおそれがあります。None で自動になります",
                    stacklevel=3,
                )
            out.append(value)
        return out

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
        replaced=(),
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
                        excluded=False,
                        replaced_init=k in replaced,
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
                replaced_init_cmp_x=[float(cmp_x[k]) for k in replaced],
                excluded_cmp_x=[],
                **extra,
            ),
        )
