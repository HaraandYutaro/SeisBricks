"""GridSearchEngine — derivative-free exhaustive search over a discretised Vs grid.

位置づけ
--------
``DampedLeastSquaresEngine`` は Jacobian を必要とする局所最適化であり、

  - データ点数が層数に比して少ないと正規方程式がほぼ特異になる
    (実測: 10 点 / 10 層で cond(J) ~ 1e6〜1e7、15 点では特異)
  - 摂動モデルで disba が根を失うと Jacobian が退化する
  - 初期モデルが悪いと局所解に留まる (実データで収束 2/89)

という弱点を持つ。本エンジンは **微分を使わず**、離散化した Vs 格子を
全探索して最小ミスフィットのモデルを選ぶ。

  - forward が例外を投げた候補は ``inf`` として捨てるだけなので、
    **探索そのものは失敗しない** (必ず何らかの結果を返す)
  - Jacobian を解かないので cond(J) の問題が存在しない
  - 上位 ``n_best`` 個を ``metadata["ensemble"]`` に保持するため、
    解の非一意性の幅がそのまま不確かさの目安になる

代償は次元の呪いである。候補数は ``n_vs_levels ** n_layers`` になるため、
**低次元モデル (3〜5 層) 専用** と考えること。``n_layers`` が大きい場合は
座標降下 (``refine_sweeps``) にフォールバックして計算量を線形に抑える。

使い方
------
``rayleigh_inversion(engine="grid_search", n_layers=4, ...)``
あるいは ``DampedLeastSquaresEngine`` の代わりに直接インスタンス化する。

探索範囲は ``init_model.vs_bounds`` (無ければ ``vs_range_factor`` を
``init_model.vs`` に掛けたもの) を各層ごとに対数等分して作る。
"""

from __future__ import annotations

import itertools
import warnings
from typing import List, Tuple

import numpy as np

from src.inversion.rayleigh.engine.base import InversionEngine
from src.inversion.rayleigh.forward.base import RayleighForwardSolver
from src.inversion.rayleigh.misfit.base import DispersionMisfit
from src.inversion.rayleigh.model import (
    LayeredEarthModel,
    PickedDispersionCurve,
    RayleighInversionResult,
)

try:  # pragma: no cover - disba が無い環境では ValueError/RuntimeError のみ捕捉
    from disba import DispersionError as _DisbaDispersionError

    _FORWARD_ERRORS: Tuple[type, ...] = (
        _DisbaDispersionError,
        ValueError,
        RuntimeError,
        ZeroDivisionError,
        ArithmeticError,
    )
except ImportError:  # pragma: no cover
    _FORWARD_ERRORS = (ValueError, RuntimeError, ZeroDivisionError, ArithmeticError)


_DEFAULT_OPTS = dict(
    n_vs_levels=7,
    vs_range_factor=(0.6, 1.8),
    n_best=10,
    max_candidates=200_000,
    refine_sweeps=3,
    monotonic=False,
)


class GridSearchEngine(InversionEngine):
    """離散 Vs 格子上の全探索 (低次元モデル向け、微分不要)。

    Parameters
    ----------
    forward, misfit
        ``InversionEngine`` の契約どおり。misfit は ``value()`` のみ使う
        (``sqrt_weights`` / Jacobian は不要)。
    n_vs_levels : int
        各層あたりの Vs 候補数。既定 7。
    vs_range_factor : tuple of float
        ``init_model.vs_bounds`` が無い場合に ``init_model.vs`` へ掛ける
        下限・上限係数。既定 (0.6, 1.8)。
    n_best : int
        ``metadata["ensemble"]`` に残す上位候補数。既定 10。
    max_candidates : int
        全探索を許す候補数の上限。既定 200000。これを超える場合は
        座標降下 (coordinate descent) に自動フォールバックする。
    refine_sweeps : int
        座標降下時の掃引回数。既定 3。
    monotonic : bool
        True の場合、深さ方向に Vs が単調非減少の候補のみを評価する。
        低速度層 (LVZ) を排除すると disba の根探索失敗が減り、探索空間も
        大幅に縮む。既定 False (LVZ を許容)。
    """

    def __init__(
        self,
        forward: RayleighForwardSolver,
        misfit: DispersionMisfit,
        **opts,
    ) -> None:
        merged = dict(_DEFAULT_OPTS)
        merged.update(opts)
        super().__init__(forward=forward, misfit=misfit, **merged)
        if int(self.opts["n_vs_levels"]) < 2:
            raise ValueError("n_vs_levels must be >= 2")
        if int(self.opts["n_best"]) < 1:
            raise ValueError("n_best must be >= 1")

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def run_single(
        self,
        observed: PickedDispersionCurve,
        init_model: LayeredEarthModel,
    ) -> RayleighInversionResult:
        opts = self.opts
        n_levels = int(opts["n_vs_levels"])
        levels = self._build_levels(init_model, n_levels)
        n_layers = init_model.n_layers

        n_full = float(n_levels) ** n_layers
        exhaustive = n_full <= float(opts["max_candidates"])

        cache: dict[Tuple[int, ...], float] = {}
        best: List[Tuple[float, Tuple[int, ...]]] = []

        def evaluate(idx: Tuple[int, ...]) -> float:
            hit = cache.get(idx)
            if hit is not None:
                return hit
            vs = np.array([levels[j][i] for j, i in enumerate(idx)], dtype=float)
            try:
                predicted = self.forward.forward(
                    init_model.copy_with_vs(vs), observed.f, mode=observed.mode
                )
                val = float(self.misfit.value(observed, predicted))
                if not np.isfinite(val):
                    val = float("inf")
            except _FORWARD_ERRORS:
                # 物理的に解けない候補は捨てるだけ。探索は止めない。
                val = float("inf")
            cache[idx] = val
            best.append((val, idx))
            return val

        if exhaustive:
            for idx in itertools.product(range(n_levels), repeat=n_layers):
                if opts["monotonic"] and not self._is_monotonic(idx, levels):
                    continue
                evaluate(idx)
            search_mode = "exhaustive"
        else:
            warnings.warn(
                f"GridSearchEngine: {n_full:.3g} candidates "
                f"({n_levels}^{n_layers}) exceeds max_candidates="
                f"{int(opts['max_candidates'])}; falling back to coordinate "
                "descent. Reduce n_layers or n_vs_levels for an exhaustive search.",
                stacklevel=2,
            )
            self._coordinate_descent(
                evaluate, n_layers, n_levels, int(opts["refine_sweeps"]), levels
            )
            search_mode = "coordinate_descent"

        finite = [(v, i) for v, i in best if np.isfinite(v)]
        if not finite:
            # 全候補が forward 失敗。初期モデルをそのまま返し、失敗を明示する。
            warnings.warn(
                "GridSearchEngine: every candidate failed in the forward solver; "
                "returning the initial model unchanged.",
                stacklevel=2,
            )
            return RayleighInversionResult(
                model=init_model,
                predicted_c=np.full_like(observed.c, np.nan),
                residuals=np.full_like(observed.c, np.nan),
                rms=float("inf"),
                n_iter=0,
                converged=False,
                jacobian=None,
                posterior_cov=None,
                metadata=dict(
                    engine="grid_search",
                    search_mode=search_mode,
                    n_evaluated=len(cache),
                    n_feasible=0,
                    all_candidates_failed=True,
                ),
            )

        finite.sort(key=lambda t: t[0])
        best_val, best_idx = finite[0]
        best_vs = np.array(
            [levels[j][i] for j, i in enumerate(best_idx)], dtype=float
        )
        best_model = init_model.copy_with_vs(best_vs)
        predicted = self.forward.forward(
            best_model, observed.f, mode=observed.mode
        )
        residuals = np.asarray(observed.c, dtype=float) - predicted
        rms = float(np.sqrt(np.mean(residuals * residuals)))

        # Jacobian は感度グリッド構築のために 1 度だけ評価する (失敗しても致命的でない)
        try:
            jacobian = self.forward.jacobian(
                best_model, observed.f, mode=observed.mode
            )
        except Exception:  # noqa: BLE001
            jacobian = None

        n_best = int(opts["n_best"])
        ensemble = [
            (
                float(v),
                np.array([levels[j][i] for j, i in enumerate(idx)], dtype=float),
            )
            for v, idx in finite[:n_best]
        ]
        ens_vs = np.stack([vs for _, vs in ensemble], axis=0)

        return RayleighInversionResult(
            model=best_model,
            predicted_c=predicted,
            residuals=residuals,
            rms=rms,
            n_iter=len(cache),
            converged=True,  # 探索は必ず完了する。適合度は rms で判断すること。
            jacobian=jacobian,
            posterior_cov=None,
            metadata=dict(
                engine="grid_search",
                search_mode=search_mode,
                n_evaluated=len(cache),
                n_feasible=len(finite),
                best_misfit=float(best_val),
                ensemble=ensemble,
                ensemble_vs_std=ens_vs.std(axis=0),
                vs_levels=[lv.copy() for lv in levels],
                opts=dict(self.opts),
                note=(
                    "converged=True only means the search finished; judge the fit "
                    "by rms and the spread in ensemble_vs_std"
                ),
            ),
        )

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    def _build_levels(
        self,
        init_model: LayeredEarthModel,
        n_levels: int,
    ) -> List[np.ndarray]:
        """各層の Vs 候補 (対数等分) を作る。"""
        lo, hi = self._bounds(init_model)
        levels: List[np.ndarray] = []
        for j in range(init_model.n_layers):
            a, b = float(lo[j]), float(hi[j])
            if not np.isfinite(a) or a <= 0.0:
                a = max(1e-3, 0.5 * abs(float(init_model.vs[j])))
            if not np.isfinite(b) or b <= a:
                b = a * 2.0
            levels.append(np.geomspace(a, b, n_levels))
        return levels

    def _bounds(
        self, model: LayeredEarthModel
    ) -> Tuple[np.ndarray, np.ndarray]:
        if model.vs_bounds is not None:
            return model.vs_bounds
        f_lo, f_hi = self.opts["vs_range_factor"]
        vs = np.asarray(model.vs, dtype=float)
        return (float(f_lo) * vs, float(f_hi) * vs)

    @staticmethod
    def _is_monotonic(idx: Tuple[int, ...], levels: List[np.ndarray]) -> bool:
        prev = -np.inf
        for j, i in enumerate(idx):
            v = levels[j][i]
            if v < prev:
                return False
            prev = v
        return True

    @staticmethod
    def _coordinate_descent(
        evaluate,
        n_layers: int,
        n_levels: int,
        sweeps: int,
        levels: List[np.ndarray],
    ) -> None:
        """層ごとに 1 次元探索を繰り返す (全探索が高すぎる場合の代替)。

        評価回数は ``sweeps * n_layers * n_levels`` で、層数に対し線形。
        大域最適は保証しないが、``evaluate`` が全候補を ``best`` に積むため
        呼び出し側は常に「これまでで最良」を得られる。
        """
        current = [n_levels // 2] * n_layers
        evaluate(tuple(current))
        for _ in range(max(1, sweeps)):
            improved = False
            for j in range(n_layers):
                vals = []
                for i in range(n_levels):
                    trial = list(current)
                    trial[j] = i
                    vals.append((evaluate(tuple(trial)), i))
                vals.sort(key=lambda t: t[0])
                if np.isfinite(vals[0][0]) and vals[0][1] != current[j]:
                    current[j] = vals[0][1]
                    improved = True
            if not improved:
                break
