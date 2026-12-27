"""ThomsonHaskellSolver — disba (Thomson-Haskell + reduced delta-matrix) wrapper.

disba は Rayleigh / Love wave dispersion の確立実装で、内部は Thomson-Haskell
+ reduced delta-matrix によって数値的に安定。本ファイルはその ``PhaseDispersion``
を薄くラップし、本リポの SI 単位 (m, m/s, kg/m^3, Hz) と
disba の単位 (km, km/s, g/cm^3, s) の橋渡しを行う。

Step ?-1a engine 契約との整合:
  - ``forward(model, freqs, mode)`` は 重みなし c(f) を返す。
  - ``jacobian`` は中心差分。列 (層) ごとに評価し、摂動モデルで forward が
    失敗した列だけ片側差分へフォールバックする (下記)。
  - 返り値は engine 側で ``sqrt(W)`` を掛けて weighted Jacobian / residual を構成
    することを前提に、**重みは一切付与しない**。

Jacobian の設計判断 (計測に基づく):
  disba は ``PhaseSensitivity`` (``srfker96``) を公開しているが、これは解析的な
  感度カーネルではなく **内部で片側 2.5% 差分** を取っているだけである
  (``disba/_cps/_srfker96.py``: ``kernel[i] = (c2 - c1) / (par[i] - tmp)``)。
  本リポの中心差分と比較計測した結果:
    - 精度   : 中心差分の相対誤差 0.0024 に対し ``PhaseSensitivity`` は 0.0283
               (高精度参照解に対する相対 Frobenius ノルム)
    - 速度   : 0.9〜1.3 倍で有意差なし
    - 頑健性 : 全体失敗 1/60 (中心差分は 0/60)
  以上より ``PhaseSensitivity`` は採用しない。

  一方、**列ごとのフォールバック** は実測で効果があった。ある層の摂動モデルで
  disba が根を失うと、従来は例外が Jacobian 全体に伝播して ``jacobian=None``
  となり、``Pseudo2DSectionBuilder`` は「1 CMP でも Jacobian が無ければ
  confidencegrid を作らない」ため **全 CMP の感度情報が失われていた**。
  列単位で片側差分に落とすことで、LVZ を含む難モデル 80 例での全体失敗が
  5/80 → 0/80 になった。
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from src.inversion.rayleigh.forward.base import RayleighForwardSolver
from src.inversion.rayleigh.model import LayeredEarthModel

_M_TO_KM = 1.0 / 1000.0
_KGM3_TO_GCM3 = 1.0 / 1000.0


class ThomsonHaskellSolver(RayleighForwardSolver):
    """disba PhaseDispersion による Rayleigh forward solver。

    Parameters
    ----------
    halfspace_thickness_km : float
        ``LayeredEarthModel.h[-1]`` が +inf または非有限の場合に
        disba へ渡す物理的な厚さ [km]。浅部探査スケール (数 100 m) では
        既定の 1000 km で十分に半無限。
    dc_km_s : float or None
        disba の root-search ステップ [km/s] (``PhaseDispersion(dc=...)``)。
        既定 0.001 km/s (1 m/s)。None の場合、disba 既定値 (0.005 km/s) に従うが、
        浅部の地盤 (Vs 数十〜数百 m/s) では粗すぎて、根が見つからない、または
        基本モードを飛び越えて高次の根を返すことがある。
    algorithm : str
        disba ``PhaseDispersion(algorithm=...)`` (既定 ``"dunkin"``)。
        Thomson-Haskell + reduced delta-matrix 系の root-finder バリアント。
    jacobian_column_fallback : bool
        True (既定) の場合、中心差分のある列 (層) で forward が失敗したとき、
        その列だけ片側差分に落として Jacobian 全体を保存する。
        False にすると従来どおり例外がそのまま伝播する。
    jacobian_eps_rel : float
        Jacobian の摂動量の Vs に対する相対比 (既定 1e-3)。
        ``jacobian(..., eps_rel=...)`` を明示指定した場合はそちらが優先。
        計測上、1e-3 と 1e-2 で逆解析結果に有意差は無かったため既定は据え置き。
    """

    def __init__(
        self,
        *,
        halfspace_thickness_km: float = 1000.0,
        dc_km_s: Optional[float] = 0.001,
        algorithm: str = "dunkin",
        jacobian_column_fallback: bool = True,
        jacobian_eps_rel: float = 1e-3,
    ) -> None:
        try:
            import disba  # noqa: F401  # 遅延 import 検証のため
        except ImportError as e:
            raise ImportError(
                "ThomsonHaskellSolver requires `disba` to be installed. "
                "Install via `uv add disba` or `pip install disba`."
            ) from e
        self.halfspace_thickness_km = float(halfspace_thickness_km)
        self.dc_km_s = dc_km_s
        self.algorithm = str(algorithm)
        self.jacobian_column_fallback = bool(jacobian_column_fallback)
        self.jacobian_eps_rel = float(jacobian_eps_rel)

    def forward(
        self,
        model: LayeredEarthModel,
        freqs: np.ndarray,
        mode: int = 0,
    ) -> np.ndarray:
        from disba import PhaseDispersion

        freqs = np.asarray(freqs, dtype=float)
        if freqs.ndim != 1 or freqs.size == 0:
            raise ValueError(f"freqs must be 1D and non-empty; got shape {freqs.shape}")
        if np.any(freqs <= 0):
            raise ValueError("freqs must be strictly positive")

        # 非物理モデル (Vs<=0 or Vp<=0) は disba 内部で ZeroDivisionError を
        # 起こしうるため事前拒否
        vs_arr = np.asarray(model.vs, dtype=float)
        vp_arr = np.asarray(model.vp, dtype=float)
        if np.any(vs_arr <= 0) or np.any(vp_arr <= 0):
            raise ValueError(
                "model.vs and model.vp must be strictly positive; "
                f"got vs_min={float(np.min(vs_arr))}, vp_min={float(np.min(vp_arr))}"
            )

        # 単位変換 (m -> km, m/s -> km/s, kg/m^3 -> g/cm^3)
        h_km = model.h * _M_TO_KM
        if not np.isfinite(h_km[-1]):
            h_km = h_km.copy()
            h_km[-1] = self.halfspace_thickness_km
        vp_km_s = model.vp * _M_TO_KM
        vs_km_s = model.vs * _M_TO_KM
        rho_gcm3 = model.rho * _KGM3_TO_GCM3

        # disba は ascending periods を期待。元の freqs 順に戻すための index を保持。
        periods = 1.0 / freqs
        sort_idx = np.argsort(periods)
        periods_sorted = periods[sort_idx]

        kwargs = dict(algorithm=self.algorithm)
        if self.dc_km_s is not None:
            kwargs["dc"] = float(self.dc_km_s)
        pd = PhaseDispersion(h_km, vp_km_s, vs_km_s, rho_gcm3, **kwargs)
        try:
            cp = pd(periods_sorted, mode=int(mode), wave="rayleigh")
        except ZeroDivisionError as e:
            # disba 内部の propagator / root-search で分母が 0 になったケース。
            # 物理仕様(伝播行列の数学)は変更せず、catchable な RuntimeError に変換して
            # engine 側の trial-forward 失敗 (inf penalty) ルートに乗せる。
            raise RuntimeError(
                "disba raised ZeroDivisionError in ThomsonHaskellSolver.forward "
                f"(periods_sorted={periods_sorted!r}, mode={mode}): {e}"
            ) from e

        # disba は不安定な周期で点を脱落させることがある (= partial result)。
        # Step ?-1b ではマスク補完せず明示的に失敗させる。
        returned_periods = np.asarray(cp.period, dtype=float)
        returned_vel_km_s = np.asarray(cp.velocity, dtype=float)
        if returned_periods.size != periods_sorted.size:
            raise RuntimeError(
                "disba returned a partial dispersion curve "
                f"({returned_periods.size}/{periods_sorted.size} points). "
                "Adjust frequency range, layer parameters, or `dc_km_s`. "
                "NaN-padded results are not supported in Step ?-1b."
            )

        # km/s -> m/s に戻し、元 freqs 順に並び戻す。
        velocity_sorted_m_s = returned_vel_km_s * 1000.0
        unsort_idx = np.argsort(sort_idx)
        return velocity_sorted_m_s[unsort_idx]

    def jacobian(
        self,
        model: LayeredEarthModel,
        freqs: np.ndarray,
        mode: int = 0,
        eps_rel: Optional[float] = None,
        eps_floor: float = 1e-2,
    ) -> np.ndarray:
        """∂c/∂Vs_j を列ごとの中心差分で計算する (失敗列は片側差分)。

        base 実装との違いは **失敗の粒度** のみで、成功時の数値は同一である
        (同じ中心差分公式・同じ摂動量)。ある層 j の摂動モデルで disba が根を
        失った場合、base 実装では例外が Jacobian 全体に伝播して呼び出し側が
        ``jacobian=None`` を受け取り、``Pseudo2DSectionBuilder`` が
        confidencegrid を丸ごと諦めてしまう。本実装はその列だけ片側差分
        (前進 → 後退の順に試行) に落とし、両方失敗した場合のみ 0 列とする。

        Parameters
        ----------
        eps_rel : float or None
            摂動量の Vs に対する相対比。None なら ``self.jacobian_eps_rel``。
        eps_floor : float
            vs_j がゼロに近いときの最小摂動量 [m/s]。
        """
        eps_rel_eff = self.jacobian_eps_rel if eps_rel is None else float(eps_rel)
        if not self.jacobian_column_fallback:
            return super().jacobian(
                model, freqs, mode=mode, eps_rel=eps_rel_eff, eps_floor=eps_floor
            )

        freqs = np.asarray(freqs, dtype=float)
        n = model.n_layers
        m = freqs.shape[0]
        jac = np.zeros((m, n), dtype=float)
        c_base: Optional[np.ndarray] = None
        degraded: list[int] = []
        failed: list[int] = []

        for j in range(n):
            eps = max(eps_rel_eff * abs(float(model.vs[j])), eps_floor)
            vs_plus = model.vs.copy()
            vs_minus = model.vs.copy()
            vs_plus[j] += eps
            vs_minus[j] -= eps

            try:
                c_plus = self.forward(model.copy_with_vs(vs_plus), freqs, mode=mode)
                c_minus = self.forward(model.copy_with_vs(vs_minus), freqs, mode=mode)
            except Exception:  # noqa: BLE001 — disba の例外種は複数ありうる
                pass
            else:
                jac[:, j] = (c_plus - c_minus) / (2.0 * eps)
                continue

            # 片側差分へフォールバック。基準値は 1 度だけ評価する。
            if c_base is None:
                try:
                    c_base = self.forward(model, freqs, mode=mode)
                except Exception:  # noqa: BLE001
                    c_base = np.full(m, np.nan)
            if not np.all(np.isfinite(c_base)):
                failed.append(j)
                continue

            for vs_side, sign in ((vs_plus, 1.0), (vs_minus, -1.0)):
                try:
                    c_side = self.forward(
                        model.copy_with_vs(vs_side), freqs, mode=mode
                    )
                except Exception:  # noqa: BLE001
                    continue
                jac[:, j] = sign * (c_side - c_base) / eps
                degraded.append(j)
                break
            else:
                failed.append(j)

        if degraded or failed:
            warnings.warn(
                "ThomsonHaskellSolver.jacobian: central difference failed for "
                f"layer(s) {sorted(degraded + failed)}; "
                f"{len(degraded)} fell back to a one-sided difference and "
                f"{len(failed)} were set to zero. The Jacobian is still usable "
                "but those layers' sensitivities are degraded.",
                stacklevel=2,
            )
        return jac
