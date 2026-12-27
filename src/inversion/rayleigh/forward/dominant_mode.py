"""DominantModeSolver — 周波数ごとに振幅が最大のモードの位相速度を返す順計算。

なぜ必要か
----------
硬い層が軟らかい層の上にある地盤や低速層を挟む地盤では、地表の上下動で高次モードが
基本モードより強くなる帯域がある。分散像の最大値を拾った観測曲線は、そこで高次モードに
移る。基本モードだけの理論曲線では、この観測を説明できない (Tokimatsu et al. 1992、
Hayashi 2012)。

計算
----
1. 各モードの位相速度 c_m(f) を disba (``PhaseDispersion``) で求める。
2. 鉛直の点震源に対する地表の上下動の応答 K(k, ω) = N/D の留数

       R_m = N(k_m) / (∂D/∂k)|_{k_m},   k_m = ω / c_m

   を求める。遠方での振幅は |R_m| k_m |H0^(2)(k_m r)| ∝ |R_m| sqrt(k_m) / sqrt(r) なので、
   |R_m| sqrt(k_m) をモード間で比べる (Harkrider 1964 の媒質応答 A_m を使った
   A_m / sqrt(k_m)、Tokimatsu et al. 1992 式 (11) と同じ比になる)。
3. 周波数ごとに、これが最大のモードの c_m を返す。

N と D は、各層の波を「上の境界から下へ減衰する波」と「下の境界から上へ減衰する波」に
分け、半空間から上へ反射行列を順に求めて計算する。指数関数的に増える項が現れないので、
高い周波数や厚い層でも桁落ちしない。∂D/∂k は中心差分で求める。

制約
----
- 半空間の Vs より速い成分 (漏洩モード・実体波) は含まない。
- 複数のモードが同じくらい強いとき、実測の見かけの位相速度は受振器の位置でも変わる
  (Tokimatsu et al. 1992)。本クラスは最も強い 1 つのモードだけを見る。
- 最大のモードは周波数の途中で入れ替わるので、c は Vs について不連続になりうる。
  微分を使うエンジン (damped_lsq、lci_damped) は、偏微分をモードを固定して求めれば
  動くが、出発点によって悪い解に落ちる。初期モデルを何通りか変えて最良の解を採る。
- 材料減衰と震源の特性は考えない。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from src.inversion.rayleigh.forward.base import RayleighForwardSolver
from src.inversion.rayleigh.model import LayeredEarthModel

#: ∂D/∂k の中心差分の刻み (k に対する比)。
_DK_REL = 1e-5


def _mul(a, b):
    """(2, 2, ...) の行列積。"""
    return np.stack(
        [
            np.stack([a[0, 0] * b[0, 0] + a[0, 1] * b[1, 0],
                      a[0, 0] * b[0, 1] + a[0, 1] * b[1, 1]]),
            np.stack([a[1, 0] * b[0, 0] + a[1, 1] * b[1, 0],
                      a[1, 0] * b[0, 1] + a[1, 1] * b[1, 1]]),
        ]
    )


def _det(a):
    return a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]


def _adj(a):
    return np.stack([np.stack([a[1, 1], -a[0, 1]]), np.stack([-a[1, 0], a[0, 0]])])


def _layer_waves(k, w, vs, vp, mu):
    """1 層の (変位, 応力) の固有ベクトル。列は P・S、下向きと上向きを返す。

    変位は (u_r, u_z)、応力は (τ_rz, σ_zz)。u_r と τ_rz は 90 度の位相差を除いてあるので
    係数は実数になる (鉛直方向に振動する波では ν が純虚数)。
    """
    kb2 = (w / vs) ** 2
    na = np.sqrt((k * k - (w / vp) ** 2).astype(complex))
    nb = np.sqrt((k * k - kb2).astype(complex))
    g = mu * (2.0 * k * k - kb2)
    kc = k.astype(complex)
    gc = g.astype(complex)
    p, s = 2.0 * mu * k * na, 2.0 * mu * k * nb
    u_dn = np.stack([np.stack([-kc, nb]), np.stack([-na, kc])])
    t_dn = np.stack([np.stack([p, -gc]), np.stack([gc, -s])])
    u_up = np.stack([np.stack([-kc, -nb]), np.stack([na, kc])])
    t_up = np.stack([np.stack([-p, -gc]), np.stack([gc, s])])
    return na, nb, u_dn, t_dn, u_up, t_up


def _response_nd(model: LayeredEarthModel, k: np.ndarray, w: np.ndarray):
    """地表の鉛直応答 K(k, ω) = N/D の (N, D)。k・w は同じ形の配列。"""
    mu = model.rho * model.vs**2
    # 応力を代表的な剛性で割り、変位と桁をそろえる
    scale = float(mu[0])
    n = model.n_layers
    _, _, u, t, _, _ = _layer_waves(k, w, model.vs[-1], model.vp[-1], mu[-1] / scale)
    # 下側の境界での (変位, 応力) を、2 つの独立な解の列で持つ
    for i in range(n - 2, -1, -1):
        na, nb, u_dn, t_dn, u_up, t_up = _layer_waves(
            k, w, model.vs[i], model.vp[i], mu[i] / scale
        )
        ea, eb = np.exp(-na * model.h[i]), np.exp(-nb * model.h[i])
        # 下の境界で t = Z u (Z = t u^-1) を満たす上向き波 b = R a を求める。
        # 両辺に det(u) を掛けて逆行列を避ける
        z, du = _mul(t, _adj(u)), _det(u)
        lhs = t_up * du - _mul(z, u_up)
        rhs = t_dn * du - _mul(z, u_dn)
        r = -_mul(_adj(lhs), rhs) / _det(lhs)
        # b は下の境界、a は上の境界で測るので、層を 1 回ずつ通る
        r = np.stack(
            [np.stack([ea * r[0, 0] * ea, ea * r[0, 1] * eb]),
             np.stack([eb * r[1, 0] * ea, eb * r[1, 1] * eb])]
        )
        u = u_dn + _mul(u_up, r)
        t = t_dn + _mul(t_up, r)
    # 地表で (τ, σ) = (0, 1) となる組み合わせの上下動
    return _mul(u, _adj(t))[1, 1] / scale, _det(t)


def surface_response_residue(
    model: LayeredEarthModel, freqs: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """モードの位相速度 ``c`` での |Res K| [m^2/N の単位系]。形は ``c`` と同じ。

    ``c`` が NaN の要素は NaN。
    """
    c = np.asarray(c, dtype=float)
    w = np.broadcast_to(2.0 * np.pi * np.asarray(freqs, dtype=float), c.shape)
    out = np.full(c.shape, np.nan)
    ok = np.isfinite(c)
    if not np.any(ok):
        return out
    k, w = w[ok] / c[ok], w[ok]
    dk = _DK_REL * k
    num, den = _response_nd(
        model, np.stack([k, k + dk, k - dk]), np.stack([w, w, w])
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        out[ok] = np.abs(num[0] * 2.0 * dk / (den[1] - den[2]))
    return out


class DominantModeSolver(RayleighForwardSolver):
    """上下動の振幅が最大のモードの位相速度を返す forward solver。

    Parameters
    ----------
    n_modes : int
        調べるモードの数 (0 次から)。Hayashi (2012) は最大 15。多いほど遅い。
    dc_km_s : float
        disba の根の探索の刻み [km/s]。粗いと、近接した 2 つのモードを見落とす。
    halfspace_thickness_km : float
        半空間として disba に渡す厚さ [km]。
    """

    def __init__(
        self,
        *,
        n_modes: int = 5,
        dc_km_s: float = 0.002,
        halfspace_thickness_km: float = 1000.0,
    ) -> None:
        try:
            import disba  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "DominantModeSolver requires `disba` to be installed. "
                "Install via `uv add disba` or `pip install disba`."
            ) from e
        if int(n_modes) < 1:
            raise ValueError("n_modes must be >= 1")
        self.n_modes = int(n_modes)
        self.dc_km_s = float(dc_km_s)
        self.halfspace_thickness_km = float(halfspace_thickness_km)

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def modal_curves(
        self, model: LayeredEarthModel, freqs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """各モードの位相速度 [m/s] と相対振幅。どちらも形は (n_modes, m)。

        振幅は |Res K| sqrt(k)。同じ周波数のモードどうしの比だけに意味がある。
        その周波数に存在しないモードは NaN。
        """
        freqs = self._check(model, freqs)
        c = self._phase_velocities(model, freqs)
        amp = surface_response_residue(model, freqs, c)
        return c, amp * np.sqrt(2.0 * np.pi * freqs / c)

    def dominant(
        self, model: LayeredEarthModel, freqs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """振幅が最大のモードの位相速度 [m/s] とモード番号。"""
        c, amp = self.modal_curves(model, freqs)
        score = np.where(np.isfinite(amp), amp, -1.0)
        idx = np.argmax(score, axis=0)
        cols = np.arange(c.shape[1])
        if np.any(score[idx, cols] < 0.0):
            raise RuntimeError(
                "DominantModeSolver: no mode was found at some frequencies "
                "(phase velocity above the half-space Vs, or root search failure)"
            )
        return c[idx, cols], idx

    def forward(
        self, model: LayeredEarthModel, freqs: np.ndarray, mode: int = 0
    ) -> np.ndarray:
        """振幅が最大のモードの c(f)。モードは自動で選ぶので ``mode`` は 0 だけ。"""
        if int(mode) != 0:
            raise ValueError("DominantModeSolver chooses the mode itself; use mode=0")
        return self.dominant(model, freqs)[0]

    def jacobian(
        self,
        model: LayeredEarthModel,
        freqs: np.ndarray,
        mode: int = 0,
        eps_rel: float = 1e-3,
        eps_floor: float = 1e-2,
    ) -> np.ndarray:
        """∂c/∂Vs_j。モードの選び方をこのモデルのものに固定した中心差分。

        感度 (断面の信頼度) を見るためのもので、モードの入れ替わりは含まない。
        摂動したモデルで同じモードが見つからない点は 0 とする。
        """
        if int(mode) != 0:
            raise ValueError("DominantModeSolver chooses the mode itself; use mode=0")
        freqs = np.asarray(freqs, dtype=float)
        _, idx = self.dominant(model, freqs)
        cols = np.arange(freqs.size)
        jac = np.zeros((freqs.size, model.n_layers))
        for j in range(model.n_layers):
            eps = max(eps_rel * abs(float(model.vs[j])), eps_floor)
            both = []
            for sign in (1.0, -1.0):
                vs = model.vs.copy()
                vs[j] += sign * eps
                both.append(
                    self._phase_velocities(
                        model.copy_with_vs(vs), freqs, int(idx.max()) + 1
                    )[idx, cols]
                )
            jac[:, j] = (both[0] - both[1]) / (2.0 * eps)
        return np.where(np.isfinite(jac), jac, 0.0)

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check(model: LayeredEarthModel, freqs: np.ndarray) -> np.ndarray:
        freqs = np.asarray(freqs, dtype=float)
        if freqs.ndim != 1 or freqs.size == 0 or np.any(freqs <= 0):
            raise ValueError("freqs must be 1D, non-empty and strictly positive")
        if np.any(model.vs <= 0) or np.any(model.vp <= 0):
            raise ValueError("model.vs and model.vp must be strictly positive")
        return freqs

    def _phase_velocities(
        self, model: LayeredEarthModel, freqs: np.ndarray, n_modes: Optional[int] = None
    ) -> np.ndarray:
        from disba import DispersionError, PhaseDispersion

        h = model.h / 1000.0
        if not np.isfinite(h[-1]):
            h = h.copy()
            h[-1] = self.halfspace_thickness_km
        solver = PhaseDispersion(
            h, model.vp / 1000.0, model.vs / 1000.0, model.rho / 1000.0,
            dc=self.dc_km_s,
        )
        periods, back = np.unique(1.0 / freqs, return_inverse=True)
        n_modes = self.n_modes if n_modes is None else n_modes
        out = np.full((n_modes, freqs.size), np.nan)
        for m in range(n_modes):
            try:
                curve = solver(periods, mode=m, wave="rayleigh")
            except (DispersionError, ZeroDivisionError):
                break
            if len(curve.period) == 0:
                break
            full = np.full(periods.size, np.nan)
            full[np.searchsorted(periods, curve.period)] = curve.velocity * 1000.0
            out[m] = full[back]
        return out
