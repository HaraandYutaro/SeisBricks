"""厚さと Vs の分かっている表層（舗装など）を載せて解く順計算。

舗装のような薄くて硬い表層は、位相速度の感度が小さく、Vs を推定しにくい
（Shen et al. 2016）。そこで厚さと Vs を既知として固定し、その下の層だけを未知数にする
（道路上の表面波探査での例は Gribler et al. 2020）。

逆解析エンジンに渡すモデルは **表層を含まない**（深さ 0 が表層の下面）。順計算のたびに
表層を足すので、エンジンの側は何も変えなくてよい。結果は ``to_full_result`` で、
表層を含むモデル（深さ 0 が地表）に戻す。
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.inversion.rayleigh.forward.thomson_haskell import ThomsonHaskellSolver
from src.inversion.rayleigh.model import LayeredEarthModel, RayleighInversionResult

#: 舗装のポアソン比と密度 [kg/m^3]（Gribler et al. 2020 が使った値）。
PAVEMENT_POISSON: float = 0.40
PAVEMENT_RHO: float = 2100.0


class FixedTopLayerSolver(ThomsonHaskellSolver):
    """``thickness`` [m]・``vs`` [m/s] の既知の層を、渡されたモデルの上に載せて解く。"""

    def __init__(
        self,
        thickness: float,
        vs: float,
        *,
        poisson: float = PAVEMENT_POISSON,
        rho: float = PAVEMENT_RHO,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        for name, value in (("thickness", thickness), ("vs", vs), ("rho", rho)):
            if not (np.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be finite and positive; got {value!r}")
        if not 0.0 <= poisson < 0.5:
            raise ValueError(f"poisson must be in [0, 0.5); got {poisson!r}")
        self.thickness = float(thickness)
        self.vs = float(vs)
        self.vp = self.vs * float(np.sqrt(2.0 * (1.0 - poisson) / (1.0 - 2.0 * poisson)))
        self.rho = float(rho)

    def full_model(self, model: LayeredEarthModel) -> LayeredEarthModel:
        """表層を足したモデル。表層の Vs の範囲は 1 点に固定し、``vp_rule`` は付けない。"""
        bounds = model.vs_bounds
        return LayeredEarthModel(
            vs=np.r_[self.vs, model.vs],
            vp=np.r_[self.vp, model.vp],
            rho=np.r_[self.rho, model.rho],
            h=np.r_[self.thickness, model.h],
            vs_bounds=(
                None if bounds is None else tuple(np.r_[self.vs, b] for b in bounds)
            ),
        )

    def forward(self, model, freqs, mode=0):
        # jacobian は親のものがこの forward を呼ぶ（未知数は表層の下の層だけ）
        return super().forward(self.full_model(model), freqs, mode=mode)

    def to_full_result(self, result: RayleighInversionResult) -> RayleighInversionResult:
        """表層の下だけの結果を、表層を含む結果にする（表層の感度と分散は 0）。"""
        jac, cov = result.jacobian, result.posterior_cov
        return replace(
            result,
            model=self.full_model(result.model),
            jacobian=None if jac is None else np.pad(np.asarray(jac), ((0, 0), (1, 0))),
            posterior_cov=None if cov is None else np.pad(np.asarray(cov), ((1, 0), (1, 0))),
        )
