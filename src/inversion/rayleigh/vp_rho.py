"""Vs の更新に合わせて Vp・密度を決め直す規則。

逆解析で動かすのは Vs だけだが、Vp を初期値のまま固定すると、初期 Vs から決めた
Vp が残差の下限を決めてしまう。``LayeredEarthModel.vp_rule`` に規則を持たせると、
``copy_with_vs`` が Vs と一緒に Vp・密度を更新する。engine も Jacobian の差分も
``copy_with_vs`` を通るので、順計算と勾配は必ず同じ Vp を使う。

規則 (``VP_RULES``)
-------------------
``"fixed"``
    Vp・密度は初期値のまま (従来の挙動)。モデルには規則を付けない。
``"ratio"``
    層ごとに、規則を付けた時点の Vp/Vs 比を保つ。密度は変えない。
``"empirical"``
    Vp = 1.29 + 1.11 Vs                      [km/s]   狐崎ほか (1990) 式 (6)
    rho = 1.2475 + 0.399 Vp - 0.026 Vp^2     [g/cm^3] Ludwig et al. (1970)

経験式の適用範囲
----------------
- 狐崎ほか (1990), 自然災害科学 9(3), 1-17 は深い堆積層の坑井データによる式で、
  Vp は必ず 1.29 km/s を超える。**地下水面より上の浅い層には合わない。**
- Ludwig et al. (1970), The Sea, vol. 4, part 1 の式は、Hayashi (2008) 京都大学
  博士論文の式 (5.8.3) からの引用。原典は未確認。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np

if TYPE_CHECKING:  # model.py が本モジュールを import するため、実行時は循環を避ける
    from src.inversion.rayleigh.model import LayeredEarthModel

VP_RULES = ("fixed", "ratio", "empirical")


def empirical_vp(vs: np.ndarray) -> np.ndarray:
    """狐崎ほか (1990) 式 (6)。入出力とも [m/s]。"""
    return 1290.0 + 1.11 * np.asarray(vs, dtype=float)


def empirical_rho(vp: np.ndarray) -> np.ndarray:
    """Ludwig et al. (1970) の Vp-密度の式。入力 [m/s]、出力 [kg/m^3]。"""
    vp_km_s = np.asarray(vp, dtype=float) * 1e-3
    return 1e3 * (1.2475 + 0.399 * vp_km_s - 0.026 * vp_km_s**2)


@dataclass(frozen=True, eq=False)
class VpRhoRule:
    """``LayeredEarthModel.vp_rule`` に入れる規則 (``attach_vp_rule`` で作る)。

    ``ratio`` は ``name="ratio"`` のときの層ごとの Vp/Vs。
    """

    name: str
    ratio: Optional[np.ndarray] = None

    def apply(self, vs: np.ndarray, rho: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """新しい Vs に対する (Vp, 密度) を、独立した配列で返す。"""
        if self.name == "ratio":
            return self.ratio * vs, rho.copy()
        vp = empirical_vp(vs)
        return vp, empirical_rho(vp)


def attach_vp_rule(model: "LayeredEarthModel", rule: str) -> "LayeredEarthModel":
    """規則を付けたモデルの複製を返す。

    ``"fixed"`` は何も付けず、``model`` をそのまま返す。``"empirical"`` では
    Vp・密度をこの時点で経験式の値に置き換える。
    """
    if rule not in VP_RULES:
        raise ValueError(f"vp_rule must be one of {list(VP_RULES)}; got {rule!r}")
    if rule == "fixed":
        return model
    out = model.copy_with_vs(model.vs)
    out.vp_rule = VpRhoRule(
        name=rule, ratio=(model.vp / model.vs) if rule == "ratio" else None
    )
    return out.copy_with_vs(model.vs)
