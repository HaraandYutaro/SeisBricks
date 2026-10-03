"""分散ピッキング編集プレビューのための薄いラッパ
(prompt23a タスク3, ``UImodify_v5.pdf`` p.5)。

``app/`` は ``src/inversion/`` を直接 import しない (依存方向
``ui → app → core → adapters``) ので、``DispersionSeries.profile_from``
に注入する callable はここで作る。やっていることは
``wavelength_depth_profile`` への**引数の形合わせ**だけである。

モジュールスコープで ``src.inversion`` を import してよい根拠:
``src.inversion.rayleigh.section_wavelength`` は numpy と ``model.py``
の dataclass だけを要し、``src/processor/group_processor.py`` のような
import 時副作用 (``warnings.filterwarnings`` / ``plt.style.use``) を
持たない (実測: クリーンなプロセスで import 可能)。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from src.inversion.rayleigh.section_wavelength import wavelength_depth_profile


def make_profile_fn(
    depth_factor: float,
    vs_ratio: float = 0.92,
) -> Callable[[Any, Any], tuple[np.ndarray, np.ndarray]]:
    """``DispersionSeries.profile_from`` に渡す callable を作る。

    ``wavelength_depth_profile`` は ``PickedDispersionCurve`` の
    ``.f`` / ``.c`` しか読まない (``section_wavelength.py``) ので、
    編集中の ``(f, c)`` は ``SimpleNamespace`` に載せて渡す。
    ``c_std`` / ``mode`` は参照されないため持たせない。

    ``depth_factor`` は ``RayleighRunResult.depth_factor`` から渡される
    —— 断面を作った係数と同じものでプロファイルを引かないと、
    右上の 1D プレビューと断面の値がずれる。

    ``vs_ratio`` は ``c → Vs`` の換算係数。既定 0.92 は Rayleigh
    (Poisson 比 0.25 の Rayleigh 方程式)。Love 波の位相速度は Vs に
    ほぼ等しいため 1.0 を渡す (plan40 §13 U2)。
    """
    depth_factor = float(depth_factor)
    if depth_factor <= 0.0:
        raise ValueError(f"depth_factor must be > 0, got {depth_factor}")
    vs_ratio = float(vs_ratio)
    if vs_ratio <= 0.0:
        raise ValueError(f"vs_ratio must be > 0, got {vs_ratio}")

    def profile(f: Any, c: Any) -> tuple[np.ndarray, np.ndarray]:
        picked = SimpleNamespace(
            f=np.asarray(f, dtype=float), c=np.asarray(c, dtype=float)
        )
        return wavelength_depth_profile(
            picked, depth_factor=depth_factor, vs_ratio=vs_ratio
        )

    return profile
