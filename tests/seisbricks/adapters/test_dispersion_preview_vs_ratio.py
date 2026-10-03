"""``make_profile_fn`` の ``vs_ratio`` 引数 (plan40 T2, prompt40_2)。

Love 波は ``vs_ratio=1.0``、Rayleigh は既定 ``0.92``。1D プレビューの
Vs はここでしか換算しない (``wavelength_depth_profile`` の ``vs_ratio``
をそのまま渡すだけ) ので、確かめるのは配線と ``ValueError`` だけでよい。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.adapters.dispersion_preview import make_profile_fn


def test_love_vs_ratio_gives_vs_that_is_rayleighs_devided_by_0_92():
    f = [10.0, 20.0]
    c = [150.0, 250.0]

    rayleigh_profile = make_profile_fn(2.5)
    love_profile = make_profile_fn(2.5, 1.0)

    _, vs_rayleigh = rayleigh_profile(f, c)
    _, vs_love = love_profile(f, c)

    np.testing.assert_allclose(vs_love, vs_rayleigh * 0.92)


def test_vs_ratio_zero_is_rejected():
    with pytest.raises(ValueError):
        make_profile_fn(2.5, 0.0)
