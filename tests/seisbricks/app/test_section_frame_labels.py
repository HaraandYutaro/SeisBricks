"""``build_section_frame`` の任意属性読み取り (prompt30_1.md T1 手順8)。

任意属性 (``x_label``/``y_label``/``value_label``/``y_down``/
``zero_as_missing``) が無いダミーで、v9 以前とビット同一の挙動になることを
確かめる (plan30 §12 G4)。
"""

from __future__ import annotations

import numpy as np

from src.seisbricks.app.section_frame import build_section_frame


class _BareSection:
    """必須 3 属性 (cmpx/depthz/vsgrid) だけを持つダミー。"""

    def __init__(self):
        self.cmpx = np.array([0.0, 1.0])
        self.depthz = np.array([0.0, 1.0, 2.0])
        self.vsgrid = np.array(
            [[100.0, 0.0], [0.0, 150.0], [200.0, 250.0]]
        )


def test_bare_section_keeps_the_pre_v10_defaults():
    frame = build_section_frame(_BareSection())

    assert frame is not None
    assert frame.x_label == "CMP 位置 [m]"
    assert frame.y_label == "深度 [m]"
    assert frame.value_label == "Vs [m/s]"
    assert frame.y_down is True
    # zero_as_missing の既定は真: 0.0 は欠測になる (v9 以前と同じ)
    assert np.isnan(frame.values).sum() == 2
