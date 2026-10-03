"""``近オフセットミュート`` (``TraceEditor.mute_near_offset`` /
``core_bridge.mute_near_offset``).

震源近傍オフセットの ch を除去する op。``remove()`` と同じく軸を選ばない
(全軸一括除去) ので、mixin にもスキーマにも ``axis`` が無い —— UI の
変数設定欄も ``offset`` の 1 行だけになる。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.mixins.single.trace_editor import TraceEditor
from src.seisbricks.adapters.core_bridge import (
    MuteNearOffsetOp,
    MuteNearOffsetParams,
    register_core_bridge_ops,
)
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.ops.registry import OpContext, OpRegistry
from src.seisbricks.ui.palette.form_generator import ParamForm
from src.seisbricks.ui.palette.op_hints import hints_for
from src.seisbricks.ui.palette.tool_blocks import (
    TOOL_COLORS,
    TOOL_GROUPS,
    TOOL_ORDER,
)

_CTX = OpContext(block_id=BlockId("b"), lane_id=LaneId("L"), geometry=None)


class _Dummy(TraceEditor):
    """``TraceEditor`` が ``remove()`` で触る属性だけを持つ最小の器。

    ``SingleProcesser`` を作らないのは、import 時の副作用
    (``plt.style.use`` 等) を避けるため —— ``core_bridge`` の設計方針と同じ。
    """

    def __init__(self, distance, source_x, n_samples=8):
        self.distance = np.asarray(distance, dtype=float)
        self.source_x = source_x
        n_ch = self.distance.shape[0]
        # ch 番号が値からわかるようにしておく (どの行が残ったかを見るため)
        base = np.arange(n_ch, dtype=float)[:, None] * np.ones(n_samples)
        self.x = base.copy()
        self.y = base.copy() + 100.0
        self.z = base.copy() + 200.0
        self.analysis_x = "raw"
        self.analysis_y = "raw"
        self.analysis_z = "raw"
        self.x_distance = self.distance.copy()
        self.z_distance = np.zeros(n_ch)
        self.Num_sensor = n_ch


# ============================================ 1. mixin: 該当 ch だけが消える
def test_removes_only_channels_within_offset() -> None:
    # 震源 6.0 m, センサーは 1..8 m。offset=1.5 なら 5.0 / 6.0 / 7.0 の 3 本。
    sp = _Dummy(distance=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], source_x=6.0)

    sp.mute_near_offset(1.5)

    assert sp.distance.tolist() == [1.0, 2.0, 3.0, 4.0, 8.0]
    assert sp.Num_sensor == 5
    # 全軸が同じインデックスで縮む
    for axis, bias in (("x", 0.0), ("y", 100.0), ("z", 200.0)):
        arr = getattr(sp, axis)
        assert arr.shape == (5, 8)
        assert arr[:, 0].tolist() == [0.0 + bias, 1.0 + bias, 2.0 + bias, 3.0 + bias, 7.0 + bias]
    # 形状メタも 1 回だけ縮む
    assert sp.x_distance.tolist() == [1.0, 2.0, 3.0, 4.0, 8.0]
    assert sp.z_distance.shape == (5,)
    # 履歴は remove() の "_rm([...])" に任せている
    assert sp.analysis_y == "raw_rm([4, 5, 6])"


# ============================================ 2. 境界は狭義不等号 (等号は残る)
def test_boundary_is_strict_less_than() -> None:
    sp = _Dummy(distance=[4.0, 5.0, 6.0, 7.0, 8.0], source_x=6.0)

    sp.mute_near_offset(1.0)  # |d-6| < 1 → 6.0 のみ (5.0 / 7.0 はちょうど 1.0)

    assert sp.distance.tolist() == [4.0, 5.0, 7.0, 8.0]


def test_default_offset_is_one_metre() -> None:
    sp = _Dummy(distance=[5.0, 5.5, 6.0, 7.0], source_x=6.0)

    sp.mute_near_offset()  # 既定 offset=1.0

    assert sp.distance.tolist() == [5.0, 7.0]


# ============================================ 3. 該当 0 本は no-op
def test_no_matching_channel_is_a_no_op() -> None:
    sp = _Dummy(distance=[1.0, 2.0, 3.0], source_x=100.0)
    before = sp.y.copy()

    sp.mute_near_offset(1.0)

    assert sp.distance.tolist() == [1.0, 2.0, 3.0]
    assert sp.Num_sensor == 3
    assert np.array_equal(sp.y, before)
    assert sp.analysis_y == "raw"  # 履歴も汚さない


def test_zero_offset_is_a_no_op() -> None:
    sp = _Dummy(distance=[1.0, 2.0, 6.0], source_x=6.0)

    sp.mute_near_offset(0.0)  # |d-6| < 0 は誰も満たさない

    assert sp.distance.tolist() == [1.0, 2.0, 6.0]


# ============================================ 4. 全 ch 該当は警告つきで実行
def test_removing_every_channel_warns() -> None:
    sp = _Dummy(distance=[5.9, 6.0, 6.1], source_x=6.0)

    with pytest.warns(UserWarning, match="全 3 ch"):
        sp.mute_near_offset(1.0)

    assert sp.distance.shape == (0,)
    assert sp.y.shape == (0, 8)


# ============================================ 5. 前提が無いときは ValueError
def test_missing_distance_raises() -> None:
    sp = _Dummy(distance=[1.0, 2.0], source_x=1.0)
    sp.distance = None

    with pytest.raises(ValueError, match="distance"):
        sp.mute_near_offset(1.0)


def test_missing_source_x_raises() -> None:
    sp = _Dummy(distance=[1.0, 2.0], source_x=1.0)
    sp.source_x = None

    with pytest.raises(ValueError, match="source_x"):
        sp.mute_near_offset(1.0)


# ============================================ 6. op: 上流を壊さない
def test_op_does_not_mutate_its_input() -> None:
    upstream = _Dummy(distance=[1.0, 2.0, 3.0, 4.0], source_x=2.0)
    y_before = upstream.y
    y_values_before = upstream.y.copy()
    distance_before = upstream.distance.copy()

    result = MuteNearOffsetOp().apply(upstream, MuteNearOffsetParams(offset=1.5), _CTX)

    assert result is not upstream
    assert upstream.y is y_before
    assert np.array_equal(upstream.y, y_values_before)
    assert np.array_equal(upstream.distance, distance_before)
    assert result.distance.tolist() == [4.0]


# ============================================ 7. registry / メタ情報
def test_op_is_registered_with_the_pdf_display_name() -> None:
    registry = OpRegistry()
    register_core_bridge_ops(registry)

    assert "core_bridge.mute_near_offset" in registry
    op = registry.get("core_bridge.mute_near_offset")
    assert op.display_name == "近オフセットミュート"
    assert op.mutates_geometry is True


def test_schema_has_offset_only_and_defaults_to_one() -> None:
    assert set(MuteNearOffsetParams.model_fields) == {"offset"}
    assert MuteNearOffsetParams().offset == 1.0


# ============================================ 8. フォーム: 1 行だけ / advanced なし
def test_form_shows_offset_only_and_no_advanced_section(qapp) -> None:
    form = ParamForm(
        MuteNearOffsetParams, hints=hints_for("core_bridge.mute_near_offset")
    )

    assert form.field_names() == ["offset"]
    assert not form.is_advanced("offset")
    assert not form.advanced_section.isVisibleTo(form)
    assert form.values() == {"offset": 1.0}


# ============================================ 9. Tools パレットへの登録
def test_registered_in_the_tool_palette_constants() -> None:
    assert "core_bridge.mute_near_offset" in TOOL_ORDER
    assert TOOL_COLORS["core_bridge.mute_near_offset"] == "#a5a5a5"
    # 除去・切り取り・ミュートの第 1 群の末尾 (= 区切り空きの直前)
    assert TOOL_GROUPS[0][-1] == "core_bridge.mute_near_offset"
    # 初動前ミュート → 後続波ミュートの直後
    order = list(TOOL_ORDER)
    assert (
        order.index("core_bridge.mute_near_offset")
        == order.index("core_bridge.mute_subsequent") + 1
    )
