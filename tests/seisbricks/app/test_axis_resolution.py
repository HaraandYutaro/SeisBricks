"""軸の解決 (UImodify_v6.pdf p.1 修正案 1).

「そのデータがどの軸を持っているか」と「プレビューが描く 1 本」を
決める純関数。**Qt を要らない** —— ``QApplication`` 無しで走ることが
このモジュールの設計そのものなので、ここに Qt の import は 1 つも無い。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.seisbricks.app.axis_resolution import (
    AXIS_ORDER,
    PREVIEW_PRIORITY,
    block_axis_for,
    resolve_preview_axis,
    valid_axes_of,
)


class _Data:
    """``SingleProcesser`` のかわり: 属性を持つだけの入れ物。"""

    def __init__(self, **axes: Any) -> None:
        for name, value in axes.items():
            setattr(self, name, value)


def _wave(n_traces: int = 3, n_samples: int = 8) -> np.ndarray:
    return np.zeros((n_traces, n_samples))


# ---------------------------------------------------------- valid_axes_of


def test_three_axes_come_back_in_axis_order():
    data = _Data(z=_wave(), x=_wave(), y=_wave())
    assert valid_axes_of(data) == ("x", "y", "z")


def test_one_axis():
    assert valid_axes_of(_Data(y=_wave())) == ("y",)


def test_no_axis_at_all():
    assert valid_axes_of(_Data()) == ()


def test_a_one_dimensional_array_is_not_a_valid_axis():
    """``build_waveform_frame`` が ``ndim != 2`` を ``ValueError`` に
    するので、判定もそこで切る (仕様確認事項(1))。"""
    assert valid_axes_of(_Data(y=np.zeros(8))) == ()


def test_a_zero_dimensional_object_array_is_not_a_valid_axis():
    """実測の要: ``sample_data/npz/realdata/*.npz`` の 29 本は ``x`` と
    ``z`` を「``None`` を包んだ 0 次元 object 配列」として持っている。

    ``isinstance(..., np.ndarray)`` も ``size > 0`` (size は 1) も通って
    しまうので、``ndim == 2`` が無いと「押しても描けないチップ」が
    29 列ぶん並ぶ。
    """
    none_array = np.array(None, dtype=object)
    data = _Data(x=none_array, y=_wave(), z=none_array)
    assert valid_axes_of(data) == ("y",)


def test_a_non_ndarray_attribute_is_not_a_valid_axis():
    assert valid_axes_of(_Data(y=[[1.0, 2.0], [3.0, 4.0]])) == ()


def test_an_empty_array_is_not_a_valid_axis():
    assert valid_axes_of(_Data(y=np.zeros((0, 8)))) == ()


def test_ax1_and_ax2_are_ordered_by_axis_order():
    """``ax1`` / ``ax2`` を持つ npz はまだ無い (仕様確認事項(2)) が、
    生えた日に並び順が正しいことをいま固定しておく。"""
    data = _Data(ax2=_wave(), y=_wave(), ax1=_wave(), x=_wave())
    assert valid_axes_of(data) == ("x", "y", "ax1", "ax2")


def test_axis_order_is_the_pdf_order():
    assert AXIS_ORDER == ("x", "y", "z", "ax1", "ax2")


# --------------------------------------------------------- block_axis_for


@dataclass
class _Block:
    span: set[str]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Row:
    index: int
    blocks: list[_Block] = field(default_factory=list)


@dataclass
class _Grid:
    rows: list[_Row] = field(default_factory=list)


def test_the_bottom_block_wins():
    grid = _Grid(
        rows=[
            _Row(0, [_Block({"L1"}, {"axis": "x"})]),
            _Row(1, [_Block({"L1"}, {"axis": "z"})]),
        ]
    )
    assert block_axis_for(grid, "L1") == "z"


def test_bottom_means_the_largest_row_index_not_the_list_tail():
    """実測: ``MoveBlock`` は行き先の行が無いと ``rows.append`` するので、
    リスト順は index 順からずれる (``[0, 1, 99, -5]`` が実際に作れる)。
    表示も実行順も index 昇順なので、最下段は **index 最大**である。
    """
    grid = _Grid(
        rows=[
            _Row(0, [_Block({"L1"}, {"axis": "x"})]),
            _Row(9, [_Block({"L1"}, {"axis": "z"})]),
            _Row(-5, [_Block({"L1"}, {"axis": "y"})]),  # リスト末尾だが最上段
        ]
    )
    assert block_axis_for(grid, "L1") == "z"


def test_blocks_without_an_axis_param_are_skipped():
    grid = _Grid(
        rows=[
            _Row(0, [_Block({"L1"}, {"axis": "x"})]),
            _Row(1, [_Block({"L1"}, {"ui_channels": "1,2"})]),
        ]
    )
    assert block_axis_for(grid, "L1") == "x"


def test_an_empty_axis_value_is_not_an_answer():
    grid = _Grid(rows=[_Row(0, [_Block({"L1"}, {"axis": None})])])
    assert block_axis_for(grid, "L1") is None


def test_a_lane_no_block_covers_has_no_block_axis():
    grid = _Grid(rows=[_Row(0, [_Block({"L1"}, {"axis": "z"})])])
    assert block_axis_for(grid, "L2") is None


def test_an_empty_grid_has_no_block_axis():
    assert block_axis_for(_Grid(), "L1") is None


# ---------------------------------------------------- resolve_preview_axis


def test_requested_wins_over_everything():
    axis = resolve_preview_axis(("x", "y", "z"), requested="x", block_axis="z")
    assert axis == "x"


def test_block_axis_wins_when_nothing_was_requested():
    assert resolve_preview_axis(("x", "y", "z"), block_axis="x") == "x"


def test_priority_decides_when_neither_is_given():
    """p.1 の「次点以降の優先順位: z>y>x>ax1>ax2」。"""
    assert resolve_preview_axis(("x", "y", "z")) == "z"
    assert resolve_preview_axis(("x", "y")) == "y"
    assert resolve_preview_axis(("x",)) == "x"
    assert resolve_preview_axis(("ax1", "ax2")) == "ax1"


def test_an_invalid_requested_axis_is_ignored():
    assert resolve_preview_axis(("y",), requested="z") == "y"


def test_an_invalid_block_axis_is_ignored():
    """同じブロックが複数レーンに掛かるので、``axis="z"`` と書いて
    あっても ``z`` を持たない列は普通にある (仕様確認事項(3))。"""
    assert resolve_preview_axis(("y",), block_axis="z") == "y"


def test_an_invalid_requested_axis_falls_back_to_the_block_axis():
    assert resolve_preview_axis(("x", "y"), requested="z", block_axis="x") == "x"


def test_no_valid_axis_at_all_is_none():
    assert resolve_preview_axis((), requested="y", block_axis="z") is None


def test_preview_priority_starts_at_z():
    """p.1 の字面の回帰。並べる順 (:data:`AXIS_ORDER`) と**逆向き**
    なのは誤記ではないので、揃えないこと。"""
    assert PREVIEW_PRIORITY == ("z", "y", "x", "ax1", "ax2")
    assert PREVIEW_PRIORITY[0] == "z"
    assert PREVIEW_PRIORITY != AXIS_ORDER
