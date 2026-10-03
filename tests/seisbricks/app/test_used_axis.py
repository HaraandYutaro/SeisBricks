"""報告1: used axis (``analysis_axis_for`` / ``resolve_used_axis``) の純関数テスト。"""

from __future__ import annotations

from types import SimpleNamespace as NS

from src.seisbricks.app.axis_resolution import (
    USED_AXIS_DATA_PRIORITY,
    analysis_axis_for,
    resolve_used_axis,
)


def _group(order, *axes):
    return NS(
        order=order,
        analyses=[NS(params={} if axis is None else {"axis": axis}) for axis in axes],
    )


def test_no_analysis_blocks_gives_none():
    assert analysis_axis_for([]) is None
    assert analysis_axis_for([_group(0), _group(1, None)]) is None


def test_bottom_most_row_wins():
    assert analysis_axis_for([_group(0, "z", "y")]) == "y"
    # 右の列のほうが深い行を持つなら、そちらの軸。
    assert analysis_axis_for([_group(0, "z"), _group(1, "x", "y")]) == "y"


def test_same_row_different_axes_takes_leftmost_column():
    assert analysis_axis_for([_group(3, "z", "x"), _group(1, "y", "y")]) == "y"
    assert analysis_axis_for([_group(1, "z", "x"), _group(3, "y", "y")]) == "x"


def test_blocks_without_axis_are_skipped():
    # Kirchhoff (axis 無し) が最下行でも、その上の NMO の軸を採る。
    assert analysis_axis_for([_group(0, "y", None)]) == "y"


def test_data_priority_is_z_y_x():
    assert USED_AXIS_DATA_PRIORITY == ("z", "y", "x")
    assert resolve_used_axis(None, ("x", "y", "z")) == "z"
    assert resolve_used_axis(None, ("x", "y")) == "y"
    assert resolve_used_axis(None, ("x",)) == "x"


def test_analysis_axis_beats_data_priority():
    assert resolve_used_axis("x", ("x", "y", "z")) == "x"


def test_analysis_axis_missing_from_data_falls_back():
    assert resolve_used_axis("x", ("y",)) == "y"


def test_allowed_restricts_the_choice():
    # Surface wave inversion は z / y しか選べない。
    assert resolve_used_axis("x", ("x", "y", "z"), allowed=("z", "y")) == "z"
    assert resolve_used_axis(None, ("x",), allowed=("z", "y")) == "z"


def test_nothing_known_gives_none():
    assert resolve_used_axis(None, ()) is None
