"""TargetBar: 幾何(純関数)とウィジェットの挙動 (prompt18 タスク3, v4 p.2).

前半は QApplication 無しで通る —— ``ui/grid_view/layout.py`` と同じ流儀で、
「どこに置くか」「どこにスナップするか」をウィジェットから切り離してある。
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent

from src.seisbricks.ui.output.target_bar import (
    TargetBar,
    format_target,
    nearest_index,
    step_index,
    value_to_x,
    x_to_value,
)

UNEVEN = [-0.25, 0.0, 1.1875, 18.75]


# --------------------------------------------------------------- 純関数
@pytest.mark.parametrize("value", [-0.25, 0.0, 4.5, 12.0, 18.75])
def test_value_and_x_round_trip(value):
    x = value_to_x(value, -0.25, 18.75, 40.0, 600.0)
    assert x_to_value(x, -0.25, 18.75, 40.0, 600.0) == pytest.approx(value)


def test_the_ends_land_on_the_ends_of_the_track():
    assert value_to_x(-0.25, -0.25, 18.75, 40.0, 600.0) == pytest.approx(40.0)
    assert value_to_x(18.75, -0.25, 18.75, 40.0, 600.0) == pytest.approx(640.0)


def test_a_single_target_sits_in_the_middle():
    """``vmin == vmax`` で 0 除算しない (target が 1 本の解析もある)."""
    assert value_to_x(3.0, 3.0, 3.0, 40.0, 600.0) == pytest.approx(340.0)
    assert x_to_value(120.0, 3.0, 3.0, 40.0, 600.0) == pytest.approx(3.0)


def test_nearest_index_snaps_on_an_uneven_target_list():
    assert nearest_index(-99.0, UNEVEN) == 0
    assert nearest_index(-0.2, UNEVEN) == 0
    assert nearest_index(0.4, UNEVEN) == 1
    assert nearest_index(1.0, UNEVEN) == 2
    assert nearest_index(9.0, UNEVEN) == 2
    assert nearest_index(10.5, UNEVEN) == 3
    assert nearest_index(99.0, UNEVEN) == 3


def test_nearest_index_does_not_assume_even_spacing():
    """等間隔とみなすと 9.0 は 3 本目 (index 3) に落ちてしまう."""
    even_answer = int(round((9.0 - -0.25) / (19.0 / 3)))
    assert nearest_index(9.0, UNEVEN) != even_answer


@pytest.mark.parametrize(
    ("index", "delta", "expected"),
    [(0, -1, 0), (0, +1, 1), (39, +1, 40), (80, +1, 80), (80, -1, 79), (5, -3, 2)],
)
def test_step_index_clamps_at_both_ends(index, delta, expected):
    assert step_index(index, delta, 81) == expected


def test_step_index_on_an_empty_series_is_zero():
    assert step_index(0, +1, 0) == 0


@pytest.mark.parametrize(
    ("value", "text"), [(1.1875, "1.1875"), (-0.25, "-0.25"), (18.75, "18.75")]
)
def test_format_target_matches_the_mock(value, text):
    assert format_target(value) == text


# ------------------------------------------------------------ ウィジェット
@pytest.fixture
def bar(qtbot):
    widget = TargetBar()
    qtbot.addWidget(widget)
    widget.resize(500, 60)
    widget.set_series(
        UNEVEN, label_for=lambda i: f"CMP target ({i + 1}/{len(UNEVEN)})"
    )
    return widget


def _mouse(bar, kind, x, *, button=Qt.MouseButton.NoButton):
    point = QPointF(float(x), bar.track_center_y())
    return QMouseEvent(
        kind, point, point, button, button, Qt.KeyboardModifier.NoModifier
    )


def test_the_handle_sits_at_the_targets_physical_position(bar):
    """位置は値 —— 不均一な target を等間隔に並べない (v4 p.2 読み取り1)."""
    bar.set_index(2)  # 1.1875 / [-0.25, 18.75]
    fraction = (1.1875 - -0.25) / (18.75 - -0.25)
    expected = bar.track_left() + fraction * bar.track_width()

    assert bar.handle_x() == pytest.approx(expected)
    assert bar.handle_x() < bar.track_left() + bar.track_width() / 2


def test_the_labels_are_the_mocks(bar):
    bar.set_index(2)
    assert bar.index_label() == "CMP target (3/4)"
    assert bar.min_label() == "-0.25 [m]"
    assert bar.max_label() == "18.75 [m]"
    assert bar.axis_label() == "Distance[m]"


def test_clicking_the_track_snaps_to_the_nearest_target(qtbot, bar):
    with qtbot.waitSignal(bar.indexChanged) as caught:
        bar.mousePressEvent(
            _mouse(
                bar,
                QEvent.Type.MouseButtonPress,
                bar.x_for_index(3) - 4,
                button=Qt.MouseButton.LeftButton,
            )
        )
    assert caught.args == [3]
    assert bar.index == 3


def test_hovering_moves_the_label_but_not_the_displayed_target(qtbot, bar):
    bar.set_index(0)
    with qtbot.waitSignal(bar.indexPreviewed) as caught:
        bar.mouseMoveEvent(_mouse(bar, QEvent.Type.MouseMove, bar.x_for_index(2)))

    assert caught.args == [2]
    assert bar.hover_index == 2
    assert bar.index == 0, "ホバーでは表示中 index を動かさない"
    assert bar.index_label() == "CMP target (3/4)", "ラベルだけがカーソルを追う"


def test_leaving_the_bar_returns_the_label_to_the_displayed_index(bar):
    bar.set_index(1)
    bar.set_hover(3)
    assert bar.index_label() == "CMP target (4/4)"

    bar.leaveEvent(QEvent(QEvent.Type.Leave))

    assert bar.hover_index is None
    assert bar.index_label() == "CMP target (2/4)"


def test_dragging_keeps_switching(qtbot, bar):
    seen: list[int] = []
    bar.indexChanged.connect(seen.append)
    bar.mousePressEvent(
        _mouse(
            bar,
            QEvent.Type.MouseButtonPress,
            bar.x_for_index(0),
            button=Qt.MouseButton.LeftButton,
        )
    )
    for index in (1, 2, 3):
        bar.mouseMoveEvent(
            _mouse(
                bar,
                QEvent.Type.MouseMove,
                bar.x_for_index(index),
                button=Qt.MouseButton.LeftButton,
            )
        )
    bar.mouseReleaseEvent(
        _mouse(
            bar,
            QEvent.Type.MouseButtonRelease,
            bar.x_for_index(3),
            button=Qt.MouseButton.LeftButton,
        )
    )

    assert seen == [1, 2, 3]
    assert bar.index == 3
    assert bar.hover_index is None


def test_an_empty_series_paints_without_raising(qtbot):
    widget = TargetBar()
    qtbot.addWidget(widget)
    widget.resize(300, 60)
    widget.show()
    widget.repaint()

    assert widget.count == 0
    assert widget.index == 0


def test_the_track_leaves_room_for_the_label_at_both_ends(bar):
    """端にハンドルが来てもラベルが窓の外に出ないだけの余白を取る."""
    assert bar.track_left() > 0
    assert bar.track_left() + bar.track_width() < bar.width()
