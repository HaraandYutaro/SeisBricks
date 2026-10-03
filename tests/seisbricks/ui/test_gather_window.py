"""GatherPreviewWindow: ターゲット送りポップアップ (prompt18 タスク4, v4 p.2).

Offscreen。確かめるのは 4 つ —— タイトル/ラベル/ハンドルが**揃って**動く
こと、``◁`` ``▷`` が端で無効になること、切り替えで**表示レンジが飛ばない**
こと、そして既存の ``WaveformWindow`` が**変わっていない**こと。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QKeyEvent

from src.seisbricks.app.gather_frames import build_gather_series
from src.seisbricks.ui.output.gather_window import GatherPreviewWindow
from src.seisbricks.ui.output.pg_toolbar import AxisLinkGroup, PgToolbar
from src.seisbricks.ui.output.waveform_window import WaveformWindow

TARGETS = (-0.25, 0.0, 1.1875, 18.75)
FS = 2000.0
N_SAMPLES = 64


@pytest.fixture(autouse=True)
def _reset_axis_link():
    AxisLinkGroup.reset()
    yield
    AxisLinkGroup.reset()


def _series():
    rng = np.random.default_rng(0)
    cmp = {float(t): rng.normal(size=(3, N_SAMPLES)) for t in TARGETS}
    offsets = {float(t): np.arange(3, dtype=float) * 0.5 for t in TARGETS}
    return build_gather_series(
        SimpleNamespace(
            targets=np.asarray(TARGETS, dtype=float),
            cmp=cmp,
            offsets=offsets,
            fs=FS,
            interval=0.5,
            axis="y",
            analysis_name="shot_CMP",
        )
    )


@pytest.fixture
def window(qtbot):
    popup = GatherPreviewWindow()
    qtbot.addWidget(popup)
    popup.set_series(_series())
    popup.resize(860, 560)
    popup.show()
    qtbot.waitExposed(popup)
    return popup


# ------------------------------------------------------------ 揃って動く
def test_show_index_moves_title_label_and_handle_together(window):
    window.show_index(2)

    assert window.current_index == 2
    assert window.windowTitle() == "CMP target = 1.1875"
    assert window.target_bar.index_label() == "CMP target (3/4)"
    assert window.target_bar.index == 2
    assert window.target_bar.handle_x() == pytest.approx(
        window.target_bar.x_for_index(2)
    )
    np.testing.assert_allclose(
        window.view.frame.values, window.series.frame_at(2).values
    )


def test_the_first_frame_is_the_first_target(window):
    assert window.current_index == 0
    assert window.windowTitle() == "CMP target = -0.25"
    assert window.view.frame.x_label == "オフセット [m]"


# ------------------------------------------------------------ ◁ / ▷
def test_the_right_arrow_steps_up_and_is_disabled_at_the_end(qtbot, window):
    window.show_index(0)
    assert window.prev_button.isEnabled() is False
    assert window.next_button.isEnabled() is True

    window.next_button.click()
    assert window.current_index == 1
    assert window.prev_button.isEnabled() is True

    window.show_index(window.count - 1)
    assert window.next_button.isEnabled() is False
    window.next_button.click()
    assert window.current_index == window.count - 1, "端では動かない"


def test_the_left_arrow_steps_down_and_is_disabled_at_the_start(window):
    window.show_index(2)
    window.prev_button.click()
    assert window.current_index == 1

    window.show_index(0)
    assert window.prev_button.isEnabled() is False
    window.prev_button.click()
    assert window.current_index == 0


def test_the_arrow_keys_do_the_same(window):
    window.show_index(1)
    window.keyPressEvent(
        QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier
        )
    )
    assert window.current_index == 2
    window.keyPressEvent(
        QKeyEvent(
            QKeyEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier
        )
    )
    assert window.current_index == 1


def test_the_arrows_sit_at_the_left_and_right_edge_of_the_plot(window):
    """v4 p.2: プロットの左端・右端、上下方向の中央."""
    origin = window._stack.mapTo(window, QPoint(0, 0))
    size = window._stack.size()
    center_x = origin.x() + size.width() / 2
    center_y = origin.y() + size.height() / 2

    assert origin.x() <= window.prev_button.x() < center_x
    assert center_x < window.next_button.x()
    right_edge = origin.x() + size.width()
    assert window.next_button.x() + window.next_button.width() <= right_edge
    for button in (window.prev_button, window.next_button):
        assert abs(button.y() + button.height() / 2 - center_y) <= 2


# ------------------------------------------------------------ レンジ保持
def test_switching_targets_keeps_the_view_range(window):
    """拡大して見比べる操作を、送るたびに壊さない."""
    window.view.view_box.setRange(xRange=(0.2, 0.8), yRange=(0.005, 0.02), padding=0)
    before = window._view_range()

    window.show_index(1)
    window.show_index(3)

    np.testing.assert_allclose(window._view_range(), before, atol=1e-9)


def test_the_autorange_button_still_refits(window):
    """レンジを保つのは切り替えのときだけ —— 自動範囲は従来どおり効く."""
    window.view.view_box.setRange(xRange=(0.2, 0.3), yRange=(0.005, 0.006), padding=0)
    window.pg_toolbar.autorange_button.click()

    assert window._view_range() != [[0.2, 0.3], [0.005, 0.006]]


# ------------------------------------------------------- スクロールバー連動
def test_the_bar_switches_the_displayed_target(qtbot, window):
    window.target_bar.indexChanged.emit(3)
    window.flush_pending()

    assert window.current_index == 3
    assert window.windowTitle() == "CMP target = 18.75"


def test_a_burst_of_drag_positions_redraws_only_the_last_one(qtbot, window):
    """ドラッグ中の再描画は間引く —— 連続する target を全部描かない."""
    drawn: list[int] = []
    window.indexChanged.connect(drawn.append)

    for index in (1, 2, 3, 2, 1):
        window.target_bar.indexChanged.emit(index)
    assert drawn == [], "イベントループを回すまでは 1 枚も描かない"

    window.flush_pending()
    assert drawn == [1], "最後の位置に対して 1 回だけ"
    assert window.current_index == 1


def test_hovering_the_bar_does_not_change_the_displayed_target(window):
    window.show_index(2)
    window.target_bar.set_hover(0)

    assert window.current_index == 2
    assert window.windowTitle() == "CMP target = 1.1875"


# ------------------------------------------------------------ ツールバー
def test_the_existing_toolbar_rides_along(window, tmp_path):
    assert isinstance(window.pg_toolbar, PgToolbar)
    path = tmp_path / "gather.png"
    window.pg_toolbar.save_image(str(path))
    assert path.exists() and path.stat().st_size > 0

    csv_path = tmp_path / "gather.csv"
    window.pg_toolbar.save_data(str(csv_path))
    assert csv_path.exists()


def test_the_backend_switch_still_works(window):
    assert window.backend == "pyqtgraph"


# ------------------------------------------------------------ 回帰
def test_a_plain_waveform_window_has_no_navigator(qtbot):
    """既存の単ショット用ポップアップは見た目も挙動も不変であること."""
    popup = WaveformWindow()
    qtbot.addWidget(popup)
    popup.show()

    assert popup.has_navigator is False
    assert popup.navigator_layout.count() == 0
    assert popup.navigator_widget.isVisible() is False
    assert popup.navigator_widget.height() <= 1 or popup.navigator_widget.isHidden()


def test_the_preview_window_puts_the_bar_in_the_navigator(window):
    assert window.has_navigator is True
    assert window.navigator_layout.itemAt(0).widget() is window.target_bar
    assert window.navigator_widget.isVisible() is True


def test_an_empty_series_does_not_raise(qtbot):
    popup = GatherPreviewWindow()
    qtbot.addWidget(popup)

    popup.show_index(3)
    popup.step(+1)

    assert popup.current_index is None
    assert popup.prev_button.isEnabled() is False
    assert popup.next_button.isEnabled() is False
