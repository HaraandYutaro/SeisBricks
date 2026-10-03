"""DispersionPickingWindow / VsProfileView (prompt23b, ``UImodify_v5.pdf`` p.5-6).

Offscreen。確かめるのは 5 つ ——

1. **揃って動く**こと (タイトル・画像・ピック・1D プレビュー・バー);
2. ``◁`` ``▷`` とレンジ保持が ``GatherPreviewWindow`` と同じであること;
3. **クリックが編集モードの入口**であり、編集中は target を送れないこと;
4. 編集操作 (追加 / 移動 / 削除 / クリア / 破棄 / Ctrl+Z / 変更を適用);
5. p.6 が名指しで消したもの —— ``go enabled`` の行と ``Cancel`` ボタン ——
   が**無い**こと。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent

from src.seisbricks.adapters.dispersion_preview import make_profile_fn
from src.seisbricks.app.dispersion_series import build_dispersion_series
from src.seisbricks.ui.output.dispersion_window import (
    HINT_LINE,
    DispersionPickingWindow,
)
from src.seisbricks.ui.output.pg_toolbar import AxisLinkGroup
from src.seisbricks.ui.output.vs_profile_view import (
    DEPTH_LABEL,
    VS_LABEL,
    VsProfileView,
)

TARGETS = (-0.25, 0.0, 1.1875, 18.75)
F_GRID = np.linspace(5.0, 30.0, 6)
C_GRID = np.linspace(100.0, 500.0, 5)
AUTO_F = F_GRID[1:4]
AUTO_C = np.array([150.0, 300.0, 400.0])
DEPTH_FACTOR = 2.5


@pytest.fixture(autouse=True)
def _reset_axis_link():
    AxisLinkGroup.reset()
    yield
    AxisLinkGroup.reset()


def _series(*, with_qc: bool = True, with_profile: bool = True, f_grid=F_GRID):
    k = len(TARGETS)
    f_grid = np.asarray(f_grid, dtype=float)
    rng = np.random.default_rng(0)
    qc = (
        [
            SimpleNamespace(
                c_min_valid=np.full(f_grid.size, 150.0),
                c_max_valid=np.full(f_grid.size, 450.0),
            )
            for _ in range(k)
        ]
        if with_qc
        else None
    )
    result = SimpleNamespace(
        cmp_x=np.asarray(TARGETS, dtype=float),
        picks=[SimpleNamespace(f=AUTO_F.copy(), c=AUTO_C.copy()) for _ in range(k)],
        qc=qc,
        res_maps=[rng.random((f_grid.size, C_GRID.size)) for _ in range(k)],
        f_meshes=[f_grid.copy() for _ in range(k)],
        c_meshes=[C_GRID.copy() for _ in range(k)],
        method="wavelength",
        depth_factor=DEPTH_FACTOR,
    )
    return build_dispersion_series(
        result,
        name="Rayleigh Wave Inversion",
        profile_fn=make_profile_fn(DEPTH_FACTOR) if with_profile else None,
    )


@pytest.fixture
def window(qtbot):
    popup = DispersionPickingWindow()
    qtbot.addWidget(popup)
    popup.set_series(_series())
    popup.resize(1200, 760)
    popup.show()
    qtbot.waitExposed(popup)
    return popup


def _scene_pos(window, f: float, c: float) -> QPointF:
    """データ座標 ``(f, c)`` をシーン座標へ (クリックの逆写像)."""
    return window.image_view.view_box.mapViewToScene(QPointF(f, c))


class _Click:
    """``sigMouseClicked`` が渡すイベントの、窓が読む 3 つだけを持つ替え玉."""

    def __init__(self, scene_pos, button=Qt.MouseButton.LeftButton) -> None:
        self._scene_pos = scene_pos
        self._button = button
        self.accepted = False

    def scenePos(self):  # noqa: N802 - pyqtgraph API
        return self._scene_pos

    def button(self):
        return self._button

    def accept(self) -> None:
        self.accepted = True


def _click(window, f: float, c: float, button=Qt.MouseButton.LeftButton) -> None:
    window._on_scene_clicked(_Click(_scene_pos(window, f, c), button))


# ======================================================== 揃って動く (p.5)
def test_show_index_moves_title_image_picks_profile_and_bar_together(window):
    window.show_index(2)

    assert window.current_index == 2
    assert window.title_label.text() == "CMP-cc target = 1.1875 m"
    assert window.windowTitle() == "CMP-cc target = 1.1875 m"
    assert window.target_bar.index == 2
    assert window.target_bar.index_label() == "分散曲線 取得位置 (3/4)"
    np.testing.assert_allclose(
        window.image_view.frame.values, window.series.image_at(2).values
    )
    np.testing.assert_allclose(window._pick_item.xData, AUTO_F)
    np.testing.assert_allclose(window._pick_item.yData, AUTO_C)
    assert window.vs_profile.is_empty is False


def test_the_image_is_on_frequency_velocity_axes_with_the_seismic_colormap(window):
    """p.6: 横軸 周波数(Hz)、縦軸 位相速度(m/s)."""
    frame = window.image_view.frame

    assert frame.x_label == "周波数 [Hz]"
    assert frame.y_label == "位相速度 [m/s]"
    assert frame.y_down is False
    assert window.image_view.cmap == "seismic"


def test_the_first_target_is_shown_first(window):
    assert window.current_index == 0
    assert window.title_label.text() == "CMP-cc target = -0.25 m"


def test_setting_a_none_series_is_a_noop(qtbot):
    popup = DispersionPickingWindow()
    qtbot.addWidget(popup)

    popup.set_series(None)

    assert popup.series is None
    assert popup.current_index is None


# ============================================================== ◁ / ▷
def test_the_right_arrow_steps_up_and_is_disabled_at_the_end(window):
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


def test_the_arrows_sit_at_the_left_and_right_edge_of_the_plot(window):
    origin = window.plot_container.mapTo(window, QPoint(0, 0))
    size = window.plot_container.size()
    center_x = origin.x() + size.width() / 2

    assert origin.x() <= window.prev_button.x() < center_x
    assert center_x < window.next_button.x()
    assert (
        window.next_button.x() + window.next_button.width()
        <= origin.x() + size.width()
    )


def test_the_bar_switches_the_displayed_target(window):
    window.target_bar.indexChanged.emit(3)
    window.flush_pending()

    assert window.current_index == 3
    assert window.title_label.text() == "CMP-cc target = 18.75 m"


def test_switching_targets_keeps_the_view_range(window):
    """拡大して見比べる操作を、送るたびに壊さない (prompt18 と同じ約束)."""
    window.image_view.view_box.setRange(
        xRange=(8.0, 12.0), yRange=(200.0, 300.0), padding=0
    )
    before = window._view_range()

    window.show_index(1)
    window.show_index(3)

    np.testing.assert_allclose(window._view_range(), before, atol=1e-9)


# =================================================== 編集モードへの入り口
def test_clicking_the_colormap_enters_edit_mode(window):
    assert window.is_editing is False

    _click(window, 15.0, 300.0)

    assert window.is_editing is True


def test_the_edit_button_does_the_same(window):
    window.edit_button.click()

    assert window.is_editing is True


def test_a_click_outside_the_plot_does_nothing(window):
    window._on_scene_clicked(_Click(QPointF(-10_000.0, -10_000.0)))

    assert window.is_editing is False


def test_edit_mode_disables_the_arrows_and_the_bar(window):
    window.enter_edit_mode()

    assert window.prev_button.isEnabled() is False
    assert window.next_button.isEnabled() is False
    assert window.target_bar.isEnabled() is False
    assert window.bottom_stack.currentIndex() == 1, "下段は 3 ボタン"

    window.step(+1)
    assert window.current_index == 0, "編集中は target を送らない"


def test_leaving_edit_mode_puts_the_bar_back(window):
    window.enter_edit_mode()
    window.leave_edit_mode()

    assert window.is_editing is False
    assert window.target_bar.isEnabled() is True
    assert window.bottom_stack.currentIndex() == 0
    assert window.next_button.isEnabled() is True
    assert window.isVisible() is True, "窓は閉じない"


# ============================================================ 編集の操作
def test_left_click_adds_a_point_snapped_to_the_grid(window):
    window.enter_edit_mode()
    before = window.n_points

    _click(window, 24.4, 351.0)

    f, c = window.points
    assert window.n_points == before + 1
    assert 25.0 in f, "f グリッドに吸着する"
    assert 400.0 in c, "c グリッドに吸着する"


def test_left_click_on_an_existing_frequency_moves_that_point(window):
    window.enter_edit_mode()
    before = window.n_points

    _click(window, float(AUTO_F[0]), 500.0)

    f, c = window.points
    assert window.n_points == before, "同じ f では増えない"
    assert c[list(f).index(AUTO_F[0])] == pytest.approx(500.0)


def test_right_click_deletes_the_nearest_point(window):
    window.enter_edit_mode()
    before = window.n_points

    _click(window, float(AUTO_F[1]), 300.0, button=Qt.MouseButton.RightButton)

    assert window.n_points == before - 1
    assert AUTO_F[1] not in window.points[0]


def test_ctrl_z_undoes_one_step(window):
    window.enter_edit_mode()
    _click(window, 30.0, 500.0)
    assert window.n_points == len(AUTO_F) + 1

    window.keyPressEvent(
        QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Z,
            Qt.KeyboardModifier.ControlModifier,
        )
    )

    np.testing.assert_allclose(window.points[0], AUTO_F)


def test_the_overlay_follows_every_edit(window):
    window.enter_edit_mode()
    _click(window, 30.0, 500.0)

    np.testing.assert_allclose(window._pick_item.xData, window.points[0])
    np.testing.assert_allclose(window._pick_item.yData, window.points[1])


def test_the_1d_preview_follows_the_edit(window):
    window.enter_edit_mode()
    before = window.vs_profile.profile

    _click(window, 30.0, 500.0)

    after = window.vs_profile.profile
    assert after[0].shape != before[0].shape or not np.allclose(after[0], before[0])


def test_clear_empties_the_picks_and_disables_apply(window):
    window.enter_edit_mode()

    window.clear_button.click()

    assert window.n_points == 0
    assert window.apply_button.isEnabled() is False
    assert window._pick_item.xData is None or window._pick_item.xData.size == 0
    assert window.vs_profile.is_empty is True


def test_clear_is_undoable(window):
    window.enter_edit_mode()
    window.clear_button.click()

    window.undo()

    np.testing.assert_allclose(window.points[0], AUTO_F)


def test_discard_restores_the_picks_and_returns_to_display_mode(window):
    window.enter_edit_mode()
    _click(window, 30.0, 500.0)

    window.discard_button.click()

    assert window.is_editing is False
    assert window.isVisible() is True, "窓は閉じない (p.6)"
    np.testing.assert_allclose(window.points[0], AUTO_F)
    np.testing.assert_allclose(window._pick_item.xData, AUTO_F)


def test_apply_emits_exactly_once(window):
    seen: list[tuple] = []
    window.picksApplied.connect(lambda target, picks: seen.append((target, picks)))
    window.show_index(2)
    window.enter_edit_mode()
    _click(window, 30.0, 500.0)

    window.apply_button.click()

    assert len(seen) == 1
    target, (f, c) = seen[0]
    assert float(target) == pytest.approx(1.1875)
    np.testing.assert_allclose(f, window.points[0])
    np.testing.assert_allclose(c, window.points[1])


def test_the_applied_pick_survives_a_round_trip_through_another_target(window):
    """バグ回帰: 変更を適用のあと ◁/▷ で離れて戻ると編集前のピックに
    戻って見えていた。``main_window._on_dispersion_picks_applied`` が
    ``series.set_pick`` で重ねる分をここで確かめる (呼び出し側は
    ``picksApplied`` が運ぶ ``(f, c)`` をそのまま渡すだけ)。
    """
    window.show_index(0)
    window.enter_edit_mode()
    _click(window, 30.0, 500.0)
    edited_f, edited_c = window.points
    target = window.series.value_at(0)

    window.series.set_pick(target, edited_f, edited_c)
    window.leave_edit_mode()

    window.step(+1)
    window.step(-1)

    f, c = window.points
    np.testing.assert_allclose(f, edited_f)
    np.testing.assert_allclose(c, edited_c)


def test_apply_needs_two_points(window):
    window.enter_edit_mode()
    window.clear_button.click()
    _click(window, 30.0, 500.0)
    assert window.apply_button.isEnabled() is False

    _click(window, 5.0, 100.0)

    assert window.apply_button.isEnabled() is True


def test_apply_cannot_fire_twice_in_a_row(window):
    seen: list[tuple] = []
    window.picksApplied.connect(lambda target, picks: seen.append((target, picks)))
    window.enter_edit_mode()

    window.apply_button.click()
    window.apply_button.click()

    assert len(seen) == 1, "再 Run が返るまで二重適用させない"


# ============================================================ タイトル (p.6)
def test_the_edit_title_is_two_japanese_lines_without_go_enabled(window):
    window.show_index(2)
    window.enter_edit_mode()

    lines = window.title_lines
    assert len(lines) == 2
    assert lines[0].startswith("分散ピッキング [3/4]")
    assert "ターゲット = 1.1875 m" in lines[0]
    assert "点数: 3" in lines[0]
    assert lines[1] == HINT_LINE
    assert "go enabled" not in window.title_label.text()
    assert "n_points" not in window.title_label.text()
    assert window.title_label.text() == "\n".join(lines)


def test_the_edit_title_warns_below_the_recommended_point_count(window):
    window.enter_edit_mode()

    assert "[警告: 点数が 3 点しかありません(推奨 8 点以上)]" in window.title_lines[0]


def test_the_warning_disappears_once_there_are_enough_points(qtbot):
    """しきい値は mixin の ``qc_min_valid_points`` と同じ 8 点."""
    popup = DispersionPickingWindow()
    qtbot.addWidget(popup)
    popup.set_series(_series(f_grid=np.linspace(5.0, 50.0, 12)))
    popup.enter_edit_mode()
    popup.clear_button.click()

    for f in popup.image_view.frame.x[:8]:
        popup.add_or_move(float(f), 300.0)

    assert popup.n_points == 8
    assert "点数: 8" in popup.title_lines[0]
    assert "警告" not in popup.title_lines[0]


def test_the_title_label_lives_outside_the_plot(window):
    """p.6「軸ラベルとボタンが被らない」—— 題は QLabel、プロットには置かない."""
    assert window.title_label.parent() is window
    assert window.image_view.plot_item.titleLabel.isVisible() is False


def test_there_is_no_cancel_button(window):
    """p.6: ``Cancel`` は要らない."""
    from PySide6.QtWidgets import QPushButton

    labels = {button.text() for button in window.findChildren(QPushButton)}
    assert "Cancel" not in labels
    assert "cancel" not in labels
    assert "キャンセル" not in labels
    window.enter_edit_mode()
    assert {"クリア", "破棄", "変更を適用"} <= {
        button.text() for button in window.findChildren(QPushButton)
    }


def test_there_is_no_undo_button(window):
    """p.6: 戻すのは ``Ctrl+Z`` —— ボタンは置かない."""
    from PySide6.QtWidgets import QPushButton

    labels = {button.text() for button in window.findChildren(QPushButton)}
    assert "Undo" not in labels
    assert "元に戻す" not in labels


# ================================================== Nyquist 帯 / プレビュー
def test_the_nyquist_band_is_drawn_when_qc_provides_it(window):
    assert window._band_lo_curve.isVisible() is True
    assert window._band_hi_curve.isVisible() is True
    assert window._shade_below.isVisible() is True
    np.testing.assert_allclose(window._band_lo_curve.yData, 150.0)


def test_the_out_of_band_shading_actually_covers_something(window):
    """``FillBetweenItem`` は片方の pen が ``None`` だと空のパスになる (実測)."""
    for item in (window._shade_below, window._shade_above):
        rect = item.boundingRect()
        assert rect.width() > 0 and rect.height() > 0, "帯外シェードが塗られていない"
    below = window._shade_below.boundingRect()
    assert below.top() <= 150.0 <= below.bottom(), "c_min の下側を塗る"


def test_no_band_is_drawn_without_qc(qtbot):
    popup = DispersionPickingWindow()
    qtbot.addWidget(popup)

    popup.set_series(_series(with_qc=False))

    assert popup._band_lo_curve.isVisible() is False
    assert popup._shade_above.isVisible() is False


def test_the_interpolated_preview_spans_the_frequency_grid(window):
    np.testing.assert_allclose(window._preview_item.xData, F_GRID)
    assert np.isfinite(window._preview_item.yData).any()


def test_the_preview_disappears_below_two_points(window):
    window.enter_edit_mode()
    window.clear_button.click()

    assert (
        window._preview_item.xData is None or window._preview_item.xData.size == 0
    )


# ================================================ コマンド列 (p.5 右下)
def test_save_image_writes_a_png(window, tmp_path):
    path = tmp_path / "dispersion.png"

    window.save_image(str(path))

    assert path.exists() and path.stat().st_size > 0


def test_save_data_writes_the_displayed_targets_picks(window, tmp_path):
    path = tmp_path / "picks.csv"
    window.show_index(2)

    window.save_data(str(path))

    text = path.read_text(encoding="utf-8").splitlines()
    assert text[0] == "# CMP-cc target = 1.1875 m"
    assert text[1] == "frequency_hz,phase_velocity_mps"
    values = np.array([[float(v) for v in row.split(",")] for row in text[2:]])
    np.testing.assert_allclose(values[:, 0], AUTO_F)
    np.testing.assert_allclose(values[:, 1], AUTO_C)


def test_image_setting_opens_the_toolbar_in_a_popover(window):
    popover = window.open_image_settings()

    assert popover.isVisible() is True
    assert popover.toolbar is window.pg_toolbar
    assert window.pg_toolbar.backend_group.isVisible() is False, (
        "SectionFrame は MplHost で描けない"
    )
    popover.close()


def test_the_stale_flag_survives_a_target_switch(window):
    window.set_stale(True)

    window.show_index(1)

    assert window.is_stale is True
    assert window.image_view.is_stale is True


def test_closing_emits_closed(window):
    seen: list[int] = []
    window.closed.connect(lambda: seen.append(1))

    window.close()

    assert seen == [1]


# ==================================================== VsProfileView 単体
def test_the_profile_view_puts_velocity_on_top_and_depth_downwards(qtbot):
    view = VsProfileView()
    qtbot.addWidget(view)

    assert view.plot_item.getAxis("top").labelText == VS_LABEL
    assert view.plot_item.getAxis("left").labelText == DEPTH_LABEL
    assert view.view_box.yInverted() is True
    assert view.plot_item.getAxis("bottom").isVisible() is False


def test_set_profile_swaps_the_data_without_rebuilding_the_item(qtbot):
    view = VsProfileView()
    qtbot.addWidget(view)
    curve = view.curve

    view.set_profile(np.array([1.0, 2.0]), np.array([100.0, 200.0]))
    view.set_profile(np.array([3.0, 4.0, 5.0]), np.array([300.0, 400.0, 500.0]))

    assert view.curve is curve, "差し替えだけで済ませる"
    np.testing.assert_allclose(view.curve.xData, [300.0, 400.0, 500.0])
    np.testing.assert_allclose(view.curve.yData, [3.0, 4.0, 5.0])
    np.testing.assert_allclose(view.profile[0], [3.0, 4.0, 5.0])


def test_a_ragged_profile_draws_nothing(qtbot):
    view = VsProfileView()
    qtbot.addWidget(view)
    view.set_profile(np.array([1.0, 2.0]), np.array([100.0, 200.0]))

    view.set_profile(np.array([1.0, 2.0, 3.0]), np.array([100.0]))

    assert view.is_empty is True


def test_the_caption_names_where_the_profile_comes_from(qtbot):
    view = VsProfileView()
    qtbot.addWidget(view)

    assert view.caption_label.text() == "参考: 波長-深度変換"
