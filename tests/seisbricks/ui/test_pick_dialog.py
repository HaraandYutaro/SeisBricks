"""PickDialog と PickOverlay 単体 (prompt6.md タスク4/タスク5, p.57/59-60).

既存のマニュアルピッキング GUI は matplotlib の ``plt.show(block=True)`` で
Qt のイベントループと共存できないため再利用しない (既存コード実測メモ)。
借りるのは **データ構造の規約だけ** — ``FirstBreakPickResult``
(invalid = -1 / NaN)、``[i/n]`` の 1 始まり表記、断面 inset の座標解決規則。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.adapters.shot_data import (
    SyntheticShotDataRef,
    generate_synthetic_shot,
    synthetic_geometry,
)
from src.seisbricks.app.waveform_frame import build_waveform_frame
from src.seisbricks.ui.output.pick_dialog import PickDialog, auto_pick_times
from src.seisbricks.ui.output.pick_overlay import PickOverlay
from src.seisbricks.ui.output.wiggle_view import WiggleView

SMALL = {"n_channels": 6, "n_samples": 256, "noise": 0.0}


@pytest.fixture
def frame():
    shot = generate_synthetic_shot(**SMALL)
    return build_waveform_frame(shot, axis="y", geometry=synthetic_geometry(shot))


@pytest.fixture
def dialog(qtbot, frame):
    widget = PickDialog(
        lane_id="L0", frame=frame, data_index=2, n_data=5, source_x=-0.125
    )
    qtbot.addWidget(widget)
    return widget


# ------------------------------------------------------------------ title
def test_title_uses_the_existing_1_based_data_index_convention(dialog):
    """既存 group GUI の ``f"[{data_index}/{n_data}]"`` に合わせる."""
    assert dialog.title_text == "First arrival manual Picking on data [2/5]"
    assert dialog.windowTitle() == dialog.title_text


# ------------------------------------------------------------- pick values
def test_picks_are_seeded_for_every_trace(dialog, frame):
    assert dialog.pick_times.shape == (frame.n_traces,)
    assert np.isfinite(dialog.pick_times).all()


def test_supplied_picks_win_over_the_seed(qtbot, frame):
    supplied = np.linspace(0.001, 0.006, frame.n_traces)
    widget = PickDialog(lane_id="L0", frame=frame, pick_times=supplied)
    qtbot.addWidget(widget)
    assert np.allclose(widget.pick_times, supplied)


def test_setting_a_pick_moves_only_that_trace(dialog):
    before = dialog.pick_times.copy()
    dialog.set_pick_at(2, 0.0321)
    after = dialog.pick_times
    assert after[2] == pytest.approx(0.0321)
    assert np.allclose(np.delete(after, 2), np.delete(before, 2))


def test_invalidating_a_pick_uses_nan_and_minus_one(dialog):
    """FirstBreakPickResult: pick_times は NaN、pick_indices は -1."""
    dialog.set_pick_at(1, None)
    assert np.isnan(dialog.pick_times[1])
    assert dialog.pick_indices()[1] == -1
    # 他のトレースは有効なまま
    assert (np.delete(dialog.pick_indices(), 1) >= 0).all()


def test_pick_indices_round_trip_through_the_sampling_rate(dialog, frame):
    fs = 1.0 / (frame.t_sec[1] - frame.t_sec[0])
    dialog.set_pick_at(0, 5.0 / fs)
    assert dialog.pick_indices()[0] == 5


def test_a_pick_out_of_range_is_ignored_rather_than_crashing(dialog):
    before = dialog.pick_times.copy()
    dialog.set_pick_at(999, 0.01)
    assert np.array_equal(dialog.pick_times, before, equal_nan=True)


# -------------------------------------------------------------- Go/cancel
def test_go_emits_the_picks_once(dialog, qtbot):
    emitted: list = []
    dialog.picksAccepted.connect(lambda lid, picks: emitted.append((lid, picks)))
    dialog.set_pick_at(0, 0.007)
    dialog.accept_picks()

    assert len(emitted) == 1
    lane_id, picks = emitted[0]
    assert lane_id == "L0"
    assert picks[0] == pytest.approx(0.007)
    assert dialog.was_accepted is True


def test_cancel_emits_no_picks(dialog):
    """受け入れ条件: cancel は ApplyOverride を出させない — そのための無信号."""
    accepted: list = []
    cancelled: list = []
    dialog.picksAccepted.connect(lambda *a: accepted.append(a))
    dialog.cancelled.connect(lambda: cancelled.append(True))

    dialog.set_pick_at(0, 0.05)
    dialog.reject()

    assert accepted == []
    assert cancelled == [True]
    assert dialog.was_accepted is False


def test_closing_with_the_cross_emits_cancelled_not_accepted(dialog):
    accepted: list = []
    cancelled: list = []
    dialog.picksAccepted.connect(lambda *a: accepted.append(a))
    dialog.cancelled.connect(lambda: cancelled.append(True))
    dialog.close()
    assert accepted == []
    assert cancelled == [True]


def test_go_does_not_also_emit_cancelled_on_close(dialog):
    cancelled: list = []
    dialog.cancelled.connect(lambda: cancelled.append(True))
    dialog.accept_picks()
    dialog.close()
    assert cancelled == []


# ---------------------------------------------------------------- inset
def test_cross_section_inset_is_shown_when_geometry_resolves(qtbot, frame):
    widget = PickDialog(
        lane_id="L0",
        frame=frame,
        sensor_x=np.linspace(0.0, 5.0, 6),
        sensor_z=np.zeros(6),
        source_x=-0.5,
    )
    qtbot.addWidget(widget)
    assert widget.inset.isVisibleTo(widget) is True


def test_cross_section_inset_hides_itself_when_geometry_is_missing(qtbot, frame):
    """座標が解決できないときは例外にせず inset を出さない (既存 backend と同じ)."""
    widget = PickDialog(lane_id="L0", frame=frame, sensor_x=None)
    qtbot.addWidget(widget)
    assert widget.inset.isVisibleTo(widget) is False


def test_inset_tolerates_a_length_mismatch_between_x_and_z(qtbot, frame):
    widget = PickDialog(
        lane_id="L0", frame=frame, sensor_x=np.arange(6.0), sensor_z=np.arange(3.0)
    )
    qtbot.addWidget(widget)
    assert widget.inset.isVisibleTo(widget) is True  # 平坦面へ退避


# --------------------------------------------------------------- overlay
def test_overlay_hides_invalid_picks_instead_of_drawing_them_at_zero(qtbot):
    view = WiggleView()
    qtbot.addWidget(view)
    overlay = PickOverlay(view.plot_item)
    x = np.arange(5.0)
    overlay.set_picks(x, [0.01, np.nan, 0.03, np.nan, 0.05])

    drawn = overlay._scatter.getData()
    assert len(drawn[0]) == 3, "NaN のピックは描かない"
    assert np.allclose(drawn[0], [0.0, 2.0, 4.0])


def test_overlay_rejects_a_length_mismatch(qtbot):
    view = WiggleView()
    qtbot.addWidget(view)
    overlay = PickOverlay(view.plot_item)
    with pytest.raises(ValueError):
        overlay.set_picks(np.arange(5.0), [0.1, 0.2])


def test_overlay_nearest_index_picks_the_closest_trace(qtbot):
    view = WiggleView()
    qtbot.addWidget(view)
    overlay = PickOverlay(view.plot_item)
    overlay.set_picks([0.0, 1.0, 2.0], [0.01, 0.02, 0.03])
    assert overlay.nearest_index(1.4) == 1
    assert overlay.nearest_index(1.6) == 2
    assert overlay.nearest_index(-99.0) == 0


def test_overlay_change_callback_fires_on_edit(qtbot):
    view = WiggleView()
    qtbot.addWidget(view)
    seen: list = []
    overlay = PickOverlay(view.plot_item, editable=True, on_changed=seen.append)
    overlay.set_picks([0.0, 1.0], [0.01, 0.02])
    overlay.set_pick_at(1, 0.05)
    assert len(seen) == 1
    assert seen[0][1] == pytest.approx(0.05)


def test_overlay_remove_detaches_from_the_plot(qtbot):
    view = WiggleView()
    qtbot.addWidget(view)
    before = len(view.plot_item.items)
    overlay = PickOverlay(view.plot_item)
    assert len(view.plot_item.items) == before + 2
    overlay.remove()
    assert len(view.plot_item.items) == before


def test_overlay_to_indices_follows_the_invalid_minus_one_rule(qtbot):
    view = WiggleView()
    qtbot.addWidget(view)
    overlay = PickOverlay(view.plot_item)
    overlay.set_picks([0.0, 1.0, 2.0], [0.01, np.nan, 0.03])
    assert overlay.to_indices(1000.0).tolist() == [10, -1, 30]


def test_auto_pick_times_returns_one_finite_time_per_trace(frame):
    picks = auto_pick_times(frame)
    assert picks.shape == (frame.n_traces,)
    assert np.isfinite(picks).all()
    assert (picks >= frame.t_sec[0]).all() and (picks <= frame.t_sec[-1]).all()


def test_pick_dialog_is_pyqtgraph_and_imports_no_matplotlib(dialog):
    """既存の manual pick GUI (plt.show(block=True)) を持ち込まないこと.

    Grepping the source would only prove the string is absent; what matters
    is that the module's *imports* never reach matplotlib (so nothing can
    start a second event loop) and that the plot really is a pyqtgraph one.
    """
    import ast

    import pyqtgraph as pg

    from src.seisbricks.ui.output import pick_dialog

    tree = ast.parse(open(pick_dialog.__file__, encoding="utf-8").read())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "matplotlib" not in imported

    assert isinstance(dialog.view.plot_item, pg.PlotItem)
    assert isinstance(dialog.view.plot_widget, pg.PlotWidget)


def test_dialog_is_modeless_so_the_grid_stays_usable(dialog):
    from PySide6.QtCore import Qt

    assert dialog.isModal() is False
    assert dialog.windowModality() == Qt.WindowModality.NonModal


def test_dialog_works_on_a_lane_ref_frame(qtbot):
    """実際の ShotDataRef 経路でも組み立てられること."""
    ref = SyntheticShotDataRef(name="s1", **SMALL)
    frame = build_waveform_frame(ref.load(), axis="y", geometry=ref.geometry)
    widget = PickDialog(lane_id="L0", frame=frame)
    qtbot.addWidget(widget)
    assert widget.pick_times.shape == (SMALL["n_channels"],)


# ------------------------------------------- 未ピック ch の補間 (案1/案2)
def test_go_emits_the_interpolated_curve_not_just_the_anchors(dialog, qtbot):
    """``Go`` が渡すのは **全 ch 分** の初動走時線である。

    右クリックで外した ch を ``NaN`` のまま渡すと、``manual_pick_times``
    としてそのまま mixin に入り ``valid_idx`` から落ちる —— 逆解析に入る
    ray が減り、合成走時が観測と合わなくなる。既存 matplotlib GUI と同じく
    ``piecewise_linear_extrapolate`` で全 ch へ伸ばして渡す。
    """
    n = dialog.frame.n_traces
    # 端の 2 点だけ残して、あとはアンカーから外す
    for index in range(1, n - 1):
        dialog.set_pick_at(index, None)
    dialog.set_pick_at(0, 0.010)
    dialog.set_pick_at(n - 1, 0.010 + 0.001 * (n - 1))

    with qtbot.waitSignal(dialog.picksAccepted, timeout=1000) as blocker:
        dialog.accept_picks()

    _lane, emitted = blocker.args
    emitted = np.asarray(emitted, dtype=float)
    assert emitted.shape == (n,)
    assert np.all(np.isfinite(emitted)), "NaN が残ったまま渡っている"
    # 2 つのアンカーを結ぶ直線上に全 ch が乗る。
    np.testing.assert_allclose(
        emitted, 0.010 + 0.001 * np.arange(n, dtype=float)
    )


def test_the_interpolation_is_identity_when_every_trace_is_an_anchor(dialog):
    """全 ch がアンカーなら補間は恒等 —— 既定 (auto seed) の挙動は不変."""
    np.testing.assert_allclose(dialog.interpolated_picks, dialog.pick_times)


def test_the_preview_line_shows_what_go_will_send(dialog):
    n = dialog.frame.n_traces
    for index in range(1, n - 1):
        dialog.set_pick_at(index, None)

    x, y = dialog._interp_line.getData()

    np.testing.assert_allclose(x, dialog.frame.spacing_array)
    np.testing.assert_allclose(y, dialog.interpolated_picks)


def test_go_is_disabled_with_fewer_than_two_anchors(dialog):
    n = dialog.frame.n_traces
    for index in range(n):
        dialog.set_pick_at(index, None)
    assert dialog.interpolated_picks is None
    assert dialog.go_button.isEnabled() is False

    dialog.set_pick_at(0, 0.010)
    assert dialog.go_button.isEnabled() is False

    dialog.set_pick_at(n - 1, 0.020)
    assert dialog.go_button.isEnabled() is True
