"""PickEdit (prompt23a タスク2, v5 p.6).

Qt は要らない —— 「左クリック: 追加 / 移動(グリッドに吸着)、
右クリック: 最近傍を削除、Ctrl+Z で 1 手戻す」の状態遷移だけを
データ座標で確かめる。
"""

from __future__ import annotations

import numpy as np
import pytest

from src.seisbricks.app.pick_edit import PickEdit

F_GRID = np.arange(1.0, 31.0, 1.0)  # 1..30 Hz
C_GRID = np.arange(100.0, 401.0, 10.0)  # 100..400 m/s

F0 = np.array([5.0, 10.0, 15.0])
C0 = np.array([200.0, 250.0, 300.0])


def _edit(f=F0, c=C0) -> PickEdit:
    return PickEdit(F_GRID, C_GRID, f, c)


# ------------------------------------------------------------ 追加と吸着
def test_add_snaps_to_the_nearest_grid_point():
    edit = _edit()

    edit.add_or_move(7.4, 224.0)

    f, c = edit.points
    assert 7.0 in f, "7.4 Hz は 7 Hz のグリッド点に吸着する"
    np.testing.assert_allclose(c[f.tolist().index(7.0)], 220.0)


def test_add_keeps_points_sorted_by_frequency():
    edit = _edit()

    edit.add_or_move(3.0, 180.0)  # 先頭に来る点
    edit.add_or_move(20.0, 350.0)

    f, _ = edit.points
    np.testing.assert_allclose(f, [3.0, 5.0, 10.0, 15.0, 20.0])


def test_clicking_the_same_f_moves_the_point_instead_of_adding():
    edit = _edit()

    edit.add_or_move(10.0, 260.0)

    f, c = edit.points
    assert f.size == 3, "点は増えない"
    np.testing.assert_allclose(f, F0)
    np.testing.assert_allclose(c, [200.0, 260.0, 300.0])


def test_clicking_the_same_f_snaps_before_comparing():
    """吸着後の f で一致判定する —— 10.2 Hz へのクリックも 10 Hz の点を動かす."""
    edit = _edit()

    edit.add_or_move(10.2, 260.0)

    f, c = edit.points
    assert f.size == 3
    np.testing.assert_allclose(c, [200.0, 260.0, 300.0])


def test_repeating_the_same_click_does_not_grow_the_history():
    edit = _edit()

    edit.add_or_move(10.0, 250.0)  # いまある値と同じ

    assert edit.history_depth == 0, "変化のない操作は undo 履歴を汚さない"
    assert edit.dirty is False


# ------------------------------------------------------------ 削除
def test_delete_removes_the_nearest_point_in_f():
    edit = _edit()

    edit.delete_nearest(10.6, 120.0)

    f, c = edit.points
    np.testing.assert_allclose(f, [5.0, 15.0])
    np.testing.assert_allclose(c, [200.0, 300.0])


def test_delete_on_an_empty_edit_is_a_noop():
    edit = _edit(f=[], c=[])

    edit.delete_nearest(10.0, 200.0)

    f, _ = edit.points
    assert f.size == 0
    assert edit.history_depth == 0


# ------------------------------------------------------------ クリアと適用可否
def test_clear_removes_every_point_and_disables_apply():
    edit = _edit()

    edit.clear()

    f, _ = edit.points
    assert f.size == 0
    assert edit.can_apply is False
    assert edit.dirty is True


def test_can_apply_needs_at_least_two_points():
    edit = _edit(f=[], c=[])
    assert edit.can_apply is False

    edit.add_or_move(5.0, 200.0)
    assert edit.can_apply is False, "1 点ではまだ適用できない"

    edit.add_or_move(10.0, 250.0)
    assert edit.can_apply is True, "2 点で適用できる (既存 GUI の go と同じ条件)"


# ------------------------------------------------------------ undo / reset
def test_undo_restores_the_previous_state():
    edit = _edit()

    edit.add_or_move(7.0, 220.0)
    edit.undo()

    f, c = edit.points
    np.testing.assert_allclose(f, F0)
    np.testing.assert_allclose(c, C0)
    assert edit.dirty is False


def test_undo_walks_back_through_multiple_edits():
    edit = _edit()

    edit.add_or_move(7.0, 220.0)
    edit.delete_nearest(5.0)
    edit.undo()  # 削除を取り消す
    edit.undo()  # 追加を取り消す

    f, c = edit.points
    np.testing.assert_allclose(f, F0)
    np.testing.assert_allclose(c, C0)


def test_undo_without_history_is_a_noop():
    edit = _edit()

    edit.undo()

    f, _ = edit.points
    np.testing.assert_allclose(f, F0)


def test_clear_is_undoable():
    edit = _edit()

    edit.clear()
    edit.undo()

    f, c = edit.points
    np.testing.assert_allclose(f, F0)
    np.testing.assert_allclose(c, C0)


def test_reset_returns_to_the_initial_state():
    edit = _edit()

    edit.add_or_move(7.0, 220.0)
    edit.delete_nearest(10.0)
    edit.reset()

    f, c = edit.points
    np.testing.assert_allclose(f, F0)
    np.testing.assert_allclose(c, C0)
    assert edit.dirty is False, "reset() で dirty は False に戻る"


def test_reset_is_itself_undoable():
    """「破棄」のつもりが誤操作だったときに編集を失わない."""
    edit = _edit()

    edit.add_or_move(7.0, 220.0)
    edit.reset()
    edit.undo()

    f, _ = edit.points
    assert 7.0 in f


def test_the_history_is_capped():
    edit = PickEdit(F_GRID, C_GRID, [], [], history_limit=100)

    for step in range(105):
        edit.add_or_move(1.0, 100.0 + 10.0 * (step % 30))

    assert edit.history_depth == 100, "上限を超えた分は古いものから捨てる"


# ------------------------------------------------------------ 初期状態の正規化
def test_points_are_always_sorted_and_unique():
    """初期値に重複する f があっても潰れる (同じ f は後勝ち)."""
    edit = PickEdit(
        F_GRID,
        C_GRID,
        f=[10.0, 5.0, 10.0, 15.0],
        c=[200.0, 180.0, 260.0, 300.0],
    )

    f, c = edit.points
    np.testing.assert_allclose(f, [5.0, 10.0, 15.0])
    np.testing.assert_allclose(c, [180.0, 260.0, 300.0]), "10 Hz は後の 260 が残る"
    assert edit.dirty is False, "正規化だけでは dirty にしない"


def test_points_returns_copies():
    edit = _edit()

    f, c = edit.points
    f[0] = 999.0

    f_again, _ = edit.points
    assert f_again[0] == 5.0, "内部状態を外から書き換えられない"


def test_mismatched_initial_lengths_are_rejected():
    with pytest.raises(ValueError, match="f / c"):
        PickEdit(F_GRID, C_GRID, [5.0, 10.0], [200.0])


def test_an_empty_grid_is_rejected():
    with pytest.raises(ValueError, match="f_grid"):
        PickEdit([], C_GRID, [], [])
