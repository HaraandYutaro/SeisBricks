"""ui/output/preview_toolbar.py tests (prompt25 タスク2, UImodify_v6.pdf p.2).

p.2 の受け入れ条件は「**見えるコマンドが 4 種だけ**」と「**選択は常に
ちょうど 1 つ**」の 2 つに尽きるので、測るのもその 2 つである。軸の
**選び方**そのもの (``PREVIEW_PRIORITY`` の順) は prompt24 の
``app/axis_resolution.py`` の持ち物なので、ここでは「委ねていること」だけ
を確かめる。
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QGroupBox, QPushButton

from src.seisbricks.ui.output.pg_toolbar import AxisLinkGroup, PgToolbar
from src.seisbricks.ui.output.plot_settings_dialog import PlotSettingsDialog
from src.seisbricks.ui.output.preview_toolbar import PreviewToolbar
from src.seisbricks.ui.output.waveform_window import WaveformWindow


@pytest.fixture(autouse=True)
def _reset_axis_link_group():
    AxisLinkGroup.reset()
    yield
    AxisLinkGroup.reset()


@pytest.fixture
def toolbar(qtbot):
    window = WaveformWindow()
    qtbot.addWidget(window)
    bar = PreviewToolbar(window.view, window=window, parent=window)
    qtbot.addWidget(bar)
    yield bar
    bar.close_popover()
    window.close()


def _buttons(toolbar: PreviewToolbar) -> list[QPushButton]:
    return [
        toolbar.axis_layout.itemAt(i).widget()
        for i in range(toolbar.axis_layout.count())
    ]


def _checked(toolbar: PreviewToolbar) -> list[str]:
    return [button.text() for button in _buttons(toolbar) if button.isChecked()]


# ------------------------------------------------------------ 表示する軸
def test_one_button_per_valid_axis_with_the_current_one_checked(toolbar):
    toolbar.set_axes(("x", "y", "z"), current="z")

    assert [button.text() for button in _buttons(toolbar)] == ["X", "Y", "Z"]
    assert _checked(toolbar) == ["Z"]
    assert toolbar.current_axis() == "z"


def test_axes_are_listed_in_axis_order_whatever_order_they_arrive_in(toolbar):
    """p.2 左欄「上から (x,y,z,ax1,ax2) の優先順位で表示」。"""
    toolbar.set_axes(("z", "ax1", "x"), current="x")

    assert [button.text() for button in _buttons(toolbar)] == ["X", "Z", "AX1"]


def test_pressing_another_axis_emits_once_and_moves_the_selection(qtbot, toolbar):
    toolbar.set_axes(("x", "y", "z"), current="z")
    seen: list[str] = []
    toolbar.axisSelected.connect(seen.append)

    _buttons(toolbar)[0].click()  # X

    assert seen == ["x"]
    assert _checked(toolbar) == ["X"]  # ちょうど 1 つ、入れ替わっている
    assert toolbar.current_axis() == "x"


def test_pressing_the_selected_axis_again_keeps_exactly_one_checked(qtbot, toolbar):
    """``setCheckable`` は押すと自分で外れる —— 選択が 0 個になる瞬間を
    作らないこと (確認事項(7): 選択は**常に**ちょうど 1 つ)。"""
    toolbar.set_axes(("x", "y"), current="y")
    seen: list[str] = []
    toolbar.axisSelected.connect(seen.append)

    _buttons(toolbar)[1].click()  # Y = 既に選択中

    assert seen == []  # 変わっていないので出さない
    assert _checked(toolbar) == ["Y"]


def test_a_single_axis_still_gets_a_button(toolbar):
    """p.2 読み取りの要点 5:「1 個しか無くても出す」。"""
    toolbar.set_axes(("y",), current="y")

    assert [button.text() for button in _buttons(toolbar)] == ["Y"]
    assert _checked(toolbar) == ["Y"]


def test_no_valid_axis_leaves_no_buttons_and_does_not_crash(toolbar):
    toolbar.set_axes((), current=None)

    assert _buttons(toolbar) == []
    assert toolbar.current_axis() is None


def test_an_unavailable_current_falls_back_to_the_preview_priority(toolbar):
    """``AXIS_ORDER`` の先頭 (x) ではなく ``PREVIEW_PRIORITY`` の答え (z)。

    2 つの順は**わざと逆向き**なので (v6 p.1)、ここを取り違えると
    ``x`` が選ばれてしまう。決めるのは prompt24 の
    ``resolve_preview_axis`` 1 か所であることの確認である。
    """
    toolbar.set_axes(("x", "y", "z"), current="ax2")

    assert toolbar.current_axis() == "z"
    assert _checked(toolbar) == ["Z"]


def test_rebuilding_the_axes_drops_the_old_buttons(toolbar):
    toolbar.set_axes(("x", "y", "z"), current="z")
    toolbar.set_axes(("y",), current="y")

    assert [button.text() for button in _buttons(toolbar)] == ["Y"]


# -------------------------------------------------- 見えるコマンドは 4 種だけ
def test_zoom_extent_and_backend_are_not_in_the_right_column(toolbar):
    """p.2 左欄「できるだけ見えるコマンドは少なくする」。

    ``PgToolbar`` は消えたのではなく ``描画パレット`` の中に居る —— 右列
    そのものの子孫に居ないことを測る。
    """
    assert toolbar.findChildren(QGroupBox) == []  # zoom / extent / axis / backend
    assert toolbar.findChildren(QDoubleSpinBox) == []  # extent の数値入力
    assert toolbar.findChildren(QCheckBox) == []  # X リンク
    assert toolbar.findChildren(PgToolbar) == []  # 中身はパレットの側


def test_the_right_column_has_no_close_button(toolbar):
    """``×`` は作らない (窓枠の × がある)。"""
    toolbar.set_axes(("x", "y"), current="x")

    assert "×" not in [button.text() for button in toolbar.findChildren(QPushButton)]


def test_only_the_four_commands_are_visible(toolbar):
    """v7 p.1 で ``表示形式`` の 3 ボタンが加わった —— それ以外は増えない。

    v10 p.2/p.4 の ``param_edit_button`` は既定で非表示・空文字なので
    ここには数えない (``set_param_edit`` が呼ばれない窓では見えないボタン,
    plan30 §12 G8)。
    """
    toolbar.set_axes(("x", "y"), current="x")

    labels = [
        button.text()
        for button in toolbar.findChildren(QPushButton)
        if button.isVisibleTo(toolbar)
    ]

    assert sorted(labels) == sorted(
        [
            "X",
            "Y",
            "波形",
            "周波数スペクトル",
            "fkスペクトル",
            "描画パレット",
            "データの保存",
            "画像を保存",
        ]
    )
    assert toolbar.axis_label.text() == "表示する軸"
    assert toolbar.display_label.text() == "表示形式"


# ---------------------------------------------------------- 描画パレット
def test_the_palette_opens_the_plot_settings_form(toolbar):
    """prompt26: パレットが開くのは v6 p.3 のフォームになった。

    差し替わったのは**中身だけ**である —— ボタンも ``clicked`` の配線も
    prompt25 のまま (``plot_settings_button`` が
    ``open_plot_settings`` を呼ぶ)。
    """
    dialog = toolbar.open_plot_settings()

    assert dialog is toolbar.plot_settings_dialog
    assert isinstance(dialog, PlotSettingsDialog)
    assert dialog.isVisible()


def test_the_palette_button_still_drives_open_plot_settings(toolbar):
    toolbar.plot_settings_button.click()

    assert toolbar.plot_settings_dialog.isVisible()


def test_opening_syncs_the_form_to_the_windows_current_settings(toolbar):
    """prompt27 タスク2: 開くたびに ``window.plot_settings`` へ揃え直す。"""
    from src.seisbricks.app.plot_settings import AxisSettings, PlotSettings

    settings = PlotSettings(title="現場 A", x=AxisSettings(label="距離 [m]"))
    toolbar._window.set_plot_settings(settings)

    dialog = toolbar.open_plot_settings()

    assert dialog.settings() == settings


def test_the_pg_toolbar_survives_as_the_save_image_implementation(toolbar):
    """``PgToolbar`` は消えていない —— ``画像を保存`` がそれを呼ぶ。

    ただし ``描画パレット`` はもうそちらを開かない (prompt26)。
    """
    toolbar.open_plot_settings()

    assert isinstance(toolbar.pg_toolbar, PgToolbar)
    assert toolbar.popover.isVisible() is False


def test_the_palette_backend_buttons_still_reach_the_window(qtbot):
    """``PgToolbar`` の ``window=`` はポップオーバー自身 (``×`` が親窓ごと
    閉じないため) なので、``set_backend`` だけが本物の窓へ中継される。"""
    window = WaveformWindow()
    qtbot.addWidget(window)
    bar = PreviewToolbar(window.view, window=window, parent=window)

    bar.pg_toolbar.matplotlib_backend_button.click()

    assert window.backend == "matplotlib"
    bar.close_popover()


def test_the_backend_list_in_the_form_switches_the_window(qtbot):
    """フォーム下端の ``バックエンド`` のリストが唯一の切り替え口。"""
    window = WaveformWindow()
    qtbot.addWidget(window)
    bar = PreviewToolbar(window.view, window=window, parent=window)
    dialog = bar.open_plot_settings()
    assert dialog.backend() == "pyqtgraph"  # 開いた時点で窓の現在値

    dialog.backend_combo.setCurrentIndex(dialog.backend_combo.findData("matplotlib"))
    dialog.backend_combo.activated.emit(dialog.backend_combo.currentIndex())

    assert window.backend == "matplotlib"
    bar.close_popover()


def test_choosing_from_the_list_keeps_the_pg_toolbar_in_step(qtbot):
    """``画像を保存`` のために生きている ``PgToolbar`` が古い選択を
    指したままにならないこと。"""
    window = WaveformWindow()
    qtbot.addWidget(window)
    bar = PreviewToolbar(window.view, window=window, parent=window)
    dialog = bar.open_plot_settings()

    dialog.backend_combo.setCurrentIndex(dialog.backend_combo.findData("matplotlib"))
    dialog.backend_combo.activated.emit(dialog.backend_combo.currentIndex())

    assert bar.pg_toolbar.matplotlib_backend_button.isChecked()
    assert not bar.pg_toolbar.pyqtgraph_backend_button.isChecked()
    bar.close_popover()


def test_switching_from_the_list_shows_the_matplotlib_note_at_once(qtbot):
    from src.seisbricks.ui.output.plot_settings_dialog import MATPLOTLIB_NOTE

    window = WaveformWindow()
    qtbot.addWidget(window)
    bar = PreviewToolbar(window.view, window=window, parent=window)
    dialog = bar.open_plot_settings()
    assert dialog.note_label.text() == ""

    dialog.backend_combo.setCurrentIndex(dialog.backend_combo.findData("matplotlib"))
    dialog.backend_combo.activated.emit(dialog.backend_combo.currentIndex())

    assert dialog.note_label.text() == MATPLOTLIB_NOTE
    bar.close_popover()


def test_reopening_the_form_shows_the_windows_current_backend(qtbot):
    window = WaveformWindow()
    qtbot.addWidget(window)
    bar = PreviewToolbar(window.view, window=window, parent=window)
    window.set_backend("matplotlib")

    dialog = bar.open_plot_settings()

    assert dialog.backend() == "matplotlib"
    bar.close_popover()


def test_the_form_is_told_the_backend_when_it_is_matplotlib(qtbot):
    """backend が matplotlib なら、効かない旨をフォームの中に注記する
    (prompt26 今後への含み)。"""
    from src.seisbricks.ui.output.plot_settings_dialog import MATPLOTLIB_NOTE

    window = WaveformWindow()
    qtbot.addWidget(window)
    bar = PreviewToolbar(window.view, window=window, parent=window)

    dialog = bar.open_plot_settings()
    assert dialog.note_label.isVisibleTo(dialog) is False

    window.set_backend("matplotlib")
    bar.open_plot_settings()

    assert dialog.note_label.text() == MATPLOTLIB_NOTE
    assert dialog.note_label.isVisibleTo(dialog)
    bar.close_popover()


# ---------------------------------------------------------- データの保存
def test_save_data_emits_a_bare_request(qtbot, toolbar):
    """窓は「押された」と言うだけ —— 書くのは ``StudioController``。"""
    seen: list[int] = []
    toolbar.saveDataRequested.connect(lambda: seen.append(1))

    toolbar.save_data_button.click()

    assert seen == [1]


def test_save_data_can_be_disabled_with_a_reason(toolbar):
    toolbar.set_save_data_enabled(False, reason="save() を持ちません")

    assert toolbar.save_data_button.isEnabled() is False
    assert toolbar.save_data_button.toolTip() == "save() を持ちません"

    toolbar.set_save_data_enabled(True)

    assert toolbar.save_data_button.isEnabled() is True


# ---------------------------------------------------------- 画像を保存
def test_save_image_is_the_tallest_button(toolbar):
    """p.2 赤字「画像の保存は大きめの目立つボタンで右下に表示」。"""
    assert (
        toolbar.save_image_button.minimumHeight()
        > toolbar.save_data_button.sizeHint().height()
    )
    assert "background-color" in toolbar.save_image_button.styleSheet()


# ============================================== 表示形式 (v7 p.1, prompt27)
# 軸ボタンと同じ約束を測る —— **選択は常にちょうど 1 つ**、既定は ``波形``、
# 押すと signal が 1 回だけ飛ぶ。絵を差し替えるのは窓の仕事なので、ここでは
# 「押された」と言えることだけを見る。
def _display_buttons(toolbar: PreviewToolbar) -> list[QPushButton]:
    return [
        toolbar.display_layout.itemAt(i).widget()
        for i in range(toolbar.display_layout.count())
    ]


def _display_checked(toolbar: PreviewToolbar) -> list[str]:
    return [button.text() for button in _display_buttons(toolbar) if button.isChecked()]


def test_three_display_buttons_in_one_column_with_the_waveform_selected(toolbar):
    assert [button.text() for button in _display_buttons(toolbar)] == [
        "波形",
        "周波数スペクトル",
        "fkスペクトル",
    ]
    assert _display_checked(toolbar) == ["波形"]
    assert toolbar.current_display_format() == "waveform"
    # 軸ボタンと同じ組み方 —— 隙間なく 1 列 (p.1 の図)。
    assert toolbar.display_layout.spacing() == 0


def test_the_display_buttons_sit_right_under_the_axis_buttons(toolbar):
    """p.1: 「表示する軸」の直下に「表示形式」。"""
    layout = toolbar.layout()
    order = [layout.itemAt(i).widget() for i in range(layout.count())]
    assert order[: order.index(toolbar.display_container) + 1] == [
        toolbar.axis_label,
        toolbar.axis_container,
        toolbar.display_label,
        toolbar.display_container,
    ]


def test_the_display_buttons_use_the_axis_colours(toolbar):
    """新しい色は持ち込まない (読み取り 2) —— 軸ボタンの写し。"""
    toolbar.set_axes(("x", "y"), current="x")
    axis_style = _buttons(toolbar)[0].styleSheet()

    assert all(b.styleSheet() == axis_style for b in _display_buttons(toolbar))


def test_pressing_a_display_button_emits_once_and_moves_the_selection(toolbar):
    seen: list[str] = []
    toolbar.displayFormatSelected.connect(seen.append)

    _display_buttons(toolbar)[1].click()  # 周波数スペクトル

    assert seen == ["spectrum"]
    assert _display_checked(toolbar) == ["周波数スペクトル"]
    assert toolbar.current_display_format() == "spectrum"


def test_pressing_the_selected_display_again_keeps_exactly_one_checked(toolbar):
    """``setCheckable`` は押すと自分で外れる —— 0 個になる瞬間を作らない。"""
    seen: list[str] = []
    toolbar.displayFormatSelected.connect(seen.append)

    _display_buttons(toolbar)[0].click()  # 既に選択中の 波形

    assert seen == []
    assert _display_checked(toolbar) == ["波形"]


def test_set_display_format_moves_the_selection_without_emitting(toolbar):
    """プロジェクト復元の入口 —— 押されたときだけ signal を出す。"""
    seen: list[str] = []
    toolbar.displayFormatSelected.connect(seen.append)

    toolbar.set_display_format("fk")

    assert seen == []
    assert _display_checked(toolbar) == ["fkスペクトル"]


def test_opening_the_palette_tells_it_the_display_format(toolbar):
    """確認事項(7): 開くたびに窓の今の表示形式を教えてから出す。"""
    toolbar._window.set_display_format("spectrum")

    dialog = toolbar.open_plot_settings()

    assert dialog.display_format() == "spectrum"
    assert dialog.cmap_combo.isVisibleTo(dialog)
