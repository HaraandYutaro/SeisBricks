"""ui/output/plot_settings_dialog.py (prompt26 タスク4, UImodify_v6.pdf p.3)。

測るのは「欄と型の往復」と「押したときに 1 回だけ出るか」だけである ——
パース・検証・換算そのものは ``app/test_plot_settings.py`` (Qt 不要) の
持ち物で、こちらで二重に測らない。
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QFormLayout, QLineEdit

from src.seisbricks.app.plot_settings import AxisSettings, PlotSettings
from src.seisbricks.ui.output.plot_settings_dialog import PlotSettingsDialog


@pytest.fixture
def dialog(qtbot):
    widget = PlotSettingsDialog()
    qtbot.addWidget(widget)
    return widget


def _applied(dialog, qtbot) -> list[PlotSettings]:
    seen: list[PlotSettings] = []
    dialog.settingsApplied.connect(seen.append)
    return seen


# ---------------------------------------------------------- 並びと見た目
def _row_labels(box) -> list[str]:
    form = box.layout()
    return [
        form.itemAt(row, QFormLayout.ItemRole.LabelRole).widget().text()
        for row in range(form.rowCount())
    ]


def test_the_form_is_in_the_order_of_p3(dialog):
    """p.3 右欄: タイトル → X 軸 (6 行) → Y 軸 (6 行)。字面もそのまま。"""
    assert dialog.x_box.title() == "X 軸"
    assert _row_labels(dialog.x_box) == [
        "X 軸",
        "◆ 左端",
        "◆ 右端",
        "◆ 主軸間隔",
        "◆ 補助間隔",
        "◆ スケール",
    ]
    assert dialog.y_box.title() == "Y 軸"
    assert _row_labels(dialog.y_box) == [
        "Y 軸",
        "◆ 上端",
        "◆ 下端",
        "◆ 主軸間隔",
        "◆ 補助間隔",
        "◆ スケール",
    ]


def test_every_float_field_is_a_line_edit_that_can_be_emptied(dialog):
    """確認事項(1): ``QDoubleSpinBox`` では「指定しない」が言えない。"""
    for edit in (
        dialog.x_box.lo_edit,
        dialog.x_box.hi_edit,
        dialog.x_box.major_edit,
        dialog.x_box.minor_edit,
        dialog.y_box.lo_edit,
        dialog.y_box.hi_edit,
        dialog.y_box.major_edit,
        dialog.y_box.minor_edit,
    ):
        assert isinstance(edit, QLineEdit)
        assert edit.validator() is not None
        assert edit.placeholderText() == "自動"


def test_the_scale_choice_is_linear_or_log(dialog):
    assert [
        dialog.x_box.scale_combo.itemData(i)
        for i in range(dialog.x_box.scale_combo.count())
    ] == ["linear", "log"]


def test_the_three_buttons_of_p3_are_there(dialog):
    assert dialog.close_button.text() == "×"
    assert dialog.reset_button.text() == "元に戻す"
    assert dialog.apply_button.text() == "変更を適用"


# ------------------------------------------------------------ バックエンド
def test_the_backend_is_a_list_you_pick_from(dialog):
    """``AGC ゲイン`` の ``axis`` と同じ方式 —— 押すと選択肢が出る。"""
    assert isinstance(dialog.backend_combo, QComboBox)
    assert [
        dialog.backend_combo.itemData(i)
        for i in range(dialog.backend_combo.count())
    ] == ["pyqtgraph", "matplotlib"]


def test_the_backend_sits_left_of_reset_at_a_similar_size(dialog):
    """下端の並びは [バックエンド] [元に戻す] … [変更を適用]。"""
    row = dialog.button_row
    widgets = [row.itemAt(i).widget() for i in range(row.count())]

    assert widgets[0] is dialog.backend_combo
    assert widgets[1] is dialog.reset_button
    assert widgets[-1] is dialog.apply_button
    hint = dialog.reset_button.sizeHint()
    assert dialog.backend_combo.minimumWidth() == hint.width()
    assert dialog.backend_combo.minimumHeight() == hint.height()


def test_picking_a_backend_emits_it_once(dialog, qtbot):
    seen: list[str] = []
    dialog.backendSelected.connect(seen.append)

    dialog.backend_combo.setCurrentIndex(1)
    dialog.backend_combo.activated.emit(1)  # ユーザが選んだ

    assert seen == ["matplotlib"]
    assert dialog.backend() == "matplotlib"


def test_setting_the_backend_programmatically_stays_silent(dialog):
    """窓の現在値にリストを合わせるだけのときは切り替えを起こさない。"""
    seen: list[str] = []
    dialog.backendSelected.connect(seen.append)

    dialog.set_backend("matplotlib")

    assert seen == []
    assert dialog.backend() == "matplotlib"


def test_an_unknown_backend_leaves_the_choice_untouched(dialog):
    dialog.set_backend("gnuplot")

    assert dialog.backend() == "pyqtgraph"


# ------------------------------------------------------------- 型との往復
def test_set_settings_then_settings_round_trips(dialog):
    settings = PlotSettings(
        title="現場 A",
        x=AxisSettings(label="距離 [m]", lo=0.0, hi=48.0, major=10.0, minor=2.0),
        y=AxisSettings(label="時間 [s]", lo=0.0, hi=0.5, scale="log"),
    )
    dialog.set_settings(settings)

    assert dialog.settings() == settings


def test_none_becomes_an_empty_field_and_an_empty_field_becomes_none(dialog):
    dialog.set_settings(PlotSettings(x=AxisSettings(lo=1.0)))

    assert dialog.x_box.lo_edit.text() == "1"
    assert dialog.x_box.hi_edit.text() == ""

    assert dialog.settings().x.hi is None


def test_a_japanese_label_survives_the_round_trip(dialog):
    dialog.set_settings(PlotSettings(title="速度構造", x=AxisSettings(label="距離 [m]")))

    assert dialog.settings().title == "速度構造"
    assert dialog.settings().x.label == "距離 [m]"


# ------------------------------------------------------------ 変更を適用
def test_apply_emits_the_settings_exactly_once(dialog, qtbot):
    seen = _applied(dialog, qtbot)
    dialog.title_edit.setText("題")

    dialog.apply_button.click()

    assert len(seen) == 1
    assert seen[0].title == "題"


def test_enter_is_the_same_as_apply(dialog, qtbot):
    """確認事項(5): ``Enter`` = ``変更を適用``。**1 回だけ**飛ぶこと。"""
    seen = _applied(dialog, qtbot)
    dialog.show()
    dialog.title_edit.setText("題")

    qtbot.keyClick(dialog.title_edit, Qt.Key.Key_Return)

    assert len(seen) == 1
    assert seen[0].title == "題"
    assert dialog.isVisible()  # Enter で閉じない


def test_editing_a_float_field_does_not_apply_on_its_own(dialog, qtbot):
    """打っている途中で ``ViewBox`` が飛ばないこと (確認事項(5))。"""
    seen = _applied(dialog, qtbot)

    dialog.x_box.lo_edit.setText("1")
    dialog.x_box.lo_edit.editingFinished.emit()
    dialog.x_box.hi_edit.setText("10")

    assert seen == []


# ------------------------------------------------------------ 断る (log)
def test_log_with_data_at_or_below_zero_does_not_apply(dialog, qtbot):
    """確認事項(3): 黙って空のプロットにしない。理由はフォームの中に出す。"""
    seen = _applied(dialog, qtbot)
    dialog.set_context(data_min_y=0.0)
    dialog.set_settings(PlotSettings(y=AxisSettings(scale="log")))

    dialog.apply_button.click()

    assert seen == []
    assert dialog.reason_label.text() != ""
    assert dialog.reason_label.isVisibleTo(dialog)
    assert "log" in dialog.reason_label.text()


def test_a_view_that_cannot_do_log_is_refused_but_the_choice_stays(dialog, qtbot):
    """「フォームから選択肢を消す」のではなく「押せるが断る」。"""
    seen = _applied(dialog, qtbot)
    dialog.set_context(log_unsupported={"y": "この波形図では使えません。"})
    dialog.set_settings(PlotSettings(y=AxisSettings(lo=1.0, hi=2.0, scale="log")))

    dialog.apply_button.click()

    assert seen == []
    assert "この波形図では使えません。" in dialog.reason_label.text()
    # 選択肢そのものは残っている
    assert dialog.y_box.scale_combo.findData("log") >= 0


def test_a_minor_only_spacing_is_refused_inside_the_form(dialog, qtbot):
    seen = _applied(dialog, qtbot)
    dialog.set_settings(PlotSettings(x=AxisSettings(minor=0.5)))

    dialog.apply_button.click()

    assert seen == []
    assert "補助間隔" in dialog.reason_label.text()


def test_the_reason_disappears_once_the_form_is_valid_again(dialog, qtbot):
    seen = _applied(dialog, qtbot)
    dialog.set_settings(PlotSettings(x=AxisSettings(minor=0.5)))
    dialog.apply_button.click()
    assert dialog.reason_label.text() != ""

    dialog.x_box.major_edit.setText("1")
    dialog.apply_button.click()

    assert len(seen) == 1
    assert dialog.reason_label.text() == ""
    assert dialog.reason_label.isVisibleTo(dialog) is False


# ------------------------------------------------------------- 元に戻す
def test_reset_empties_every_field_and_applies_the_default(dialog, qtbot):
    seen = _applied(dialog, qtbot)
    dialog.set_settings(
        PlotSettings(
            title="題",
            x=AxisSettings(label="距離", lo=1.0, hi=2.0, major=1.0, scale="log"),
            y=AxisSettings(lo=3.0, hi=4.0, minor=None, major=2.0),
        )
    )

    dialog.reset_button.click()

    assert len(seen) == 1
    assert seen[0].is_default
    assert dialog.title_edit.text() == ""
    for box in (dialog.x_box, dialog.y_box):
        assert box.label_edit.text() == ""
        assert box.lo_edit.text() == ""
        assert box.hi_edit.text() == ""
        assert box.major_edit.text() == ""
        assert box.minor_edit.text() == ""
        assert box.scale_combo.currentData() == "linear"


# --------------------------------------------------------------- 注記 / ×
def test_the_note_is_hidden_until_there_is_one(dialog):
    assert dialog.note_label.isVisibleTo(dialog) is False

    dialog.set_context(note="matplotlib です")

    assert dialog.note_label.text() == "matplotlib です"
    assert dialog.note_label.isVisibleTo(dialog)


def test_the_close_button_hides_the_form(dialog, qtbot):
    dialog.show()
    assert dialog.isVisible()

    dialog.close_button.click()

    assert dialog.isVisible() is False


def test_the_dialog_is_modeless(dialog):
    """親の波形窓を触りながら数値を詰められること (確認事項(5))。"""
    assert dialog.isModal() is False


# ==================== v7 (prompt27): 表示形式でフォームの行が変わる (確認事項(7))
# 「フォームは 1 つ、出す行だけが変わる」ことを測る。``settings()`` は
# どちらの表示形式でも ``PlotSettings`` を丸ごと返し、隠れた欄は既定のまま。
def _shown(dialog, widget) -> bool:
    return widget.isVisibleTo(dialog)


def test_the_waveform_form_is_prompt26_unchanged(dialog):
    """既定は波形 —— カラーマップ / 補完 / カラーバーは**出さない**。"""
    assert dialog.display_format() == "waveform"
    assert _shown(dialog, dialog.cmap_combo) is False
    assert _shown(dialog, dialog.interpolation_combo) is False
    assert _shown(dialog, dialog.colorbar_box) is False
    # 補助間隔は波形では出る (p.3 の 6 行構成のまま)。
    assert _shown(dialog, dialog.x_box.minor_edit) is True
    assert _shown(dialog, dialog.y_box.minor_edit) is True


@pytest.mark.parametrize("fmt", ["spectrum", "fk"])
def test_the_spectrum_form_adds_the_colour_rows_and_drops_the_minor_row(dialog, fmt):
    """p.2/p.3 右欄 —— 構成は 2 枚とも同じ (違うのは既定の軸ラベルだけ)。"""
    dialog.set_display_format(fmt)

    assert _shown(dialog, dialog.cmap_combo) is True
    assert _shown(dialog, dialog.interpolation_combo) is True
    assert _shown(dialog, dialog.colorbar_box) is True
    assert _shown(dialog, dialog.colorbar_box.vmin_edit) is True
    assert _shown(dialog, dialog.colorbar_box.vmax_edit) is True
    # ``◆ 補助間隔`` は p.2/p.3 に無い。
    assert _shown(dialog, dialog.x_box.minor_edit) is False
    assert _shown(dialog, dialog.y_box.minor_edit) is False
    # 残りの 4 行は消えない。
    assert _shown(dialog, dialog.x_box.major_edit) is True
    assert _shown(dialog, dialog.y_box.scale_combo) is True


def test_going_back_to_the_waveform_restores_the_rows(dialog):
    dialog.set_display_format("spectrum")
    dialog.set_display_format("waveform")

    assert _shown(dialog, dialog.cmap_combo) is False
    assert _shown(dialog, dialog.colorbar_box) is False
    assert _shown(dialog, dialog.x_box.minor_edit) is True


def test_settings_is_always_a_whole_plot_settings(dialog):
    """隠れている欄は**既定値**のまま入る (型は 1 つ)。"""
    dialog.set_display_format("waveform")
    settings = dialog.settings()

    assert isinstance(settings, PlotSettings)
    assert settings.cmap == ""
    assert settings.interpolation == ""
    assert settings.colorbar_label == ""
    assert settings.colorbar_vmin is None
    assert settings.is_default


def test_the_defaults_of_the_colour_rows_are_the_pyqtgraph_ones(dialog):
    """スペクトル/fk の既定配色は ``jet``、補完の既定は ``nearest``。"""
    dialog.set_display_format("spectrum")

    assert dialog.cmap_combo.currentData() == "jet"
    assert dialog.interpolation_combo.currentData() == "nearest"
    # 既定を選んだままなら「自動」= 空文字 (他の欄の「空欄 = 自動」に揃える)。
    assert dialog.settings().cmap == ""
    assert dialog.settings().interpolation == ""


def test_only_names_that_work_in_both_backends_are_offered(dialog):
    """``COLORMAPS`` にある名前だけ = pyqtgraph でも matplotlib でも同じ絵。"""
    from src.seisbricks.ui.output.image_view import COLORMAPS
    from src.seisbricks.ui.output.plot_settings_dialog import CMAPS

    offered = [dialog.cmap_combo.itemData(i) for i in range(dialog.cmap_combo.count())]
    assert offered == list(CMAPS)
    assert set(offered) == set(COLORMAPS)


def test_the_colour_rows_round_trip(dialog):
    from src.seisbricks.app.plot_settings import PlotSettings as PS

    settings = PS(
        cmap="viridis",
        interpolation="bilinear",
        colorbar_label="エネルギー",
        colorbar_vmin=0.0,
        colorbar_vmax=0.2,
    )
    dialog.set_display_format("spectrum")
    dialog.set_settings(settings)

    assert dialog.settings() == settings


def test_a_collapsed_colorbar_range_is_refused_inside_the_form(dialog, qtbot):
    seen = _applied(dialog, qtbot)
    dialog.set_display_format("spectrum")
    dialog.colorbar_box.vmin_edit.setText("1")
    dialog.colorbar_box.vmax_edit.setText("1")

    dialog.apply_button.click()

    assert seen == []  # 通っていない
    assert "カラーバー" in dialog.reason_label.text()
    assert dialog.reason_label.isVisibleTo(dialog)


def test_the_pyqtgraph_interpolation_note_appears_only_for_spectra(dialog):
    """「pyqtgraph では補完は nearest 固定」の注記 (確認事項(6))。

    波形では補完の欄そのものが出ないので、注記も出ない。
    """
    from src.seisbricks.ui.output.plot_settings_dialog import (
        PYQTGRAPH_INTERPOLATION_NOTE,
    )

    assert PYQTGRAPH_INTERPOLATION_NOTE not in dialog.note_label.text()

    dialog.set_display_format("spectrum")
    assert dialog.note_label.text() == PYQTGRAPH_INTERPOLATION_NOTE

    dialog.set_backend("matplotlib")
    assert PYQTGRAPH_INTERPOLATION_NOTE not in dialog.note_label.text()

    dialog.set_backend("pyqtgraph")
    dialog.set_display_format("waveform")
    assert dialog.note_label.text() == ""
