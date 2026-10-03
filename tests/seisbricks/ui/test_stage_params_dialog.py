"""``StageParamsDialog`` の検査 (prompt30_3.md T3 手順8)。

汎用ダイアログ ―― ``CMP`` 用と ``NMO`` 用を区別しない。ここでは欄の型 /
初期値 / ``変更を適用`` / ``破棄`` / ``set_values`` の 5 点だけを見る。
"""

from __future__ import annotations

from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox

from src.seisbricks.ui.output.stage_params_dialog import (
    ParamFieldSpec,
    StageParamsDialog,
)

FIELDS = (
    ParamFieldSpec("round_targets", "round_targets", "int", 0, 12),
    ParamFieldSpec("criterion", "criterion", "int", 1, 100000),
    ParamFieldSpec("v_min", "v_min  [m/s]", "float", 0.1, 100000.0),
)


def _dialog(qtbot, values=None):
    dialog = StageParamsDialog(
        title="CMP パラメータ編集",
        fields=FIELDS,
        values=values or {"round_targets": 4, "criterion": 4, "v_min": 10.0},
    )
    qtbot.addWidget(dialog)
    return dialog


def test_int_and_float_fields_become_the_right_spinbox_type(qtbot):
    dialog = _dialog(qtbot)

    assert isinstance(dialog._inputs["round_targets"], QSpinBox)
    assert isinstance(dialog._inputs["criterion"], QSpinBox)
    assert isinstance(dialog._inputs["v_min"], QDoubleSpinBox)


def test_initial_values_populate_the_fields(qtbot):
    dialog = _dialog(qtbot, {"round_targets": 6, "criterion": 8, "v_min": 12.5})

    assert dialog.values() == {"round_targets": 6, "criterion": 8, "v_min": 12.5}


def test_apply_emits_once_with_current_values_and_closes(qtbot):
    dialog = _dialog(qtbot)
    dialog.show()
    received: list[dict] = []
    dialog.applied.connect(received.append)

    dialog._inputs["criterion"].setValue(9)
    dialog.apply_button.click()

    assert received == [{"round_targets": 4, "criterion": 9, "v_min": 10.0}]
    assert dialog.isVisible() is False


def test_discard_does_not_emit_and_closes(qtbot):
    dialog = _dialog(qtbot)
    dialog.show()
    received: list[dict] = []
    dialog.applied.connect(received.append)

    dialog.discard_button.click()

    assert received == []
    assert dialog.isVisible() is False


def test_set_values_rewrites_the_fields(qtbot):
    dialog = _dialog(qtbot)

    dialog.set_values({"round_targets": 2, "criterion": 3, "v_min": 20.0})

    assert dialog.values() == {"round_targets": 2, "criterion": 3, "v_min": 20.0}
