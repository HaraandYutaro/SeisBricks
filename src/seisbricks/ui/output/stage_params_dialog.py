"""stage のパラメータ編集ポップアップ (``UImodify_v10.pdf`` p.2 / p.4)。

**汎用**である —— 欄の定義 (:class:`ParamFieldSpec` の並び) を外から渡すので、
``CMP パラメータ編集`` と ``NMO パラメータ編集`` は同じクラスの 2 つの呼び出しに
なる。stage が増えたときに窓を増やさないための約束である。

**Document を書かない** (plan30 §7): ``変更を適用`` は ``applied`` Signal に
値の dict を載せて上げるだけで、``update_analysis_params`` を呼ぶのは
``MainWindow`` である。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.ui.output.dispersion_window import EDIT_BUTTON_STYLE

__all__ = [
    "APPLY_LABEL",
    "DISCARD_LABEL",
    "ParamFieldSpec",
    "StageParamsDialog",
]


@dataclass(frozen=True)
class ParamFieldSpec:
    """1 欄ぶんの定義。``Block.params`` のキーと、それをどう出すか。"""

    name: str
    """``Block.params`` のキー。"""
    label: str
    """表示名 (単位込み。例 ``"v_min  [m/s]"``)。"""
    kind: str
    """``"int"`` | ``"float"``。"""
    minimum: float
    maximum: float
    decimals: int = 4
    """``kind == "float"`` のときだけ使う。"""


DISCARD_LABEL = "破棄"
APPLY_LABEL = "変更を適用"


class StageParamsDialog(QDialog):
    """欄の定義を外から受ける汎用パラメータ編集ポップアップ。"""

    applied = Signal(dict)
    """``{name: value}`` (変更の有無に関わらず現在の欄の値)。"""

    closed = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        title: str,
        fields: Sequence[ParamFieldSpec],
        values: dict[str, Any],
    ) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowTitle(title)
        self._fields = tuple(fields)
        self._closed = False
        self._inputs: dict[str, QSpinBox | QDoubleSpinBox] = {}

        root = QVBoxLayout(self)

        form_widget = QWidget(self)
        form = QFormLayout(form_widget)
        for spec in self._fields:
            box: QSpinBox | QDoubleSpinBox
            if spec.kind == "int":
                box = QSpinBox(form_widget)
                box.setRange(int(spec.minimum), int(spec.maximum))
            else:
                box = QDoubleSpinBox(form_widget)
                box.setDecimals(spec.decimals)
                box.setRange(spec.minimum, spec.maximum)
            form.addRow(spec.label, box)
            self._inputs[spec.name] = box
        root.addWidget(form_widget)

        root.addWidget(self._build_buttons())

        self.set_values(values)

    # ------------------------------------------------------------ 組み立て
    def _build_buttons(self) -> QWidget:
        """``[破棄][変更を適用]`` —— ``破棄`` が左、``変更を適用`` が右。"""
        widget = QWidget(self)
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch(1)
        self.discard_button = QPushButton(DISCARD_LABEL, widget)
        self.apply_button = QPushButton(APPLY_LABEL, widget)
        self.apply_button.setStyleSheet(EDIT_BUTTON_STYLE)
        self.apply_button.setDefault(True)
        layout.addWidget(self.discard_button)
        layout.addWidget(self.apply_button)
        self.discard_button.clicked.connect(self.reject)
        self.apply_button.clicked.connect(self._on_apply)
        return widget

    def _on_apply(self) -> None:
        self.applied.emit(self.values())
        self.accept()

    # ---------------------------------------------------------------- 状態
    def values(self) -> dict[str, Any]:
        """いま欄に入っている値。"""
        result: dict[str, Any] = {}
        for spec in self._fields:
            box = self._inputs[spec.name]
            result[spec.name] = box.value()
        return result

    def set_values(self, values: dict[str, Any]) -> None:
        """欄を ``values`` の値に揃える (無いキーは触らない)。"""
        for spec in self._fields:
            if spec.name not in values:
                continue
            box = self._inputs[spec.name]
            box.setValue(values[spec.name])

    # ---------------------------------------------------------------- 窓
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        if not self._closed:
            self._closed = True
            self.closed.emit()
        super().closeEvent(event)
