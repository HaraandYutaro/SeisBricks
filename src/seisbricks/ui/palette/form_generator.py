"""Generate a parameter form from a pydantic schema (prompt3.md タスク5).

Mapping (Seismo_UI.pdf p.11-13):

* ``Literal[...]``           -> ``QComboBox`` of the allowed values (p.11)
* ``int`` / ``float``        -> ``QSpinBox`` / ``QDoubleSpinBox`` (p.12)
* ``bool``                   -> ``QCheckBox``
* ``list[int|float|str]``    -> comma-separated ``QLineEdit``
* anything else              -> ``QLineEdit``

Fields flagged advanced go into a collapsed ``Advanced settings`` group,
pre-filled with their defaults (p.13). A field counts as advanced when its
``Field(json_schema_extra={"advanced": True})`` says so, or when the op's
entry in :mod:`ui.palette.op_hints` names it.

Two further layers sit on top of that split (prompt20 タスク4,
``UImodify_v5.pdf`` p.1), both driven by ``OpUiHints`` and both no-ops when
the op declares neither:

``hidden_fields``
    no widget is built at all. The field still appears in ``values()`` at
    its schema default (or ``initial``), so it survives into
    ``Block.params`` and the fingerprint — it is simply not editable.
``visible_when``
    the row (label *and* editor) is shown only while another field holds
    one of the listed values, re-evaluated on every ``valueChanged``.
    The value of a hidden row is still reported by ``values()``: hiding is
    presentation, and the schema has to validate with the field present.

``choices`` (constructor argument) narrows a ``Literal`` field's combo box
at run time — ``group.backscatter_distribution`` uses it to list only the
axes the group's data actually has. Values outside the schema's ``Literal``
are ignored, and a value not among the choices falls back to the first one.

``values()`` returns a plain ``dict`` and never raises; ``validate()`` runs
it through the schema and returns the error string, so the caller (ParamDock)
can keep ``Go`` disabled instead of dying on a half-typed number.
"""

from __future__ import annotations

import types
import typing
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticUndefined
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.ui.palette.op_hints import EMPTY_HINTS, OpUiHints

_SPIN_RANGE = (-1e12, 1e12)
_INT_RANGE = (-(2**31), 2**31 - 1)


class CollapsibleSection(QWidget):
    """A ``QToolButton`` + body pair; the PDF's "Advanced settings" (p.13)."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.toggle = QToolButton(self)
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(False)
        self.toggle.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.toggle.toggled.connect(self._on_toggled)

        self.body = QWidget(self)
        self.body_layout = QFormLayout(self.body)
        self.body_layout.setContentsMargins(12, 4, 0, 4)
        self.body_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.body.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.toggle)
        layout.addWidget(self.body)

    def _on_toggled(self, checked: bool) -> None:
        self.toggle.setArrowType(
            Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
        )
        self.body.setVisible(checked)

    @property
    def is_expanded(self) -> bool:
        return self.toggle.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        self.toggle.setChecked(expanded)


class ParamForm(QWidget):
    """Widgets for one ``BaseModel`` schema, plus value round-tripping."""

    valueChanged = Signal()

    def __init__(
        self,
        schema: type[BaseModel],
        *,
        hints: OpUiHints = EMPTY_HINTS,
        initial: dict[str, Any] | None = None,
        choices: dict[str, tuple[Any, ...]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.schema = schema
        self.hints = hints
        # ``Literal`` 欄のコンボを実行時に絞る (``axis_from_data``)。空なら
        # 従来どおりスキーマの全選択肢を並べる。
        self._choices: dict[str, tuple[Any, ...]] = {
            name: tuple(values) for name, values in (choices or {}).items() if values
        }
        self._editors: dict[str, QWidget] = {}
        self._kinds: dict[str, str] = {}
        self._rows: dict[str, tuple[QFormLayout, int]] = {}
        self._hidden_values: dict[str, Any] = {}
        self._value_order: list[str] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._basic_layout = QFormLayout()
        self._basic_layout.setContentsMargins(0, 0, 0, 0)
        self._basic_layout.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        # 日本語ラベルは長いので、狭いときは折り返して縦に積む
        # (パレット全体に横スクロールバーを出さないため)。
        self._basic_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.addLayout(self._basic_layout)

        self.advanced_section = CollapsibleSection("Advanced settings", self)
        layout.addWidget(self.advanced_section)

        values = dict(hints.defaults)
        if initial:
            values.update(initial)

        has_advanced = False
        field_order = list(hints.order) + [
            name for name in schema.model_fields if name not in hints.order
        ]
        self._value_order = list(field_order)
        for name in field_order:
            field_info = schema.model_fields[name]
            initial_value = self._initial_value(name, field_info, values)
            if name in hints.hidden_fields:
                # ウィジェットを作らない。値だけ持って values() に出す。
                self._hidden_values[name] = initial_value
                continue
            advanced = self._is_advanced(name, field_info)
            editor, kind = self._make_editor(name, field_info)
            self._editors[name] = editor
            self._kinds[name] = kind
            label = QLabel(hints.labels.get(name, name))
            color = hints.colors.get(name)
            if color:
                # ラベルだけ着色 (p.4-6 の作図: 入力ボックス自体は着色しない)。
                label.setStyleSheet(f"color: {color};")
            tooltip = hints.tooltips.get(name)
            if tooltip:
                label.setToolTip(tooltip)
                editor.setToolTip(tooltip)
            target = (
                self.advanced_section.body_layout if advanced else self._basic_layout
            )
            target.addRow(label, editor)
            # setRowVisible() は 6.4+。実測 (PySide6 6.11.2): ラベルと editor の
            # 両方を隠し、``CollapsibleSection.body`` が畳まれていても
            # isRowVisible() は行ごとの真偽を正しく返す。
            self._rows[name] = (target, target.rowCount() - 1)
            has_advanced = has_advanced or advanced
            self._set_editor_value(name, initial_value)

        self.advanced_section.setVisible(has_advanced)
        self._connect_visibility()

    # -- values --------------------------------------------------------
    def values(self) -> dict[str, Any]:
        """Every schema field, editor-backed or not.

        ``hidden_fields`` contribute their stored value and rows hidden by
        ``visible_when`` contribute their editor's — both have to be here
        for ``validate()`` to see a complete model, and for
        ``Block.params`` to record what the run actually used.
        """
        return {
            name: (
                self._hidden_values[name]
                if name in self._hidden_values
                else self._editor_value(name)
            )
            for name in self._value_order
        }

    def set_values(self, values: dict[str, Any]) -> None:
        for name, value in values.items():
            if name in self._editors:
                self._set_editor_value(name, value)
            elif name in self._hidden_values:
                self._hidden_values[name] = value

    def validate(self) -> str | None:
        """``None`` when the current values satisfy the schema, else why not."""
        try:
            self.schema.model_validate(self.values())
        except ValidationError as error:
            return "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or '(値)'}: {e['msg']}"
                for e in error.errors()
            )
        return None

    def validated_params(self) -> dict[str, Any]:
        """Schema-coerced params, ready for ``Block.params``."""
        model = self.schema.model_validate(self.values())
        return model.model_dump()

    def field_names(self) -> list[str]:
        return list(self._editors)

    def editor(self, name: str) -> QWidget:
        return self._editors[name]

    def is_advanced(self, name: str) -> bool:
        editor = self._editors[name]
        return self.advanced_section.body.isAncestorOf(editor)

    # -- 非表示欄 / 条件付き表示 (prompt20 タスク4) -----------------------
    def is_hidden(self, name: str) -> bool:
        """True when the op declared the field ``hidden_fields``.

        A hidden field has **no widget at all** — ``editor(name)`` raises
        and ``field_names()`` does not list it — but ``values()`` still
        reports it.
        """
        return name in self._hidden_values

    def is_visible(self, name: str) -> bool:
        """True when the field's row is currently on screen.

        False for a ``hidden_fields`` entry (there is no row) and for a
        ``visible_when`` row whose controlling field is out of range.
        Reads the layout rather than ``QWidget.isVisible()`` so that a
        collapsed ``Advanced settings`` does not report every row as gone.
        """
        row = self._rows.get(name)
        if row is None:
            return False
        layout, index = row
        return layout.isRowVisible(index)

    def _connect_visibility(self) -> None:
        if not self.hints.visible_when:
            # 宣言が無い op では 1 行も触らない (既存フォームの回帰防止)。
            return
        self.valueChanged.connect(self._apply_visibility)
        self._apply_visibility()

    def _apply_visibility(self) -> None:
        for name, (controller, allowed) in self.hints.visible_when.items():
            row = self._rows.get(name)
            if row is None:
                continue
            layout, index = row
            layout.setRowVisible(index, self._value_of(controller) in tuple(allowed))

    def _value_of(self, name: str) -> Any:
        if name in self._hidden_values:
            return self._hidden_values[name]
        if name in self._editors:
            return self._editor_value(name)
        return None

    # -- construction --------------------------------------------------
    def _is_advanced(self, name: str, field_info: Any) -> bool:
        extra = getattr(field_info, "json_schema_extra", None)
        if isinstance(extra, dict) and extra.get("advanced"):
            return True
        return name in self.hints.advanced_fields

    def _initial_value(self, name: str, field_info: Any, seeds: dict[str, Any]) -> Any:
        if name in seeds:
            return seeds[name]
        if field_info.default is not PydanticUndefined:
            return field_info.default
        factory = getattr(field_info, "default_factory", None)
        if factory is not None:
            return factory()
        return _zero_value(field_info.annotation)

    def _make_editor(self, name: str, field_info: Any) -> tuple[QWidget, str]:
        annotation = field_info.annotation
        choices = _literal_choices(annotation)
        if choices is not None and name in self._choices:
            choices = tuple(c for c in self._choices[name] if c in choices) or choices
        if choices is not None:
            combo = QComboBox(self)
            for choice in choices:
                combo.addItem(str(choice), choice)
            combo.currentIndexChanged.connect(self.valueChanged)
            return combo, "choice"

        base = _unwrap_optional(annotation)
        if base is bool:
            check = QCheckBox(self)
            check.toggled.connect(self.valueChanged)
            return check, "bool"

        if _is_sequence(base):
            line = QLineEdit(self)
            line.setPlaceholderText("例: 1, 12")
            line.textChanged.connect(self.valueChanged)
            return line, "list:" + _sequence_item_kind(base)

        if base is int:
            spin = QSpinBox(self)
            low, high = self.hints.ranges.get(name, _INT_RANGE)
            spin.setRange(int(low), int(high))
            spin.valueChanged.connect(self.valueChanged)
            return spin, "int"

        if base is float or _accepts_number(base):
            spin = QDoubleSpinBox(self)
            low, high = self.hints.ranges.get(name, _SPIN_RANGE)
            spin.setRange(float(low), float(high))
            spin.setDecimals(4)
            spin.setSingleStep(1.0)
            spin.valueChanged.connect(self.valueChanged)
            if (
                base is float
                and field_info.default is None
                and _is_union(annotation)
                and type(None) in get_args(annotation)
            ):
                # 既定が None の ``Optional[float]``: 最小値を「空欄」として
                # 扱い、``None`` と相互変換する (``basement_vs`` など)。
                spin.setRange(0.0, float(high))
                spin.setSpecialValueText(
                    self.hints.blank_texts.get(name, "（自動）")
                )
                return spin, "optfloat"
            # int | float: keep an integral value integral so the existing
            # history-string format ("_Hp(p200-s800Hz)") does not become
            # "p200.0" (adapters/core_bridge.py::_FilterParams).
            return spin, "number" if _accepts_int(base) else "float"

        line = QLineEdit(self)
        line.textChanged.connect(self.valueChanged)
        return line, "str"

    # -- editor <-> value ----------------------------------------------
    def _editor_value(self, name: str) -> Any:
        editor = self._editors[name]
        kind = self._kinds[name]
        if kind == "choice":
            return editor.currentData()
        if kind == "bool":
            return editor.isChecked()
        if kind == "int":
            return editor.value()
        if kind == "float":
            return float(editor.value())
        if kind == "optfloat":
            value = float(editor.value())
            return value if value > 0.0 else None
        if kind == "number":
            value = editor.value()
            return int(value) if float(value).is_integer() else float(value)
        if kind.startswith("list:"):
            return _parse_list(editor.text(), kind.split(":", 1)[1])
        return editor.text()

    def _set_editor_value(self, name: str, value: Any) -> None:
        editor = self._editors[name]
        kind = self._kinds[name]
        blocked = editor.blockSignals(True)
        try:
            if kind == "choice":
                index = editor.findData(value)
                editor.setCurrentIndex(index if index >= 0 else 0)
            elif kind == "bool":
                editor.setChecked(bool(value))
            elif kind == "int":
                editor.setValue(int(value or 0))
            elif kind in ("float", "number", "optfloat"):
                editor.setValue(float(value or 0.0))
            elif kind.startswith("list:"):
                items = value or []
                editor.setText(", ".join(str(v) for v in items))
            else:
                editor.setText("" if value is None else str(value))
        finally:
            editor.blockSignals(blocked)
        self.valueChanged.emit()


# -- annotation helpers -------------------------------------------------
# ``int | float`` (PEP 604) reports ``types.UnionType``; ``Optional[int]``
# reports ``typing.Union``. Both shapes occur in the shipped op schemas.
_UNION_ORIGINS = (Union, typing.Union, types.UnionType)


def _is_union(annotation: Any) -> bool:
    return get_origin(annotation) in _UNION_ORIGINS


def _unwrap_optional(annotation: Any) -> Any:
    """``X | None`` -> ``X``; leaves other unions alone."""
    if _is_union(annotation):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _literal_choices(annotation: Any) -> tuple[Any, ...] | None:
    base = _unwrap_optional(annotation)
    if get_origin(base) is Literal:
        return get_args(base)
    return None


def _is_sequence(annotation: Any) -> bool:
    return get_origin(annotation) in (list, tuple, set, frozenset)


def _sequence_item_kind(annotation: Any) -> str:
    args = get_args(annotation)
    if args and args[0] is int:
        return "int"
    if args and args[0] is float:
        return "float"
    return "str"


def _union_members(annotation: Any) -> tuple[Any, ...]:
    if _is_union(annotation):
        return get_args(annotation)
    return (annotation,)


def _accepts_number(annotation: Any) -> bool:
    return any(m in (int, float) for m in _union_members(annotation))


def _accepts_int(annotation: Any) -> bool:
    members = _union_members(annotation)
    return int in members and float in members


def _zero_value(annotation: Any) -> Any:
    base = _unwrap_optional(annotation)
    choices = _literal_choices(base)
    if choices:
        return choices[0]
    if base is bool:
        return False
    if _is_sequence(base):
        return []
    if _accepts_number(base):
        return 0
    return ""


def _parse_list(text: str, item_kind: str) -> list[Any]:
    """Parse "1, 12" into ``[1, 12]``; unparsable tokens are dropped.

    Dropping rather than raising keeps the form usable while the user is
    still typing ("1," is a transient state); ``validate()`` is what
    reports a genuinely wrong value.
    """
    parts = [p.strip() for p in text.replace(";", ",").split(",")]
    values: list[Any] = []
    for part in parts:
        if not part:
            continue
        if item_kind == "int":
            try:
                values.append(int(float(part)))
            except ValueError:
                continue
        elif item_kind == "float":
            try:
                values.append(float(part))
            except ValueError:
                continue
        else:
            values.append(part)
    return values


def default_params_for(
    schema: type[BaseModel],
    hints: OpUiHints,
    initial: dict[str, Any] | None = None,
    choices: dict[str, tuple[Any, ...]] | None = None,
) -> dict[str, Any]:
    """フォームを見せずに置くときの params (v12 D&D, plan33 §4.3.3)。

    ``ParamForm`` と**同じ合成**(スキーマ既定 + ``hints.defaults`` +
    ``initial``)を使う —— ``HighpassParams.fpass`` のようにスキーマに既定が
    無い欄は ``hints.defaults`` を通さないと ``model_validate`` が落ちるため、
    ここだけ別のロジックを書くと初期値規則が二重管理になる。親のいない
    ``ParamForm`` を 1 個作って捨てる。
    """
    form = ParamForm(schema, hints=hints, initial=initial, choices=choices)
    try:
        return form.validated_params()
    finally:
        form.deleteLater()
