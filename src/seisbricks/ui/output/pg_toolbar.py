"""PgToolbar: ``WaveformWindow``'s built-in toolbar (prompt5.md タスク3).

Populates ``WaveformWindow.toolbar_layout`` — left **empty on purpose** by
prompt3.md タスク4 for exactly this — with the pyqtgraph-native equivalent of
matplotlib's qtagg toolbar: a zoom-mode switch, numeric extent entry, an
axis-link toggle, ``Save image``, ``Save data``, and the window's own close
button. There is no independent adjustment popup; every one of those lives
in this strip (prompt5.md 前提コンテキスト: AdjustDialog は作らない、廃止・
確定), stacked vertically down ``WaveformWindow``'s right edge per
``ui_compsition.pdf`` 2 枚目.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

import pyqtgraph as pg
from pyqtgraph.exporters import CSVExporter
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.app.figure_export import FigureSpec
from src.seisbricks.ui.output import figure_capture, save_image_dialog
from src.seisbricks.ui.output.figure_capture import CaptureSource
from src.seisbricks.ui.output.wiggle_view import WiggleView

_SPIN_RANGE = 1.0e9


class AxisLinkGroup:
    """Lets multiple ``WaveformWindow``s link their X axis together.

    pyqtgraph's ``ViewBox.setXLink`` links to exactly one other ViewBox; a
    shared "leader" lets N windows join/leave in any order without each one
    tracking who else is linked (task 3: 「axis link トグル」).
    """

    _leader: ClassVar["pg.ViewBox | None"] = None
    _members: ClassVar[list["pg.ViewBox"]] = []

    @classmethod
    def join(cls, view_box: "pg.ViewBox") -> None:
        if view_box not in cls._members:
            cls._members.append(view_box)
        if cls._leader is None:
            cls._leader = view_box
            return
        if view_box is not cls._leader:
            view_box.setXLink(cls._leader)

    @classmethod
    def leave(cls, view_box: "pg.ViewBox") -> None:
        if view_box in cls._members:
            cls._members.remove(view_box)
        view_box.setXLink(None)
        if cls._leader is view_box:
            cls._leader = cls._members[0] if cls._members else None
            for member in cls._members[1:]:
                member.setXLink(cls._leader)

    @classmethod
    def reset(cls) -> None:
        """Test helper: drop every membership without touching any ViewBox."""
        cls._leader = None
        cls._members = []


class PgToolbar(QWidget):
    """The vertical button strip ``WaveformWindow`` reserves on its right
    edge. Owns no data of its own — everything reads/writes ``view``."""

    def __init__(
        self, view: WiggleView, *, window: QWidget, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._view = view
        self._window = window
        self._capture_source: Callable[[], CaptureSource | None] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        layout.addWidget(self._build_zoom_group())
        layout.addWidget(self._build_extent_group())
        layout.addWidget(self._build_axis_group())
        self.backend_group = self._build_backend_group()
        """backend 切り替えの箱。**隠せるように名前が要る** (prompt21) ——
        ``MplHost`` は ``WaveformFrame`` (``t_sec`` / ``spacing_array``) しか
        描けないので、``SectionFrame`` を映しているウィンドウでは押させて
        はならない。既定は従来どおり表示。"""
        layout.addWidget(self.backend_group)

        self.save_image_button = QPushButton("Save image", self)
        self.save_image_button.clicked.connect(self.prompt_save_image)
        layout.addWidget(self.save_image_button)

        self.save_data_button = QPushButton("Save data", self)
        self.save_data_button.clicked.connect(self._on_save_data)
        layout.addWidget(self.save_data_button)

        layout.addStretch(1)

        self.close_button = QPushButton("×", self)
        self.close_button.setToolTip("閉じる")
        self.close_button.clicked.connect(self._window.close)
        layout.addWidget(self.close_button)

    def deleteLater(self) -> None:  # noqa: N802 - Qt API
        AxisLinkGroup.leave(self._view.view_box)
        super().deleteLater()

    # -- zoom (task 3: Pan モード / 範囲 Zoom モード) ----------------------
    def _build_zoom_group(self) -> QGroupBox:
        box = QGroupBox("zoom", self)
        inner = QVBoxLayout(box)
        self.pan_button = QPushButton("Pan", box)
        self.pan_button.setCheckable(True)
        self.pan_button.setChecked(True)
        self.rect_zoom_button = QPushButton("範囲 Zoom", box)
        self.rect_zoom_button.setCheckable(True)
        self.pan_button.clicked.connect(lambda: self.set_zoom_mode(rect=False))
        self.rect_zoom_button.clicked.connect(lambda: self.set_zoom_mode(rect=True))
        inner.addWidget(self.pan_button)
        inner.addWidget(self.rect_zoom_button)
        return box

    def set_zoom_mode(self, *, rect: bool) -> None:
        """Pan モード: 左ドラッグ=pan / 右ドラッグ=zoom(``ViewBox.PanMode``
        の既定動作そのまま)。範囲 Zoom モード: 左ドラッグ=矩形選択ズーム
        (``ViewBox.RectMode``)。"""
        self.pan_button.setChecked(not rect)
        self.rect_zoom_button.setChecked(rect)
        mode = pg.ViewBox.RectMode if rect else pg.ViewBox.PanMode
        self._view.view_box.setMouseMode(mode)

    @property
    def is_rect_zoom(self) -> bool:
        return self.rect_zoom_button.isChecked()

    # -- extent (task 3: 数値入力 / setRange) ------------------------------
    def _build_extent_group(self) -> QGroupBox:
        box = QGroupBox("extent", self)
        form = QFormLayout(box)
        self.xmin_spin = self._extent_spin(box)
        self.xmax_spin = self._extent_spin(box)
        self.ymin_spin = self._extent_spin(box)
        self.ymax_spin = self._extent_spin(box)
        form.addRow("x min", self.xmin_spin)
        form.addRow("x max", self.xmax_spin)
        form.addRow("y min", self.ymin_spin)
        form.addRow("y max", self.ymax_spin)
        self.extent_apply_button = QPushButton("適用", box)
        self.extent_apply_button.clicked.connect(self._on_apply_extent)
        self.extent_fetch_button = QPushButton("現在値を取得", box)
        self.extent_fetch_button.clicked.connect(self.sync_extent_from_view)
        form.addRow(self.extent_fetch_button)
        form.addRow(self.extent_apply_button)
        return box

    @staticmethod
    def _extent_spin(parent: QWidget) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(parent)
        spin.setRange(-_SPIN_RANGE, _SPIN_RANGE)
        spin.setDecimals(4)
        return spin

    def sync_extent_from_view(self) -> None:
        (xmin, xmax), (ymin, ymax) = self._view.view_box.viewRange()
        self.xmin_spin.setValue(xmin)
        self.xmax_spin.setValue(xmax)
        self.ymin_spin.setValue(ymin)
        self.ymax_spin.setValue(ymax)

    def _on_apply_extent(self) -> None:
        self.apply_extent(
            self.xmin_spin.value(),
            self.xmax_spin.value(),
            self.ymin_spin.value(),
            self.ymax_spin.value(),
        )

    def apply_extent(self, xmin: float, xmax: float, ymin: float, ymax: float) -> None:
        self._view.view_box.setRange(xRange=(xmin, xmax), yRange=(ymin, ymax), padding=0)

    # -- axis (task 3: 軸設定 / axis link トグル) --------------------------
    def _build_axis_group(self) -> QGroupBox:
        box = QGroupBox("axis", self)
        inner = QVBoxLayout(box)
        self.autorange_button = QPushButton("自動範囲", box)
        self.autorange_button.clicked.connect(lambda: self._view.view_box.autoRange())
        self.link_axis_checkbox = QCheckBox("他ウィンドウと X をリンク", box)
        self.link_axis_checkbox.toggled.connect(self._on_link_axis_toggled)
        inner.addWidget(self.autorange_button)
        inner.addWidget(self.link_axis_checkbox)
        return box

    def _on_link_axis_toggled(self, checked: bool) -> None:
        if checked:
            AxisLinkGroup.join(self._view.view_box)
        else:
            AxisLinkGroup.leave(self._view.view_box)

    # -- backend switch (task 5: pyqtgraph / matplotlib) -------------------
    def _build_backend_group(self) -> QGroupBox:
        box = QGroupBox("backend", self)
        inner = QVBoxLayout(box)
        self.pyqtgraph_backend_button = QPushButton("pyqtgraph", box)
        self.pyqtgraph_backend_button.setCheckable(True)
        self.pyqtgraph_backend_button.setChecked(True)
        self.matplotlib_backend_button = QPushButton("matplotlib", box)
        self.matplotlib_backend_button.setCheckable(True)
        self.pyqtgraph_backend_button.clicked.connect(
            lambda: self._on_backend_selected("pyqtgraph")
        )
        self.matplotlib_backend_button.clicked.connect(
            lambda: self._on_backend_selected("matplotlib")
        )
        inner.addWidget(self.pyqtgraph_backend_button)
        inner.addWidget(self.matplotlib_backend_button)
        return box

    def _on_backend_selected(self, backend: str) -> None:
        self._window.set_backend(backend)
        self.pyqtgraph_backend_button.setChecked(backend == "pyqtgraph")
        self.matplotlib_backend_button.setChecked(backend == "matplotlib")

    # -- Save image (PNG / SVG、「PDF でも出力」。plan52) ---------------------
    def set_capture_source(self, fn: Callable[[], CaptureSource | None] | None) -> None:
        """保存する絵の取り込み元を差し替える。

        窓が別の絵 (スペクトル・matplotlib 表示) を出すとき、``_view`` のままでは
        波形を写してしまうので、窓が「いま見えている絵」を返す関数を渡す。
        """
        self._capture_source = fn

    def capture_spec(self) -> FigureSpec | None:
        """いま見えている絵の保存用データ。保存する図が無ければ ``None``。"""
        if self._capture_source is not None:
            source = self._capture_source()
        else:
            source = CaptureSource(self._view.plot_item, base=self._view)
        if source is None:
            return None
        if source.base is not None and getattr(source.base, "frame", None) is None:
            return None
        return figure_capture.capture(source)

    def prompt_save_image(self, *, caption: str = "波形を画像として保存") -> None:
        """``Save image`` の押下処理そのもの (保存先を訊いて書き出す)。

        公開名なのは v6 p.2 の ``画像を保存`` (``PreviewToolbar``) が
        **同じ処理を呼ぶ**ためである (prompt25 タスク2:「重複実装せず、
        ``PgToolbar`` の関数を呼ぶ」)。``caption`` をキーワード専用にしてあるのは、
        ``clicked(bool)`` が送る ``False`` が位置引数として入らないようにするため。
        """
        save_image_dialog.run_save(self, caption, self.capture_spec)

    def save_image(self, path: str, *, svg: bool = False, also_pdf: bool = False) -> None:
        save_image_dialog.save_spec_to(self.capture_spec(), path, svg=svg, also_pdf=also_pdf)

    # -- Save data (task 3: 曲線は CSVExporter) ----------------------------
    def _on_save_data(self) -> None:
        path, _chosen_filter = QFileDialog.getSaveFileName(
            self, "波形データを保存", "", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            self.save_data(path)
        except Exception as error:  # noqa: BLE001 - surfaced to the user, not swallowed
            QMessageBox.warning(self, "保存に失敗しました", str(error))

    def save_data(self, path: str) -> None:
        CSVExporter(self._view.plot_item).export(path)
