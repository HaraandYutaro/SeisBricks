"""GeometryWindow: センサー・地表面・震源の断面図を描く別窓 (prompt51 タスク2)。

座標・欠けた値の補完・表示範囲はすべて
:class:`~src.seisbricks.app.geometry_frame.GeometryFrame` が持っている
(T1)。この窓はそれを受け取って ``pyqtgraph`` で描くだけで、計算し直さない
(``_CrossSectionInset`` と同じ流儀, ``pick_dialog.py``)。
"""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout, QWidget

from src.seisbricks.app.geometry_frame import GeometryFrame

__all__ = ["NO_GEOMETRY_TEXT", "GeometryWindow"]

NO_GEOMETRY_TEXT = "センサー位置の情報が無いため、ジオメトリを表示できません。"

_GROUND_FILL = (215, 215, 215)
_SENSOR_BRUSH = (255, 140, 0)
_SENSOR_PEN = (190, 100, 0)
_SOURCE_BRUSH = (220, 20, 20)
_SOURCE_PEN = (140, 0, 0)


class GeometryWindow(QDialog):
    """``WaveformWindow`` が 1 つだけ持つモードレス窓 (D7)。"""

    def __init__(
        self, parent: QWidget | None = None, *, title: str = "ジオメトリ"
    ) -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowTitle(title)
        self.resize(640, 380)

        layout = QVBoxLayout(self)
        self.plot_widget = pg.PlotWidget(background="w")
        self.plot_item = self.plot_widget.getPlotItem()
        self.plot_item.setLabel("left", "標高 (m)")
        self.plot_item.setLabel("bottom", "水平位置 (m)")
        self.plot_item.getViewBox().invertX(False)
        self.plot_item.getViewBox().invertY(False)
        self.plot_item.addLegend()
        layout.addWidget(self.plot_widget)

        self.note_label = QLabel(self)
        self.note_label.setWordWrap(True)
        self.note_label.setVisible(False)
        layout.addWidget(self.note_label)

        self.ground_item: pg.PlotCurveItem | None = None
        self.sensor_item: pg.ScatterPlotItem | None = None
        self.source_item: pg.ScatterPlotItem | None = None
        self._frame: GeometryFrame | None = None

    def set_frame(self, frame: GeometryFrame | None) -> None:
        for item in (self.ground_item, self.sensor_item, self.source_item):
            if item is not None:
                self.plot_item.removeItem(item)
        self.ground_item = self.sensor_item = self.source_item = None
        self._frame = frame

        if frame is None:
            self.note_label.setText(NO_GEOMETRY_TEXT)
            self.note_label.setVisible(True)
            return

        self.ground_item = pg.PlotCurveItem(
            frame.surface_x,
            frame.surface_z,
            pen=pg.mkPen(None),
            fillLevel=frame.z_floor,
            brush=pg.mkBrush(_GROUND_FILL),
        )
        self.ground_item.setZValue(-10)
        self.plot_item.addItem(self.ground_item)

        self.sensor_item = pg.ScatterPlotItem(
            x=frame.sensor_x,
            y=frame.sensor_z,
            symbol="t1",
            size=12,
            brush=pg.mkBrush(_SENSOR_BRUSH),
            pen=pg.mkPen(_SENSOR_PEN),
            name="センサー",
        )
        self.sensor_item.setZValue(10)
        self.plot_item.addItem(self.sensor_item)

        self.source_item = pg.ScatterPlotItem(
            x=[frame.source_x],
            y=[frame.source_z],
            symbol="o",
            size=12,
            brush=pg.mkBrush(_SOURCE_BRUSH),
            pen=pg.mkPen(_SOURCE_PEN),
            name="震源",
        )
        self.source_item.setZValue(20)
        self.plot_item.addItem(self.source_item)

        self.plot_item.setXRange(*frame.x_range, padding=0)
        self.plot_item.setYRange(*frame.z_range, padding=0)

        if frame.notes:
            self.note_label.setText("\n".join(frame.notes))
            self.note_label.setVisible(True)
        else:
            self.note_label.setVisible(False)

    def frame(self) -> GeometryFrame | None:
        return self._frame
