"""ゲイン特性曲線ビュー (prompt9.md タスク4, ``UImodify_v1.pdf`` p.4-6)。

縦軸ゲイン(log) / 横軸周波数[Hz]。内部は黄緑 alpha=0.5 で fill し、各コーナー
周波数にその欄と同色の縦線を引く。``ParamDock`` は ``set_curve`` 1 本で
これを更新する — 値がまだ有効かどうかの判断は ``ParamDock`` 側の仕事で、
ここは渡された ``ResponseCurve`` をそのまま描くだけにしてある。
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from src.seisbricks.app.filter_response import ResponseCurve

_FILL_COLOR = QColor(154, 205, 50, 128)  # 黄緑 alpha=0.5 (p.4-6)
_NO_CURVE_MESSAGE = "特性を計算できません"
_PLOT_HEIGHT = 140
_MIN_GAIN = 1e-12  # log 軸で 0 を渡さないための下限


class FilterResponseView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.plot = pg.PlotWidget(self)
        self.plot.setFixedHeight(_PLOT_HEIGHT)
        self.plot.setLogMode(x=False, y=True)
        self.plot.setLabel("left", "増幅率")
        self.plot.setLabel("bottom", "周波数(Hz)")
        layout.addWidget(self.plot)

        self.empty_label = QLabel(_NO_CURVE_MESSAGE, self)
        self.empty_label.setStyleSheet("color: #888888;")
        self.empty_label.setVisible(False)
        layout.addWidget(self.empty_label)

        self.notice_label = QLabel("", self)
        self.notice_label.setStyleSheet("color: #888888; font-size: 10px;")
        self.notice_label.setWordWrap(True)
        self.notice_label.setVisible(False)
        layout.addWidget(self.notice_label)

        self._curve_item = self.plot.plot(
            [], [], pen=pg.mkPen("y"), fillLevel=np.log10(_MIN_GAIN), brush=_FILL_COLOR
        )
        self._markers: list[pg.InfiniteLine] = []

    def set_curve(self, curve: ResponseCurve | None, colors: dict[str, str]) -> None:
        self._clear_markers()
        if curve is None:
            self._curve_item.setData([], [])
            self.empty_label.setVisible(True)
            return
        self.empty_label.setVisible(False)

        gain = np.clip(curve.gain, _MIN_GAIN, None)
        self._curve_item.setData(curve.freq, gain)

        freqs = [freq for _name, freq in curve.markers]
        for name, freq in curve.markers:
            color = colors.get(name, "#888888")
            pen = pg.mkPen(color, width=2, style=Qt.PenStyle.DashLine)
            line = pg.InfiniteLine(pos=freq, angle=90, pen=pen)
            self.plot.addItem(line)
            self._markers.append(line)

        if freqs:
            margin = max(max(freqs) - min(freqs), max(freqs) * 0.1, 1.0) * 0.2
            self.plot.setXRange(max(0.0, min(freqs) - margin), max(freqs) + margin)

    def set_default_fs_notice(self, default_fs: float | None) -> None:
        if default_fs is None:
            self.notice_label.setVisible(False)
            return
        self.notice_label.setText(
            f"サンプリング周波数が不明のため既定値 {default_fs:g} Hz で表示しています"
        )
        self.notice_label.setVisible(True)

    def _clear_markers(self) -> None:
        for line in self._markers:
            self.plot.removeItem(line)
        self._markers = []
