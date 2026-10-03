"""VsProfileView: 1D Vs プロファイルの小窓
(prompt23b タスク1, ``UImodify_v5.pdf`` p.5)。

p.5 の右上に置かれる「ピッキング結果プレビュー」——編集中の分散曲線
``(f, c)`` を波長-深度変換で写した ``(z, vs)`` を、**横軸 S波速度 [m/s]
が上、縦軸 深度 [m] が下向き**で描くだけのウィジェット。

分散イメージ本体 (:class:`~src.seisbricks.ui.output.image_view.
ImageFrameView`) と同じく、ここには「Rayleigh なら」も「CMP なら」も
現れない。受け取るのは ``z`` と ``vs`` の 2 本と、由来を書いた
``caption`` だけである。写像そのものは
``adapters/dispersion_preview.py::make_profile_fn`` が持ち、
:class:`~src.seisbricks.app.dispersion_series.DispersionSeries` 経由で
呼ばれる —— このビューは**結果しか知らない**。

**差し替えだけで済ませる**のが要件 (p.5 は編集のたびに追随することを求めて
おり、点を 1 つ動かすたびに ``PlotItem`` を組み直すと編集が重くなる)。
``PlotDataItem`` を 1 つだけ持ち、:meth:`set_profile` は ``setData`` を
呼ぶだけにしてある。
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

VS_LABEL = "S波速度 [m/s]"
DEPTH_LABEL = "深度 [m]"

DEFAULT_CAPTION = "参考: 波長-深度変換"
"""p.5 の「参考」書き —— この折れ線が逆解析の結果ではなく、
``wavelength_depth_profile`` による当たりであることを画面に残す。"""

CURVE_COLOR = (30, 90, 200)
CURVE_WIDTH = 1.8
SYMBOL_SIZE = 5


class VsProfileView(QWidget):
    """1D の ``(深度, Vs)`` 折れ線を 1 本描く pyqtgraph ビュー。"""

    def __init__(self, parent: QWidget | None = None, *, background: str = "w") -> None:
        super().__init__(parent)
        self._z = np.empty(0, dtype=float)
        self._vs = np.empty(0, dtype=float)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self._plot_widget = pg.PlotWidget(background=background)
        self._plot: pg.PlotItem = self._plot_widget.getPlotItem()
        self._plot.setMenuEnabled(False)
        self._plot.showGrid(x=True, y=True, alpha=0.12)
        # 横軸は**上**、縦軸は下向き (p.5 の指示)。``bottom`` を消して
        # ``top`` を出すので、軸ラベルの設定先も ``top`` になる。
        self._plot.showAxis("top")
        self._plot.hideAxis("bottom")
        self._plot.setLabel("top", VS_LABEL)
        self._plot.setLabel("left", DEPTH_LABEL)
        self._plot.invertY(True)
        layout.addWidget(self._plot_widget, stretch=1)

        self._curve = pg.PlotDataItem(
            pen=pg.mkPen(CURVE_COLOR, width=CURVE_WIDTH),
            symbol="o",
            symbolSize=SYMBOL_SIZE,
            symbolBrush=CURVE_COLOR,
            symbolPen=pg.mkPen((0, 0, 0), width=0.4),
        )
        self._plot.addItem(self._curve)

        self.caption_label = QLabel(DEFAULT_CAPTION, self)
        self.caption_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.caption_label.setStyleSheet("color: #5a6472; font-size: 10px;")
        layout.addWidget(self.caption_label)

    # -- 口 ---------------------------------------------------------------
    @property
    def plot_item(self) -> pg.PlotItem:
        return self._plot

    @property
    def view_box(self) -> pg.ViewBox:
        return self._plot.vb

    @property
    def curve(self) -> pg.PlotDataItem:
        """描いている折れ線。**同一性が保たれる** (差し替えは ``setData``)。"""
        return self._curve

    @property
    def profile(self) -> tuple[np.ndarray, np.ndarray]:
        """いま描いている ``(z, vs)``。"""
        return self._z.copy(), self._vs.copy()

    @property
    def is_empty(self) -> bool:
        return self._z.size == 0

    def set_profile(
        self, z: np.ndarray, vs: np.ndarray, *, caption: str = DEFAULT_CAPTION
    ) -> None:
        """``(z, vs)`` を差し替える。``PlotDataItem`` は作り直さない。

        描く向きは ``x = vs`` / ``y = z`` である —— 横軸が S波速度、縦軸が
        深度なので、``(z, vs)`` の並びで受け取ったものをここで入れ替える。
        長さが違うときは**何も描かない** (片方だけ古い曲線が残るより、
        消えているほうが読める)。
        """
        z_array = np.asarray(z, dtype=float).ravel()
        vs_array = np.asarray(vs, dtype=float).ravel()
        if z_array.shape != vs_array.shape:
            self.clear(caption=caption)
            return
        self._z, self._vs = z_array, vs_array
        self._curve.setData(x=vs_array, y=z_array)
        self.caption_label.setText(caption)

    def clear(self, *, caption: str = DEFAULT_CAPTION) -> None:
        """曲線を空にする (点が 2 点未満でプロファイルを引けないとき)。"""
        self._z = np.empty(0, dtype=float)
        self._vs = np.empty(0, dtype=float)
        self._curve.setData(x=self._z, y=self._vs)
        self.caption_label.setText(caption)
