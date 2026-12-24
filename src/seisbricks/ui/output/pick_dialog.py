"""PickDialog: manual first-break picking (prompt6.md タスク5, p.59-60).

``Seismo_UI.pdf`` p.59 is one modal-looking popup — title
"First arrival manual Picking on data 1st", a wiggle plot with the picks
drawn over it, a ``Go`` button and a ``×`` — and this is a faithful,
**pyqtgraph-native** rebuild of it.

Why not reuse the existing manual picking GUI: ``matplotlib_backend.py``'s
implementation ends in ``plt.show(block=True)``, which spins matplotlib's
own event loop and cannot coexist with Qt's (prompt6.md 既存コード実測メモ).
What *is* reused is the data contract, which is the part that matters:

* picks are ``FirstBreakPickResult``'s — ``pick_times`` in seconds with
  ``NaN`` for invalid, ``pick_indices`` in samples with ``-1``;
* the title's ``[i/n]`` is the existing ``data_index``/``n_data``
  convention (1-based, ``matplotlib_backend``'s ``f"[{data_index}/{n_data}]"``);
* the cross-section inset resolves its coordinates by
  the tomography grid's rule (``resolve_line_geometry``) — horizontal when
  ``x_distance`` or ``z_distance`` is given (``x_distance`` estimated from arc
  length and elevation when absent), arc length ``distance`` only for a flat
  line, and the source in *that same* coordinate system.

``Go`` emits :attr:`picksAccepted`; ``cancel`` / ``×`` emit nothing at all,
which is what makes the "cancel issues no ``ApplyOverride``" acceptance
condition checkable — there is no signal for the controller to mishear.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.app.waveform_frame import WaveformFrame
from src.io.params import interp_extrap
from src.seisbricks.core.model.ids import LaneId
from src.seisbricks.ui.output.pick_overlay import (
    INTERP_PEN,
    PickOverlay,
    interpolate_picks,
)
from src.seisbricks.ui.output.wiggle_view import WiggleView


def auto_pick_times(frame: WaveformFrame) -> np.ndarray:
    """A starting pick per trace when nothing has been picked yet.

    Peak |amplitude| time — the same cheap stand-in
    ``synthetic_group_ops`` uses. This is a *seed for hand editing*, not a
    picking algorithm: the real automatic modes live in
    ``src/mixins/single/traveltime_tomography.py`` and run inside the
    analysis, whereas this dialog exists precisely for the cases where the
    user does not trust them.
    """
    values = np.asarray(frame.values, dtype=float)
    if values.size == 0 or frame.t_sec.size == 0:
        return np.full(values.shape[0], np.nan)
    return np.asarray(frame.t_sec, dtype=float)[np.argmax(np.abs(values), axis=1)]


class PickDialog(QDialog):
    """The manual picking popup (p.59-60)."""

    picksAccepted = Signal(str, object)
    """``(lane_id, pick_times)`` — emitted by ``Go`` only."""

    cancelled = Signal()
    """Emitted by ``cancel``/``×``. Carries no picks, on purpose."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        lane_id: LaneId | str,
        frame: WaveformFrame,
        pick_times: np.ndarray | None = None,
        data_index: int = 1,
        n_data: int = 1,
        source_x: float | None = None,
        sensor_x: np.ndarray | None = None,
        sensor_z: np.ndarray | None = None,
    ) -> None:
        super().__init__(parent)
        self.lane_id = str(lane_id)
        self.frame = frame
        self.data_index = int(data_index)
        self.n_data = int(n_data)
        self._accepted = False

        self.setWindowTitle(self.title_text)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.resize(900, 620)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self.title_label = QLabel(self.title_text, self)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet("font-weight: bold; font-size: 13px;")
        root.addWidget(self.title_label)

        self.view = WiggleView(self)
        self.view.set_frame(frame)
        root.addWidget(self.view, stretch=1)

        # 打った点から全 ch へ伸ばした初動走時線 (``Go`` が渡すのはこちら)。
        # ``PickOverlay`` より **下** に敷いて、打った点 (赤い破線 +
        # マーカー) が上に来るようにする。
        self._interp_line = pg.PlotDataItem(pen=INTERP_PEN, antialias=True)
        self._interp_line.setZValue(49)
        self.view.plot_item.addItem(self._interp_line)
        self._interpolated: np.ndarray | None = None

        self.overlay = PickOverlay(
            self.view.plot_item, editable=True, on_changed=self._on_picks_changed
        )
        seeded = auto_pick_times(frame) if pick_times is None else np.asarray(
            pick_times, dtype=float
        )
        self._offsets = np.asarray(frame.spacing_array, dtype=float).ravel()
        self.overlay.set_picks(frame.spacing_array, seeded)

        self.inset = _CrossSectionInset(
            self, sensor_x=sensor_x, sensor_z=sensor_z, source_x=source_x
        )
        root.addWidget(self.inset)

        self.hint_label = QLabel(
            "波形上をドラッグすると、その位置のトレースのピックを移動できます。"
            "右クリックでそのトレースをアンカーから外します。"
            "(橙の線 = 打った点から全 ch へ補間した、実際に解かれる初動)",
            self,
        )
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("color: #5a6472;")
        root.addWidget(self.hint_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QPushButton("cancel", self)
        self.go_button = QPushButton("Go", self)
        self.go_button.setDefault(True)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.go_button)
        root.addLayout(buttons)

        self.go_button.clicked.connect(self.accept_picks)
        self.cancel_button.clicked.connect(self.reject)

        # ``go_button`` が出来てから (``_update_go_enabled`` が触るため)。
        self._refresh_interpolation()

        scene = self.view.plot_widget.scene()
        scene.sigMouseClicked.connect(self._on_scene_clicked)
        self._proxy = pg.SignalProxy(
            scene.sigMouseMoved, rateLimit=60, slot=self._on_scene_moved
        )

    # -- labels ---------------------------------------------------------
    @property
    def title_text(self) -> str:
        """p.59 の見出し。``[i/n]`` は既存 group GUI と同じ 1 始まり表記."""
        return f"First arrival manual Picking on data [{self.data_index}/{self.n_data}]"

    # -- picks ----------------------------------------------------------
    @property
    def pick_times(self) -> np.ndarray:
        return self.overlay.pick_times

    def pick_indices(self) -> np.ndarray:
        fs = 1.0 / (self.frame.t_sec[1] - self.frame.t_sec[0]) if (
            self.frame.t_sec.size > 1
        ) else 1.0
        return self.overlay.to_indices(fs)

    @property
    def interpolated_picks(self) -> np.ndarray | None:
        """打った点から全 ch へ伸ばした初動走時 [s]。作れなければ ``None``。

        **``Go`` が渡すのはこの配列**である (:meth:`accept_picks`)。
        """
        return None if self._interpolated is None else self._interpolated.copy()

    def _refresh_interpolation(self) -> None:
        """補間をやり直し、プレビューの線を引き直す。

        規約は ``TomographyRecomputeDialog`` (``手動調整`` → ``変更を適用``)
        と同一 —— ``pick_overlay.interpolate_picks`` の 1 か所に寄せてある。
        右クリックの無効化は「そのトレースを**アンカーから外す**」の意味に
        なり、線はその ch を跨いで引き直される (既存 matplotlib GUI と同じ)。
        """
        self._interpolated = interpolate_picks(
            self._offsets, self.overlay.pick_times
        )
        if self._interpolated is None:
            self._interp_line.setData(x=[], y=[])
        else:
            self._interp_line.setData(x=self._offsets, y=self._interpolated)
        self._update_go_enabled()

    def _update_go_enabled(self) -> None:
        """アンカーが 2 点未満なら ``Go`` は押せない (線を決められない)."""
        self.go_button.setEnabled(self._interpolated is not None)

    def set_pick_at(self, index: int, time_sec: float | None) -> None:
        """Programmatic edit — the same path a drag takes (for tests)."""
        self.overlay.set_pick_at(index, time_sec)
        self._refresh_interpolation()

    def _on_picks_changed(self, _picks: np.ndarray) -> None:
        self.inset.set_marked_trace(self.overlay.dragging_index)
        self._refresh_interpolation()

    # -- Go / cancel ----------------------------------------------------
    def accept_picks(self) -> None:
        """``Go`` (p.60): hand the edited picks over, then close.

        The controller turns this into ``ApplyOverride`` and continues
        straight through to the Run (p.62-63) — the user does not press Run
        separately.
        """
        picks = self.interpolated_picks
        if picks is None:
            return
        self._accepted = True
        # 渡すのは **補間済みの全 ch 分**。打った点だけを渡すと、無効化した
        # ch が ``NaN`` のまま逆解析へ流れて ray から落ち、合成走時が観測と
        # 合わなくなる (``pick_overlay.interpolate_picks`` の docstring)。
        self.picksAccepted.emit(self.lane_id, picks)
        self.accept()

    def reject(self) -> None:  # noqa: D102 - QDialog API
        if not self._accepted:
            self.cancelled.emit()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        if not self._accepted:
            self.cancelled.emit()
        super().closeEvent(event)

    @property
    def was_accepted(self) -> bool:
        return self._accepted

    # -- mouse ----------------------------------------------------------
    def _scene_to_data(self, scene_pos) -> tuple[float, float] | None:
        view_box = self.view.view_box
        if not view_box.sceneBoundingRect().contains(scene_pos):
            return None
        point = view_box.mapSceneToView(scene_pos)
        return float(point.x()), float(point.y())

    def _on_scene_clicked(self, event) -> None:
        position = self._scene_to_data(event.scenePos())
        if position is None:
            return
        x, t = position
        if event.button() == Qt.MouseButton.RightButton:
            index = self.overlay.nearest_index(x)
            if index is not None:
                self.overlay.set_pick_at(index, None)  # invalid = NaN
            event.accept()
            return
        index = self.overlay.begin_drag_at(x)
        if index is not None:
            self.overlay.set_pick_at(index, t)
        self.overlay.end_drag()
        event.accept()

    def _on_scene_moved(self, args) -> None:
        """Live drag: only while a button is held (Qt gives us no press
        state in ``sigMouseMoved``, so the buttons are read directly)."""
        from PySide6.QtWidgets import QApplication

        if not (QApplication.mouseButtons() & Qt.MouseButton.LeftButton):
            return
        position = self._scene_to_data(args[0])
        if position is None:
            return
        x, t = position
        if self.overlay.dragging_index is None:
            self.overlay.begin_drag_at(x)
        self.overlay.drag_to(t)


class _CrossSectionInset(QWidget):
    """The survey-line cross-section strip (existing GUI's右上 inset).

    Coordinates come from the tomography grid's rule (``resolve_line_geometry``
    / ``geometry_bridge.line_coordinates``), applied by the caller: receivers
    and the source in one coordinate system. Purely informational — when
    the geometry cannot be resolved the widget hides itself rather than
    drawing an axis with no data, which is what the existing backend does.
    """

    HEIGHT = 110

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        sensor_x: np.ndarray | None = None,
        sensor_z: np.ndarray | None = None,
        source_x: float | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._plot_widget = pg.PlotWidget(background="w")
        self._plot_widget.setFixedHeight(self.HEIGHT)
        self._plot = self._plot_widget.getPlotItem()
        self._plot.setLabel("left", "標高 [m]")
        self._plot.setLabel("bottom", "測線位置 [m]")
        self._plot.setMenuEnabled(False)
        layout.addWidget(self._plot_widget)

        if sensor_x is None or len(sensor_x) == 0:
            self.setVisible(False)
            self._marker = None
            self._sensor_x = np.zeros(0)
            return

        self._sensor_x = np.asarray(sensor_x, dtype=float).ravel()
        z = (
            np.zeros_like(self._sensor_x)
            if sensor_z is None
            else np.asarray(sensor_z, dtype=float).ravel()
        )
        if z.shape != self._sensor_x.shape:  # 長さ不一致は平坦面へ退避
            z = np.zeros_like(self._sensor_x)

        self._plot.plot(
            self._sensor_x, z, pen=pg.mkPen((90, 110, 140), width=1.5)
        )
        self._plot.plot(
            self._sensor_x,
            z,
            pen=None,
            symbol="t1",
            symbolSize=6,
            symbolBrush=(60, 160, 220),
        )
        if source_x is not None:
            # K7-a: 受振器列外は端勾配で外挿する。matplotlib 版の inset
            # (_manual_pick_geometry_inset) と挙動をそろえる。
            source_z = interp_extrap(float(source_x), self._sensor_x, z)
            self._plot.plot(
                [float(source_x)],
                [source_z],
                pen=None,
                symbol="star",
                symbolSize=14,
                symbolBrush=(240, 190, 40),
            )
        self._marker = pg.InfiniteLine(
            angle=90, pen=pg.mkPen((214, 39, 40), width=2)
        )
        self._marker.setVisible(False)
        self._plot.addItem(self._marker)

    def set_marked_trace(self, index: int | None) -> None:
        """Show which receiver the pick being dragged belongs to."""
        if self._marker is None:
            return
        if index is None or not 0 <= index < self._sensor_x.size:
            self._marker.setVisible(False)
            return
        self._marker.setPos(float(self._sensor_x[index]))
        self._marker.setVisible(True)
