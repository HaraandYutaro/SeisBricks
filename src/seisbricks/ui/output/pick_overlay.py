"""Draggable first-break pick overlay (prompt6.md タスク4/タスク5, p.57).

One pyqtgraph item pair — a scatter of per-trace pick markers plus the red
dashed line joining them — that can be laid over *any* ``WiggleView``. Two
callers use it, which is why it is its own class rather than part of either:

* R14 (p.57): selecting a Stage draws the picks **inside each lane's
  ``WaveformWindow``** (prompt6.md タスク4 is explicit that the overlay does
  not go on the grid block), read-only;
* ``PickDialog`` (p.59-60): the same overlay with ``editable=True``, where
  dragging a marker moves that trace's pick.

Coordinates match ``WiggleView``: x is the trace's ``spacing_array``
position, y is time in seconds with the axis inverted. Invalid picks follow
``FirstBreakPickResult`` — ``NaN`` in seconds — and are simply not drawn,
so a trace with no pick shows a gap rather than a marker at t=0.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt

_PICK_PEN = pg.mkPen(color=(214, 39, 40), width=2, style=Qt.PenStyle.DashLine)
_PICK_BRUSH = pg.mkBrush(214, 39, 40, 200)
_PICK_BRUSH_EDIT = pg.mkBrush(255, 140, 0, 230)

INTERP_PEN = pg.mkPen(color=(255, 140, 0), width=1, style=Qt.PenStyle.SolidLine)
"""補間プレビュー (全 ch 分の初動走時線) の線。

打った点を結ぶ赤い破線 (:data:`_PICK_PEN`) と区別できるよう細い橙の実線に
する。**実際に解かれるのはこちらの線**である。
"""

MIN_ANCHOR_POINTS = 2
"""全 ch 分の初動走時線を引くのに要る最少アンカー数。

既存 matplotlib 手動ピッキング GUI の ``go`` の条件 (``n_points >= 2``、
``app/pick_edit.py::MIN_APPLY_POINTS`` と同じ) —— 1 点では線を一意に
決められない。
"""


def interpolate_picks(offsets: Any, pick_times: Any) -> np.ndarray | None:
    """有効ピックをアンカーとみなし、全 ch 分の初動走時線 [s] を作る。

    既存 matplotlib 手動ピッキング GUI が「少数のクリック点から全 ch の
    初動走時線 (赤線) を作る」のに使っているのと **同じ関数**
    (``src/plotters/manual_pick_plotter.py::piecewise_linear_extrapolate``)
    を通す —— 内側は区分線形、外側は端の傾きで外挿。

    これを通さないと、打った ch だけが有効なほぼ ``NaN`` の配列が逆解析へ
    流れる。無効ピックは ``valid_idx`` で落とされるので、96 ch のモデルを
    ray 数本で拘束することになり、合成走時が観測とまるで合わなくなる
    (実測: アンカー 4 点で ray 3/96、RMS 14.4 ms → 補間ありで ray 95/96、
    RMS 8.7 ms)。

    全 ch が有効なとき (ピックを数点ドラッグしただけの場合) は、評価点が
    アンカーそのものなので **恒等変換**になる —— 従来の挙動は変わらない。

    Returns
    -------
    ndarray or None
        ``offsets`` と同じ長さの初動走時 [s]。アンカーが
        :data:`MIN_ANCHOR_POINTS` 未満、一意な x が 2 点未満、長さ不一致
        なら ``None`` (線を一意に決められない)。
    """
    from src.plotters.manual_pick_plotter import piecewise_linear_extrapolate

    x = np.asarray(offsets, dtype=float).ravel()
    t = np.asarray(pick_times, dtype=float).ravel()
    if x.shape != t.shape or x.size == 0:
        return None
    valid = np.isfinite(t)
    if int(valid.sum()) < MIN_ANCHOR_POINTS:
        return None
    try:
        return np.asarray(
            piecewise_linear_extrapolate(x[valid], t[valid], x), dtype=float
        )
    except ValueError:
        # 一意な x が 2 点未満 (全アンカーが同じトレース位置) 等。
        return None


class PickOverlay:
    """Pick markers + connecting line on one ``pg.PlotItem``.

    Not a ``QGraphicsItem`` subclass: it owns *two* items (line and
    scatter) that must stay in step, and a plain object holding both is
    simpler than a composite item whose bounding rect has to be maintained
    by hand.
    """

    def __init__(
        self,
        plot_item: pg.PlotItem,
        *,
        editable: bool = False,
        on_changed: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.plot_item = plot_item
        self.editable = editable
        self.on_changed = on_changed

        self._x = np.zeros(0)
        self._t = np.zeros(0)

        self._line = pg.PlotDataItem(pen=_PICK_PEN, antialias=True)
        self._line.setZValue(50)
        self._scatter = pg.ScatterPlotItem(
            size=9,
            brush=_PICK_BRUSH_EDIT if editable else _PICK_BRUSH,
            pen=pg.mkPen(color=(90, 20, 20), width=1),
        )
        self._scatter.setZValue(51)
        plot_item.addItem(self._line)
        plot_item.addItem(self._scatter)

        self._dragging_index: int | None = None
        if editable:
            self._scatter.sigClicked.connect(self._on_point_clicked)

    # -- data -----------------------------------------------------------
    @property
    def pick_times(self) -> np.ndarray:
        """Current picks in seconds, NaN where invalid (invalid = NaN)."""
        return self._t.copy()

    def to_indices(self, fs: float) -> np.ndarray:
        """``FirstBreakPickResult.pick_indices``: sample number, invalid = -1."""
        with np.errstate(invalid="ignore"):
            indices = np.where(
                np.isfinite(self._t), np.round(self._t * float(fs)), -1
            )
        return indices.astype(int)

    def set_picks(self, x: Sequence[float], pick_times: Sequence[float]) -> None:
        self._x = np.asarray(x, dtype=float)
        self._t = np.asarray(pick_times, dtype=float)
        if self._t.shape[0] != self._x.shape[0]:
            raise ValueError(
                f"pick 長 {self._t.shape[0]} が trace 数 {self._x.shape[0]} と"
                "一致しません"
            )
        self._redraw()

    def set_pick_at(self, index: int, time_sec: float | None) -> None:
        """Move (or invalidate, with ``None``) one trace's pick."""
        if not 0 <= index < self._t.shape[0]:
            return
        self._t[index] = np.nan if time_sec is None else float(time_sec)
        self._redraw()
        if self.on_changed is not None:
            self.on_changed(self.pick_times)

    def nearest_index(self, x: float) -> int | None:
        """Trace nearest to scene x — how a click chooses what it edits."""
        if self._x.size == 0:
            return None
        return int(np.argmin(np.abs(self._x - float(x))))

    # -- visibility -----------------------------------------------------
    def set_visible(self, visible: bool) -> None:
        self._line.setVisible(visible)
        self._scatter.setVisible(visible)

    def remove(self) -> None:
        """Detach from the plot (Stage の選択解除でオーバーレイを外す)."""
        for item in (self._line, self._scatter):
            try:
                self.plot_item.removeItem(item)
            except Exception:  # noqa: BLE001 - already gone with the scene
                pass

    # -- drawing --------------------------------------------------------
    def _redraw(self) -> None:
        valid = np.isfinite(self._t)
        self._line.setData(x=self._x[valid], y=self._t[valid])
        self._scatter.setData(
            x=self._x[valid],
            y=self._t[valid],
            data=np.flatnonzero(valid),
        )

    # -- editing --------------------------------------------------------
    def _on_point_clicked(self, _scatter, points) -> None:
        if not points:
            return
        self._dragging_index = int(points[0].data())

    @property
    def dragging_index(self) -> int | None:
        return self._dragging_index

    def begin_drag_at(self, x: float) -> int | None:
        index = self.nearest_index(x)
        self._dragging_index = index
        return index

    def drag_to(self, time_sec: float) -> None:
        if self._dragging_index is None:
            return
        self.set_pick_at(self._dragging_index, time_sec)

    def end_drag(self) -> None:
        self._dragging_index = None
