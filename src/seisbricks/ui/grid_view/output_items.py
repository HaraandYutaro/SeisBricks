"""Output-row QGraphicsItems (prompt8.md タスク3, UImodify_v1.pdf p.3).

Three drawables under the last row band: a black rule across the grid, an
``output`` caption in the left gutter, and one thumbnail per data column
showing that column's chain output — the result after *every* row has been
applied, which is exactly what ``ExecutionRun.results[lane_id]`` already
holds.

Why hand-rolled ``QPainter`` drawing rather than pyqtgraph: 30 columns
would mean 30 ``PlotWidget``s. Each one is a full widget with its own
ViewBox, mouse handling and (on some platforms) its own paint device —
built or recycled on every recompute, inside a ``QGraphicsScene`` that is
itself rebuilt whenever the Document changes. A thumbnail needs none of
that; it needs a polyline on a ``QPixmap``.

The pixmap is baked once per (lane, frame, size) through
``app/output_preview.py``'s :class:`ThumbnailCache` and blitted by
``paint()``. Rasterizing inside ``paint()`` would redraw ~64 polylines per
column on every scroll and hover; caching *inside* the item would be worse
than useless, since ``GridStackView.rebuild()`` throws every item away on
each Document change.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QGraphicsRectItem,
    QStyleOptionGraphicsItem,
    QWidget,
)

from src.seisbricks.app.line_frame import LineFrame
from src.seisbricks.app.output_preview import PreviewState
from src.seisbricks.app.section_frame import SectionFrame
from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.core.model.ids import LaneId
from src.seisbricks.ui.grid_view.items import GridItem, draw_warning_icon
from src.seisbricks.ui.grid_view.layout import Rect
from src.seisbricks.ui.output.image_view import render_image
from src.seisbricks.ui.output.wiggle_view import _decimate_for_fill

_RULE_COLOR = QColor(0, 0, 0)
_CAPTION_COLOR = QColor(32, 36, 44)
_THUMB_BACKGROUND = QColor(255, 255, 255)
_THUMB_TRACE = QColor(20, 20, 20)
_LOAD_COLOR = QColor(21, 96, 130)
"""p.3 の ``[load]`` アイコンの実測色 (#156082)。"""

STALE_OPACITY = 0.45
"""Same dimming ``WiggleView`` uses for a stale plot (prompt5)."""

MAX_THUMBNAIL_TRACES = 64
"""Above this, traces are subsampled: 168px cannot show more."""

POINTS_PER_PIXEL = 2.0
"""Sample budget per pixel of thumbnail width (prompt8.md タスク3)."""

THUMBNAIL_SPACING = 0.8
"""``WiggleView.spacing``: trace amplitude as a fraction of the pitch."""

LOAD_ICON_RATIO = 0.62
"""Icon diameter as a fraction of the cell height (p.3 は約 0.7)."""


class OutputRuleItem(QGraphicsRectItem):
    """The black horizontal rule separating the rows from the output row."""

    def __init__(self, rect: Rect) -> None:
        super().__init__(QRectF(*rect))
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setBrush(QBrush(_RULE_COLOR))
        self.setZValue(-5)


class OutputCaptionItem(QGraphicsRectItem):
    """``output`` in the left gutter.

    Drawn the way ``RowGuide`` draws ``row N`` — same gutter box, same
    right alignment — so the two captions line up in the same column
    (prompt8.md「``RowGuide`` の字面に揃える」).
    """

    def __init__(self, rect: Rect, *, text: str = "output") -> None:
        super().__init__(QRectF(*rect))
        self.text = text
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self.setZValue(-5)

    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        painter.setPen(QPen(_CAPTION_COLOR))
        painter.drawText(
            self.rect().adjusted(6, 0, -10, 0),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
            self.text,
        )


class OutputPreviewItem(GridItem):
    """One data column's chain-output thumbnail.

    Frameless on purpose (p.3: 枠なしの素の波形絵) and never part of the
    selection — a click opens the waveform window instead, which is why
    ``GridStackView`` gives it its own click handler rather than the shared
    ``_on_item_clicked``.
    """

    def __init__(self, rect: Rect, *, lane_id: LaneId) -> None:
        super().__init__(rect)
        self.lane_id = lane_id
        self.state: PreviewState = "loading"
        self.pixmap: QPixmap | None = None
        self.setPen(QPen(Qt.PenStyle.NoPen))
        self.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._apply_tooltip()

    # -- state ---------------------------------------------------------
    def set_preview(self, state: PreviewState, pixmap: QPixmap | None) -> None:
        """Swap in a new raster/state without rebuilding the scene.

        stale-while-revalidate: a ``None`` pixmap never clears one that is
        already here. A failed recompute leaves the last good picture on
        screen, dimmed, instead of dropping back to ``[load]``.

        **``"invalid"`` はその規則の唯一の例外**で、古い絵を捨てて ⚠ を
        出す (UImodify_v6.pdf p.1)。stale-while-revalidate が古い絵を
        残すのは「もう一度計算すれば直るかもしれない、それまでの最良の
        答え」だからである。有効な軸が 1 本も無いことは**再計算では
        直らない** —— 直すにはデータかブロックの対象軸を変えるしかない。
        そこに前の絵を残すと、いま画面にある波形がいまの設定の答えだと
        読めてしまう。
        """
        if state == "invalid":
            self.pixmap = None
        elif pixmap is not None:
            self.pixmap = pixmap
        if self.pixmap is None and state != "invalid":
            state = "loading"
        self.state = state
        self._apply_tooltip()
        self.update()

    @property
    def has_pixmap(self) -> bool:
        return self.pixmap is not None

    def _apply_tooltip(self) -> None:
        if self.state == "loading":
            self.setToolTip("計算中…")
        elif self.state == "stale":
            self.setToolTip("再計算中… (前回の波形を表示しています)")
        elif self.state == "invalid":
            self.setToolTip("有効な軸がありません (x/y/z/ax1/ax2 のいずれも読めません)")
        else:
            self.setToolTip("クリックで波形を表示します")

    # -- drawing -------------------------------------------------------
    def paint(  # noqa: N802 - Qt API
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        rect = self.rect()
        if self.state == "invalid":
            # ⚠: 描ける軸が無い (v6 p.1)。⟳ とは違い、待っても変わらない。
            draw_warning_icon(painter, rect)
            return
        if self.state == "loading" or self.pixmap is None:
            _draw_load_icon(painter, rect)
            return
        painter.save()
        if self.state == "stale":
            painter.setOpacity(STALE_OPACITY)
        painter.drawPixmap(rect, self.pixmap, QRectF(self.pixmap.rect()))
        painter.restore()


def _draw_load_icon(painter: QPainter, rect: QRectF) -> None:
    """The ``[load]`` glyph: a thick open arc with an arrow head (p.3).

    Static, never animated: a spinner would repaint the whole
    ``QGraphicsView`` on a timer for as long as anything is computing, and
    would make offscreen rendering tests depend on when they looked.
    """
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    diameter = min(rect.width(), rect.height()) * LOAD_ICON_RATIO
    box = QRectF(0, 0, diameter, diameter)
    box.moveCenter(rect.center())

    thickness = max(diameter * 0.18, 2.0)
    pen = QPen(_LOAD_COLOR)
    pen.setWidthF(thickness)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    painter.setPen(pen)
    painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
    # 開いた円弧: 上部右寄りに切れ目を作り、そこへ矢頭を置く。
    inset = box.adjusted(thickness / 2, thickness / 2, -thickness / 2, -thickness / 2)
    painter.drawArc(inset, int(105 * 16), int(300 * 16))

    # 矢頭: 円弧の終端 (角度 45°) に、外向きの三角形を載せる。
    radius = inset.width() / 2
    center = inset.center()
    angle = np.deg2rad(45.0)
    tip = QPointF(
        center.x() + radius * np.cos(angle), center.y() - radius * np.sin(angle)
    )
    size = thickness * 1.9
    head = QPolygonF(
        [
            QPointF(tip.x() + size * 0.9, tip.y() - size * 0.2),
            QPointF(tip.x() - size * 0.5, tip.y() - size * 0.9),
            QPointF(tip.x() - size * 0.2, tip.y() + size * 0.8),
        ]
    )
    painter.setPen(QPen(Qt.PenStyle.NoPen))
    painter.setBrush(QBrush(_LOAD_COLOR))
    painter.drawPolygon(head)
    painter.restore()


def render_thumbnail(frame: WaveformFrame, size: tuple[int, int]) -> QPixmap:
    """Rasterize ``frame`` as a bare wiggle picture at ``size`` pixels.

    No axes labels, no legend, no title — p.3's thumbnails have none, and
    at 168×76 there is no room for them anyway. Both dimensions of the data
    are decimated first: traces down to ``MAX_THUMBNAIL_TRACES`` by taking
    an even subset, samples down to ``POINTS_PER_PIXEL`` per pixel by
    ``wiggle_view._decimate_for_fill``'s peak decimation (peak rather than
    stride so a narrow lobe cannot alias away entirely).
    """
    width, height = max(int(size[0]), 1), max(int(size[1]), 1)
    pixmap = QPixmap(width, height)
    pixmap.fill(_THUMB_BACKGROUND)

    raw = frame.values
    t_sec = np.asarray(frame.t_sec, dtype=float)
    spacing_array = np.asarray(frame.spacing_array, dtype=float)
    if raw.ndim != 2 or raw.size == 0 or t_sec.size < 2:
        return pixmap

    # 間引いてから float 化する —— 96ch × 16k の float64 を作らないための 1 か所。
    #   _subsample_traces は dtype を変えないので、npz 由来の int32 のまま間引ける。
    raw, spacing_array = _subsample_traces(raw, spacing_array)
    values = np.asarray(raw, dtype=float)

    # 振幅スケーリングは WiggleView._redraw と同一。同じ絵の縮小版に見せる。
    max_amplitude = float(np.abs(values).max())
    if max_amplitude == 0.0:
        max_amplitude = 1.0
    space = THUMBNAIL_SPACING * max_amplitude
    ratio = frame.interval / space if space else 1.0
    x = values * ratio + spacing_array[:, None]

    max_points = max(int(width * POINTS_PER_PIXEL), 2)
    xs, ts, _offsets = _decimate_for_fill(x, t_sec, spacing_array, max_points)

    merge = frame.interval / THUMBNAIL_SPACING if THUMBNAIL_SPACING else frame.interval
    x_min = float(spacing_array.min()) - merge
    x_max = float(spacing_array.max()) + merge
    if x_max <= x_min:
        x_min, x_max = x_min - 1.0, x_min + 1.0
    t_min, t_max = float(ts[0]), float(ts[-1])
    if t_max <= t_min:
        t_max = t_min + 1.0

    px = (xs - x_min) / (x_max - x_min) * width
    py = (ts - t_min) / (t_max - t_min) * height  # 時間は下向き

    # Python の lineTo ループ(1 枚あたり約 21,500 回)を 1 回の C 呼び出しに置き換える。
    #   connect の各行末を 0 にして、トレースごとにサブパスを切る
    #   (wiggle_view._build_fill_path と同じ流儀)。
    connect = np.ones(px.shape, dtype=np.uint8)
    connect[:, -1] = 0
    path = pg.arrayToQPath(
        np.ascontiguousarray(px, dtype=np.float64).reshape(-1),
        np.ascontiguousarray(
            np.broadcast_to(py, px.shape), dtype=np.float64
        ).reshape(-1),
        connect=connect.reshape(-1),
    )

    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(_THUMB_TRACE)
        pen.setWidthF(0.7)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        painter.drawPath(path)
    finally:
        painter.end()
    return pixmap


def _subsample_traces(
    values: np.ndarray, spacing_array: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Keep at most ``MAX_THUMBNAIL_TRACES`` evenly spread traces."""
    n_traces = values.shape[0]
    if n_traces <= MAX_THUMBNAIL_TRACES:
        return values, spacing_array
    keep = np.linspace(0, n_traces - 1, MAX_THUMBNAIL_TRACES).astype(int)
    return values[keep], spacing_array[keep]


def render_section_thumbnail(frame: SectionFrame, size: tuple[int, int]) -> QPixmap:
    """``frame`` を ``size`` ピクセルの断面サムネイルにする (prompt21 タスク3)。

    ``render_thumbnail`` と同じ流儀 —— ``QPainter``/``QImage`` で直に描き、
    matplotlib は通さない (確認事項(2))。軸も目盛りもカラーバーも無いのは
    ``render_thumbnail`` と同じ理由で、v5 p.2 のプレビューにそれらの余地が
    無く、拡大窓 (``ImageFrameWindow``) が軸付きの絵を持っているから。

    背景を先に白で塗るのは ``NaN`` が**透明**だからで、塗らないと欠測セルに
    その下のグリッド線が透けて出る。
    """
    width, height = max(int(size[0]), 1), max(int(size[1]), 1)
    pixmap = QPixmap(width, height)
    pixmap.fill(_THUMB_BACKGROUND)

    image = render_image(frame, (width, height))
    painter = QPainter(pixmap)
    try:
        painter.drawImage(0, 0, image)
    finally:
        painter.end()
    return pixmap


_LINE_COLOR = QColor(31, 119, 180)
"""``BackscatterWindow.CURVE_COLOR`` と同じ青 —— 拡大窓と同じ絵の縮小版に見せる。"""

_LINE_AXIS_COLOR = QColor(160, 166, 176)
_LINE_MARGIN = 6.0


def render_line_thumbnail(frame: LineFrame, size: tuple[int, int]) -> QPixmap:
    """``frame`` を ``size`` ピクセルの折れ線サムネイルにする。

    ``render_section_thumbnail`` と同じ流儀で目盛りもラベルも無い (拡大窓が
    軸付きの絵を持っている)。左と下に細い軸線だけ引き、点が少なくても
    形が読めるよう小さなマーカーを打つ。
    """
    width, height = max(int(size[0]), 1), max(int(size[1]), 1)
    pixmap = QPixmap(width, height)
    pixmap.fill(_THUMB_BACKGROUND)

    xs = np.asarray(frame.x, dtype=float)
    ys = np.asarray(frame.y, dtype=float)
    if xs.size == 0 or xs.size != ys.size:
        return pixmap

    x_min, x_max = frame.x_range
    y_min, y_max = frame.y_range
    if x_max <= x_min:
        x_min, x_max = x_min - 1.0, x_min + 1.0
    if y_max <= y_min:
        y_min, y_max = y_min - 1.0, y_min + 1.0

    left = top = _LINE_MARGIN
    plot_w = max(width - 2 * _LINE_MARGIN, 1.0)
    plot_h = max(height - 2 * _LINE_MARGIN, 1.0)
    px = left + (xs - x_min) / (x_max - x_min) * plot_w
    py = top + (1.0 - (ys - y_min) / (y_max - y_min)) * plot_h  # 振幅は上向き

    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        axis_pen = QPen(_LINE_AXIS_COLOR)
        axis_pen.setWidthF(1.0)
        painter.setPen(axis_pen)
        painter.drawLine(
            QPointF(left, top), QPointF(left, top + plot_h)
        )
        painter.drawLine(
            QPointF(left, top + plot_h), QPointF(left + plot_w, top + plot_h)
        )

        pen = QPen(_LINE_COLOR)
        pen.setWidthF(1.4)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        points = [QPointF(float(x), float(y)) for x, y in zip(px, py)]
        if len(points) >= 2:
            painter.drawPolyline(QPolygonF(points))
        painter.setBrush(QBrush(_LINE_COLOR))
        radius = 1.6
        for point in points:
            painter.drawEllipse(point, radius, radius)
    finally:
        painter.end()
    return pixmap
