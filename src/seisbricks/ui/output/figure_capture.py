"""画面の pyqtgraph から保存用データ (``FigureSpec``) を取り込む (plan52 / prompt52_2, T2)。

保存図は画面をそのまま写さず、``app/figure_export`` が matplotlib で描き直す。
ここはその材料を **読むだけ** で集める層である (画面のアイテム・範囲・ラベルは変えない)。

* 波形と画像は、画面の (縦の画素数に合わせて間引いた) 曲線ではなく ``frame`` の
  全サンプルから ``WiggleSpec`` / ``ImageSpec`` を作る。
* 重ね描きは ``plot_item.items`` を順に見て、種類ごとに変換する (規則は plan52 D-8)。
* 軸ラベルは **加工しない**。英語化は ``figure_export.saved_label`` が描画時に行う。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt

from src.seisbricks.app.figure_export import (
    AxesSpec,
    AxLineSpec,
    FigureSpec,
    FillSpec,
    ImageSpec,
    LineSpec,
    ScatterSpec,
    WiggleSpec,
)
from src.seisbricks.app.plot_settings import PlotSettings
from src.seisbricks.ui.output.image_view import ImageFrameView
from src.seisbricks.ui.output.wiggle_view import WiggleView

_LOG = logging.getLogger(__name__)

_TRANSPARENT = (0.0, 0.0, 0.0, 0.0)
_LINESTYLES = {
    Qt.PenStyle.SolidLine: "-",
    Qt.PenStyle.DashLine: "--",
    Qt.PenStyle.DotLine: ":",
    Qt.PenStyle.DashDotLine: "-.",
}
_SYMBOLS = {
    "o": "o",
    "s": "s",
    "t": "v",
    "t1": "^",
    "t2": ">",
    "t3": "<",
    "d": "D",
    "+": "+",
    "x": "x",
    "star": "*",
    "p": "p",
    "h": "h",
}
_Z_BASE = 3.0  # 画像 1、波形 2、重ね描きは 3 から
_Z_STEP = 0.01


@dataclass(frozen=True)
class CaptureSource:
    plot_item: pg.PlotItem  # 軸ラベル・範囲・重ね描きの出どころ
    base: WiggleView | ImageFrameView | None = None  # 元データから描き直す土台。None は重ね描きだけ
    settings: PlotSettings | None = None  # 目盛間隔 (x/y の major・minor) だけを使う
    view_range: tuple[tuple[float, float], tuple[float, float]] | None = None  # None = いまの範囲


# --------------------------------------------------------------------------
# 色・ペン
# --------------------------------------------------------------------------


def _rgba(color) -> tuple[float, float, float, float]:
    r, g, b, a = color.getRgbF()
    return (float(r), float(g), float(b), float(a))


def _pen_of(spec) -> "pg.QtGui.QPen":
    return pg.mkPen(spec)


def _pen_visible(pen) -> bool:
    return pen.style() != Qt.PenStyle.NoPen and pen.color().alphaF() > 0.0


def _pen_width_px(pen) -> float:
    return max(1.0, float(pen.widthF()))


def _brush_color(brush):
    """塗りの色。塗り無し (``NoBrush``) は透明。"""
    if brush.style() == Qt.BrushStyle.NoBrush:
        return _TRANSPARENT
    return _rgba(brush.color())


def _symbol(value) -> str:
    return _SYMBOLS.get(value, "o") if isinstance(value, str) else "o"


def _arrays(x, y) -> tuple[np.ndarray, np.ndarray] | None:
    if x is None or y is None:
        return None
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0 or x.shape != y.shape:
        return None
    return x, y


def _closed_polygon(x1, y1, x2, y2) -> tuple[np.ndarray, np.ndarray] | None:
    """曲線 1 と曲線 2 (逆順) をつないだ閉じた多角形。NaN を含む点は捨てる。"""
    x = np.concatenate([np.asarray(x1, float), np.asarray(x2, float)[::-1]])
    y = np.concatenate([np.asarray(y1, float), np.asarray(y2, float)[::-1]])
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    return x[ok], y[ok]


# --------------------------------------------------------------------------
# 重ね描きの変換
# --------------------------------------------------------------------------


class _Converter:
    def __init__(self, x_log: bool, y_log: bool) -> None:
        self.x_log = x_log
        self.y_log = y_log

    def restore(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """log 軸のとき、log10 の座標を元の値に戻す (``setLogMode`` を持たないアイテム用)。"""
        return (10.0**x if self.x_log else x, 10.0**y if self.y_log else y)

    def _curve_xy(self, item) -> tuple[np.ndarray, np.ndarray] | None:
        if isinstance(item, pg.PlotDataItem):
            return _arrays(item.xData, item.yData)  # log でも元の値
        got = _arrays(*item.getData())
        return None if got is None else self.restore(*got)

    def plot_data_item(self, item: pg.PlotDataItem) -> list:
        xy = _arrays(item.xData, item.yData)
        if xy is None:
            return []
        x, y = xy
        pen = _pen_of(item.opts.get("pen"))
        has_line = _pen_visible(pen)
        symbol = item.opts.get("symbol")
        out: list = []
        if has_line or symbol is not None:
            marker = None
            msize = 0.0
            face = edge = None
            edgew = 1.0
            if symbol is not None:
                marker = _symbol(symbol)
                msize = float(item.opts.get("symbolSize") or 10)
                brush = pg.mkBrush(item.opts.get("symbolBrush"))
                spen = pg.mkPen(item.opts.get("symbolPen"))
                face = _brush_color(brush)
                edge = _rgba(spen.color()) if _pen_visible(spen) else face
                edgew = _pen_width_px(spen) if _pen_visible(spen) else 0.5
            out.append(
                LineSpec(
                    x,
                    y,
                    color=_rgba(pen.color()) if has_line else (0.0, 0.0, 0.0, 1.0),
                    linewidth_px=_pen_width_px(pen) if has_line else 1.0,
                    linestyle=_LINESTYLES.get(pen.style(), "-") if has_line else "",
                    marker=marker,
                    markersize_px=msize,
                    marker_facecolor=face,
                    marker_edgecolor=edge,
                    marker_edgewidth_px=edgew,
                )
            )
        out.extend(self._fill_to_level(item, x, y, item.opts.get("fillLevel"),
                                       item.opts.get("fillBrush")))
        return out

    def _fill_to_level(self, item, x, y, level, brush) -> list:
        if level is None or brush is None:
            return []
        color = _brush_color(pg.mkBrush(brush))
        if color[3] <= 0.0:
            return []
        poly = _closed_polygon(x, y, x, np.full_like(y, float(level)))
        return [] if poly is None else [FillSpec(poly[0], poly[1], color=color)]

    def plot_curve_item(self, item: pg.PlotCurveItem) -> list:
        xy = self._curve_xy(item)
        if xy is None:
            return []
        x, y = xy
        pen = _pen_of(item.opts.get("pen"))
        out: list = []
        if _pen_visible(pen):
            out.append(
                LineSpec(
                    x,
                    y,
                    color=_rgba(pen.color()),
                    linewidth_px=_pen_width_px(pen),
                    linestyle=_LINESTYLES.get(pen.style(), "-"),
                )
            )
        level = item.opts.get("fillLevel")
        if level is not None and item.opts.get("brush") is not None:
            if self.y_log:
                level = 10.0 ** float(level)
            out.extend(self._fill_to_level(item, x, y, level, item.opts.get("brush")))
        return out

    def scatter_plot_item(self, item: pg.ScatterPlotItem) -> list:
        xy = _arrays(*item.getData())
        if xy is None:
            return []
        x, y = self.restore(*xy)
        brush = pg.mkBrush(item.opts.get("brush"))
        pen = pg.mkPen(item.opts.get("pen"))
        face = _brush_color(brush)
        edge = _rgba(pen.color()) if _pen_visible(pen) else face
        size = item.opts.get("size")
        return [
            ScatterSpec(
                x,
                y,
                marker=_symbol(item.opts.get("symbol")),
                size_px=float(size) if isinstance(size, (int, float)) else 10.0,
                facecolor=face,
                edgecolor=edge,
                edgewidth_px=_pen_width_px(pen) if _pen_visible(pen) else 0.5,
            )
        ]

    def fill_between_item(self, item: pg.FillBetweenItem) -> list:
        color = _rgba(item.brush().color())
        if color[3] <= 0.0:
            return []
        c1, c2 = item.curves
        a, b = self._curve_xy(c1), self._curve_xy(c2)
        if a is None or b is None:
            return []
        poly = _closed_polygon(a[0], a[1], b[0], b[1])
        return [] if poly is None else [FillSpec(poly[0], poly[1], color=color)]

    def infinite_line(self, item: pg.InfiniteLine) -> list:
        angle = float(item.angle) % 180.0
        if angle == 90.0:
            orientation, value = "v", float(item.value())
            value = 10.0**value if self.x_log else value
        elif angle == 0.0:
            orientation, value = "h", float(item.value())
            value = 10.0**value if self.y_log else value
        else:
            return []
        pen = _pen_of(item.pen)
        if not _pen_visible(pen):
            return []
        return [
            AxLineSpec(
                orientation,
                value,
                color=_rgba(pen.color()),
                linewidth_px=_pen_width_px(pen),
                linestyle=_LINESTYLES.get(pen.style(), "-"),
            )
        ]

    def convert(self, item) -> list:
        # FillBetweenItem は QGraphicsPathItem なので、曲線系より先に見る
        if isinstance(item, pg.FillBetweenItem):
            return self.fill_between_item(item)
        if isinstance(item, pg.PlotDataItem):
            return self.plot_data_item(item)
        if isinstance(item, pg.PlotCurveItem):
            return self.plot_curve_item(item)
        if isinstance(item, pg.ScatterPlotItem):
            return self.scatter_plot_item(item)
        if isinstance(item, pg.InfiniteLine):
            return self.infinite_line(item)
        _LOG.debug("figure_capture: 写さないアイテム %s", type(item).__name__)
        return []


# --------------------------------------------------------------------------
# 軸・土台・凡例
# --------------------------------------------------------------------------


def _axes_spec(source: CaptureSource) -> tuple[AxesSpec, bool, bool, float | None]:
    plot = source.plot_item
    vb = plot.vb
    bottom, left = plot.getAxis("bottom"), plot.getAxis("left")
    x_log, y_log = bool(bottom.logMode), bool(left.logMode)
    if source.view_range is not None:
        (x0, x1), (y0, y1) = source.view_range
    else:
        (x0, x1), (y0, y1) = vb.viewRange()
    if x_log:
        x0, x1 = 10.0**x0, 10.0**x1
    if y_log:
        y0, y1 = 10.0**y0, 10.0**y1
    x_range = (float(min(x0, x1)), float(max(x0, x1)))
    y_range = (float(min(y0, y1)), float(max(y0, y1)))

    def tick(axis_key: str, which: str, log: bool):
        s = source.settings
        if s is None or log:
            return None
        axis = s.axis(axis_key)
        if axis.scale != "linear":
            return None
        return getattr(axis, which)

    state = vb.state
    width, height = vb.width(), vb.height()
    aspect = float(height / width) if width > 0 and height > 0 else None
    axes = AxesSpec(
        x_label=str(bottom.labelText or ""),
        y_label=str(left.labelText or ""),
        x_range=x_range,
        y_range=y_range,
        x_log=x_log,
        y_log=y_log,
        x_inverted=bool(state.get("xInverted", False)),
        y_inverted=bool(state.get("yInverted", False)),
        x_major=tick("x", "major", x_log),
        x_minor=tick("x", "minor", x_log),
        y_major=tick("y", "major", y_log),
        y_minor=tick("y", "minor", y_log),
    )
    return axes, x_log, y_log, aspect


def _base_specs(base) -> tuple[WiggleSpec | None, ImageSpec | None]:
    frame = getattr(base, "frame", None)
    if frame is None:
        return None, None
    if isinstance(base, WiggleView):
        return (
            WiggleSpec(
                values=np.asarray(frame.values, dtype=float),
                t_sec=np.asarray(frame.t_sec, dtype=float),
                spacing_array=np.asarray(frame.spacing_array, dtype=float),
                interval=float(frame.interval),
                spacing=float(base.spacing),
                fill=bool(base.fill),
                source=None if frame.source is None else float(frame.source),
            ),
            None,
        )
    if isinstance(base, ImageFrameView):
        vmin, vmax = base.levels
        return None, ImageSpec(
            values=np.asarray(frame.values, dtype=float),
            x=np.asarray(frame.x, dtype=float),
            y=np.asarray(frame.y, dtype=float),
            cmap=base.cmap,
            vmin=float(vmin),
            vmax=float(vmax),
            colorbar_label=base.colorbar_label,
            y_edges=frame.y_edges,
        )
    return None, None


def _legends(plot: pg.PlotItem) -> list[pg.LegendItem]:
    found: list[pg.LegendItem] = []
    legend = getattr(plot, "legend", None)
    if isinstance(legend, pg.LegendItem):
        found.append(legend)
    for child in plot.vb.childItems():
        if isinstance(child, pg.LegendItem) and child not in found:
            found.append(child)
    return [lg for lg in found if lg.isVisible()]


def capture(source: CaptureSource) -> FigureSpec:
    """画面の ``source`` から保存用データを作る (読むだけ。画面は変えない)。"""
    plot = source.plot_item
    axes, x_log, y_log, aspect = _axes_spec(source)
    wiggle, image = _base_specs(source.base)

    skip = {id(i) for i in source.base.export_skip_items()} if source.base is not None else set()
    conv = _Converter(x_log, y_log)
    # zValue の昇順 (同値は plot_item.items の順)。sorted は安定
    ordered = sorted(plot.items, key=lambda it: it.zValue() if hasattr(it, "zValue") else 0.0)
    items: list = []
    primary: dict[int, int] = {}  # アイテム → items 内の添字 (凡例のラベルを付ける先)
    for item in ordered:
        if id(item) in skip or isinstance(item, pg.TextItem):
            continue
        if hasattr(item, "isVisible") and not item.isVisible():
            continue
        specs = conv.convert(item)
        if not specs:
            continue
        for spec in specs:
            z = _Z_BASE + _Z_STEP * len(items)
            items.append(replace(spec, zorder=z))
        primary[id(item)] = len(items) - len(specs)

    # 凡例に載っているアイテムだけ、表示名をラベルにする (name() は使わない)
    for legend in _legends(plot):
        for sample, label in legend.items:
            idx = primary.get(id(getattr(sample, "item", None)))
            if idx is None or not hasattr(items[idx], "label"):
                continue
            items[idx] = replace(items[idx], label=str(label.text))

    return FigureSpec(
        axes=axes,
        wiggle=wiggle,
        image=image,
        items=tuple(items),
        view_aspect=aspect,
    )
