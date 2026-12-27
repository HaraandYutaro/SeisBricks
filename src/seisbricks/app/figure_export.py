"""保存図の様式・フォント・英語ラベル・描画・保存 (plan52 / prompt52_1, T1)。

画面の pyqtgraph をそのまま書き出す代わりに、画面から取り込んだ
:class:`FigureSpec` を matplotlib で描き直して、論文の図の寸法
(幅 110 mm、PNG 600 dpi、8 pt、``pdf.fonttype 42``) で保存する。

* ここは **PySide6 / pyqtgraph を import しない** (``app/`` の約束)。画面から
  :class:`FigureSpec` を作る側は ``ui/output/figure_capture.py`` (prompt52_2)。
* グローバルな ``matplotlib.rcParams`` は書き換えない。設定は
  :func:`save_figure` が ``rc_context`` の中でだけ行う (``fonts.py`` と
  ``matplotlib_backend.py`` が import 時にグローバルを書き換えるので、
  保存図の設定をそこへ漏らさず、そこからも受けない)。
* ``matplotlib.pyplot`` は使わない (``Figure`` を直接作る)。
* 軸ラベルと凡例は :func:`saved_label` を通す。アプリ既定の文字列だけ英語になり、
  それ以外 (利用者が入れたラベルなど) は訳さずそのまま出す。
"""

from __future__ import annotations

import functools
import glob
import logging
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib
import matplotlib.backends.backend_agg  # noqa: F401  (配布版が取りこぼさないよう静的に import)
import matplotlib.backends.backend_pdf  # noqa: F401
import matplotlib.backends.backend_svg  # noqa: F401
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, NullLocator

from src.seisbricks.app.section_frame import regular_grid

# --------------------------------------------------------------------------
# D-1 定数
# --------------------------------------------------------------------------

FIGURE_WIDTH_MM = 110.0
FIGURE_HEIGHT_MM_DEFAULT = 80.0  # 画面の縦横比が取れないとき
FIGURE_HEIGHT_MM_RANGE = (55.0, 150.0)  # 画面の縦横比から決めた高さの下限・上限
RASTER_DPI = 600
FONT_SIZE_PT = 8.0
AXES_LINEWIDTH_PT = 0.6
LINEWIDTH_PER_PX = 0.6  # 画面のペン幅 (px) → 保存図の線幅 (pt)
LINEWIDTH_RANGE_PT = (0.6, 1.5)
MARKERSIZE_PER_PX = 0.45  # 画面のマーカー径 (px) → 保存図の markersize (pt)
MARKERSIZE_RANGE_PT = (2.0, 7.0)
WIGGLE_LINEWIDTH_PT = 0.4  # 波形トレースだけは細く (密なので)
SOURCE_LINEWIDTH_PT = 0.6
MAIN_FORMATS = ("png", "svg")  # 主形式。pdf は「PDF でも出力」の追加分

_MM_PER_INCH = 25.4

# --------------------------------------------------------------------------
# D-2 フォント
# --------------------------------------------------------------------------

ARIAL_FILENAMES = (
    "arial.ttf",
    "arialbd.ttf",
    "ariali.ttf",
    "arialbi.ttf",
    "Arial.ttf",
    "Arial Bold.ttf",
    "Arial Italic.ttf",
    "Arial Bold Italic.ttf",
)
# glob 可。存在しないものは黙って飛ばす (UI から呼ばれるので)。
FONT_SEARCH_DIRS = (
    "/mnt/c/Windows/Fonts",
    "/mnt/c/Users/*/AppData/Local/Microsoft/Windows/Fonts",
    os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"),
    "/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "~/Library/Fonts",
    "~/.local/share/fonts",
    "~/.fonts",
    "/usr/share/fonts/truetype/msttcorefonts",
)
HELVETICA_FAMILIES = (
    "Helvetica",
    "Helvetica Neue",
    "Liberation Sans",
    "Nimbus Sans",
    "Nimbus Sans L",
    "Arimo",
    "TeX Gyre Heros",
    "FreeSans",
)
TIMES_FAMILIES = (
    "Times New Roman",
    "Times",
    "Liberation Serif",
    "Nimbus Roman",
    "Nimbus Roman No9 L",
    "Tinos",
    "TeX Gyre Termes",
    "FreeSerif",
)
DEFAULT_FAMILY = "DejaVu Sans"
# 優先順 (ユーザー指定: MS 明朝 → MS ゴシック)。fonts.py の Meiryo 優先は持ち込まない。
JAPANESE_FONT_FILES = (("MS Mincho", "msmincho.ttc"), ("MS Gothic", "msgothic.ttc"))


@dataclass(frozen=True)
class FontChoice:
    family: str  # 欧文の family 名
    rank: Literal["arial", "helvetica", "times", "default"]
    path: str  # findfont が解決したファイル
    japanese: tuple[str, ...]  # 使える日本語 family (MS 明朝, MS ゴシックの順。無ければ空)

    @property
    def families(self) -> list[str]:
        """``rcParams["font.family"]`` に渡す並び。"""
        return [self.family, *self.japanese]


def _search_dirs() -> list[str]:
    dirs: list[str] = []
    for pattern in FONT_SEARCH_DIRS:
        dirs.extend(sorted(glob.glob(os.path.expanduser(pattern))))
    return [d for d in dirs if os.path.isdir(d)]


def _register(path: str) -> bool:
    """``addfont`` する。登録済みなら何もしない。壊れた 1 本は飛ばす。"""
    try:
        if path not in {f.fname for f in font_manager.fontManager.ttflist}:
            font_manager.fontManager.addfont(path)
        return True
    except Exception:  # noqa: BLE001  壊れたフォント 1 本で保存を止めない
        return False


def _find(family: str) -> str | None:
    try:
        return font_manager.findfont(
            font_manager.FontProperties(family=family), fallback_to_default=False
        )
    except ValueError:
        return None


@functools.lru_cache(maxsize=1)
def resolve_font() -> FontChoice:
    """保存図に使うフォントを決める (欧文: Arial → Helvetica 系 → Times 系 → 既定)。"""
    logger = logging.getLogger("matplotlib.font_manager")
    old_level = logger.level
    logger.setLevel(logging.ERROR)  # 「Font family not found」の大量出力を抑える
    try:
        dirs = _search_dirs()

        # Arial: 最初に arial.ttf / Arial.ttf が見つかったディレクトリのものだけ登録する。
        for d in dirs:
            if any(os.path.isfile(os.path.join(d, n)) for n in ("arial.ttf", "Arial.ttf")):
                for name in ARIAL_FILENAMES:
                    p = os.path.join(d, name)
                    if os.path.isfile(p):
                        _register(p)
                break

        family, rank, path = DEFAULT_FAMILY, "default", ""
        candidates = (
            [("Arial", "arial")]
            + [(f, "helvetica") for f in HELVETICA_FAMILIES]
            + [(f, "times") for f in TIMES_FAMILIES]
        )
        for name, r in candidates:
            found = _find(name)
            if found is not None:
                family, rank, path = name, r, found
                break
        if rank == "default":
            path = _find(DEFAULT_FAMILY) or ""

        japanese: list[str] = []
        for fam, filename in JAPANESE_FONT_FILES:
            if _find(fam) is None:
                for d in dirs:
                    p = os.path.join(d, filename)
                    if os.path.isfile(p) and _register(p):
                        break
            if _find(fam) is not None:
                japanese.append(fam)
        return FontChoice(family, rank, path, tuple(japanese))  # type: ignore[arg-type]
    finally:
        logger.setLevel(old_level)


def reset_font_cache() -> None:
    """テスト用: :func:`resolve_font` の結果を捨てる。"""
    resolve_font.cache_clear()


# --------------------------------------------------------------------------
# D-3 rcParams
# --------------------------------------------------------------------------


def rc_params(font: FontChoice) -> dict[str, object]:
    """保存図の rcParams。``rc_context`` に渡して使う。

    ``font.family`` は family 名の並びにする。総称名 (``"sans-serif"``) だと
    matplotlib は文字ごとに日本語フォントへ切り替えず、豆腐になる (plan52 §4.4)。
    """
    return {
        "font.family": font.families,
        "font.size": FONT_SIZE_PT,
        "axes.labelsize": FONT_SIZE_PT,
        "xtick.labelsize": FONT_SIZE_PT,
        "ytick.labelsize": FONT_SIZE_PT,
        "legend.fontsize": FONT_SIZE_PT,
        "axes.titlesize": FONT_SIZE_PT,
        "axes.linewidth": AXES_LINEWIDTH_PT,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": False,
        # Arial などの欧文フォントは U+2212 を持つ。画面側の False は持ち込まない。
        "axes.unicode_minus": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",  # 別の PC で開いても字形が変わらない
        "savefig.dpi": RASTER_DPI,
        "savefig.facecolor": "white",
        "mathtext.default": "regular",
    }


# --------------------------------------------------------------------------
# D-4 寸法
# --------------------------------------------------------------------------


def figure_size_mm(view_aspect: float | None) -> tuple[float, float]:
    """(幅, 高さ) [mm]。幅は常に 110 mm、高さは画面の縦横比 (高さ/幅) から決める。"""
    lo, hi = FIGURE_HEIGHT_MM_RANGE
    if view_aspect is None or not np.isfinite(view_aspect) or view_aspect <= 0:
        return (FIGURE_WIDTH_MM, FIGURE_HEIGHT_MM_DEFAULT)
    h = round(FIGURE_WIDTH_MM * float(view_aspect) * 2.0) / 2.0  # 0.5 mm 単位
    return (FIGURE_WIDTH_MM, float(min(max(h, lo), hi)))


# --------------------------------------------------------------------------
# D-5 ラベル
# --------------------------------------------------------------------------

LABEL_TRANSLATIONS: dict[str, str] = {
    "水平距離 x [m]": "Horizontal distance x (m)",
    "測線沿い距離 s [m]": "Distance along line s (m)",
    "チャンネル位置 [m](座標系不明)": "Channel position (m)",
    "オフセット [m]": "Offset (m)",
    "時間 [s]": "Time (s)",
    "距離 [m]": "Distance (m)",
    "CMP 位置 [m]": "CMP position (m)",
    "深度 [m]": "Depth (m)",
    "Vs [m/s]": "S-wave velocity (m/s)",
    "S波速度 [m/s]": "S-wave velocity (m/s)",
    "周波数 [Hz]": "Frequency (Hz)",
    "周波数(Hz)": "Frequency (Hz)",
    "位相速度 [m/s]": "Phase velocity (m/s)",
    "振幅": "Amplitude",
    "チャンネル": "Channel",
    "波数(1/m)": "Wavenumber (1/m)",
    "標高 [m]": "Elevation (m)",
    "測線位置 [m]": "Distance along line (m)",
    "final velocity model [m/s]": "Velocity (m/s)",
    "スタック速度 [m/s]": "Stacking velocity (m/s)",
    "corrected time [s]": "Corrected time (s)",
    "distance [m]": "Distance (m)",
    "Elevation [m]": "Elevation (m)",
    "amp ratio": "Amplitude ratio",
    "iteration": "Iteration",
    "RMS misfit [s]": "RMS misfit (s)",
    "ground surface": "Ground surface",
    "receivers": "Receivers",
    "source": "Source",
    "センサー": "Receivers",
    "震源": "Source",
}


def saved_label(text: str) -> str:
    """アプリ既定の文字列は英語に、それ以外はそのまま返す。

    前後の空白を除き、連続する空白を 1 つにした形が表のキーに完全一致したときだけ訳す。
    自動で訳さない・ASCII 以外を除かない・大文字にしない (2026-10-25 ユーザー決定)。
    """
    stripped = text.strip()
    return LABEL_TRANSLATIONS.get(re.sub(r"\s+", " ", stripped), stripped)


# --------------------------------------------------------------------------
# D-6 保存用データ
# --------------------------------------------------------------------------

Color = tuple[float, float, float, float]  # (r, g, b, a) 0〜1


@dataclass(frozen=True)
class LineSpec:
    x: np.ndarray
    y: np.ndarray
    color: Color = (0.0, 0.0, 0.0, 1.0)
    linewidth_px: float = 1.0
    linestyle: str = "-"  # "-", "--", ":", "-."  ("" = 線なし)
    marker: str | None = None
    markersize_px: float = 0.0
    marker_facecolor: Color | None = None
    marker_edgecolor: Color | None = None
    marker_edgewidth_px: float = 1.0
    label: str | None = None
    zorder: float = 3.0


@dataclass(frozen=True)
class ScatterSpec:
    x: np.ndarray
    y: np.ndarray
    marker: str = "o"
    size_px: float = 8.0
    facecolor: Color = (0.0, 0.0, 0.0, 1.0)
    edgecolor: Color = (0.0, 0.0, 0.0, 1.0)
    edgewidth_px: float = 1.0
    label: str | None = None
    zorder: float = 3.0


@dataclass(frozen=True)
class FillSpec:
    x: np.ndarray  # 閉じた多角形 1 つ
    y: np.ndarray
    color: Color = (0.0, 0.0, 0.0, 0.3)
    zorder: float = 2.5


@dataclass(frozen=True)
class AxLineSpec:
    orientation: Literal["v", "h"]
    value: float
    color: Color = (0.0, 0.0, 0.0, 1.0)
    linewidth_px: float = 1.0
    linestyle: str = "--"
    zorder: float = 3.0


@dataclass(frozen=True)
class WiggleSpec:
    values: np.ndarray  # (トレース数, 時間サンプル数)
    t_sec: np.ndarray
    spacing_array: np.ndarray  # トレースごとの基準位置
    interval: float
    spacing: float
    fill: bool = True
    source: float | None = None


@dataclass(frozen=True)
class ImageSpec:
    values: np.ndarray  # (len(y), len(x))。行 0 が y[0]
    x: np.ndarray  # セル中心
    y: np.ndarray
    cmap: str
    vmin: float
    vmax: float
    colorbar_label: str = ""
    y_edges: np.ndarray | None = None  # 行の境目 (len(y)+1)。None = 中心の中点


@dataclass(frozen=True)
class AxesSpec:
    x_label: str  # 画面の文字列のまま (英語化は描画時)
    y_label: str
    x_range: tuple[float, float]  # データ単位・昇順
    y_range: tuple[float, float]
    x_log: bool = False
    y_log: bool = False
    x_inverted: bool = False
    y_inverted: bool = False
    x_major: float | None = None
    x_minor: float | None = None
    y_major: float | None = None
    y_minor: float | None = None


@dataclass(frozen=True)
class FigureSpec:
    axes: AxesSpec
    wiggle: WiggleSpec | None = None
    image: ImageSpec | None = None
    items: tuple[LineSpec | ScatterSpec | FillSpec | AxLineSpec, ...] = ()
    view_aspect: float | None = None  # 画面のプロット領域の 高さ/幅


# --------------------------------------------------------------------------
# D-7 描画
# --------------------------------------------------------------------------


def cell_edges(axis: np.ndarray) -> tuple[float, float]:
    """セル中心の格子 ``axis`` の両端 (両端に隣との間隔の半分を足す)。

    ``ui/output/image_view.py::_span`` と同じ規則。Qt を引くのでそこからは import しない。
    1 点しかない軸は ±0.5。
    """
    axis = np.asarray(axis, dtype=float)
    if axis.size < 2:
        center = float(axis[0]) if axis.size else 0.0
        return (center - 0.5, center + 0.5)
    half_lo = (axis[1] - axis[0]) / 2.0
    half_hi = (axis[-1] - axis[-2]) / 2.0
    return (float(axis[0] - half_lo), float(axis[-1] + half_hi))


def _pt(px: float) -> float:
    return float(np.clip(px * LINEWIDTH_PER_PX, *LINEWIDTH_RANGE_PT))


def _ms(px: float) -> float:
    return float(np.clip(px * MARKERSIZE_PER_PX, *MARKERSIZE_RANGE_PT))


def _draw_image(fig: Figure, ax, image: ImageSpec) -> None:
    cmap = matplotlib.colormaps[image.cmap].with_extremes(bad=(0, 0, 0, 0))
    # imshow も全部の行・列を同じ大きさで描く (画面と同じ割り当て直しを通す)
    x, y, values = regular_grid(image.x, image.y, image.values, y_edges=image.y_edges)
    x0, x1 = cell_edges(x)
    y0, y1 = cell_edges(y)
    im = ax.imshow(
        np.ma.masked_invalid(np.asarray(values, dtype=float)),
        origin="lower",  # 上下の向きは軸の反転だけで決める
        extent=(x0, x1, y0, y1),
        cmap=cmap,
        vmin=image.vmin,
        vmax=image.vmax,
        interpolation="nearest",
        aspect="auto",
        rasterized=True,
        zorder=1,
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05)
    if image.colorbar_label:
        cbar.set_label(saved_label(image.colorbar_label))
    cbar.ax.tick_params(direction="in", labelsize=FONT_SIZE_PT)


def _draw_wiggle(ax, wiggle: WiggleSpec) -> None:
    values = np.asarray(wiggle.values, dtype=float)
    t = np.asarray(wiggle.t_sec, dtype=float)
    offsets = np.asarray(wiggle.spacing_array, dtype=float)
    if values.shape[0] == 0 or t.size == 0:
        return
    # 画面と同じ振幅スケーリング (wiggle_view.py の _redraw)
    max_amp = float(np.abs(values).max())
    if max_amp == 0.0:
        max_amp = 1.0
    space = wiggle.spacing * max_amp
    ratio = wiggle.interval / space if space != 0 else 1.0
    x = values * ratio + offsets[:, None]

    ink = (20 / 255, 20 / 255, 20 / 255)
    if wiggle.fill:
        polys = []
        for xi, off in zip(x, offsets):
            fwd = np.column_stack([np.maximum(xi, off), t])
            back = np.column_stack([np.full(t.size, off), t])[::-1]
            polys.append(np.vstack([fwd, back]))
        ax.add_collection(
            PolyCollection(
                polys, facecolors=[(*ink, 205 / 255)], linewidths=0, rasterized=True, zorder=2
            )
        )
    ax.add_collection(
        LineCollection(
            [np.column_stack([xi, t]) for xi in x],
            colors=[ink],
            linewidths=WIGGLE_LINEWIDTH_PT,
            rasterized=True,
            zorder=2,
        )
    )
    if wiggle.source is not None:
        ax.axvline(
            wiggle.source,
            color=(200 / 255, 30 / 255, 30 / 255),
            linewidth=SOURCE_LINEWIDTH_PT,
            linestyle="--",
            zorder=4,
        )


def _draw_items(ax, items) -> None:
    handles = []
    labels = []
    for it in items:
        if isinstance(it, LineSpec):
            (h,) = ax.plot(
                it.x,
                it.y,
                color=it.color,
                linewidth=_pt(it.linewidth_px),
                linestyle=it.linestyle or "None",
                marker=it.marker if it.marker else "None",
                markersize=_ms(it.markersize_px),
                markerfacecolor=it.marker_facecolor if it.marker_facecolor is not None else it.color,
                markeredgecolor=it.marker_edgecolor if it.marker_edgecolor is not None else it.color,
                markeredgewidth=max(0.3, 0.6 * it.marker_edgewidth_px),
                zorder=it.zorder,
            )
            label = it.label
        elif isinstance(it, ScatterSpec):
            # scatter ではなく plot (凡例の見本が揃うため)
            (h,) = ax.plot(
                it.x,
                it.y,
                linestyle="None",
                marker=it.marker,
                markersize=_ms(it.size_px),
                markerfacecolor=it.facecolor,
                markeredgecolor=it.edgecolor,
                markeredgewidth=max(0.3, 0.6 * it.edgewidth_px),
                zorder=it.zorder,
            )
            label = it.label
        elif isinstance(it, FillSpec):
            ax.fill(it.x, it.y, color=it.color, linewidth=0, zorder=it.zorder)
            continue
        elif isinstance(it, AxLineSpec):
            draw = ax.axvline if it.orientation == "v" else ax.axhline
            draw(
                it.value,
                color=it.color,
                linewidth=_pt(it.linewidth_px),
                linestyle=it.linestyle,
                zorder=it.zorder,
            )
            continue
        else:
            raise TypeError(f"未対応の重ね描き: {type(it).__name__}")
        if label:
            handles.append(h)
            labels.append(saved_label(label))
    if handles:
        ax.legend(handles, labels, loc="best", frameon=False)


def _apply_axes(ax, a: AxesSpec) -> None:
    ax.set_xscale("log" if a.x_log else "linear")
    ax.set_yscale("log" if a.y_log else "linear")
    xlo, xhi = a.x_range
    ylo, yhi = a.y_range
    ax.set_xlim((xhi, xlo) if a.x_inverted else (xlo, xhi))
    ax.set_ylim((yhi, ylo) if a.y_inverted else (ylo, yhi))
    for axis, log, major, minor in (
        (ax.xaxis, a.x_log, a.x_major, a.x_minor),
        (ax.yaxis, a.y_log, a.y_major, a.y_minor),
    ):
        if log:
            continue  # log は既定の LogLocator のまま
        if major:
            axis.set_major_locator(MultipleLocator(major))
        axis.set_minor_locator(MultipleLocator(minor) if minor else NullLocator())
    ax.set_xlabel(saved_label(a.x_label))
    ax.set_ylabel(saved_label(a.y_label))


def render_figure(spec: FigureSpec) -> Figure:
    """``spec`` から保存図を描く。呼び出し側が ``rc_context`` の中で呼ぶ。"""
    w_mm, h_mm = figure_size_mm(spec.view_aspect)
    fig = Figure(figsize=(w_mm / _MM_PER_INCH, h_mm / _MM_PER_INCH), layout="constrained")
    ax = fig.add_subplot()  # タイトル・グリッドは付けない
    if spec.image is not None:
        _draw_image(fig, ax, spec.image)
    if spec.wiggle is not None:
        _draw_wiggle(ax, spec.wiggle)
    _draw_items(ax, spec.items)
    _apply_axes(ax, spec.axes)
    return fig


# --------------------------------------------------------------------------
# D-11 保存 / D-12 通知文
# --------------------------------------------------------------------------

_MISSING_GLYPH = re.compile(r"Glyph (\d+) .*?missing from font")


@dataclass(frozen=True)
class SaveOutcome:
    paths: tuple[Path, ...]  # 書いたファイル (主形式, [pdf])
    font: FontChoice
    missing_glyphs: str  # フォントに無く豆腐になった文字 (重複なし・出現順。無ければ "")


def pdf_path_for(path: str | Path) -> Path:
    """主ファイルと同名の ``.pdf``。"""
    return Path(path).with_suffix(".pdf")


def save_figure(
    spec: FigureSpec,
    path: str | Path,
    *,
    fmt: Literal["png", "svg"],
    also_pdf: bool = False,
) -> SaveOutcome:
    """``spec`` を ``path`` に保存する。PDF は確認なしで上書きする (確認は対話側)。"""
    if fmt not in MAIN_FORMATS:
        raise ValueError(f"fmt は {MAIN_FORMATS} のどれか: {fmt!r}")
    path = Path(path)
    font = resolve_font()
    written = [path]
    with matplotlib.rc_context(rc_params(font)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = render_figure(spec)
            fig.savefig(path, format=fmt, dpi=RASTER_DPI)
            if also_pdf:
                pdf = pdf_path_for(path)
                fig.savefig(pdf, format="pdf", dpi=RASTER_DPI)
                written.append(pdf)
    chars: list[str] = []
    for w in caught:
        m = _MISSING_GLYPH.search(str(w.message))
        if m is None:
            # 豆腐以外の警告は握りつぶさず出し直す
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
            continue
        ch = chr(int(m.group(1)))
        if ch not in chars:
            chars.append(ch)
    return SaveOutcome(tuple(written), font, "".join(chars))


def status_text(outcome: SaveOutcome, *, pdf_skipped: bool = False) -> str:
    """保存後にステータスバーへ出す通知文。"""
    names = [p.name for p in outcome.paths]
    text = "画像を保存しました: " + "、".join(names)
    if pdf_skipped:
        text += "（PDF は保存しませんでした）"
    if outcome.font.rank != "arial":
        text += f"（Arial が見つからないため {outcome.font.family} で保存）"
    if outcome.missing_glyphs:
        chars = outcome.missing_glyphs[:10]
        if not outcome.font.japanese:
            text += (
                "（注意: 日本語フォント（MS 明朝・MS ゴシック）が見つからないため、"
                f"日本語の文字が □ で出力されています: {chars}）"
            )
        else:
            text += f"（注意: フォントに無い文字が □ で出力されています: {chars}）"
    return text
