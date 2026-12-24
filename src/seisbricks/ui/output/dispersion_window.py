"""DispersionPickingWindow: 分散イメージを送って見て、その場で編集する窓
(prompt23b タスク2, ``UImodify_v5.pdf`` p.5-6)。

p.5 が**表示モード**、p.6 が**編集モード**で、窓は 1 つ・モードレス。
:class:`~src.seisbricks.ui.output.gather_window.GatherPreviewWindow`
(prompt18) との関係は「同じ送り方・違う中身」で、送りボタン ``◁`` / ``▷``
は ``ui/output/nav_buttons.py`` を共有し (確認事項(1))、下段の
:class:`~src.seisbricks.ui.output.target_bar.TargetBar` も同じものを使う。
違うのは *右列* —— 1D Vs プレビューとコマンド列 —— と、*クリックの意味* で
ある。

なぜ既存の matplotlib 手動ピッキング GUI を使い回さないか
--------------------------------------------------------
``_rayleigh_manual_pick_impl`` (``src/plotting/backends/matplotlib_backend.py``)
は ``plt.show(block=True)`` で matplotlib 自身のイベントループを回す。
Qt のループと同居できない —— :class:`~src.seisbricks.ui.output.
pick_dialog.PickDialog` が初動ピックで通ったのと同じ理由である。
**使い回すのは規約と配色**で、そちらは 1 ビットも変えない:

* 配色の出典は ``src/plotters/rayleigh_manual_pick_plotter.py`` の
  ``_DEFAULT_*`` 定数 —— ``cmap="seismic"`` / ピックは黄色 ``--`` + ``o``
  (黒縁) / Nyquist 帯は水色 ``--`` + 帯外を黒 35% でシェード / 補間
  プレビューはオレンジ実線。下の ``_PICK_*`` / ``_BAND_*`` / ``_PREVIEW_*``
  はその写しであり、選び直したものではない;
* 補間プレビューの中身も ``piecewise_linear_extrapolate`` そのもので、
  帯外・軸外を ``NaN`` にして消す手順まで同じ
  (``_redraw_preview``);
* 「2 点以上で ``go``」という条件は
  :data:`~src.seisbricks.app.pick_edit.MIN_APPLY_POINTS` に写してある。

p.6 が明示的に**変える**もの: タイトルは日本語 2 行・大きめ、
``go enabled (n_points=N)`` の行は出さない、``Cancel`` は置かない。
戻す手段は ``破棄`` (編集前に戻して表示モードへ) と ``Ctrl+Z`` の 2 つで、
窓を閉じることではない。

窓は Document を知らない
------------------------
``PickDialog`` と同じ分離。編集の結果は :attr:`picksApplied` を 1 回
飛ばすだけで、``ApplyOverride`` → 再 ``Run`` は呼び出し側
(``MainWindow`` / ``GroupController``、prompt23c) の仕事である。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QFont
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

# 補間プレビューは既存 GUI と**同じ関数**を通す。``src/plotters/
# manual_pick_plotter.py`` はモジュール docstring のとおり matplotlib を
# 要さない純ロジックを持ち、``ui/output/mpl_host.py`` 経由で matplotlib は
# どのみち読み込まれているので、ここでの import が起動を重くすることはない。
from src.plotters.manual_pick_plotter import piecewise_linear_extrapolate
from src.seisbricks.app.dispersion_series import DispersionSeries
from src.seisbricks.app.gather_frames import format_target
from src.seisbricks.app.pick_edit import MIN_APPLY_POINTS, PickEdit
from src.seisbricks.ui.output.image_view import ImageFrameView
from src.seisbricks.ui.output.nav_buttons import (
    NEXT_LABEL,
    PREV_LABEL,
    arrow_button,
    place_arrow_buttons,
)
from src.seisbricks.ui.output.target_bar import TargetBar, step_index
from src.seisbricks.ui.output.toolbar_popover import ToolbarPopover
from src.seisbricks.ui.output.vs_profile_view import VsProfileView

# -- 配色 (出典: src/plotters/rayleigh_manual_pick_plotter.py の _DEFAULT_*) --
CMAP = "seismic"  # _DEFAULT_CMAP
_PICK_COLOR = (255, 255, 0)  # _DEFAULT_PICK_COLOR = "yellow"
_PICK_WIDTH = 1.3  # _DEFAULT_PICK_LINE_WIDTH
_PICK_EDGE_COLOR = (0, 0, 0)  # _DEFAULT_PICK_EDGECOLOR = "black"
_PICK_SYMBOL = "o"  # _DEFAULT_PICK_MARKER
_HIGH_C_COLOR = (255, 0, 0)  # レポート図 7.11 と同じ赤の下向き三角
_HIGH_C_SYMBOL = "t"  # pyqtgraph の 't' = 下向き三角
_HIGH_C_SIZE = 8
_PICK_SYMBOL_SIZE = 6  # _DEFAULT_PICK_SIZE = 30 (面積) ≒ 直径 6 px
_BAND_COLOR = (0, 255, 255)  # _DEFAULT_BAND_COLOR = "cyan"
_BAND_WIDTH = 1.0  # _DEFAULT_BAND_LINE_WIDTH
_BAND_SHADE = (0, 0, 0, 89)  # _DEFAULT_BAND_SHADE_COLOR/ALPHA = black / 0.35
_PREVIEW_COLOR = (255, 165, 0)  # _DEFAULT_PREVIEW_COLOR = "orange"
_PREVIEW_WIDTH = 1.6  # _DEFAULT_PREVIEW_LINE_WIDTH
# 理論分散曲線は matplotlib 版に対応する定数が無いので新たに選んだ色:
# seismic の青・白・赤とも、ピックの黄・補間のオレンジとも重ならない緑。
_THEORY_COLOR = (0, 200, 0)
_THEORY_WIDTH = 2.0

THEORY_NOTE = "緑の実線 = 理論分散曲線 (Haskell 法)"
"""理論曲線を描いているときだけ判定の 1 行に添える凡例。"""

MIN_VALID_POINTS = 8
"""p.6 の警告のしきい値。mixin の ``qc_min_valid_points`` の既定と同じ。"""

DEFAULT_SIZE = (1200, 760)
"""p.5-6 の「大きめ」。"""

RIGHT_COLUMN_WIDTH = 260

EDIT_BUTTON_STYLE = (
    "QPushButton { background-color: #c0392b; color: white; font-weight: bold;"
    " padding: 6px; }"
    "QPushButton:disabled { background-color: #d9a09a; color: #f2f2f2; }"
)
"""p.5 の主コマンドは赤。``Run`` と同じ「押すと状態が変わる」ボタンの色。"""

HINT_LINE = "左クリック: 追加 / 移動(グリッドに吸着)　右クリック: 最近傍を削除"
"""p.6 の 2 行目。``go enabled (n_points=N)`` の行は**出さない**。"""


class DispersionPickingWindow(QDialog):
    """分散イメージのモードレス・ピッキング窓 (v5 p.5-6)。"""

    picksApplied = Signal(str, object)
    """``(target 値, (f, c))`` —— ``変更を適用`` だけが飛ばす。

    target は ``str(float(値))``。``ApplyOverride`` の patch のキーになり、
    ``adapters/group_ops.py::RayleighInversionOp._apply_manual_picks`` が
    ``float()`` で読み直して最近傍 target に吸着させる (prompt23a)。
    """

    indexChanged = Signal(int)
    """表示中の index が変わった (テストと呼び出し元の観測点)。"""

    closed = Signal()
    """``WaveformWindow`` と同じ —— 呼び出し側が窓の登録を外すための口。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.series: DispersionSeries | None = None
        self.pick_edit: PickEdit | None = None
        self._index: int | None = None
        self._pending_index: int | None = None
        self._flush_armed = False
        self._editing = False
        self._stale = False
        self._closed = False
        self._band: tuple[np.ndarray | None, np.ndarray | None] | None = None
        """表示中 target の Nyquist 帯 (補間プレビューのマスクにも使う)。"""

        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowTitle("分散ピッキング")
        self.resize(*DEFAULT_SIZE)

        root = QGridLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # -- タイトル: **プロットの外** (p.6「軸ラベルとボタンが被らない」)
        self.title_label = QLabel("", self)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setWordWrap(True)
        title_font = QFont(self.title_label.font())
        title_font.setPointSizeF(max(title_font.pointSizeF(), 10.0) * 1.25)
        title_font.setBold(True)
        self.title_label.setFont(title_font)
        root.addWidget(self.title_label, 0, 0, 1, 2)

        # -- 判定の要約と残差 RMS: タイトル (2 行) には触れず、別の 1 行にする
        self.diagnosis_label = QLabel("", self)
        self.diagnosis_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.diagnosis_label.setWordWrap(True)
        diagnosis_font = QFont(self.diagnosis_label.font())
        diagnosis_font.setPointSizeF(max(diagnosis_font.pointSizeF(), 9.0))
        self.diagnosis_label.setFont(diagnosis_font)
        self.diagnosis_label.setVisible(False)
        root.addWidget(self.diagnosis_label, 1, 0, 1, 2)

        # -- 中央メイン: 分散イメージ
        self.plot_container = QWidget(self)
        container_layout = QVBoxLayout(self.plot_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        self.image_view = ImageFrameView(self.plot_container, cmap=CMAP)
        container_layout.addWidget(self.image_view)
        root.addWidget(self.plot_container, 2, 0)

        # -- 右上: 1D Vs プレビュー
        self.vs_profile = VsProfileView(self)
        self.vs_profile.setFixedWidth(RIGHT_COLUMN_WIDTH)
        root.addWidget(self.vs_profile, 2, 1)

        # -- 下段: 表示モード = TargetBar / 編集モード = 3 ボタン
        self.bottom_stack = QStackedWidget(self)
        self.target_bar = TargetBar(self.bottom_stack)
        self.target_bar.indexChanged.connect(self._on_bar_index_changed)
        self.bottom_stack.addWidget(self.target_bar)
        self.bottom_stack.addWidget(self._build_edit_buttons())
        self.bottom_stack.setFixedHeight(self.target_bar.minimumHeight() + 8)
        root.addWidget(self.bottom_stack, 3, 0)

        # -- 右下: コマンド列
        root.addWidget(self._build_command_column(), 3, 1)

        root.setColumnStretch(0, 1)
        root.setColumnStretch(1, 0)
        root.setRowStretch(2, 1)

        # -- 左右端の ◁ / ▷ (GatherPreviewWindow と同じ見た目)
        self.prev_button = arrow_button(self, PREV_LABEL, "1 つ小さい target")
        self.next_button = arrow_button(self, NEXT_LABEL, "1 つ大きい target")
        self.prev_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(+1))

        # -- Image setting のポップオーバー (確認事項(3): QDialog)
        # 実体は ui/output/toolbar_popover.py に移した (prompt25 タスク1) ——
        # v6 p.2 の ``描画パレット`` がまったく同じものを要るため。既定
        # (``show_backend=False``) が従来の挙動そのままである。
        self._settings_popover = ToolbarPopover(self, self.image_view)
        self.pg_toolbar = self._settings_popover.toolbar

        self._build_overlays()
        self._update_buttons()
        self._update_title()

        self.image_view.plot_widget.scene().sigMouseClicked.connect(
            self._on_scene_clicked
        )

    # ------------------------------------------------------------ 組み立て
    def _build_edit_buttons(self) -> QWidget:
        """p.6 下段の 3 ボタン。**``Cancel`` は無い** (p.6)。"""
        widget = QWidget(self)
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch(1)
        self.clear_button = QPushButton("クリア", widget)
        self.clear_button.setToolTip("全点を消す (Ctrl+Z で戻せます)")
        self.discard_button = QPushButton("破棄", widget)
        self.discard_button.setToolTip("編集前に戻して表示モードへ")
        self.apply_button = QPushButton("変更を適用", widget)
        self.apply_button.setToolTip(
            f"編集したピックで解析をやり直す ({MIN_APPLY_POINTS} 点以上で有効)"
        )
        self.apply_button.setDefault(True)
        for button in (self.clear_button, self.discard_button, self.apply_button):
            layout.addWidget(button)
        layout.addStretch(1)
        self.clear_button.clicked.connect(self._on_clear)
        self.discard_button.clicked.connect(self._on_discard)
        self.apply_button.clicked.connect(self._on_apply)
        return widget

    def _build_command_column(self) -> QWidget:
        """p.5 右下の縦積みコマンド列。"""
        widget = QWidget(self)
        widget.setFixedWidth(RIGHT_COLUMN_WIDTH)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.edit_button = QPushButton("ピッキング編集", widget)
        self.edit_button.setStyleSheet(EDIT_BUTTON_STYLE)
        self.edit_button.clicked.connect(self.enter_edit_mode)
        self.save_image_button = QPushButton("Save image", widget)
        self.save_image_button.clicked.connect(self._on_save_image)
        self.save_data_button = QPushButton("Save data", widget)
        self.save_data_button.setToolTip(
            "表示中 target の (周波数, 位相速度) のピックを CSV で保存"
        )
        self.save_data_button.clicked.connect(self._on_save_data)
        self.image_setting_button = QPushButton("Image setting", widget)
        self.image_setting_button.clicked.connect(self.open_image_settings)
        for button in (
            self.edit_button,
            self.save_image_button,
            self.save_data_button,
            self.image_setting_button,
        ):
            layout.addWidget(button)
        layout.addStretch(1)
        return widget

    def _build_overlays(self) -> None:
        """ピック / 補間プレビュー / Nyquist 帯を分散イメージに重ねる。

        すべて ``ignoreBounds=True`` —— 表示レンジを決めるのは
        ``SectionFrame`` の格子であって、重ねた曲線ではない。
        """
        plot = self.image_view.plot_item

        # 帯外シェードは「軸の端」と「帯」の間を塗る。軸側の 2 本は
        # 見せないが、**pen=None にはできない** —— 実測で
        # ``FillBetweenItem.updatePath`` が読む ``PlotDataItem.curve`` が
        # pen 無しでは空のパスを返し、塗りが 1 px も出ない。透明な pen を
        # 与えて線だけを消す。
        invisible = pg.mkPen((0, 0, 0, 0))
        self._axis_lo_curve = pg.PlotDataItem(pen=invisible)
        self._axis_hi_curve = pg.PlotDataItem(pen=invisible)
        self._band_lo_curve = pg.PlotDataItem(
            pen=pg.mkPen(_BAND_COLOR, width=_BAND_WIDTH, style=Qt.PenStyle.DashLine)
        )
        self._band_hi_curve = pg.PlotDataItem(
            pen=pg.mkPen(_BAND_COLOR, width=_BAND_WIDTH, style=Qt.PenStyle.DashLine)
        )
        self._shade_below = pg.FillBetweenItem(
            self._axis_lo_curve, self._band_lo_curve, brush=pg.mkBrush(_BAND_SHADE)
        )
        self._shade_above = pg.FillBetweenItem(
            self._band_hi_curve, self._axis_hi_curve, brush=pg.mkBrush(_BAND_SHADE)
        )
        self._preview_item = pg.PlotDataItem(
            pen=pg.mkPen(_PREVIEW_COLOR, width=_PREVIEW_WIDTH), connect="finite"
        )
        self._theory_item = pg.PlotDataItem(
            pen=pg.mkPen(_THEORY_COLOR, width=_THEORY_WIDTH)
        )
        self._pick_item = pg.PlotDataItem(
            pen=pg.mkPen(_PICK_COLOR, width=_PICK_WIDTH, style=Qt.PenStyle.DashLine),
            symbol=_PICK_SYMBOL,
            symbolSize=_PICK_SYMBOL_SIZE,
            symbolBrush=pg.mkBrush(_PICK_COLOR),
            symbolPen=pg.mkPen(_PICK_EDGE_COLOR, width=0.4),
        )
        # 判定則に当たった点 (argmax が高速度側に出た点)。クリックは奪わない。
        self._high_c_item = pg.ScatterPlotItem(
            symbol=_HIGH_C_SYMBOL,
            size=_HIGH_C_SIZE,
            brush=pg.mkBrush(_HIGH_C_COLOR),
            pen=pg.mkPen(_PICK_EDGE_COLOR, width=0.4),
            pxMode=True,
        )
        self._high_c_item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._high_c_item.setAcceptHoverEvents(False)
        # z 順は matplotlib 側の zorder をそのまま写す (2 / 3 / 3.5 / 4)。
        for item, z in (
            (self._axis_lo_curve, 1),
            (self._axis_hi_curve, 1),
            (self._shade_below, 2),
            (self._shade_above, 2),
            (self._band_lo_curve, 3),
            (self._band_hi_curve, 3),
            (self._preview_item, 3.5),
            (self._theory_item, 3.8),
            (self._pick_item, 4),
            (self._high_c_item, 5),
        ):
            item.setZValue(z)
            plot.addItem(item, ignoreBounds=True)
        self._set_band_visible(False)

    def _set_band_visible(self, visible: bool) -> None:
        for item in (
            self._band_lo_curve,
            self._band_hi_curve,
            self._shade_below,
            self._shade_above,
        ):
            item.setVisible(visible)

    # ------------------------------------------------------------------ 列
    def set_series(self, series: DispersionSeries | None) -> None:
        """分散イメージ列を差し替え、先頭を表示する。

        ``series`` が ``None`` なら何もしない —— 「まだ Run していない」
        「この解析はピッキング編集非対応」の判定は呼び出し側が行い、
        窓を開かない (prompt23c)。
        """
        if series is None:
            return
        self.series = series
        self._index = None
        self._pending_index = None
        self.leave_edit_mode()
        self.target_bar.set_series(
            series.targets, label_for=series.label_for, unit_label="m"
        )
        self.show_index(0)

    @property
    def current_index(self) -> int | None:
        return self._index

    @property
    def count(self) -> int:
        return int(getattr(self.series, "count", 0))

    @property
    def is_editing(self) -> bool:
        return self._editing

    @property
    def is_stale(self) -> bool:
        return self._stale

    def set_stale(self, stale: bool) -> None:
        """新しい結果を待っている間、絵を消さずに薄くする (prompt12 層2)。"""
        self._stale = bool(stale)
        self.image_view.set_stale(self._stale)

    def show_index(self, index: int) -> None:
        """``index`` 番目を出す —— タイトル・画像・ピック・1D・バーが**同時に**動く。"""
        if self.series is None or self.count == 0:
            return
        index = self.series.clamp(index)
        # 1 枚目だけ自動レンジに任せ、以降は target を送ってもレンジを保つ
        # (``GatherPreviewWindow.show_index`` の退避・復元をそのまま踏襲)。
        keep = self._view_range() if self._index is not None else None
        self.image_view.set_frame(self.series.image_at(index))
        # タイトルは窓上部の QLabel が持つ。プロット内の題は軸と競合する。
        self.image_view.plot_item.setTitle(None)
        if keep is not None:
            self._set_view_range(keep)
        # ``set_frame`` は stale を降ろすので、窓が持っている事実で上書きする。
        self.image_view.set_stale(self._stale)
        self._index = index
        self.target_bar.set_index(index)
        self._load_pick_edit(index)
        self._draw_band(index)
        self._draw_theory(index)
        self._refresh_overlays()
        self._update_buttons()
        self._update_title()
        self._update_diagnosis()
        self._update_profile()
        self.indexChanged.emit(index)

    def step(self, delta: int) -> None:
        """``◁`` / ``▷`` の 1 手 (端でクランプ)。編集中は動かない。"""
        if self.series is None or self.count == 0 or self._editing:
            return
        self.show_index(step_index(self._index or 0, delta, self.count))

    # -- レンジの保存 (GatherPreviewWindow と同じ) -------------------------
    def _view_range(self) -> list[list[float]]:
        return [list(axis) for axis in self.image_view.view_box.viewRange()]

    def _set_view_range(self, view_range: list[list[float]]) -> None:
        self.image_view.view_box.setRange(
            xRange=view_range[0], yRange=view_range[1], padding=0
        )

    # -- スクロールバー ----------------------------------------------------
    def _on_bar_index_changed(self, index: int) -> None:
        """ドラッグ中の再描画を間引く (prompt18 と同じ 1 段の保留)。"""
        if self._editing:
            return
        self._pending_index = index
        if self._flush_armed:
            return
        self._flush_armed = True
        QTimer.singleShot(0, self._flush_pending)

    def _flush_pending(self) -> None:
        self._flush_armed = False
        index, self._pending_index = self._pending_index, None
        if index is not None:
            self.show_index(index)

    def flush_pending(self) -> None:
        """保留中の切り替えを今すぐ描く (イベントループを回さないテスト用)。"""
        if self._pending_index is not None:
            self._flush_pending()

    # ------------------------------------------------------------ 編集状態
    def _load_pick_edit(self, index: int) -> None:
        """表示中 target のピックを :class:`PickEdit` に載せ直す。

        p.6「立ち上げ時は現在のピッキング結果を表示」——編集モードに入る
        たびに作り直すのではなく、**表示のたび**に作る。表示モードの
        オーバーレイと編集モードの状態が同じ 1 本から出ることになり、
        「編集に入った瞬間に線が変わる」ことが起こらない。
        """
        frame = self.image_view.frame
        if self.series is None or frame is None:
            self.pick_edit = None
            return
        f, c = self.series.picks_at(index)
        self.pick_edit = PickEdit(frame.x, frame.y, f, c)

    @property
    def points(self) -> tuple[np.ndarray, np.ndarray]:
        """いま画面に出ているピック ``(f, c)``。"""
        if self.pick_edit is None:
            return np.empty(0, dtype=float), np.empty(0, dtype=float)
        return self.pick_edit.points

    @property
    def n_points(self) -> int:
        return int(self.points[0].size)

    def enter_edit_mode(self) -> None:
        """p.5 → p.6。``ピッキング編集`` ボタン、または画像のクリック。"""
        if self.series is None or self._editing or self.pick_edit is None:
            return
        self._editing = True
        self.bottom_stack.setCurrentIndex(1)
        self.target_bar.setEnabled(False)
        self.edit_button.setEnabled(False)
        self._update_buttons()
        self._update_title()
        self._update_apply_enabled()

    def leave_edit_mode(self) -> None:
        """p.6 → p.5。窓は閉じない。"""
        if not self._editing:
            # 初期化時にも通る —— 下段と右列を表示モードの姿に揃えておく。
            self.bottom_stack.setCurrentIndex(0)
            self.target_bar.setEnabled(True)
            self.edit_button.setEnabled(True)
            return
        self._editing = False
        self.bottom_stack.setCurrentIndex(0)
        self.target_bar.setEnabled(True)
        self.edit_button.setEnabled(True)
        self._update_buttons()
        self._update_title()

    # -- 編集操作 ----------------------------------------------------------
    def add_or_move(self, f: float, c: float) -> None:
        """左クリック相当 (テストと入力ハンドラの共通の入口)。"""
        if self.pick_edit is None:
            return
        self.pick_edit.add_or_move(f, c)
        self._after_edit()

    def delete_nearest(self, f: float, c: float | None = None) -> None:
        """右クリック相当。"""
        if self.pick_edit is None:
            return
        self.pick_edit.delete_nearest(f, c)
        self._after_edit()

    def undo(self) -> None:
        """``Ctrl+Z``。``Undo`` ボタンは置かない (p.6)。"""
        if self.pick_edit is None:
            return
        self.pick_edit.undo()
        self._after_edit()

    def _on_clear(self) -> None:
        if self.pick_edit is None:
            return
        self.pick_edit.clear()
        self._after_edit()

    def _on_discard(self) -> None:
        """``破棄``: 編集前に戻して表示モードへ。**窓は閉じない** (p.6)。"""
        if self.pick_edit is not None:
            self.pick_edit.reset()
        self.leave_edit_mode()
        self._refresh_overlays()
        self._update_title()
        self._update_profile()

    def _on_apply(self) -> None:
        """``変更を適用``: :attr:`picksApplied` を **1 回だけ**飛ばす。"""
        if self.series is None or self.pick_edit is None or self._index is None:
            return
        if not self.pick_edit.can_apply:
            return
        f, c = self.pick_edit.points
        target = str(float(self.series.value_at(self._index)))
        # 二重適用を防ぐ: 再 Run が返ってくるまで押せなくする。成功すれば
        # 呼び出し側が ``set_series`` で描き直し、そこで押せる状態に戻る。
        self.apply_button.setEnabled(False)
        self.picksApplied.emit(target, (f, c))

    def _after_edit(self) -> None:
        """1 手の編集のあと、重ね描き・タイトル・1D・``変更を適用`` を揃える。

        1D プレビューが**編集に追随する**のは p.5 の要求である。
        """
        self._refresh_overlays()
        self._update_title()
        self._update_profile()
        self._update_apply_enabled()

    def refresh_apply_enabled(self) -> None:
        """``変更を適用`` の可否を、いまの点数から引き直す。

        再 ``Run`` が**失敗した**ときに呼び出し側が使う入口 ——
        :meth:`_on_apply` が二重適用よけで落としたボタンを、直して押し直せる
        状態に戻す (窓は編集モードのまま残る)。
        """
        self._update_apply_enabled()

    def _update_apply_enabled(self) -> None:
        can_apply = self.pick_edit is not None and self.pick_edit.can_apply
        self.apply_button.setEnabled(bool(can_apply))

    # ------------------------------------------------------------ 重ね描き
    def _refresh_overlays(self) -> None:
        """ピック曲線と補間プレビューを描き直す。"""
        f, c = self.points
        self._pick_item.setData(f, c)
        self._preview_item.setData(*self._preview_curve(f, c))
        self._refresh_high_c()

    def _refresh_high_c(self) -> None:
        """判定則に当たった点 (赤の下向き三角) を、表示中の target に合わせる。"""
        points = None
        if self.series is not None and self._index is not None:
            points = self.series.high_c_points_at(self._index)
        if points is None:
            self._high_c_item.setData([], [])
            return
        self._high_c_item.setData(points[0], points[1])

    def _draw_theory(self, index: int) -> None:
        """逆解析モデルの理論分散曲線 (緑の実線)。無い target では消す。

        ピック編集では動かない —— 次の ``Run`` までは直近の逆解析の曲線。
        """
        theory = self.series.theory_at(index) if self.series is not None else None
        if theory is None:
            self._theory_item.setData([], [])
            return
        self._theory_item.setData(theory[0], theory[1])

    def _update_diagnosis(self) -> None:
        """タイトル直下の 1 行: 判定の要約、表示中 target の残差 RMS、理論曲線の凡例。"""
        text = ""
        if self.series is not None and self._index is not None:
            parts = [self.series.diagnosis_text()]
            rms = self.series.rms_at(self._index)
            if rms is not None:
                parts.append(f"残差 RMS = {rms:.1f} m/s")
            theory = self.series.theory_at(self._index)
            if theory is not None:
                parts.append(THEORY_NOTE + ("" if theory[2] else "（未収束）"))
            text = "／".join(part for part in parts if part)
        self.diagnosis_label.setText(text)
        self.diagnosis_label.setVisible(bool(text))

    def _preview_curve(
        self, f: np.ndarray, c: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """アンカーを f グリッド上へ densify し、帯外・軸外を ``NaN`` で消す。

        ``_redraw_preview`` (``matplotlib_backend.py``) と同じ手順 ——
        downstream の ``_collect_picks_with_qc`` が行う densify + 帯マスクを
        画面上で先取りして見せるためのもので、判断が変わらないように
        同じ順で同じことをする。
        """
        empty = (np.empty(0, dtype=float), np.empty(0, dtype=float))
        frame = self.image_view.frame
        if frame is None or f.size < MIN_APPLY_POINTS:
            return empty
        f_grid = np.asarray(frame.x, dtype=float)
        try:
            dense = piecewise_linear_extrapolate(f, c, f_grid)
        except ValueError:
            return empty
        dense = np.asarray(dense, dtype=float).copy()
        band = self._band
        with np.errstate(invalid="ignore"):
            if band is not None:
                lo, hi = band
                if lo is not None:
                    dense[dense < lo] = np.nan
                if hi is not None:
                    dense[dense > hi] = np.nan
            c0, c1 = float(frame.y[0]), float(frame.y[-1])
            dense[(dense < c0) | (dense > c1)] = np.nan
        return f_grid, dense

    def _draw_band(self, index: int) -> None:
        """Nyquist 帯 (水色 ``--``) と帯外シェード (黒 35%)。

        ``band_at`` が ``None``、または帯が f グリッドと揃っていなければ
        **描かない** (``_as_band`` が ``shape`` 不一致を弾くのと同じ)。
        """
        self._band = None
        frame = self.image_view.frame
        band = self.series.band_at(index) if self.series is not None else None
        if frame is None or band is None:
            self._set_band_visible(False)
            return
        f_grid = np.asarray(frame.x, dtype=float)
        lo, hi = (self._as_band(part, f_grid) for part in band)
        if lo is None and hi is None:
            self._set_band_visible(False)
            return
        c0, c1 = float(frame.y[0]), float(frame.y[-1])
        self._band = (lo, hi)
        self._axis_lo_curve.setData(f_grid, np.full(f_grid.shape, c0))
        self._axis_hi_curve.setData(f_grid, np.full(f_grid.shape, c1))
        if lo is not None:
            self._band_lo_curve.setData(f_grid, np.clip(lo, c0, c1))
        if hi is not None:
            self._band_hi_curve.setData(f_grid, np.clip(hi, c0, c1))
        self._set_band_visible(True)
        self._band_lo_curve.setVisible(lo is not None)
        self._shade_below.setVisible(lo is not None)
        self._band_hi_curve.setVisible(hi is not None)
        self._shade_above.setVisible(hi is not None)

    @staticmethod
    def _as_band(values: Any, f_grid: np.ndarray) -> np.ndarray | None:
        if values is None:
            return None
        band = np.asarray(values, dtype=float).ravel()
        return band if band.shape == f_grid.shape else None

    # -------------------------------------------------------------- 1D 側
    def _update_profile(self) -> None:
        """右上の 1D Vs プレビューを、いまのピックに合わせる。"""
        f, c = self.points
        if self.series is None or not self.series.has_profile_fn or f.size < 2:
            self.vs_profile.clear()
            return
        try:
            z, vs = self.series.profile_from(f, c)
        except (RuntimeError, ValueError):
            self.vs_profile.clear()
            return
        self.vs_profile.set_profile(z, vs)

    # ------------------------------------------------------------ タイトル
    @property
    def title_lines(self) -> list[str]:
        """タイトルの行 (プレーンテキスト)。テストと :meth:`_update_title` の共有。

        表示モードは 1 行 ``CMP-cc target = 1.1875 m`` (p.5)、編集モードは
        **日本語 2 行** (p.6)。``go enabled (n_points=N)`` に相当する行は
        p.6 の指示どおり**出さない**。
        """
        if self.series is None or self._index is None:
            return ["分散ピッキング"]
        if not self._editing:
            return [self.series.title_for(self._index)]
        n_points = self.n_points
        target = format_target(self.series.value_at(self._index))
        notice = (
            f"  [警告: 点数が {n_points} 点しかありません"
            f"(推奨 {MIN_VALID_POINTS} 点以上)]"
            if n_points < MIN_VALID_POINTS
            else ""
        )
        return [
            f"分散ピッキング [{self._index + 1}/{self.count}]"
            f"  |  ターゲット = {target} m  |  点数: {n_points}{notice}",
            HINT_LINE,
        ]

    def _update_title(self) -> None:
        lines = self.title_lines
        self.title_label.setText("\n".join(lines))
        self.setWindowTitle(lines[0])

    # -------------------------------------------------------------- 入力
    def _scene_to_data(self, scene_pos) -> tuple[float, float] | None:
        """``PickDialog._scene_to_data`` と同じ流儀。x=周波数, y=位相速度。"""
        view_box = self.image_view.view_box
        if not view_box.sceneBoundingRect().contains(scene_pos):
            return None
        point = view_box.mapSceneToView(scene_pos)
        return float(point.x()), float(point.y())

    def _on_scene_clicked(self, event) -> None:
        position = self._scene_to_data(event.scenePos())
        if position is None:
            return
        f, c = position
        if not self._editing:
            # p.5: カラーマップのクリックが編集モードへの入口 (右クリックは
            # 何もしない —— 削除の意味は編集モードの中でだけ通じる)。
            if event.button() == Qt.MouseButton.LeftButton:
                self.enter_edit_mode()
                event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.delete_nearest(f, c)
        else:
            self.add_or_move(f, c)
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        """``Ctrl+Z`` = 1 手戻す。``←`` / ``→`` は ``◁`` / ``▷``。"""
        if (
            event.key() == Qt.Key.Key_Z
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            if self._editing:
                self.undo()
                event.accept()
                return
        if not self._editing:
            if event.key() == Qt.Key.Key_Left:
                self.step(-1)
                event.accept()
                return
            if event.key() == Qt.Key.Key_Right:
                self.step(+1)
                event.accept()
                return
        super().keyPressEvent(event)

    # ---------------------------------------------------------- コマンド列
    def open_image_settings(self) -> ToolbarPopover:
        """``Image setting``: ``PgToolbar`` を小さなポップオーバーで開く。"""
        self._settings_popover.show()
        self._settings_popover.raise_()
        self._settings_popover.activateWindow()
        return self._settings_popover

    def _on_save_image(self) -> None:
        self.pg_toolbar.prompt_save_image(caption="分散イメージを画像として保存")

    def save_image(self, path: str, *, svg: bool = False, also_pdf: bool = False) -> None:
        """``PgToolbar`` の同名処理をそのまま呼ぶ。"""
        self.pg_toolbar.save_image(path, svg=svg, also_pdf=also_pdf)

    def _on_save_data(self) -> None:
        path, _chosen = QFileDialog.getSaveFileName(
            self, "ピックを保存", "", "CSV (*.csv)"
        )
        if not path:
            return
        try:
            self.save_data(path)
        except Exception as error:  # noqa: BLE001 - 握り潰さず利用者に出す
            QMessageBox.warning(self, "保存に失敗しました", str(error))

    def save_data(self, path: str) -> None:
        """**表示中 target のピック**を CSV で書き出す (p.5)。

        ``PgToolbar.save_data`` の ``CSVExporter`` ではないのは、あれが
        ``plot_item`` に載っている**全曲線** (帯・補間プレビュー・軸の
        端まで) を列にするため。ここで欲しいのは「この target の
        ``(周波数, 位相速度)``」の 2 列だけである。
        """
        f, c = self.points
        header = "frequency_hz,phase_velocity_mps"
        if self.series is not None and self._index is not None:
            header = f"# {self.series.title_for(self._index)}\n{header}"
        np.savetxt(
            path,
            np.column_stack([f, c]),
            delimiter=",",
            fmt="%.6g",
            header=header,
            comments="",
        )

    # ------------------------------------------------------------ 配置 / 窓
    def _update_buttons(self) -> None:
        """``◁`` / ``▷`` の可否。**編集中は無効** (送ると編集が消えるため)。"""
        index = self._index or 0
        enabled = self.count > 0 and not self._editing
        self.prev_button.setEnabled(enabled and index > 0)
        self.next_button.setEnabled(enabled and index < self.count - 1)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._place_buttons()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._place_buttons()

    def _place_buttons(self) -> None:
        place_arrow_buttons(
            self.prev_button,
            self.next_button,
            origin=self.plot_container.mapTo(self, QPoint(0, 0)),
            size=self.plot_container.size(),
        )

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        if not self._closed:
            self._closed = True
            self._settings_popover.close()
            self.closed.emit()
        super().closeEvent(event)

