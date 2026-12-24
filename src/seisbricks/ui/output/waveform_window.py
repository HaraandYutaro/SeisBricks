"""WaveformWindow: the modeless popup that hosts one :class:`WiggleView`
(prompt3.md タスク4, ui_compsition.pdf 2 枚目).

Container only. Every drawing decision lives in ``WiggleView``; this class
owns the window-ness (modeless ``QDialog``, title, close bookkeeping) and
the right-hand toolbar strip the PDF shows. Keeping the split at that line
is the point: replacing ``QDialog`` with a ``QDockWidget`` later is a change
to this file alone.

prompt3.md タスク4 left the toolbar strip empty for exactly this: prompt5.md
タスク3 fills it with ``PgToolbar`` — ``Save image`` / ``Save data`` /
``extent`` / ``axis`` / ``zoom`` / close, stacked vertically down the right
edge per ``ui_compsition.pdf`` 2 枚目. No independent adjustment popup exists
(prompt5.md 前提コンテキスト: AdjustDialog は作らない・廃止確定) — every one
of those controls lives inside ``toolbar_layout``.

右列は 2 種類ある (prompt25 確認事項(1), ``UImodify_v6.pdf`` p.2)
-----------------------------------------------------------------
``toolbar="pg"`` (**既定**) が上の従来どおりの ``PgToolbar``、
``toolbar="preview"`` が v6 p.2 の
:class:`~src.seisbricks.ui.output.preview_toolbar.PreviewToolbar`
(軸ボタン / 描画パレット / データの保存 / 画像を保存 の 4 種だけ) である。

**既定を従来のままにしてある**のは、v4 p.2 が
:class:`~src.seisbricks.ui.output.gather_window.GatherPreviewWindow` の
右列に ``PgToolbar`` を描いているからで、単ショットの output プレビュー窓を
開く側 (``StudioController._default_window_factory``) だけが
``"preview"`` を指定する。gather 窓は 1 行も変わらない。
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.app.geometry_frame import GeometryFrame
from src.seisbricks.app.plot_settings import PlotSettings, sanitized
from src.seisbricks.app.section_frame import SectionFrame
from src.seisbricks.app.spectrum_frame import build_spectrum_frame
from src.seisbricks.app.view_state import DISPLAY_FORMAT_NAMES, DisplayFormat
from src.seisbricks.app.waveform_frame import WaveformFrame
from src.seisbricks.ui.output.figure_capture import CaptureSource
from src.seisbricks.ui.output.geometry_window import GeometryWindow
from src.seisbricks.ui.output.image_view import ImageFrameView
from src.seisbricks.ui.output.mpl_host import MplHost
from src.seisbricks.ui.output.plot_settings_apply import (
    PlotDefaults,
    apply_plot_settings,
    data_minimums,
)
from src.seisbricks.ui.output.pg_toolbar import PgToolbar
from src.seisbricks.ui.output.preview_toolbar import PreviewToolbar
from src.seisbricks.ui.output.wiggle_view import WiggleView

TOOLBAR_WIDTH = 190

NO_SPECTRUM_REASON = "このデータではスペクトルを計算できません。"
"""スペクトルを断る理由 (v7 確認事項(2))。

``_spectra_core`` / ``_fk_core`` を持たないデータ (合成データなど) では
**窓の中央にこれを出す** —— ボタンは押せるが断る、が方針であり、
黙って空のプロットにはしない。"""

NO_GEOMETRY_REASON = "センサー位置の情報が無いため、ジオメトリを表示できません。"
"""ジオメトリを断る理由 (prompt51)。``GeometryFrame`` が作れない
(未実行・``distance``/``source`` が無い・測線が矛盾) ときに tooltip へ出す。"""


class WaveformWindow(QDialog):
    """A modeless waveform popup. Satisfies ``app.WaveformWindowHandle``."""

    closed = Signal()

    axisSelected = Signal(str)
    """``toolbar="preview"`` の軸ボタンが押された (v6 p.2)。

    **窓は Document を知らない** —— ``AxisSpec`` に書いてフレームを組み
    直すのは ``StudioController`` の仕事である (``PickDialog`` /
    ``DispersionPickingWindow`` と同じ分離、prompt25 確認事項(2))。
    ``toolbar="pg"`` の窓では一度も飛ばない。"""

    saveDataRequested = Signal()
    """``toolbar="preview"`` の ``データの保存`` が押された (v6 p.2)。

    保存先を訊いて npz を書くのも ``StudioController`` —— 窓は
    ``ExecutionResult`` を持っていない (prompt25 確認事項(3))。"""

    parameterEditRequested = Signal()
    """``toolbar="preview"`` の ``パラメータ編集`` が押された (v10 p.2/p.4)。

    ``toolbar="pg"`` の窓では一度も飛ばない。"""

    displayFormatSelected = Signal(str)
    """``toolbar="preview"`` の表示形式ボタンが押された (v7 p.1)。

    **絵はもう差し替えてある** —— 上へ出すのは ``AxisSpec.display`` に
    書き戻してもらうためだけで、``StudioController`` は ``recompute_now()``
    を呼ばない (表示形式は ViewState であって DAG ではない, 確認事項(5))。
    ``plotSettingsChanged`` とは**別の signal** である。"""

    sectionViewSelected = Signal(str)
    """``toolbar="preview"`` の断面窓 (v10 p.6) で見せる中身が切り替わった。

    ``toolbar="pg"`` の窓、および 2 つ目以降のビューを持たない断面窓では
    一度も飛ばない (``PreviewToolbar.set_section_views`` の条件と同じ)。"""

    plotSettingsChanged = Signal(object)
    """描画パレットの設定が変わった (v6 p.3, prompt26)。

    積み荷は :class:`~src.seisbricks.app.plot_settings.PlotSettings`。
    **絵はもう変えてある** —— 上へ出すのは ``AxisSpec.plot`` に書き戻して
    もらうためだけで、``StudioController`` は ``recompute_now()`` を
    呼ばない (描画設定は ViewState であって DAG ではない)。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        title: str = "波形",
        view: WiggleView | None = None,
        toolbar: str = "pg",
        section: bool = False,
    ) -> None:
        super().__init__(parent)
        # モードレス: 親ウィンドウ(左パレット・グリッド)の操作を止めない。
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        # Qt.Dialog keeps it above the main window without stealing input;
        # WA_DeleteOnClose stays off so the controller can still read the
        # handle inside its `closed` slot.
        self.setWindowTitle(title)
        self.resize(860, 560)

        self.view = view if view is not None else WiggleView(self)
        # matplotlib backend (task 5) — created lazily on the first switch
        # to it, since building a Figure per frame costs more than
        # WiggleView's incremental setData() (see set_backend()).
        self.mpl_host: MplHost | None = None

        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)
        self._stack = QStackedWidget(self)
        self._stack.addWidget(self.view)

        # v7 p.1: 表示形式は**同じ窓の中身を差し替える** (確認事項(1))。
        # スペクトルは 2 次元格子なので ``ImageFrameView`` (prompt21) が
        # そのまま描ける —— 新しいビューは書かない。``mpl_host`` と同じく
        # **初めてスペクトルを出すときに作る**: ``toolbar="pg"`` の窓
        # (gather 窓・断面窓) は表示形式を持たないので、そこに
        # ``GraphicsLayoutWidget`` を 1 枚増やす理由が無い。
        self.image_view: ImageFrameView | None = None

        # 断る理由の置き場所 (確認事項(2))。空のプロットではなく**文字**を
        # 出すので、``QLabel`` を 3 枚目として積む。
        self.message_label = QLabel("", self)
        self.message_label.setObjectName("waveformMessage")
        self.message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message_label.setWordWrap(True)
        self._stack.addWidget(self.message_label)

        # プロット列 = プロット本体 + その下のナビゲータ領域
        # (prompt18 タスク4)。既定では領域は**空で、隠されている** ——
        # レイアウトは隠されたウィジェットを勘定に入れないので、
        # 単ショットの波形ポップアップの見た目は 1 px も変わらない。
        # ``UImodify_v4.pdf`` p.2 の右列 (PgToolbar) は従来どおり
        # ウィンドウ全高に渡るので、ここには入れない。
        self.plot_column = QWidget(self)
        column = QVBoxLayout(self.plot_column)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)

        # プロットの上の見出し (v6 p.2 確認事項(6))。既定では**隠されて
        # いる** —— レイアウトは隠されたウィジェットを勘定に入れないので、
        # ``toolbar="pg"`` の窓の見た目は 1 px も変わらない。
        # ``plot_item.setTitle`` ではなく ``QLabel`` なのは、題をプロットの
        # 中に置くと prompt26 の「描画パレットのタイトル設定」と喧嘩する
        # ため (prompt23 の「題はプロットの外」と同じ理由)。
        self.heading_label = QLabel("", self.plot_column)
        self.heading_label.setObjectName("waveformHeading")
        self.heading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        heading_font = self.heading_label.font()
        heading_font.setPointSizeF(heading_font.pointSizeF() * 1.15)
        heading_font.setBold(True)
        self.heading_label.setFont(heading_font)
        self.heading_label.setVisible(False)
        column.addWidget(self.heading_label)

        column.addWidget(self._stack, stretch=1)
        self.navigator_widget = QWidget(self.plot_column)
        self.navigator_widget.setObjectName("waveformNavigator")
        self.navigator_layout = QVBoxLayout(self.navigator_widget)
        self.navigator_layout.setContentsMargins(0, 0, 0, 0)
        self.navigator_layout.setSpacing(0)
        self.navigator_widget.setVisible(False)
        column.addWidget(self.navigator_widget)
        root.addWidget(self.plot_column, stretch=1)

        self.toolbar_widget = QWidget(self)
        self.toolbar_widget.setObjectName("waveformToolbar")
        self.toolbar_widget.setFixedWidth(TOOLBAR_WIDTH)
        self.toolbar_layout = QVBoxLayout(self.toolbar_widget)
        self.toolbar_layout.setContentsMargins(0, 0, 0, 0)
        self.toolbar_layout.setSpacing(6)

        if toolbar not in ("pg", "preview"):
            raise ValueError(f"unknown toolbar: {toolbar!r}")
        self.toolbar_kind = toolbar

        self.pg_toolbar: PgToolbar | None = None
        """右列そのものの ``PgToolbar`` —— ``toolbar="pg"`` のときだけ。

        ``"preview"`` では ``None`` が入る (属性の有無で分岐させない)。
        描画設定は消えたわけではなく ``描画パレット`` の中に居るので、
        そちらは ``preview_toolbar.pg_toolbar`` から引ける。"""
        self.preview_toolbar: PreviewToolbar | None = None
        """v6 p.2 の右列 —— ``toolbar="preview"`` のときだけ。"""

        self._section_mode = bool(section)
        """断面窓 (v9 p.3) か —— ``view=`` に ``ImageFrameView`` を差して
        開かれた窓である。``_display_format`` とは**別のフラグ**にする
        (断面は「表示形式」を持たない, plan29 §13 (1))。"""

        if toolbar == "preview":
            self.preview_toolbar = PreviewToolbar(
                self.view, window=self, parent=self.toolbar_widget
            )
            if self._section_mode:
                # 軸ボタンと表示形式は出さない (v9 p.3 の右列は 3 つだけ)。
                self.preview_toolbar.set_section_mode(True)
            self.preview_toolbar.axisSelected.connect(self.axisSelected)
            self.preview_toolbar.displayFormatSelected.connect(
                self._on_display_format_selected
            )
            self.preview_toolbar.saveDataRequested.connect(self.saveDataRequested)
            self.preview_toolbar.parameterEditRequested.connect(
                self.parameterEditRequested
            )
            self.preview_toolbar.plotSettingsApplied.connect(
                self._on_plot_settings_applied
            )
            self.preview_toolbar.sectionViewSelected.connect(
                self.sectionViewSelected
            )
            self.preview_toolbar.geometryRequested.connect(self.open_geometry)
            self.toolbar_layout.addWidget(self.preview_toolbar)
            self.heading_label.setVisible(True)
            # 題が 2 つ出ないように、プロットの内側の題は消す (確認事項(6))。
            # ``WaveformFrame.title`` 自体は変えない —— gather 窓と
            # ``MplHost`` が同じ文字列を見ている。
            if hasattr(self.view, "set_title_enabled"):
                self.view.set_title_enabled(False)
        else:
            self.pg_toolbar = PgToolbar(
                self.view, window=self, parent=self.toolbar_widget
            )
            self.toolbar_layout.addWidget(self.pg_toolbar)
        # 保存は「いま見えている絵」を写す (スペクトル・matplotlib 表示も)。
        (
            self.pg_toolbar
            if self.pg_toolbar is not None
            else self.preview_toolbar.pg_toolbar
        ).set_capture_source(self._capture_source)
        root.addWidget(self.toolbar_widget)

        self._closed = False

        self._plot_settings = PlotSettings()
        """描画パレットの設定 (v6 p.3)。既定は「全部自動」。"""

        self._backend = "pyqtgraph"
        """どちらの絵で波形を描くか。``_stack`` の現在ページからは読めない
        —— スペクトル表示中は 3 枚目 (``ImageFrameView``) が出ているので、
        「いま何が見えているか」と「波形をどちらで描くか」は別に覚える
        (v7 確認事項(1): 表示形式は**窓の中身の差し替え**である)。"""

        self._display_format: DisplayFormat = "waveform"
        """いま出している絵 (v7 p.1)。既定は波形 = 今までどおり。"""

        self._spectrum_source: object | None = None
        """スペクトルの計算元 (チェーンの出力)。``StudioController`` が
        :meth:`set_spectrum_source` で渡す —— 窓は ``ExecutionResult`` を
        持たないままで、``_spectra_core`` を持つオブジェクト 1 つだけを
        受け取る (prompt25 確認事項(3) の分離を崩さない)。"""

        self._plot_settings_touched = False
        """一度でも非既定の設定を掛けたか。

        既定のまま一度も触られていない窓には :func:`apply_plot_settings` を
        **掛けない** —— 掛けると空欄の軸が ``enableAutoRange`` になり、
        ``WiggleView.set_frame`` が計算した ``[min-merge, max+merge]`` の
        レンジが上書きされてしまう。「触られるまで従来どおり」であることが
        prompt26 の回帰条件である。``元に戻す`` のときだけは掛ける必要が
        あるので (自動へ戻す指示そのものだから)、掛けた事実を覚えておく。
        """

        self._default_cmap: str = ""
        """v10 p.7: この窓の既定カラーマップ (空 = 従来どおり ``jet``)。

        :meth:`set_default_cmap` が窓を開く側 (``MainWindow``) から
        差し込む。``NMO correction result`` だけ ``"gray"`` になる。
        """

        self._geometry_frame: GeometryFrame | None = None
        """最後に ``set_geometry_frame`` で受けた材料 (prompt51 D5)。"""
        self.geometry_window: GeometryWindow | None = None
        """押すたびに開く別窓。初回 ``open_geometry`` で作り、以後は再利用
        する (D7)。"""

    # -- 下段ナビゲータ (prompt18 タスク4) --------------------------------
    def set_navigator(self, widget: QWidget) -> None:
        """プロットの下に 1 つウィジェットを置く (``TargetBar`` の席)。

        サブクラス専用の入口。基底クラスがこれを自分で呼ぶことはない ——
        既存の ``WaveformWindow`` にナビゲータが出ないことが回帰条件。
        """
        self.navigator_layout.addWidget(widget)
        self.navigator_widget.setVisible(True)

    @property
    def has_navigator(self) -> bool:
        return self.navigator_layout.count() > 0

    # -- WaveformWindowHandle -----------------------------------------
    def set_frame(self, frame: WaveformFrame) -> None:
        self.view.set_frame(frame)
        if self.mpl_host is not None:
            self.mpl_host.set_frame(frame)
        if self.preview_toolbar is None:
            self.setWindowTitle(frame.title or "波形")
            return
        if self._section_mode:
            # 断面 (``SectionFrame``) には ``name`` も表示形式も無い ——
            # 題は ``title``、絵はいつでも 1 枚だけである。
            self.setWindowTitle(frame.title or "断面")
            self._refresh_heading()
            self._apply_plot_settings()
            return
        # v6 p.2: 窓枠の題は ``{sg.name}`` だけ。軸は見出しの側にある。
        self.setWindowTitle(frame.name or "波形")
        self._refresh_heading()
        # ``WiggleView.set_frame`` はラベルもレンジも毎回書き直すので、
        # 描画設定は**そのあと**に掛け直す。軸ボタン (prompt25) で軸を
        # 変えるたびにラベルが戻ってしまうのを防ぐ 1 か所 (確認事項(7))。
        self._apply_plot_settings()
        if self._display_format != "waveform":
            # スペクトルは**この frame の軸**で計算する (v7)。軸ボタンで
            # 軸を変えたら、絵もその軸のスペクトルに差し替わる。
            self._show_spectrum()

    # -- 描画パレット (v6 p.3, prompt26) ----------------------------------
    @property
    def plot_settings(self) -> PlotSettings:
        return self._plot_settings

    def set_default_cmap(self, name: str) -> None:
        """v10 p.7: この窓の既定カラーマップを差し込む (``MainWindow`` 専用)。

        自分で覚えるだけでなく、``描画パレット`` のフォームにも
        揃える —— 開いたときの欄の初期選択がここで決まる。
        """
        self._default_cmap = name
        if self.preview_toolbar is not None:
            self.preview_toolbar.plot_settings_dialog.set_default_cmap(name)

    def set_plot_settings(self, settings: PlotSettings) -> None:
        """設定を丸ごと差し替えて掛け直す (プロジェクト復元の入口)。

        フォームの欄も揃える —— 復元した設定が絵にだけ効いていて、
        パレットを開くと空、では辻褄が合わない。
        """
        self._plot_settings = settings
        if self.preview_toolbar is not None:
            self.preview_toolbar.set_plot_settings(settings)
        if not settings.is_default:
            self._plot_settings_touched = True
        self._refresh_heading()
        self._reapply()

    def _on_plot_settings_applied(self, settings: PlotSettings) -> None:
        """``変更を適用`` / ``元に戻す`` が通った (フォームは検証済み)。

        (a) 見出しを更新し、(b) ``PlotItem`` に掛け、(c) 上へ出す
        (タスク5)。並びはこの順でなければならない —— 見出しは
        ``QLabel``、レンジは ``ViewBox`` と行き先が別なので、片方だけ
        更新して戻る道を作らない。
        """
        self._plot_settings = settings
        if not settings.is_default:
            self._plot_settings_touched = True
        self._refresh_heading()
        self._reapply()
        self.plotSettingsChanged.emit(settings)

    def _reapply(self) -> None:
        """設定が丸ごと変わったあとの掛け直し。

        スペクトルは**組み直す** —— 周波数の範囲 (Y 軸の上端・下端) は
        表示のレンジであると同時に**計算の範囲**でもあるため (確認事項(4))、
        ``PlotItem`` に掛け直すだけでは「上端を 120 Hz にしたのに 25 kHz
        まで計算したまま」になる。波形はレンジを変えても中身が変わらない
        ので、従来どおり掛け直すだけでよい。
        """
        if self._display_format == "waveform":
            self._apply_plot_settings()
        else:
            self._show_spectrum()

    def _refresh_heading(self) -> None:
        """見出し = タイトル欄。空なら ``{name} axis:[X]`` に戻す (確認事項(2))。

        ``plot_item.setTitle`` は使わない (題が 2 つ出る)。
        ``WaveformFrame.title`` も書き換えない。
        """
        if self.preview_toolbar is None:
            return
        if self._section_mode:
            # 断面の自動見出しは ``SectionFrame.title``。``self.view`` が
            # その ``ImageFrameView`` である (``image_view`` ではない)。
            frame = getattr(self.view, "frame", None)
            automatic = frame.title if frame is not None else ""
            self.heading_label.setText(self._plot_settings.title or automatic)
            return
        if self._display_format == "waveform":
            frame = self.view.frame
            automatic = build_heading(frame) if frame is not None else ""
        else:
            # スペクトルの自動見出しは ``SectionFrame.title``
            # (``{name} axis:[Z] 周波数スペクトル``)。ここでも題は 1 つ
            # だけ —— ``ImageFrameView`` の内側の題は下で消してある。
            section = self.section_frame
            automatic = section.title if section is not None else ""
        self.heading_label.setText(self._plot_settings.title or automatic)

    def _sanitized_plot_settings(
        self, frame: WaveformFrame | None
    ) -> tuple[PlotSettings, PlotDefaults]:
        """いまの ``self._plot_settings`` を、この ``frame`` に掛けられる形に
        する (prompt27 タスク1: pyqtgraph 側にも matplotlib 側にも**同じ**
        ものを掛けるための 1 か所 ―― 2 backend が食い違わないようにする)。

        ``log_unsupported`` は ``WiggleView`` (塗りを ``QGraphicsPathItem``
        で描く) の制約なので、``MplHost`` (matplotlib は log を素直に描け
        る) にとっては本来より保守的な判定になりうるが、2 backend で判断を
        分けない方を優先する (小さな追加判定ロジックを持ち込まない)。
        """
        defaults = PlotDefaults(
            x_label=frame.x_label if frame is not None else "",
            y_label=frame.y_label if frame is not None else "",
        )
        data_min_x, data_min_y = data_minimums(self.view.plot_item)
        # 保存済みプロジェクトから戻ってきた ``log`` が、塗りで描く
        # ``WiggleView`` に掛かることがある。フォームは断るが、こちらは
        # 黙って壊れた絵を出すより線形で出す (``sanitized`` の docstring)。
        sanitized_settings = sanitized(
            self._plot_settings,
            data_min_x=data_min_x,
            data_min_y=data_min_y,
            log_unsupported=getattr(self.view, "log_unsupported_axes", {}),
        )
        return sanitized_settings, defaults

    def _apply_plot_settings(self) -> None:
        """設定を ``PlotItem`` / ``MplHost`` に掛け直す (フレームが入る
        たびに 1 か所で)。"""
        if self.preview_toolbar is None or not self._plot_settings_touched:
            return
        if self._section_mode:
            self._apply_section_plot_settings()
            return
        if self._display_format != "waveform":
            self._apply_image_plot_settings()
            return
        frame = self.view.frame
        sanitized_settings, defaults = self._sanitized_plot_settings(frame)
        apply_plot_settings(self.view.plot_item, sanitized_settings, defaults=defaults)
        if self.mpl_host is not None and frame is not None:
            # 空欄 (自動) へ戻ったときのために、掛け直す前に一度素の状態
            # へ作り直す ―― pyqtgraph の ``enableAutoRange`` に相当する
            # 操作が matplotlib の ``Axes`` には無いため (``set_frame`` が
            # 決め直す xlim/ylim の上に、指定された値だけを重ねる)。
            self.mpl_host.set_frame(frame)
            self.mpl_host.apply_settings(sanitized_settings, defaults=defaults)
        if self._plot_settings.is_default:
            # 「完全に自動へ戻した」ので、次のフレームからは掛けない
            # (``set_frame`` が決めるレンジをまた上書きしないため)。
            self._plot_settings_touched = False

    # -- 表示形式 (v7 p.1, 確認事項(1)(2)) ---------------------------------
    @property
    def display_format(self) -> DisplayFormat:
        """いま出している絵 (``"waveform"`` / ``"spectrum"`` / ``"fk"``)。"""
        return self._display_format

    def set_spectrum_source(self, data: object | None) -> None:
        """スペクトルの計算元を渡す (``StudioController`` が実行のたびに)。

        窓が持つのは ``_spectra_core`` / ``_fk_core`` を生やしている
        オブジェクト**そのもの 1 つ**だけで、``ExecutionResult`` でも
        ``Document`` でもない。すでにスペクトルを出している最中に新しい
        結果が来たら、その場で描き直す (波形の ``set_frame`` と同じ)。
        """
        self._spectrum_source = data
        if self._display_format != "waveform":
            self._show_spectrum()

    # -- ジオメトリ (prompt51) --------------------------------------------
    def set_geometry_frame(self, frame: GeometryFrame | None) -> None:
        """ジオメトリの材料を渡す (``StudioController`` が実行のたびに)。

        ボタンの可否は材料の有無で決める。すでに別窓が開いていれば
        その場で描き直す (``set_spectrum_source`` と同じ分離)。
        """
        self._geometry_frame = frame
        if self.preview_toolbar is not None:
            self.preview_toolbar.set_geometry_available(
                frame is not None,
                reason="" if frame is not None else NO_GEOMETRY_REASON,
            )
        if self.geometry_window is not None:
            self.geometry_window.set_frame(frame)

    @property
    def geometry_frame(self) -> GeometryFrame | None:
        return self._geometry_frame

    def open_geometry(self) -> GeometryWindow | None:
        """``ジオメトリ`` ボタンが押された。別窓を出す (1 つだけ再利用, D7)。"""
        if self._geometry_frame is None:
            return None
        if self.geometry_window is None:
            self.geometry_window = GeometryWindow(
                self, title=f"ジオメトリ — {self.windowTitle()}"
            )
        self.geometry_window.set_frame(self._geometry_frame)
        self.geometry_window.show()
        self.geometry_window.raise_()
        self.geometry_window.activateWindow()
        return self.geometry_window

    def set_display_format(
        self, fmt: DisplayFormat, frame: WaveformFrame | None = None
    ) -> None:
        """窓の中身を ``fmt`` の絵に差し替える (**別窓は出さない**)。

        :param fmt: ``"waveform"`` なら従来の ``WiggleView`` /
            ``MplHost`` (backend に従う)、スペクトルなら
            :class:`ImageFrameView`。
        :param frame: 波形のフレーム。渡されたときだけ ``set_frame``
            相当に差し替える (プロジェクト復元の入口が
            ``set_plot_settings`` と同じ形で呼べるようにするため)。

        ``build_spectrum_frame`` が ``None`` を返したら **絵は差し替えず**、
        窓の中央に理由を出す (確認事項(2): 黙って空のプロットにしない)。
        表示形式そのものは切り替わったままにする —— 押せるが断る、である。
        """
        self._display_format = fmt if fmt in DISPLAY_FORMAT_NAMES else "waveform"
        if self.preview_toolbar is not None:
            self.preview_toolbar.set_display_format(self._display_format)
        if frame is not None:
            self.set_frame(frame)
        if self._display_format == "waveform":
            self._show_waveform()
        else:
            self._show_spectrum()

    def _show_waveform(self) -> None:
        """波形へ戻す。どちらのビューを出すかは backend が決める。"""
        self.set_backend(self.backend)
        self._refresh_heading()

    def _show_spectrum(self) -> None:
        """スペクトルを組み直して出す (計算できなければ理由を出す)。

        周波数の範囲は**描画パレットの Y 軸**が決める (確認事項(4))。
        空欄なら ``None`` を渡し、``build_spectrum_frame`` が ``fs/2`` まで
        取る —— フォームの「空欄 = 自動」がそのまま計算の既定になる。
        """
        frame = self.view.frame
        section = build_spectrum_frame(
            self._spectrum_source,
            axis=str(frame.axis) if frame is not None else "z",
            kind=self._display_format,
            freq=_freq_range(self._plot_settings),
        )
        if section is None:
            self._show_message(NO_SPECTRUM_REASON)
            return
        view = self._ensure_image_view()
        view.set_frame(section)
        self._stack.setCurrentWidget(view)
        self._refresh_heading()
        self._apply_plot_settings()

    def _capture_source(self) -> CaptureSource | None:
        """画像保存の取り込み元 (いま ``_stack`` に見えている絵)。"""
        current = self._stack.currentWidget()
        if self.image_view is not None and current is self.image_view:
            return CaptureSource(
                self.image_view.plot_item, base=self.image_view, settings=self._plot_settings
            )
        if self.mpl_host is not None and current is self.mpl_host:
            axes = self.mpl_host.figure.axes
            if not axes:
                return None
            ax = axes[0]
            return CaptureSource(
                self.view.plot_item,
                base=self.view,
                settings=self._plot_settings,
                view_range=(
                    tuple(sorted(ax.get_xlim())),
                    tuple(sorted(ax.get_ylim())),
                ),
            )
        if current is self.view:
            return CaptureSource(
                self.view.plot_item, base=self.view, settings=self._plot_settings
            )
        return None  # 理由の表示など

    def _ensure_image_view(self) -> ImageFrameView:
        if self.image_view is None:
            self.image_view = ImageFrameView(self, cmap="jet")
            if self.preview_toolbar is not None:
                # 題は窓の見出し (``heading_label``) に出すので、プロットの
                # 内側の題は消す —— ``WiggleView`` に対してやっているのと
                # 同じこと (題が 2 つ出ない, prompt26 確認事項(2))。
                self.image_view.set_title_enabled(False)
            self._stack.addWidget(self.image_view)
        return self.image_view

    def _show_message(self, text: str) -> None:
        """窓の中央に理由を出す (絵は差し替えない)。"""
        self.message_label.setText(text)
        self._stack.setCurrentWidget(self.message_label)

    def _on_display_format_selected(self, fmt: str) -> None:
        """表示形式ボタンが押された: 絵を差し替えて 1 回だけ上へ出す。

        ``plotSettingsChanged`` は**飛ばさない** —— 描画設定は 1 つも
        変わっていない (別の signal である)。
        """
        self.set_display_format(fmt)  # type: ignore[arg-type]
        self.displayFormatSelected.emit(self._display_format)

    @property
    def section_frame(self) -> SectionFrame | None:
        """いまスペクトルとして描いている 2 次元格子 (無ければ ``None``)。"""
        return self.image_view.frame if self.image_view is not None else None

    def _apply_image_plot_settings(self) -> None:
        """スペクトル側 (``ImageFrameView``) へ掛ける (v7 タスク7)。

        戻り先のラベルは ``SectionFrame`` 由来 (``チャンネル`` /
        ``周波数(Hz)`` / ``振幅``) —— 波形の ``WaveformFrame`` ではない。
        ``image_view=`` を渡すのはここだけで、カラーマップとカラーバーが
        効くのもここだけである (波形には掛からない, 確認事項(4))。
        """
        view = self.image_view
        section = self.section_frame
        if view is None or section is None:
            return
        defaults = PlotDefaults(
            x_label=section.x_label,
            y_label=section.y_label,
            colorbar_label=section.value_label,
            cmap=self._default_cmap,
        )
        data_min_x, data_min_y = data_minimums(view.plot_item)
        apply_plot_settings(
            view.plot_item,
            sanitized(
                self._plot_settings,
                data_min_x=data_min_x,
                data_min_y=data_min_y,
                log_unsupported=getattr(view, "log_unsupported_axes", {}),
            ),
            defaults=defaults,
            image_view=view,
        )

    def _apply_section_plot_settings(self) -> None:
        """断面窓 (v9 p.3) へ掛ける —— 宛先は ``self.view`` である。

        :meth:`_apply_image_plot_settings` の写しだが、見るのが
        ``self.image_view`` (表示形式で作られるスペクトル用のビュー) では
        なく、``view=`` で外から差された ``ImageFrameView`` である点だけが
        違う (plan29 §13 (1) の穴)。``image_view=`` を渡すのを忘れると
        カラーマップとカラーバーが効かない。
        """
        view = self.view
        section = getattr(view, "frame", None)
        if section is None:
            return
        defaults = PlotDefaults(
            x_label=section.x_label,
            y_label=section.y_label,
            colorbar_label=section.value_label,
            cmap=self._default_cmap,
        )
        data_min_x, data_min_y = data_minimums(view.plot_item)
        apply_plot_settings(
            view.plot_item,
            sanitized(
                self._plot_settings,
                data_min_x=data_min_x,
                data_min_y=data_min_y,
                log_unsupported=getattr(view, "log_unsupported_axes", {}),
            ),
            defaults=defaults,
            image_view=view,
        )

    def set_stale(self, stale: bool) -> None:
        self.view.set_stale(stale)

    # -- 表示する軸 (v6 p.2, ``toolbar="preview"`` のみ) ------------------
    def set_axes(self, axes: Sequence[str], *, current: str | None = None) -> None:
        """右列の軸ボタンを作り直す。``"pg"`` の窓では**何もしない**。"""
        if self.preview_toolbar is not None:
            self.preview_toolbar.set_axes(axes, current=current)

    def current_axis(self) -> str | None:
        return (
            self.preview_toolbar.current_axis()
            if self.preview_toolbar is not None
            else None
        )

    def set_save_data_enabled(self, enabled: bool, *, reason: str = "") -> None:
        """``データの保存`` の可否 (``save()`` を持たないデータでは押せない)。"""
        if self.preview_toolbar is not None:
            self.preview_toolbar.set_save_data_enabled(enabled, reason=reason)

    # -- 表示レンジの退避・復元 -------------------------------------------
    def view_range(self) -> list[list[float]]:
        """今の ``ViewBox`` のレンジ (``[[xmin, xmax], [ymin, ymax]]``)。

        ``GatherPreviewWindow.show_index`` が target を送るときに使って
        いたものを基底クラスへ上げた (prompt25 確認事項(2)) —— 軸を
        切り替えるときも**同じデータの別成分**なので、``WiggleView.
        set_frame`` が毎回掛ける自動レンジで拡大表示が飛ぶのは困る。
        """
        return [list(axis) for axis in self.view.view_box.viewRange()]

    def set_view_range(self, view_range: list[list[float]]) -> None:
        self.view.view_box.setRange(
            xRange=view_range[0], yRange=view_range[1], padding=0
        )

    # -- backend switch (task 5: pyqtgraph / matplotlib) ------------------
    def set_backend(self, backend: str) -> None:
        """Switch the visible content; ``WiggleView`` keeps receiving every
        frame regardless (it stays authoritative for ``frame``/``is_stale``).

        スペクトルを出している間は**ページを切り替えない** (v7) ——
        backend は「波形をどちらで描くか」の選択であり、いま見えている絵は
        ``ImageFrameView`` だからである。覚えておいて、波形へ戻った瞬間に
        効かせる (``_show_waveform``)。
        """
        if backend not in ("pyqtgraph", "matplotlib"):
            raise ValueError(f"unknown backend: {backend!r}")
        self._backend = backend
        if self._display_format != "waveform":
            return
        if backend == "matplotlib":
            if self.mpl_host is None:
                self.mpl_host = MplHost(self)
                self._stack.addWidget(self.mpl_host)
                if self.view.frame is not None:
                    self.mpl_host.set_frame(self.view.frame)
                    # 既に描画パレットで非既定の設定が掛かっているなら、
                    # 初めて matplotlib へ切り替えた瞬間にもそれを反映する
                    # (prompt27 タスク1: 遅延生成の抜け穴を塞ぐ)。
                    if self.preview_toolbar is not None and self._plot_settings_touched:
                        sanitized_settings, defaults = self._sanitized_plot_settings(
                            self.view.frame
                        )
                        self.mpl_host.apply_settings(
                            sanitized_settings, defaults=defaults
                        )
            self._stack.setCurrentWidget(self.mpl_host)
        else:
            self._stack.setCurrentWidget(self.view)

    @property
    def backend(self) -> str:
        """波形をどちらで描くか (**いま見えている絵とは別**, 上を参照)。"""
        return self._backend

    # -- window bookkeeping -------------------------------------------
    @property
    def frame(self) -> WaveformFrame | None:
        return self.view.frame

    @property
    def is_stale(self) -> bool:
        return self.view.is_stale

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        if not self._closed:
            self._closed = True
            if self.mpl_host is not None:
                self.mpl_host.clear()  # release the embedded Figure
            if self.preview_toolbar is not None:
                # 描画パレットを置き去りにしない (DispersionPickingWindow
                # が ``_settings_popover`` にしているのと同じ後始末)。
                self.preview_toolbar.close_popover()
            if self.geometry_window is not None:
                self.geometry_window.close()
            self.closed.emit()
        super().closeEvent(event)


def _freq_range(settings: PlotSettings) -> tuple[float, float]:
    """描画パレットの Y 軸 → スペクトルの周波数範囲 (確認事項(4))。

    **両方埋まっているときだけ**ユーザ指定の範囲になる。片方だけの指定は
    :func:`~src.seisbricks.app.plot_settings.view_range` と同じく
    「自動」に落とす —— 半端な範囲でスペクトルを切り出すと、絵のレンジと
    計算の範囲が食い違って「上端を打ったのに何も変わらない」ように見える。
    「自動」の既定は ``[1, 400]`` Hz —— ``fs/2`` より狭ければ
    ``_spectra_core``/``_fk_core`` 側が自分で ``fs/2`` にクリップする。
    """
    axis = settings.y
    if axis.lo is None or axis.hi is None:
        return (1.0, 400.0)
    low, high = sorted((float(axis.lo), float(axis.hi)))
    return (low, high)


def build_heading(frame: WaveformFrame) -> str:
    """プロットの上の見出し (v6 p.2 確認事項(6): ``{name} axis:[{AXIS}]``)。

    ``analysis`` は出さない —— p.2 の見出しに無い。軸を大文字にするのは
    ``app/waveform_frame.py`` の ``_build_title`` の慣行に揃えたもの。
    """
    return f"{frame.name} axis:[{str(frame.axis).upper()}]"
