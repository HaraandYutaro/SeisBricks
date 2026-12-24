"""PreviewToolbar: output プレビュー窓の右列 (prompt25 タスク2, v6 p.2)。

p.2 左欄の思想は 1 行である ——「**できるだけ見えるコマンドは少なくする**」。
``PgToolbar`` が並べていた zoom / extent / axis / backend / ``×`` は全部
消え、右列に残るのは 4 種だけになる (v7 p.1 で ``表示形式`` が加わって 5 種):

1. ``表示する軸`` …… データが実際に持っている軸 (:func:`valid_axes_of`)
   ぶんのボタンを :data:`AXIS_ORDER` 順に 1 列。表示中の 1 つが「選択」
   (濃い青)、残りが「非選択」(水色) で、**選択は常にちょうど 1 つ**;
2. ``表示形式`` …… 軸ボタンの**すぐ下** (v7 p.1)。``波形`` /
   ``周波数スペクトル`` / ``fkスペクトル`` の 3 つを同じ組み方・同じ色で
   1 列に積む。ここも**選択は常にちょうど 1 つ**で、既定は ``波形``
   (= 今までどおりの見た目)。新しい色は持ち込まない —— p.1 の図の
   マゼンタはモックの色であって指定ではない (prompt27 読み取り 2);
3. ``描画パレット`` …… 描画設定のフォーム
   (:class:`~src.seisbricks.ui.output.plot_settings_dialog.PlotSettingsDialog`
   —— v6 p.3 の「タイトル / X 軸 / Y 軸」)。地味に置く;
4. ``データの保存`` …… npz。地味に置く。窓は :attr:`saveDataRequested`
   を出すだけで、書くのは ``StudioController`` である —— 窓は
   ``ExecutionResult`` を持っていない (``PickDialog`` と同じ分離);
5. ``画像を保存`` …… **緑背景・白文字・大きめ**で右下 (p.2 赤字)。
6. ``ジオメトリ`` …… ``表示形式`` の下。既定は非表示で、単ショット波形窓
   だけが出す (prompt51)。

``×`` は**作らない**。窓枠の × があるので 2 つ要らない (p.2 の図でも
右上に 1 つだけ)。

配色の出典
----------
濃い青 / 水色 / 枠 / 文字は ``ui/grid_view/items.py`` の既存定数の**写し**
であり、選び直したものではない (``dispersion_window.py`` が
``rayleigh_manual_pick_plotter.py`` の ``_DEFAULT_*`` を写しているのと同じ
流儀)。緑だけは既存の色定数に無いのでここで決めている。
"""

from __future__ import annotations

from typing import Any, Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.app.axis_resolution import AXIS_ORDER, resolve_preview_axis
from src.seisbricks.app.plot_settings import PlotSettings
from src.seisbricks.app.view_state import (
    DISPLAY_FORMAT_NAMES,
    DISPLAY_FORMATS,
    DisplayFormat,
)
from src.seisbricks.ui.output.plot_settings_apply import data_minimums
from src.seisbricks.ui.output.plot_settings_dialog import (
    MATPLOTLIB_NOTE,
    PlotSettingsDialog,
)
from src.seisbricks.ui.output.toolbar_popover import ToolbarPopover

__all__ = ["PreviewToolbar"]

# -- 配色 (出典: src/seisbricks/ui/grid_view/items.py) --------------------
_AXIS_FILL_SELECTED = "#3a76c8"  # _DROP_INDICATOR = QColor(58, 118, 200) = 濃い青
_AXIS_FILL = "#c6dbf6"  # _HEADER_FILL_SELECTED = QColor(198, 219, 246) = 水色
_AXIS_BORDER = "#96a3b6"  # _HEADER_BORDER = QColor(150, 163, 182)
_AXIS_TEXT = "#20242c"  # _TEXT = QColor(32, 36, 44)

_SAVE_IMAGE_GREEN = "#2e8b57"
"""``画像を保存`` の緑 (p.2 赤字「大きめの目立つボタン」)。

既存の色定数に緑は無い —— ``ui/palette/filter_response_view.py`` の
``_FILL_COLOR`` (黄緑・半透明) はプロットの塗りであってボタン色ではない。
``seagreen``: 白文字とのコントラスト比が 4.5:1 を超える濃さで、かつ
警告色 (``items.WARNING_COLOR``) とも選択色 (青) とも衝突しない。
"""
_SAVE_IMAGE_GREEN_HOVER = "#257146"  # 押下・ホバー時に一段濃く

_AXIS_BUTTON_STYLE = f"""
QPushButton {{
    background-color: {_AXIS_FILL};
    color: {_AXIS_TEXT};
    border: 1px solid {_AXIS_BORDER};
    padding: 6px 4px;
    font-weight: 600;
}}
QPushButton:checked {{
    background-color: {_AXIS_FILL_SELECTED};
    color: white;
}}
"""

_SAVE_IMAGE_STYLE = f"""
QPushButton {{
    background-color: {_SAVE_IMAGE_GREEN};
    color: white;
    border: 1px solid {_SAVE_IMAGE_GREEN_HOVER};
    font-weight: 700;
}}
QPushButton:hover {{ background-color: {_SAVE_IMAGE_GREEN_HOVER}; }}
QPushButton:disabled {{ background-color: #9bbfab; color: #eef4f0; }}
"""

_SAVE_IMAGE_HEIGHT_RATIO = 1.5
"""``画像を保存`` の高さ (p.2 赤字「大きめ」)。地味な 2 つの 1.5 倍。"""


class PreviewToolbar(QWidget):
    """v6 p.2 の右列。``WaveformWindow(toolbar="preview")`` が載せる。"""

    axisSelected = Signal(str)
    """軸ボタンが押された。**押した本人は何も描き替えない** ——
    ``AxisSpec`` は ViewState なので、書き込みとフレームの組み直しは
    ``StudioController`` の仕事である (prompt25 確認事項(2))。"""

    displayFormatSelected = Signal(str)
    """表示形式のボタンが押された (v7 p.1)。積み荷は ``DisplayFormat``。

    軸ボタンと**同じ分離**である —— 窓は「押された」と言うだけで、絵を
    差し替えるのは ``WaveformWindow``、``AxisSpec.display`` に書くのは
    ``StudioController`` (prompt25 確認事項(2))。"""

    saveDataRequested = Signal()
    """``データの保存`` が押された。保存先を訊いて npz を書くのは
    ``StudioController`` (窓は ``ExecutionResult`` を持っていない)。"""

    plotSettingsApplied = Signal(object)
    """描画パレットの ``変更を適用`` / ``元に戻す`` が通った (v6 p.3)。

    積み荷は :class:`~src.seisbricks.app.plot_settings.PlotSettings`。
    ここも「押された」と言うだけ —— 見出しと ``PlotItem`` を触るのは
    ``WaveformWindow``、``AxisSpec`` に書くのは ``StudioController``。
    """

    parameterEditRequested = Signal()
    """v10 p.2/p.4:「CMP(NMO)パラメータ編集」が押された。

    **押しただけでは何も起きない** —— 何の欄を出すかは stage が決めることなので、
    受けるのは ``MainWindow`` である (View は Document を書かない, plan30 §7)。
    """

    sectionViewSelected = Signal(str)
    """v10 p.6: 断面結果窓で見せる中身が切り替わった (``"reflection"`` など)。"""

    geometryRequested = Signal()
    """``ジオメトリ`` ボタンが押された (prompt51)。

    押した本人は何も描かない —— 材料 (``GeometryFrame``) を持っているのは
    ``WaveformWindow`` で、それを別窓 (``GeometryWindow``) に渡すのも
    ``WaveformWindow`` の仕事である (軸ボタンと同じ分離)。"""

    def __init__(
        self, view: Any, *, window: QWidget, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._view = view
        self._window = window
        self._axis_buttons: dict[str, QPushButton] = {}
        self._current_axis: str | None = None
        self._section_view_buttons: dict[str, QPushButton] = {}
        self._current_section_view: str | None = None
        self._display_buttons: dict[str, QPushButton] = {}
        self._current_display: DisplayFormat = "waveform"
        self._section_mode = False
        """断面窓 (v9 p.3) か。既定は偽 = 従来どおりの波形プレビュー。"""
        self._geometry_offered = False
        """``set_geometry_available`` が一度でも呼ばれたか (prompt51 D4)。

        呼ばれていない窓 (断面窓 2 種) では見出し・ボタンを常に隠す。"""
        self._palette_display_format: DisplayFormat | None = None
        """v10 p.3/p.5: ``描画パレット`` が出す形式を断面既定より優先する。

        ``None`` なら :meth:`open_plot_settings` の従来の三項式に落ちる。
        """

        # ``描画パレット`` の中身 (v6 p.3 のフォーム)。**先に**組むのは
        # prompt25 と同じ理由 —— 一度も押されなくても存在していること。
        self.plot_settings_dialog = PlotSettingsDialog(window)
        self.plot_settings_dialog.settingsApplied.connect(self.plotSettingsApplied)
        self.plot_settings_dialog.backendSelected.connect(self._on_backend_selected)

        # ``PgToolbar`` は消えたのではなく、**画像の保存の実装**として
        # 残っている (``画像を保存`` が ``prompt_save_image`` を呼ぶ)。
        # prompt26 で ``描画パレット`` が開くのはもうこちらではないので、
        # このポップオーバーは**押しても出てこない** —— zoom / extent /
        # axis の置き場所としてだけ生きている。``backend`` の切り替えは
        # フォームの下端のリストへ移した (:meth:`_on_backend_selected`)。
        self.popover = ToolbarPopover(
            window, view, title="描画設定", show_backend=True, backend_target=window
        )
        self.pg_toolbar = self.popover.toolbar
        """``画像を保存`` の実装と、zoom / extent / axis / backend の置き場所。"""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.axis_label = QLabel("表示する軸", self)
        layout.addWidget(self.axis_label)

        # 軸ボタンは 1 列に**隙間なく**積む (p.2 赤字「1 列に配置」——
        # 図でも 3 つが 1 つの枠を分け合っている)。
        self.axis_container = QWidget(self)
        self.axis_layout = QVBoxLayout(self.axis_container)
        self.axis_layout.setContentsMargins(0, 0, 0, 0)
        self.axis_layout.setSpacing(0)
        layout.addWidget(self.axis_container)

        # v7 p.1: 「表示する軸」の**直下**に「表示形式」。見出しも組み方も
        # 色も軸ボタンの写しで、違うのは字面が日本語であることだけ。
        self.display_label = QLabel("表示形式", self)
        layout.addWidget(self.display_label)

        self.display_container = QWidget(self)
        self.display_layout = QVBoxLayout(self.display_container)
        self.display_layout.setContentsMargins(0, 0, 0, 0)
        self.display_layout.setSpacing(0)
        layout.addWidget(self.display_container)

        for fmt in DISPLAY_FORMATS:
            button = QPushButton(DISPLAY_FORMAT_NAMES[fmt], self.display_container)
            button.setCheckable(True)
            button.setStyleSheet(_AXIS_BUTTON_STYLE)
            button.setToolTip(f"{DISPLAY_FORMAT_NAMES[fmt]}を表示する")
            button.clicked.connect(
                lambda _checked, f=fmt: self._on_display_clicked(f)
            )
            self.display_layout.addWidget(button)
            self._display_buttons[fmt] = button
        self._sync_display_checked()

        # prompt51: 「表示形式」の**直下**に「ジオメトリ」。既定は非表示
        # (D4) —— 単ショット波形窓だけが set_geometry_available を呼ぶ。
        self.geometry_label = QLabel("ジオメトリ", self)
        layout.addWidget(self.geometry_label)

        self.geometry_container = QWidget(self)
        geometry_layout = QVBoxLayout(self.geometry_container)
        geometry_layout.setContentsMargins(0, 0, 0, 0)
        geometry_layout.setSpacing(0)
        layout.addWidget(self.geometry_container)

        self.geometry_button = QPushButton("ジオメトリ", self.geometry_container)
        self.geometry_button.setCheckable(False)
        self.geometry_button.setStyleSheet(_AXIS_BUTTON_STYLE)
        self.geometry_button.setToolTip("センサー・震源の位置と地表面を表示する")
        self.geometry_button.clicked.connect(self.geometryRequested.emit)
        geometry_layout.addWidget(self.geometry_button)

        self._sync_geometry_visibility()

        layout.addStretch(1)

        # v10 p.6: 断面結果窓の「反射断面 / NMOスタック速度分布」。
        # 軸ボタンと同じ組み方 (1 列・隙間なし・チェック可能)。
        self.section_view_container = QWidget(self)
        self.section_view_layout = QVBoxLayout(self.section_view_container)
        self.section_view_layout.setContentsMargins(0, 0, 0, 0)
        self.section_view_layout.setSpacing(0)
        self.section_view_container.setVisible(False)
        layout.addWidget(self.section_view_container)

        # v10 p.2/p.4: 右列の一番上のボタン。既定では出さない ——
        # 既存の波形窓・断面窓 (v6/v9) には無いボタンである (plan30 §12 G8)。
        self.param_edit_button = QPushButton("", self)
        self.param_edit_button.setVisible(False)
        self.param_edit_button.clicked.connect(
            lambda: self.parameterEditRequested.emit()
        )
        layout.addWidget(self.param_edit_button)

        self.plot_settings_button = QPushButton("描画パレット", self)
        self.plot_settings_button.setToolTip("波形の描画設定をまとめて開く")
        self.plot_settings_button.clicked.connect(self.open_plot_settings)
        layout.addWidget(self.plot_settings_button)

        self.save_data_button = QPushButton("データの保存", self)
        self.save_data_button.setToolTip("波形処理済みデータを npz で保存する")
        self.save_data_button.clicked.connect(lambda: self.saveDataRequested.emit())
        layout.addWidget(self.save_data_button)

        self.save_image_button = QPushButton("画像を保存", self)
        self.save_image_button.setStyleSheet(_SAVE_IMAGE_STYLE)
        self.save_image_button.setMinimumHeight(
            int(round(self.save_data_button.sizeHint().height() * _SAVE_IMAGE_HEIGHT_RATIO))
        )
        # 保存の実処理は ``PgToolbar`` の 1 つだけ (prompt25 タスク2)。
        self.save_image_button.clicked.connect(self.pg_toolbar.prompt_save_image)
        layout.addWidget(self.save_image_button)

    # -- 断面モード (v9 p.3) ----------------------------------------------
    def set_section_mode(self, enabled: bool) -> None:
        """断面窓の右列 (v9 p.3): 軸ボタンと表示形式を出さない。

        断面には「表示する軸」も「表示形式」も無い —— p.3 の目標図でも
        右列の上半分は空である。ボタンを灰色で残さず、見出しごと落とす。

        あわせて ``描画パレット`` が出す行を ``spectrum`` に固定する ——
        断面は 2 次元格子なので、カラーマップ / 補完 / カラーバーが要る
        (``tomography_window.open_section_settings`` と同じ扱い)。
        """
        self._section_mode = bool(enabled)
        self.axis_label.setVisible(not self._section_mode)
        self.axis_container.setVisible(not self._section_mode)
        self.display_label.setVisible(not self._section_mode)
        self.display_container.setVisible(not self._section_mode)
        self._sync_geometry_visibility()

    # -- ジオメトリ (prompt51) --------------------------------------------
    def set_geometry_available(self, available: bool, *, reason: str = "") -> None:
        """``ジオメトリ`` の可否。呼ばれた窓だけ見出し・ボタンを出す (D4)。

        材料 (``GeometryFrame``) が無いとき (未実行・測線が矛盾) は
        ``データの保存`` と同じく、押せるように見せたまま disabled にし、
        tooltip に理由を出す。
        """
        self._geometry_offered = True
        self.geometry_button.setEnabled(bool(available))
        if reason:
            self.geometry_button.setToolTip(reason)
        elif available:
            self.geometry_button.setToolTip("センサー・震源の位置と地表面を表示する")
        self._sync_geometry_visibility()

    def _sync_geometry_visibility(self) -> None:
        visible = self._geometry_offered and not self._section_mode
        self.geometry_label.setVisible(visible)
        self.geometry_container.setVisible(visible)

    def section_mode(self) -> bool:
        """断面窓の右列になっているか。"""
        return self._section_mode

    def set_param_edit(self, label: str, *, tooltip: str = "") -> None:
        """v10 p.2/p.4: 右列の先頭に「〜パラメータ編集」を出す。

        空文字を渡すと隠す。呼ばれない窓 (v6 の波形窓 / v9 の断面窓) では
        ボタンは作られていても**見えない**。
        """
        self.param_edit_button.setText(label)
        self.param_edit_button.setToolTip(tooltip or label)
        self.param_edit_button.setVisible(bool(label))

    def set_palette_display_format(self, fmt: DisplayFormat | None) -> None:
        """``描画パレット`` が開くフォームを断面既定より優先して固定する。

        v10 p.3/p.5 は ``section_mode`` (断面) でも ``"waveform"`` フォーム
        を出す stage 窓なので、:meth:`open_plot_settings` の断面既定の三項式
        を壊さずに上書きできる場所が要る。``None`` に戻せば従来どおり。
        """
        self._palette_display_format = fmt

    # -- 描画パレット (v6 p.3) --------------------------------------------
    def open_plot_settings(self) -> PlotSettingsDialog:
        """``描画パレット``: 「タイトル / X 軸 / Y 軸」のフォームを出す。

        prompt25 からの差し替え点はここ**だけ**である —— ボタンも
        ``clicked`` の配線も 1 行も変わっていない (prompt26 位置づけ)。

        開くたびに :meth:`PlotSettingsDialog.set_context` を掛け直す ——
        ``log`` を断る材料 (いま描かれている中身の最小値、このビューが
        ``log`` を扱えるか) も backend の注記も、**開いた瞬間の**事情で
        あって組み立て時のものではない。

        開くたびにフォームの欄も ``window.plot_settings`` (いま実際に
        絵へ掛かっている設定) へ揃え直す (prompt27 タスク2)。ダイアログは
        窓の生存中ずっと同じインスタンスなので、これをしないと「開いたが
        触らずに閉じた」ときの未適用の入力が次に開いたときも残ってしまう
        —— フォームは常に「いまの適用値」を初期値として見せる約束にする。
        """
        dialog = self.plot_settings_dialog
        self.set_plot_settings(self._window.plot_settings)
        # 出す行は**開いた瞬間の**表示形式で決まる (prompt27 確認事項(7))。
        # ``refresh_plot_settings_context`` と同じく、開くたびに掛け直す。
        if self._palette_display_format is not None:
            dialog.set_display_format(self._palette_display_format)
        else:
            dialog.set_display_format(
                "spectrum"
                if self._section_mode
                else getattr(self._window, "display_format", self._current_display)
            )
        self.refresh_plot_settings_context()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def refresh_plot_settings_context(self) -> None:
        """フォームに「いまのプロットの事情」を教える (確認事項(3))。"""
        data_min_x, data_min_y = data_minimums(self._view.plot_item)
        backend = getattr(self._window, "backend", "pyqtgraph")
        self.plot_settings_dialog.set_backend(backend)
        self.plot_settings_dialog.set_context(
            data_min_x=data_min_x,
            data_min_y=data_min_y,
            log_unsupported=getattr(self._view, "log_unsupported_axes", {}),
            note=MATPLOTLIB_NOTE if backend == "matplotlib" else "",
        )

    def _on_backend_selected(self, backend: str) -> None:
        """フォームの ``バックエンド`` のリストから選ばれた。

        ``PgToolbar`` の 2 つのトグルボタンは**同じ状態を映している**ので、
        こちらから切り替えたときも揃えておく —— 揃えないと、``画像を保存``
        のために生きているあのツールバーが古い選択を指したままになる。
        注記 (「いまは matplotlib です」) も切り替え直後に出したいので、
        文脈を掛け直す。
        """
        self._window.set_backend(backend)
        self.pg_toolbar.pyqtgraph_backend_button.setChecked(backend == "pyqtgraph")
        self.pg_toolbar.matplotlib_backend_button.setChecked(backend == "matplotlib")
        self.refresh_plot_settings_context()

    def set_plot_settings(self, settings: PlotSettings) -> None:
        """フォームの欄を ``settings`` に合わせる (プロジェクト復元の入口)。

        **``settingsApplied`` は飛ばない** —— 欄を埋めるだけである。
        絵に掛けるのは ``WaveformWindow`` の仕事。
        """
        self.plot_settings_dialog.set_settings(settings)

    def plot_settings(self) -> PlotSettings:
        """いまフォームに入っている設定 (読めない欄があれば既定)。"""
        try:
            return self.plot_settings_dialog.settings()
        except ValueError:
            return PlotSettings()

    # -- 表示する軸 (p.2 左欄 + 赤字) ------------------------------------
    def set_axes(self, axes: Sequence[str], *, current: str | None = None) -> None:
        """``axes`` (= このデータが持っている軸) ぶんのボタンを作り直す。

        並びは :data:`AXIS_ORDER` (「上から (x,y,z,ax1,ax2) の優先順位で
        表示」)。**1 本しか無くても出す** —— 「今どの軸を見ているか」は
        見出し以外にも要る (p.2 読み取りの要点 5)。0 本のときはボタンが
        1 つも出ないが、それも正しい姿である (⚠ の列)。

        ``current`` が ``axes`` に無ければ ``resolve_preview_axis`` に
        委ねる —— 「窓が描いている軸」と「選択されているボタン」を
        別々に決めると必ずずれるので、決めるのは prompt24 の 1 か所。
        """
        ordered = tuple(axis for axis in AXIS_ORDER if axis in set(axes))
        while self.axis_layout.count():
            item = self.axis_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._axis_buttons.clear()

        for axis in ordered:
            button = QPushButton(axis.upper(), self.axis_container)
            button.setCheckable(True)
            button.setStyleSheet(_AXIS_BUTTON_STYLE)
            button.setToolTip(f"{axis} 軸を表示する")
            button.clicked.connect(lambda _checked, a=axis: self._on_axis_clicked(a))
            self.axis_layout.addWidget(button)
            self._axis_buttons[axis] = button

        self._current_axis = resolve_preview_axis(ordered, requested=current)
        self._sync_checked()

    def current_axis(self) -> str | None:
        """選択されている軸 (ボタンが 1 つも無ければ ``None``)。"""
        return self._current_axis

    def _sync_checked(self) -> None:
        """**排他は自前で管理**する (確認事項(7))。選択はちょうど 1 つ。"""
        for axis, button in self._axis_buttons.items():
            button.setChecked(axis == self._current_axis)

    def _on_axis_clicked(self, axis: str) -> None:
        """押されたボタンを選択にし、元の軸を非選択に戻して 1 回だけ出す。

        既に選択中の軸を押しても ``axisSelected`` は出さない ——
        ``QPushButton`` は ``setCheckable`` なので押すと自分で
        ``checked`` が外れる。そこを ``_sync_checked`` で戻すだけにして、
        「選択が 0 個になる」瞬間を作らない。
        """
        if axis == self._current_axis:
            self._sync_checked()
            return
        self._current_axis = axis
        self._sync_checked()
        self.axisSelected.emit(axis)

    # -- 断面結果窓のビュー切替 (v10 p.6) -----------------------------------
    def set_section_views(self, views: Sequence[tuple[str, str]]) -> None:
        """``[(key, label), ...]``。**2 つ未満なら container ごと隠す**
        (plan30 §13 (8): 選べない選択肢を灰色で残さない)。
        先頭が初期選択 (v10 p.6「[反射断面]: 初期[選択状態]」)。
        """
        while self.section_view_layout.count():
            item = self.section_view_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._section_view_buttons.clear()
        self._current_section_view = None

        if len(views) < 2:
            self.section_view_container.setVisible(False)
            return

        for key, label in views:
            button = QPushButton(label, self.section_view_container)
            button.setCheckable(True)
            button.setStyleSheet(_AXIS_BUTTON_STYLE)
            button.setToolTip(label)
            button.clicked.connect(
                lambda _checked, k=key: self._on_section_view_clicked(k)
            )
            self.section_view_layout.addWidget(button)
            self._section_view_buttons[key] = button

        self._current_section_view = views[0][0]
        self._sync_section_view_checked()
        self.section_view_container.setVisible(True)

    def current_section_view(self) -> str | None:
        """選択されている断面ビュー (ボタン群が無ければ ``None``)。"""
        return self._current_section_view

    def _sync_section_view_checked(self) -> None:
        """**排他は自前で管理**する (``_sync_checked`` と同じ理由)。"""
        for key, button in self._section_view_buttons.items():
            button.setChecked(key == self._current_section_view)

    def _on_section_view_clicked(self, key: str) -> None:
        """同じものを押し直しても再描画はする (チェックが外れないように)。"""
        self._current_section_view = key
        self._sync_section_view_checked()
        self.sectionViewSelected.emit(key)

    # -- 表示形式 (v7 p.1) ------------------------------------------------
    def current_display_format(self) -> DisplayFormat:
        """選択されている表示形式 (既定は ``waveform``)。"""
        return self._current_display

    def set_display_format(self, fmt: DisplayFormat) -> None:
        """ボタンの選択を ``fmt`` に合わせる (プロジェクト復元の入口)。

        **``displayFormatSelected`` は飛ばない** —— 押されたときだけ出す
        (``set_plot_settings`` / ``PlotSettingsDialog.set_backend`` と同じ
        約束)。絵を差し替えるのは窓の仕事である。
        """
        if fmt not in self._display_buttons:
            return
        self._current_display = fmt
        self._sync_display_checked()

    def _sync_display_checked(self) -> None:
        """**選択は常にちょうど 1 つ** (p.1 左欄)。軸ボタンと同じ手。"""
        for fmt, button in self._display_buttons.items():
            button.setChecked(fmt == self._current_display)

    def _on_display_clicked(self, fmt: DisplayFormat) -> None:
        """押されたほうを選択にして 1 回だけ出す。

        既に選択中のものを押しても ``displayFormatSelected`` は出さない ——
        ``setCheckable`` は押すと自分で外れるので、``_sync_display_checked``
        で戻して「選択が 0 個になる」瞬間を作らない (軸ボタンと同じ)。
        """
        if fmt == self._current_display:
            self._sync_display_checked()
            return
        self._current_display = fmt
        self._sync_display_checked()
        self.displayFormatSelected.emit(fmt)

    # -- データの保存 (確認事項(3)) --------------------------------------
    def set_save_data_enabled(self, enabled: bool, *, reason: str = "") -> None:
        """``データの保存`` の可否。``reason`` は tooltip に出す。

        合成データ (``SyntheticShot``) には ``save()`` が無いので、押せる
        ように見せてから失敗させるのではなく最初から disabled にする。
        """
        self.save_data_button.setEnabled(bool(enabled))
        if reason:
            self.save_data_button.setToolTip(reason)
        elif enabled:
            self.save_data_button.setToolTip("波形処理済みデータを npz で保存する")

    # -- 後始末 -----------------------------------------------------------
    def close_popover(self) -> None:
        """窓が閉じるときに描画パレットも閉じる (置き去りにしない)。"""
        self.plot_settings_dialog.close()
        self.popover.close()
