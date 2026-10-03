"""PlotSettingsDialog: 描画パレットの中身 (prompt26 タスク4, v6 p.3)。

p.3 右欄そのままの順で **タイトル → X 軸 (6 行) → Y 軸 (6 行)** を並べ、
下端に ``元に戻す`` / ``変更を適用``、上端右端に ``×`` を置く。

なぜ ``QLineEdit`` で ``QDoubleSpinBox`` ではないか (確認事項(1))
----------------------------------------------------------------
4 つの float (左端 / 右端 / 主軸間隔 / 補助間隔) は「**指定しない**」を
表現できないと使い物にならない —— 新しいデータを開くたびに古い数値の枠に
閉じ込められる。``QDoubleSpinBox`` は空にできないので、
``QLineEdit`` + ``QDoubleValidator`` にして **空欄 = 自動**とする。
``PgToolbar._extent_spin`` が ``QDoubleSpinBox`` なのは「現在値を取得 →
適用」の往復専用で、空にできる必要が無かったからで、要求が違う。

なぜロジックがここに無いか (タスク4)
------------------------------------
``QApplication`` 抜きでは ``QDialog`` を作れない。パース
(``parse_optional_float``)・検証 (``validate``)・換算 (``view_range``) を
すべて ``app/plot_settings.py`` の純関数に置き、このクラスは
**欄と型の間を往復するだけ**にしてある。おかげでフォームの判断は
Qt 無しのテストで測れる。

``バックエンド`` はリストから選ぶ
--------------------------------
下端の左端に ``QComboBox`` を 1 つ置く。押すと ``pyqtgraph`` /
``matplotlib`` の選択肢が出て、選んだ瞬間に切り替わる —— ``AGC ゲイン``
の ``axis`` や ``Advanced settings`` の選択欄 (``ui/palette/form_generator.py``
の ``Literal[...] -> QComboBox``) と**同じ方式**である。``PgToolbar`` の
``backend`` の箱 (2 つのトグルボタン) の置き換えで、p.3 のフォームには
無いが、これが唯一の切り替え口になるので中へ入れてある。

**ここだけは ``変更を適用`` を待たない。** バックエンドは書式ではなく
「どちらの絵を出すか」であり、``ViewBox`` のレンジを飛ばす類の操作でも
ないため、選んだ瞬間に効かせる (``PgToolbar`` の 2 ボタンと同じ挙動)。

``変更を適用`` を押すまで絵は変わらない (確認事項(5))
----------------------------------------------------
``QLineEdit.editingFinished`` で即時適用**しない**。float 欄を打っている
途中で ``ViewBox`` が飛ぶのを避けるためである。``Enter`` は
``変更を適用`` と同義 —— ``apply_button`` を ``default`` にしてあるので、
``QLineEdit`` が受け流した ``Return`` を ``QDialog`` がそのボタンへ回す。
"""

from __future__ import annotations

from typing import Mapping

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.app.plot_settings import (
    SCALES,
    AxisSettings,
    PlotSettings,
    format_optional_float,
    parse_optional_float,
    validate,
)
from src.seisbricks.app.view_state import DisplayFormat
from src.seisbricks.ui.output.image_view import COLORMAPS

__all__ = [
    "CMAPS",
    "DEFAULT_INTERPOLATION",
    "INTERPOLATIONS",
    "MATPLOTLIB_NOTE",
    "PYQTGRAPH_INTERPOLATION_NOTE",
    "PlotSettingsDialog",
]

_AUTO = "自動"
"""空欄の placeholder。「空にすれば自動」を欄そのものに書いておく。"""

_REASON_STYLE = "color: #b03030;"
"""断った理由の赤字。``QMessageBox`` は出さない —— 設定窓の中で完結させる
(確認事項(3))。"""

_NOTE_STYLE = "color: #8a6d1f;"

MATPLOTLIB_NOTE = (
    "いまの描画バックエンドは matplotlib です。この設定は "
    "pyqtgraph の表示にだけ効きます。"
)
"""backend が matplotlib のときにフォームの中へ出す注記 (prompt26 今後への含み)。

``MplHost`` は ``WaveformFrame`` を毎回描き直す別経路であり、p.3 の
フォームを ``Figure`` に掛けるのは別プロンプトの仕事である。**黙って
効かない**のが一番悪いので、その旨だけは中に書いておく。
"""


PYQTGRAPH_INTERPOLATION_NOTE = (
    "pyqtgraph では補完は nearest 固定です。ここでの選択は matplotlib に"
    "切り替えたときに効きます。"
)
"""スペクトル表示 + pyqtgraph のときにフォームの中へ出す注記 (確認事項(6))。

``ImageFrameView._resample`` は最近傍である —— 「線形補間ではないのは、
欠測が NaN で表現されているため」(``image_view.py`` の docstring)。
**選択肢は消さない** (matplotlib へ切り替えたときに効くので) が、
黙って効かないのが一番悪いので、その旨だけは中に書いておく。
"""

CMAPS: tuple[str, ...] = tuple(sorted(COLORMAPS))
"""``カラーマップ`` の選択肢 (v7 p.2/p.3「cmap の種類から選択」)。

**pyqtgraph と matplotlib の両方に通じる名前だけ**を出す ——
``ui/output/image_view.py::COLORMAPS`` は matplotlib の同名の配色を焼いた
定数表なので、そこにある名前はどちらの backend でも同じ絵になる。表に無い
matplotlib の名前を並べると、pyqtgraph では「選べるのに効かない欄」に
なってしまう (確認事項(6))。
"""

INTERPOLATIONS: tuple[str, ...] = (
    "nearest",
    "bilinear",
    "bicubic",
    "spline16",
    "hanning",
    "lanczos",
)
"""``補完`` の選択肢 (``matplotlib`` の ``imshow`` が受けるもののうち代表)。

**pyqtgraph では効かない** (``_resample`` が最近傍固定) が、選択肢自体は出す
—— matplotlib へ切り替えたときに効くためで、効かないことは注記で言う
(確認事項(6))。
"""

DEFAULT_CMAP_NAME = "jet"
"""``カラーマップ`` 欄の既定 (v10 p.7 の「default 〔gray〕」に差し替わる口)。

:meth:`PlotSettingsDialog.set_default_cmap` が窓ごとに上書きする ——
``NMO correction result`` は ``gray``、それ以外は既定のまま ``jet``。
"""

DEFAULT_INTERPOLATION = "nearest"
"""``補完`` の既定 (p.2/p.3 左「default interpolation = nearest」)。

pyqtgraph 側の実装 (最近傍固定) とも一致するので、既定のまま使うかぎり
2 つの backend で絵が食い違わない。"""


class _ColorbarBox(QGroupBox):
    """``カラーバー`` の 3 行 (v7 p.2/p.3 右欄、Y 軸ブロックの下)。

    ``_AxisBox`` と同じ組み方で、違うのは ``◆`` が 2 行 (最大値 / 最小値) で
    スケールが無いことだけ。**波形表示では丸ごと隠れる** —— ``WiggleView``
    にカラーバーは無く、出せば「効かない欄」になる (確認事項(7))。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("カラーバー", parent)
        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.label_edit = QLineEdit(self)
        self.label_edit.setPlaceholderText(_AUTO)
        self.label_edit.setToolTip("カラーバーのラベル。空にすると自動 (「振幅」)")
        form.addRow("カラーバー", self.label_edit)

        # p.2/p.3 の並びは 最大値 → 最小値 (上が大きい = カラーバーの向き)。
        self.vmax_edit = _float_edit(self)
        self.vmin_edit = _float_edit(self)
        form.addRow("◆ 最大値", self.vmax_edit)
        form.addRow("◆ 最小値", self.vmin_edit)

    def values(self) -> tuple[str, float | None, float | None]:
        """欄 → ``(ラベル, 最小値, 最大値)``。

        :raises ValueError: 数として読めない欄がある (理由は日本語)。
        """
        return (
            self.label_edit.text().strip(),
            parse_optional_float(self.vmin_edit.text()),
            parse_optional_float(self.vmax_edit.text()),
        )

    def set_settings(self, settings: PlotSettings) -> None:
        self.label_edit.setText(settings.colorbar_label)
        self.vmax_edit.setText(format_optional_float(settings.colorbar_vmax))
        self.vmin_edit.setText(format_optional_float(settings.colorbar_vmin))


class _AxisBox(QGroupBox):
    """``X 軸`` / ``Y 軸`` の 6 行 (p.3 右欄の 1 ブロック)。"""

    def __init__(
        self, title: str, *, lo_label: str, hi_label: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(title, parent)
        form = QFormLayout(self)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.label_edit = QLineEdit(self)
        self.label_edit.setPlaceholderText(_AUTO)
        form.addRow(title, self.label_edit)

        self.lo_edit = _float_edit(self)
        self.hi_edit = _float_edit(self)
        self.major_edit = _float_edit(self)
        self.minor_edit = _float_edit(self)
        form.addRow(f"◆ {lo_label}", self.lo_edit)
        form.addRow(f"◆ {hi_label}", self.hi_edit)
        form.addRow("◆ 主軸間隔", self.major_edit)
        form.addRow("◆ 補助間隔", self.minor_edit)
        self._form = form

        self.scale_combo = QComboBox(self)
        for scale in SCALES:
            self.scale_combo.addItem(scale, scale)
        form.addRow("◆ スケール", self.scale_combo)

    # -- 表示形式による出し分け (確認事項(7)) ----------------------------
    def set_minor_visible(self, visible: bool) -> None:
        """``◆ 補助間隔`` の行を出すか (p.2/p.3 右欄には**無い**)。

        欄は消さずに隠すだけである —— :meth:`settings` は常に
        :class:`AxisSettings` を丸ごと返し、隠れている欄は入力されないので
        既定 (``None`` = 自動) のまま入る。型は 1 つ、表示だけが変わる。
        """
        self._form.setRowVisible(self.minor_edit, bool(visible))

    # -- 型との往復 ----------------------------------------------------
    def settings(self) -> AxisSettings:
        """欄 → :class:`AxisSettings`。

        :raises ValueError: 数として読めない欄がある (理由は日本語)。
        """
        return AxisSettings(
            label=self.label_edit.text().strip(),
            lo=parse_optional_float(self.lo_edit.text()),
            hi=parse_optional_float(self.hi_edit.text()),
            major=parse_optional_float(self.major_edit.text()),
            minor=parse_optional_float(self.minor_edit.text()),
            scale=self.scale_combo.currentData(),
        )

    def set_settings(self, settings: AxisSettings) -> None:
        self.label_edit.setText(settings.label)
        self.lo_edit.setText(format_optional_float(settings.lo))
        self.hi_edit.setText(format_optional_float(settings.hi))
        self.major_edit.setText(format_optional_float(settings.major))
        self.minor_edit.setText(format_optional_float(settings.minor))
        index = self.scale_combo.findData(settings.scale)
        self.scale_combo.setCurrentIndex(index if index >= 0 else 0)


BACKENDS: tuple[str, ...] = ("pyqtgraph", "matplotlib")
"""``バックエンド`` の選択肢 (``PgToolbar._build_backend_group`` と同じ 2 つ)。"""


class PlotSettingsDialog(QDialog):
    """v6 p.3 のフォーム。**モードレス** —— 親の波形窓を触りながら詰められる。"""

    settingsApplied = Signal(object)
    """``変更を適用`` (または ``元に戻す``) が通った。積み荷は
    :class:`PlotSettings`。

    **窓は何も描き替えない** —— 見出しを書き替え、``PlotItem`` へ掛け、
    ``AxisSpec`` へ書き戻すのは ``WaveformWindow`` と ``StudioController``
    の仕事である (prompt25 の軸ボタンと同じ分離)。
    """

    backendSelected = Signal(str)
    """``バックエンド`` のリストから選ばれた (``"pyqtgraph"`` / ``"matplotlib"``)。

    **ユーザが選んだときだけ**飛ぶ (``QComboBox.activated``) ——
    :meth:`set_backend` で窓の現在値に合わせるときは飛ばない。切り替える
    のは窓の側 (``PreviewToolbar`` → ``WaveformWindow.set_backend``) で、
    ここも「押された」と言うだけである。
    """

    def __init__(self, parent: QWidget | None = None, *, title: str = "描画設定") -> None:
        super().__init__(parent)
        self.setModal(False)
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowTitle(title)

        self._data_min_x: float | None = None
        self._data_min_y: float | None = None
        self._log_unsupported: dict[str, str] = {}
        self._display: DisplayFormat = "waveform"
        """いまフォームが映している表示形式 (v7 p.1)。**既定は波形** ——
        prompt26 の見た目がそのまま既定である。"""
        self._context_note = ""
        """:meth:`set_context` で外から渡された注記。表示形式由来の注記
        (:data:`PYQTGRAPH_INTERPOLATION_NOTE`) とは別に覚えておく ——
        両方出ることがあり、片方を消しても他方が残るようにするため。"""
        self._backend = "pyqtgraph"
        self._default_cmap = DEFAULT_CMAP_NAME
        """``カラーマップ`` 欄が「自動」のときに見せる名前 (v10 p.7)。"""

        root = QVBoxLayout(self)

        # -- 上端右端の ``×`` (p.3 右上) ---------------------------------
        header = QHBoxLayout()
        header.addStretch(1)
        self.close_button = QPushButton("×", self)
        self.close_button.setToolTip("描画設定を閉じる")
        self.close_button.setFixedWidth(28)
        self.close_button.setAutoDefault(False)
        self.close_button.clicked.connect(self.close)
        header.addWidget(self.close_button)
        root.addLayout(header)

        # -- タイトル ----------------------------------------------------
        title_form = QFormLayout()
        title_form.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        self.title_edit = QLineEdit(self)
        self.title_edit.setPlaceholderText(_AUTO)
        self.title_edit.setToolTip(
            "プロットの上の見出し。空にすると自動 (「{名前} axis:[軸]」) に戻る"
        )
        title_form.addRow("タイトル:", self.title_edit)

        # v7 p.2/p.3: **タイトルの直下**が カラーマップ / 補完 で、X 軸の
        # ブロックより上にある。どちらも自由記述ではなく選択式
        # (「cmap の種類から選択」/「interpolation の種類から選択」)。
        self.cmap_combo = QComboBox(self)
        self.cmap_combo.setToolTip("スペクトルの配色")
        for name in CMAPS:
            self.cmap_combo.addItem(name, name)
        title_form.addRow("カラーマップ:", self.cmap_combo)

        self.interpolation_combo = QComboBox(self)
        self.interpolation_combo.setToolTip("スペクトルの補完 (matplotlib の imshow)")
        for name in INTERPOLATIONS:
            self.interpolation_combo.addItem(name, name)
        title_form.addRow("補完:", self.interpolation_combo)

        # 既定の選択: 周波数スペクトル/fk スペクトルの既定配色は ``jet``。
        # ``settings()`` は「既定が選ばれている = 自動」と読むため、
        # ここがずれると開いた瞬間から非既定の設定になってしまう。
        _select(self.cmap_combo, self._default_cmap)
        _select(self.interpolation_combo, DEFAULT_INTERPOLATION)

        self._title_form = title_form
        root.addLayout(title_form)

        # -- X 軸 / Y 軸 -------------------------------------------------
        # 「上端」「下端」は**表示の**上下であって値の大小ではない
        # (時間軸は下向きなので上端 < 下端になる, 確認事項 読み取り 1)。
        self.x_box = _AxisBox("X 軸", lo_label="左端", hi_label="右端", parent=self)
        self.y_box = _AxisBox("Y 軸", lo_label="上端", hi_label="下端", parent=self)
        root.addWidget(self.x_box)
        root.addWidget(self.y_box)

        # v7 p.2/p.3: ``カラーバー`` は Y 軸ブロックの**下**の独立ブロック。
        self.colorbar_box = _ColorbarBox(self)
        root.addWidget(self.colorbar_box)

        # -- 断った理由 / 注記 (フォームの中で完結させる) -----------------
        self.reason_label = QLabel("", self)
        self.reason_label.setStyleSheet(_REASON_STYLE)
        self.reason_label.setWordWrap(True)
        self.reason_label.setVisible(False)
        root.addWidget(self.reason_label)

        self.note_label = QLabel("", self)
        self.note_label.setStyleSheet(_NOTE_STYLE)
        self.note_label.setWordWrap(True)
        self.note_label.setVisible(False)
        root.addWidget(self.note_label)

        # -- 下端のボタン (確認事項(5)) -----------------------------------
        self.button_row = QHBoxLayout()
        buttons = self.button_row
        self.reset_button = QPushButton("元に戻す", self)
        self.reset_button.setToolTip("全欄を空にして適用する (完全に自動へ戻す)")
        self.reset_button.setAutoDefault(False)
        self.reset_button.clicked.connect(self._on_reset)

        # ``元に戻す`` の**左**に、同じくらいの大きさで置く。
        self.backend_combo = QComboBox(self)
        self.backend_combo.setToolTip("波形を描くバックエンドを選ぶ")
        for backend in BACKENDS:
            self.backend_combo.addItem(backend, backend)
        # ``activated`` は**ユーザが選んだときだけ**飛ぶ (``setCurrentIndex``
        # では飛ばない) —— 窓の現在値に合わせる :meth:`set_backend` が
        # 切り替えを起こしてしまうのを避ける。
        self.backend_combo.activated.connect(self._on_backend_activated)
        _match_size(self.backend_combo, self.reset_button)
        buttons.addWidget(self.backend_combo)

        buttons.addWidget(self.reset_button)
        buttons.addStretch(1)
        self.apply_button = QPushButton("変更を適用", self)
        self.apply_button.setDefault(True)  # Enter = 変更を適用
        self.apply_button.setAutoDefault(True)
        self.apply_button.clicked.connect(self._on_apply)
        buttons.addWidget(self.apply_button)
        root.addLayout(buttons)

        # 既定は波形 = prompt26 の行構成そのまま (カラーマップ / 補完 /
        # カラーバーは出ない)。
        self.set_display_format("waveform")

    # -- 型との往復 ------------------------------------------------------
    def settings(self) -> PlotSettings:
        """欄 → :class:`PlotSettings`。

        :raises ValueError: 数として読めない欄がある。``_on_apply`` が
            受け止めて赤字に出す (``QMessageBox`` は出さない)。
        """
        label, vmin, vmax = self.colorbar_box.values()
        return PlotSettings(
            title=self.title_edit.text().strip(),
            # 隠れている欄も**そのまま読む** —— 波形表示では触りようが
            # 無いので既定 (空 / ``None``) のまま入る (確認事項(7):
            # 「欄を隠すだけで型は 1 つ」)。
            cmap=_chosen(self.cmap_combo, default=self._default_cmap),
            interpolation=_chosen(
                self.interpolation_combo, default=DEFAULT_INTERPOLATION
            ),
            colorbar_label=label,
            colorbar_vmin=vmin,
            colorbar_vmax=vmax,
            x=self.x_box.settings(),
            y=self.y_box.settings(),
        )

    def set_default_cmap(self, name: str) -> None:
        """v10 p.7:「カラーマップ欄 -> default 〔gray〕」。

        **欄の選択肢は変えない** —— 空欄 (=「自動」) のときに何を選んで
        見せるかだけを変える。窓ごとに違うのが仕様なので、ダイアログを
        作った側 (``MainWindow``) が開く前に 1 回呼ぶ。
        """
        if name in CMAPS:
            self._default_cmap = name
            _select(self.cmap_combo, name)

    def set_settings(self, settings: PlotSettings) -> None:
        """:class:`PlotSettings` → 欄。``None`` は**空欄**になる。"""
        self.title_edit.setText(settings.title)
        _select(self.cmap_combo, settings.cmap or self._default_cmap)
        _select(
            self.interpolation_combo,
            settings.interpolation or DEFAULT_INTERPOLATION,
        )
        self.colorbar_box.set_settings(settings)
        self.x_box.set_settings(settings.x)
        self.y_box.set_settings(settings.y)
        self._show_reasons([])

    # -- 表示形式による出し分け (v7 p.1, 確認事項(7)) ----------------------
    def display_format(self) -> DisplayFormat:
        """いまフォームが映している表示形式。"""
        return self._display

    def set_display_format(self, fmt: DisplayFormat) -> None:
        """出す行を表示形式に合わせる。**フォームは 1 つのまま**である。

        * ``waveform`` …… prompt26 どおり (タイトル / X 軸 6 行 / Y 軸 6 行)。
          カラーマップ / 補完 / カラーバーは**出さない** —— ``WiggleView``
          にはどれも無く、出せば「効かない欄」になる;
        * ``spectrum`` / ``fk`` …… タイトル / カラーマップ / 補完 /
          X 軸 4 行 / Y 軸 4 行 / カラーバー 3 行 (p.2/p.3 右欄)。
          ``◆ 補助間隔`` は p.2/p.3 に無いので隠す。

        隠すだけで :meth:`settings` の返りは常に :class:`PlotSettings` 丸ごと
        であり、隠れた欄は既定値のまま入る (確認事項(7))。
        """
        self._display = fmt if fmt in ("waveform", "spectrum", "fk") else "waveform"
        is_image = self._display != "waveform"
        self._title_form.setRowVisible(self.cmap_combo, is_image)
        self._title_form.setRowVisible(self.interpolation_combo, is_image)
        self.colorbar_box.setVisible(is_image)
        # p.2/p.3 右欄の X 軸・Y 軸は ◆ 4 行 —— ``◆ 補助間隔`` が無い。
        self.x_box.set_minor_visible(not is_image)
        self.y_box.set_minor_visible(not is_image)
        self._refresh_note()

    # -- 相手の事情 (log を断る材料 / 注記) --------------------------------
    def set_context(
        self,
        *,
        data_min_x: float | None = None,
        data_min_y: float | None = None,
        log_unsupported: Mapping[str, str] | None = None,
        note: str = "",
    ) -> None:
        """いま映しているプロットの事情を教える。

        :param data_min_x: 描かれている中身の X 最小値 (``log`` の可否)。
        :param data_min_y: 同 Y。
        :param log_unsupported: ``log`` を掛けられない軸 → 理由。
            ``WiggleView`` は塗りが ``log`` 座標に付いてこないので
            ``{"x": …, "y": …}`` が来る (確認事項(3) の実測)。
            **選択肢は消さない** —— 押せるが断る。
        :param note: フォームの中に出す注記 (backend が matplotlib のとき)。
        """
        self._data_min_x = data_min_x
        self._data_min_y = data_min_y
        self._log_unsupported = dict(log_unsupported or {})
        self._context_note = note
        self._refresh_note()

    def _refresh_note(self) -> None:
        """注記 = 外から来たもの + 表示形式由来のもの。

        スペクトル表示で backend が pyqtgraph のときだけ
        :data:`PYQTGRAPH_INTERPOLATION_NOTE` が足される —— 波形表示では
        補完の欄そのものが出ないので、注記も要らない。
        """
        notes = [self._context_note] if self._context_note else []
        if self._display != "waveform" and self._backend != "matplotlib":
            notes.append(PYQTGRAPH_INTERPOLATION_NOTE)
        text = "\n".join(notes)
        self.note_label.setText(text)
        self.note_label.setVisible(bool(text))

    # -- バックエンド ------------------------------------------------------
    def backend(self) -> str:
        """いまリストで選ばれているバックエンド。"""
        return str(self.backend_combo.currentData())

    def set_backend(self, backend: str) -> None:
        """窓の現在値にリストを合わせる。**``backendSelected`` は飛ばない。**"""
        index = self.backend_combo.findData(backend)
        if index >= 0:
            self.backend_combo.setCurrentIndex(index)
        self._backend = str(backend)
        self._refresh_note()

    def _on_backend_activated(self, index: int) -> None:
        self.backendSelected.emit(str(self.backend_combo.itemData(index)))

    # -- ボタン -----------------------------------------------------------
    def _on_apply(self) -> None:
        """検証を通ったときだけ :attr:`settingsApplied` を 1 回出す。"""
        try:
            settings = self.settings()
        except ValueError as error:
            self._show_reasons([str(error)])
            return
        reasons = validate(
            settings,
            data_min_x=self._data_min_x,
            data_min_y=self._data_min_y,
            log_unsupported=self._log_unsupported,
        )
        if reasons:
            self._show_reasons(reasons)
            return
        self._show_reasons([])
        self.settingsApplied.emit(settings)

    def _on_reset(self) -> None:
        """全欄を空にして適用する (= 完全に自動へ戻す, 確認事項(5))。"""
        self.set_settings(PlotSettings())
        self._on_apply()

    def _show_reasons(self, reasons: list[str]) -> None:
        self.reason_label.setText("\n".join(reasons))
        self.reason_label.setVisible(bool(reasons))


def _chosen(combo: QComboBox, *, default: str) -> str:
    """リストの選択 → :class:`PlotSettings` の値。**既定の選択は空文字**。

    ``PlotSettings.cmap`` / ``interpolation`` は「空 = 自動」であり、
    他の欄 (空欄 = 自動) と同じ約束にしてある。``QComboBox`` は空にできない
    ので、**既定の名前が選ばれている = 何も指定していない**と読む —— そう
    しないと、フォームを開いて閉じただけで「全部自動」でなくなり、
    ``元に戻す`` が効いたかどうかも言えなくなる。

    見せ方は p.2/p.3 のモックどおり具体的な名前 (``jet`` の欄) のままで、
    意味だけが「自動」である。
    """
    value = str(combo.currentData())
    return "" if value == default else value


def _select(combo: QComboBox, value: str) -> None:
    """``combo`` の選択を ``value`` に合わせる (無い値は 0 番目のまま)。

    知らない名前で例外にしないのは、保存済みプロジェクトが**別の環境で
    選ばれた名前**を持って戻ってくることがあるため —— 開けなくなるより、
    既定の配色で開くほうが害が少ない (``AxisSettings.from_dict`` と同じ手)。
    """
    index = combo.findData(value)
    combo.setCurrentIndex(index if index >= 0 else 0)


def _match_size(widget: QWidget, reference: QWidget) -> None:
    """``widget`` を ``reference`` と同程度の大きさにする。

    ``QComboBox`` は中身の文字幅で決まるので、放っておくと ``元に戻す``
    より狭くなったり広くなったりする。**隣り合う 2 つの大きさを揃える**
    のが要求なので、幅と高さの下限を参照ウィジェットに合わせる。
    """
    hint = reference.sizeHint()
    widget.setMinimumHeight(hint.height())
    widget.setMinimumWidth(hint.width())


def _float_edit(parent: QWidget) -> QLineEdit:
    """float 1 個ぶんの欄。**空欄が許される**ことが ``QDoubleSpinBox`` との差。"""
    edit = QLineEdit(parent)
    edit.setPlaceholderText(_AUTO)
    validator = QDoubleValidator(parent)
    validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
    edit.setValidator(validator)
    return edit
