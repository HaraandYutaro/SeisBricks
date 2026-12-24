"""ParamDock: the ``Parameter settings`` section (prompt3.md タスク5 +
prompt4.md タスク6 調整モード + prompt9.md タスク1/5 param-setting パレット
刷新).

Holds the generated form for whichever tool is selected plus exactly two
command buttons (prompt9.md — ``UImodify_v1.pdf`` p.4-6):

``apply_button``   the primary command (赤背景・白文字). Its *label* carries
                    the mode: ``設置`` (旧 ``Go`` / ``InsertBlock``) while
                    inserting, ``変更`` (旧 ``change`` / ``UpdateParams``)
                    while adjusting. Pressing it while adjusting does
                    **not** leave 調整モード — the mock's loop is edit →
                    変更 → look at the updated output → edit again, and
                    only ``取消`` ends it.
``cancel_button``  always labelled ``取消``. While inserting this is the
                    old ``cancel`` (closes the form, emits nothing the
                    controller could act on — no Command, model or engine
                    touched). While adjusting this is the old ``Exit``
                    (leaves 調整モード without writing anything).

The ``goRequested`` / ``changeRequested`` / ``exitRequested`` /
``cancelRequested`` signals are unchanged from the four-button era —
``MainWindow``'s wiring and the mode semantics it encodes still key off
which one fires, only the widgets that used to fire them one-to-one are
gone. See ``archive/finished_tasks/ui/prompts_claude/prompt9.md``「仕様の衝突と解決 (1)」.

The panel therefore has exactly two states, matching ``Seismo_UI.pdf``
p.24-27: **挿入モード** (a tool is picked from ``Tools``; ``apply_button``
inserts a new Block) and **調整モード** (a Block on the grid is clicked; the
form opens pre-filled with that block's current params).

prompt6.md タスク5 adds a further button, **``set manual picking and run
analysis``** — the label ``ui_compsition.pdf`` 1 枚目 annotates the ``Run``
button with. It is shown only while a Group tool that declares a
manual-picking stage is being adjusted, because that is the only state in
which it means anything, and pressing it starts the whole p.59-63 chain
(PickDialog → ``Go`` → ``ApplyOverride`` → 差分再計算 → Run) rather than
merely opening a dialog.

prompt9.md タスク3/4 adds the gain characteristic curve
(``FilterResponseView``) under the two command buttons, shown only for the
three filter ops.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.app.filter_response import DEFAULT_FS, filter_response
from src.seisbricks.core.model.ids import BlockId
from src.seisbricks.core.ops.registry import ProcessingOp
from src.seisbricks.ui.palette.filter_response_view import FilterResponseView
from src.seisbricks.ui.palette.form_generator import ParamForm
from src.seisbricks.ui.palette.op_hints import hints_for

_PLACEHOLDER = "Tools からツールを選択してください"

_CAUTION_TEXT_COLOR = "#b03a2e"
"""赤系の注意色。フォームの検証エラー (``message_label``) と、設置先が未指定
のときの注意文 (``caution_label``) の両方がこれを使う —— どちらも「押しても
進まない理由」なので、2 色に分けると意味の違いが無い区別になる。"""

_FILTER_OP_IDS = frozenset(
    {"core_bridge.highpass", "core_bridge.lowpass", "core_bridge.bandpass"}
)

DEPTH_FIELD = "depth_m"
"""クランプの対象になる欄の名前 (``UImodify_v8.pdf`` p.1 の ``深度(m)``)。

op_id では分岐しない —— ``depth_m`` という名前の欄を持ち、かつ
:meth:`ParamDock.set_depth_floor` が下限を教えられた op でだけ効く。
"""

DEPTH_CLAMP_NOTE = (
    "深度(m) は受信機標高差 + 5 = {floor:g} m 以上が必要なため、"
    "{floor:g} m に訂正しました。"
)
"""p.1「(受信機標高差+5) より小さい値が入れられたら, (受信機標高差+5) m に
訂正して、最小値側の境界条件を設定する」—— **訂正した理由**をフォームの
中に出す。"""


class ParamDock(QWidget):
    """Generated parameter form + 主コマンド(設置/変更)+ 取消."""

    goRequested = Signal(str, dict)
    changeRequested = Signal(str, dict)
    exitRequested = Signal()
    cancelRequested = Signal()
    adjustModeChanged = Signal(bool)

    runAnalysisRequested = Signal(str, dict)
    """(op_id, params) — Group tool の ``Run`` (p.52, 手動)."""

    manualPickingRequested = Signal(str)
    """analysis block id — ``set manual picking and run analysis`` (p.59)."""

    MANUAL_PICKING_LABEL = "set manual picking and run analysis"

    PLACEMENT_CAUTION = "ブロックの設置する位置を右マップから選択してください"
    """``UImodify_v3.pdf`` p.1 項目2 の字面そのまま。"""

    INSERT_LABEL = "設置"  # 挿入モード (旧 Go)
    ADJUST_LABEL = "変更"  # 調整モード (旧 change)
    CANCEL_LABEL = "取消"  # 両モード共通 (旧 cancel / Exit)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._op: ProcessingOp | None = None
        self._adjust_block_id: BlockId | None = None
        self._analysis_block_id: BlockId | None = None
        self._supports_manual_picking = False
        self._fs: float | None = None
        self._depth_floor: float | None = None
        """``深度(m)`` の下限 = 受信機標高差 + 5 [m] (prompt28 確認事項(4))。

        ``_fs`` と**同じ役回り**の注入である —— データ由来の値をフォームに
        教える precedent はこの 2 つだけで、どちらも pydantic の
        バリデータでは書けない (スキーマはデータを知らない)。
        """
        self.form: ParamForm | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        self.title_label = QLabel(_PLACEHOLDER, self)
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self.title_label)

        self._form_host = QWidget(self)
        self._form_host_layout = QVBoxLayout(self._form_host)
        self._form_host_layout.setContentsMargins(0, 0, 0, 0)
        self._form_host.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum
        )
        layout.addWidget(self._form_host)

        self.message_label = QLabel("", self)
        self.message_label.setWordWrap(True)
        self.message_label.setStyleSheet(f"color: {_CAUTION_TEXT_COLOR};")
        self.message_label.setVisible(False)
        layout.addWidget(self.message_label)

        # prompt14 (v3 p.1 ②): 設置先が未指定のまま ``設置`` を押したときの
        # 注意文。**主コマンドの直上**に出す —— 押したボタンのすぐ横で答える
        # のが最短で、prompt11 で決めた「モーダルはグループ化失敗だけ」も
        # 壊さない (prompt14 確認事項(3)、ユーザ確認済み)。
        # prompt28 (v8 p.1): ``深度(m)`` を訂正したときの一言。注意色は
        # 検証エラー / 設置先未指定と同じ —— どれも「そのままでは進めない
        # (ので直した)」の色である。
        self.depth_label = QLabel("", self)
        self.depth_label.setObjectName("depthClampNotice")
        self.depth_label.setWordWrap(True)
        self.depth_label.setStyleSheet(f"color: {_CAUTION_TEXT_COLOR};")
        self.depth_label.setVisible(False)
        layout.addWidget(self.depth_label)

        self.caution_label = QLabel("", self)
        self.caution_label.setObjectName("placementCaution")
        self.caution_label.setWordWrap(True)
        self.caution_label.setStyleSheet(f"color: {_CAUTION_TEXT_COLOR};")
        self.caution_label.setVisible(False)
        layout.addWidget(self.caution_label)

        # 主コマンド: advanced settings のすぐ下、右寄せで大きく (p.4-6)。
        apply_row = QHBoxLayout()
        apply_row.addStretch(1)
        self.apply_button = QPushButton(self.INSERT_LABEL, self)
        self.apply_button.setObjectName("applyCommand")
        self.apply_button.setStyleSheet(
            "background-color: #d0021b; color: white; font-weight: bold;"
        )
        self.apply_button.setMinimumWidth(120)
        apply_row.addWidget(self.apply_button)
        layout.addLayout(apply_row)

        # 取消: 主コマンドのすぐ下、同じく右寄せ (p.4-6)。
        cancel_row = QHBoxLayout()
        cancel_row.addStretch(1)
        self.cancel_button = QPushButton(self.CANCEL_LABEL, self)
        self.cancel_button.setObjectName("cancelCommand")
        cancel_row.addWidget(self.cancel_button)
        layout.addLayout(cancel_row)

        self.apply_button.clicked.connect(self._on_apply)
        self.cancel_button.clicked.connect(self._on_cancel)

        # ゲイン特性曲線: 取消の下 (p.4-6)。フィルタ 3 op のときだけ出す。
        self.filter_response_view = FilterResponseView(self)
        self.filter_response_view.setVisible(False)
        layout.addWidget(self.filter_response_view)

        # p.59 の入口。Group tool 調整中だけ現れるので、既定は非表示。
        self.manual_picking_button = QPushButton(self.MANUAL_PICKING_LABEL, self)
        self.manual_picking_button.setObjectName("setManualPickingAndRunAnalysis")
        self.manual_picking_button.setToolTip(
            "対象データのピッキングを手動で編集し、そのまま解析を実行します。"
        )
        self.manual_picking_button.setVisible(False)
        self.manual_picking_button.clicked.connect(self._on_manual_picking)
        layout.addWidget(self.manual_picking_button)

        self.run_button = QPushButton("Run", self)
        self.run_button.setObjectName("runAnalysis")
        self.run_button.setVisible(False)
        self.run_button.clicked.connect(self._on_run)
        layout.addWidget(self.run_button)

        layout.addStretch(1)

        self._update_enabled()

    # -- 設置先の注意文 (prompt14, v3 p.1 ②) -----------------------------
    def show_caution(self, text: str) -> None:
        """主コマンドの直上に注意文を出す (既定は非表示)。"""
        self.caution_label.setText(text)
        self.caution_label.setVisible(True)

    def clear_caution(self) -> None:
        """注意文を消す。**位置が選ばれた時点**で呼ばれる (prompt14 タスク3)。

        フォームの再生成 (``set_op``) では消さない —— ツールを選び直しても
        「位置がまだ無い」ことは変わらないので、そこで消えると注意文が
        言っていた条件を満たさないまま消えることになる。
        """
        self.caution_label.setVisible(False)

    @property
    def caution_text(self) -> str:
        """The shown caution, or ``""`` when there is none.

        ``isVisibleTo`` rather than ``isVisible``: the question is whether
        *this panel* is showing the label, not whether the window happens to
        be on screen (offscreen tests never realise one).
        """
        return self.caution_label.text() if self.caution_label.isVisibleTo(self) else ""

    # -- op selection --------------------------------------------------
    @property
    def op(self) -> ProcessingOp | None:
        return self._op

    def set_op(
        self, op: ProcessingOp | None, *, params: dict[str, Any] | None = None
    ) -> None:
        """Show ``op``'s generated form (``None`` clears the panel).

        Picking a tool always leaves 調整モード: the two states share one
        form, and a ``change`` aimed at a block the user is no longer
        looking at would edit the wrong thing.
        """
        self._set_adjust_block(None)
        self._set_analysis_block(None, supports_manual_picking=False)
        self._show_form(op, params)

    def _show_form(
        self,
        op: ProcessingOp | None,
        params: dict[str, Any] | None,
        choices: dict[str, tuple[Any, ...]] | None = None,
    ) -> None:
        self._clear_form()
        # 別の解析を映す間は前の下限を持ち越さない (次に
        # ``set_depth_floor`` が呼ばれるまでクランプしない)。
        self._depth_floor = None
        self.depth_label.setVisible(False)
        self._op = op
        if op is None:
            self.title_label.setText(_PLACEHOLDER)
            self._update_enabled()
            return
        self.title_label.setText(op.display_name)
        self.form = ParamForm(
            op.param_schema,
            hints=hints_for(op.op_id),
            initial=params,
            choices=choices,
            parent=self._form_host,
        )
        self.form.valueChanged.connect(self._on_value_changed)
        self._form_host_layout.addWidget(self.form)
        self._update_enabled()

    def params(self) -> dict[str, Any]:
        return self.form.validated_params() if self.form is not None else {}

    # -- 調整モード (prompt4.md タスク6 / PDF p.24-27) --------------------
    @property
    def is_adjusting(self) -> bool:
        return self._adjust_block_id is not None

    @property
    def adjust_block_id(self) -> BlockId | None:
        """The block ``change`` would rewrite, or ``None`` when inserting."""
        return self._adjust_block_id

    def enter_adjust_mode(
        self, op: ProcessingOp, params: dict[str, Any], block_id: BlockId
    ) -> None:
        """Open ``block_id``'s current parameters for editing (PDF p.25)."""
        self._show_form(op, params)
        self._set_adjust_block(block_id)

    def exit_adjust_mode(self) -> None:
        """Leave 調整モード and clear the form (``Exit``, PDF p.27).

        Like ``cancel``, this issues nothing: leaving the mode must not
        write the half-edited values back.
        """
        if not self.is_adjusting and not self.is_adjusting_analysis:
            return
        self._set_adjust_block(None)
        self._set_analysis_block(None, supports_manual_picking=False)
        self._show_form(None, None)

    # -- Group tool 調整 (prompt6.md タスク3/5, p.51-59) -------------------
    @property
    def is_adjusting_analysis(self) -> bool:
        return self._analysis_block_id is not None

    @property
    def analysis_block_id(self) -> BlockId | None:
        """The AnalysisBlock ``Run`` / ``change`` would act on."""
        return self._analysis_block_id

    @property
    def supports_manual_picking(self) -> bool:
        return self._supports_manual_picking

    def enter_analysis_mode(
        self,
        op: Any,
        params: dict[str, Any],
        block_id: BlockId,
        *,
        supports_manual_picking: bool = False,
        choices: dict[str, tuple[Any, ...]] | None = None,
    ) -> None:
        """Show a Group tool's parameters (ui_compsition.pdf 1 枚目).

        ``op`` is a ``GroupOp``, not a ``ProcessingOp`` — they are separate
        protocols, but ``ParamDock`` only ever touches ``display_name`` and
        ``param_schema``, which both have, so the form generator works
        unchanged on either.
        """
        self._set_adjust_block(None)
        self._show_form(op, params, choices)
        self._set_analysis_block(
            block_id, supports_manual_picking=supports_manual_picking
        )

    def _set_analysis_block(
        self, block_id: BlockId | None, *, supports_manual_picking: bool
    ) -> None:
        self._analysis_block_id = block_id
        self._supports_manual_picking = bool(
            supports_manual_picking and block_id is not None
        )
        self._update_enabled()

    def _set_adjust_block(self, block_id: BlockId | None) -> None:
        if self._adjust_block_id == block_id:
            return
        self._adjust_block_id = block_id
        self._update_enabled()
        self.adjustModeChanged.emit(self.is_adjusting)

    def _clear_form(self) -> None:
        if self.form is not None:
            self._form_host_layout.removeWidget(self.form)
            self.form.setParent(None)
            self.form.deleteLater()
            self.form = None
        self.message_label.setVisible(False)

    # -- 深度のクランプ (prompt28 確認事項(4), v8 p.1) --------------------
    def set_depth_floor(self, floor: float | None) -> None:
        """``深度(m)`` の下限 (= 受信機標高差 + 5) を教える。

        ``None`` は「座標が取れないのでクランプしない」。教えた瞬間にも
        1 度クランプする —— 既定値 10 m が下限を割っているグループを
        開いたとき、押す前に直っているほうが正しい。
        """
        self._depth_floor = None if floor is None else float(floor)
        self._clamp_depth()

    @property
    def depth_floor(self) -> float | None:
        return self._depth_floor

    @property
    def depth_notice(self) -> str:
        """クランプの理由 (出ていなければ ``""``)。テストの観測点でもある。"""
        return (
            self.depth_label.text() if self.depth_label.isVisibleTo(self) else ""
        )

    def _clamp_depth(self) -> None:
        """下限を割った ``深度(m)`` をその場で訂正し、理由を出す。

        欄が無い op (= ``depth_m`` を持たない) では何もしない。
        訂正は ``setValue`` を通るので ``valueChanged`` が再入するが、
        訂正後の値は下限以上なので 2 度目で止まる。
        """
        floor = self._depth_floor
        form = self.form
        if floor is None or form is None or DEPTH_FIELD not in form.field_names():
            self.depth_label.setVisible(False)
            return
        editor = form.editor(DEPTH_FIELD)
        setter = getattr(editor, "setValue", None)
        getter = getattr(editor, "value", None)
        if setter is None or getter is None:
            self.depth_label.setVisible(False)
            return
        if float(getter()) >= floor - 1e-9:
            self.depth_label.setVisible(False)
            return
        setter(float(floor))
        self.depth_label.setText(DEPTH_CLAMP_NOTE.format(floor=floor))
        self.depth_label.setVisible(True)

    # -- buttons -------------------------------------------------------
    def _on_value_changed(self) -> None:
        self._clamp_depth()
        self._update_enabled()

    def _update_enabled(self) -> None:
        error = self.form.validate() if self.form is not None else None
        valid = self._op is not None and error is None
        adjusting = self.is_adjusting
        analysis = self.is_adjusting_analysis
        mode_adjusting = adjusting or analysis
        # 旧 go_button の「調整中は無効」は撤廃: 主コマンドが両モードを兼ねる
        # 以上、op があってフォームが valid なら常に有効(prompt9.md タスク1)。
        self.apply_button.setEnabled(valid)
        self.apply_button.setText(
            self.ADJUST_LABEL if mode_adjusting else self.INSERT_LABEL
        )
        self.cancel_button.setEnabled(self._op is not None)
        # p.51-52: Run と手動ピッキングは Group tool のときだけ出す。
        self.run_button.setVisible(analysis)
        self.run_button.setEnabled(valid and analysis)
        self.manual_picking_button.setVisible(analysis and self._supports_manual_picking)
        self.manual_picking_button.setEnabled(
            valid and analysis and self._supports_manual_picking
        )
        if error:
            self.message_label.setText(error)
            self.message_label.setVisible(True)
        else:
            self.message_label.setVisible(False)
        self._update_response_curve()

    def _on_apply(self) -> None:
        """主コマンド: モードで ``goRequested`` / ``changeRequested`` に分岐。

        調整モード (Block / 解析ブロックのどちらか) を押しても、そのモード
        は抜けない — mock の編集ループ (edit → 変更 → 出力を見る → また
        edit) を回すためで、抜ける手段は ``取消`` だけ(PDF p.24-27)。
        """
        if self._op is None or self.form is None:
            return
        error = self.form.validate()
        if error:
            self.message_label.setText(error)
            self.message_label.setVisible(True)
            return
        params = self.form.validated_params()
        if self.is_adjusting or self.is_adjusting_analysis:
            self.changeRequested.emit(self._op.op_id, params)
        else:
            self.goRequested.emit(self._op.op_id, params)

    def _on_run(self) -> None:
        """``Run`` (p.52): explicit, manual execution of a Group tool."""
        if self._op is None or self.form is None or not self.is_adjusting_analysis:
            return
        if self.form.validate():
            return
        self.runAnalysisRequested.emit(self._op.op_id, self.form.validated_params())

    def _on_manual_picking(self) -> None:
        """``set manual picking and run analysis`` (p.59).

        Emits the *block id*, not the params: the controller opens the
        dialog for that block's picking stage, and everything from ``Go``
        onwards (override → 差分再計算 → Run) happens without a second
        button press (p.60-63).
        """
        if self._analysis_block_id is None or not self._supports_manual_picking:
            return
        self.manualPickingRequested.emit(str(self._analysis_block_id))

    def _on_cancel(self) -> None:
        """``取消``: モードで旧 ``Exit`` / 旧 ``cancel`` に分岐。

        調整モードなら旧 ``Exit`` — モードを抜け、何も書かない。それ以外
        は旧 ``cancel`` — フォームを閉じるだけで、モデルにもエンジンにも
        一切影響しない(受け入れ条件)。どちらも Command を発行しない。
        """
        self.clear_caution()
        if self.is_adjusting or self.is_adjusting_analysis:
            self.exit_adjust_mode()
            self.exitRequested.emit()
        else:
            self.set_op(None)
            self.cancelRequested.emit()

    # -- ゲイン特性曲線 (prompt9.md タスク3/5) ------------------------------
    def set_sampling_rate(self, fs: float | None) -> None:
        """``MainWindow`` が選択列から ``resolve_fs()`` で注入する fs。

        ``None`` は「列が未選択、または fs 不明」— その場合は
        :data:`DEFAULT_FS` で曲線を描き、その旨を曲線の下に断り書きする。
        """
        self._fs = fs
        self._update_response_curve()

    def _update_response_curve(self) -> None:
        if (
            self._op is None
            or self._op.op_id not in _FILTER_OP_IDS
            or self.form is None
        ):
            self.filter_response_view.setVisible(False)
            return
        self.filter_response_view.setVisible(True)
        if self.form.validate() is not None:
            # フォームが invalid な間は直前の有効な曲線を残す(打鍵の途中で
            # 絵が消えると読みづらいため)。
            return
        used_default_fs = self._fs is None
        fs = self._fs if self._fs is not None else DEFAULT_FS
        curve = filter_response(
            self._op.op_id,
            self.form.validated_params(),
            fs,
            used_default_fs=used_default_fs,
        )
        if curve is None:
            self.filter_response_view.set_curve(None, {})
            self.filter_response_view.set_default_fs_notice(None)
            return
        self.filter_response_view.set_curve(curve, hints_for(self._op.op_id).colors)
        self.filter_response_view.set_default_fs_notice(
            DEFAULT_FS if used_default_fs else None
        )
