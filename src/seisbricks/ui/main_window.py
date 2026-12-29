"""MainWindow: left command palette + right block grid (prompt3.md タスク1).

``ui_compsition.pdf`` page 1 is the specification: a two-pane split with the
scrollable command column on the left and the scrollable ``GridStackView``
on the right, and **no fixed output pane** — waveforms live in the modeless
``WaveformWindow`` popup (page 2), which is why nothing here reserves space
for a plot.

This class is wiring only. Widgets emit intent, ``StudioController`` turns
intent into Commands and engine runs; the View never edits the model.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any, Literal, get_args, get_origin

import psutil
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSizePolicy,
    QSplitter,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from src.seisbricks.adapters.group_ops import RayleighInversionOp
from src.seisbricks import app_info
from src.seisbricks.app import app_settings
from src.seisbricks.app.axis_resolution import (
    USED_AXIS_DATA_PRIORITY,
    analysis_axis_for,
    resolve_used_axis,
    valid_axes_of,
)
from src.seisbricks.app.commands import (
    CompositeCommand,
    InsertBlock,
    InsertRow,
    resolve_grid,
)
from src.seisbricks.app.document import Document
from src.seisbricks.app.group_commands import resolve_fs
from src.seisbricks.app.guide_steps import GuideInputs, group_button_hint, next_step
from src.seisbricks.app.section_frame import write_section_csv
from src.seisbricks.app import stage_window_registry
from src.seisbricks.core.engine.cache import CacheStore
from src.seisbricks.core.model.grid import Block
from src.seisbricks.core.model.group import AnalysisBlock
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.ops.group_registry import GroupOpRegistry
from src.seisbricks.core.ops.registry import OpRegistry
from src.seisbricks.ui.controller import ControllerPreviewSource, StudioController
from src.seisbricks.app.run_log import RunLog
from src.seisbricks.core.ops.run_events import RunBegin, RunEnd
from src.seisbricks.ui.docks.guide_bar import GuideBar, TargetHighlight
from src.seisbricks.ui.docks.progress import ProgressDock, format_tqdm_line
from src.seisbricks.ui.docks.run_log import RunLogDock
from src.seisbricks.ui.grid_view.grid_stack_view import GridStackView
from src.seisbricks.ui.group_controller import PICKING_EDITED_NOTE, GroupController
from src.seisbricks.ui.output.dispersion_window import DispersionPickingWindow
from src.seisbricks.ui.output.gather_window import GatherPreviewWindow
from src.seisbricks.ui.output.image_view import DEFAULT_CMAP as DEFAULT_IMAGE_CMAP
from src.seisbricks.ui.output.image_view import ImageFrameView
from src.seisbricks.ui.output.stage_params_dialog import (
    ParamFieldSpec,
    StageParamsDialog,
)
from src.seisbricks.ui.output.waveform_window import WaveformWindow
from src.seisbricks.ui.palette.command_palette import (
    PALETTE_MIN_WIDTH,
    PALETTE_WIDTH_RATIO,
    CommandPalette,
)
from src.seisbricks.ui.palette.form_generator import default_params_for
from src.seisbricks.ui.palette.op_hints import DATA_AXIS_PRIORITY, hints_for
from src.seisbricks.ui.recompute import DEFAULT_DEBOUNCE_MS, Runner

WINDOW_TITLE = app_info.DISPLAY_NAME

RESOURCE_MONITOR_INTERVAL_MS = 2000

REJECTED_LIST_LIMIT = 10
"""開けなかったファイルを通知の本文に並べる上限 (理由ごと)。残りは
「…ほか N 件」とし、全件は詳細欄とログへ回す。本文を件数に比例させると、
数千件で窓が画面を超え、閉じるボタンに手が届かなくなる。"""

logger = logging.getLogger(__name__)

GROUP_ERROR_TITLE = "Error"
GROUP_ERROR_TEXT = "グループ化できませんでした"
"""``UImodify_v2.pdf`` p.6 の体裁。タイトル ``Error``、1 行目に何ができな
かったか、2 行目以降に ``理由: …``。"""


def _load_edition_stage_windows() -> None:
    """この edition が持つ Stage の窓を登録表に入れる (seam S-3 の入口)。

    GUI process でここだけが ``edition`` を呼ぶ。``edition.py`` は有料・
    研究用の module を名指ししてよい唯一の file (G2 の案 (ii')) で、無料版
    の ``edition.py`` は何も登録しない —— そのとき共通の UI は有料の窓の
    module を 1 行も import しない。

    ``MainWindow`` は test で何枚も作られるので、登録は名前で差し替わる
    (``stage_window_registry.register``)。何度呼んでも表は増えない。
    """
    from src.seisbricks.edition import register_stage_windows

    register_stage_windows(stage_window_registry.register)


def _axis_choices_of(schema) -> tuple[str, ...] | None:
    """スキーマの ``axis`` 欄が選べる軸 (``Literal`` の値)。``Literal`` でなければ ``None``。"""
    field = schema.model_fields.get("axis")
    annotation = getattr(field, "annotation", None)
    if get_origin(annotation) is Literal:
        return tuple(str(value) for value in get_args(annotation))
    return None


class MainWindow(QMainWindow):
    """The application's only fixed window."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        document: Document | None = None,
        registry: OpRegistry | None = None,
        cache: CacheStore | None = None,
        group_registry: GroupOpRegistry | None = None,
        start_dir: str = "",
        debounce_ms: int = DEFAULT_DEBOUNCE_MS,
        runner: Runner | None = None,
        settings: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(1280, 760)
        self._settings = (
            settings if settings is not None else app_settings.default_settings()
        )

        self.controller = StudioController(
            document=document,
            registry=registry,
            cache=cache,
            window_parent=self,
            debounce_ms=debounce_ms,
            runner=runner,
            parent=self,
        )
        self.group_controller = GroupController(
            self.controller, group_registry=group_registry, parent=self
        )

        self.command_palette = CommandPalette(self, start_dir=start_dir)
        self.command_palette.setMinimumWidth(PALETTE_MIN_WIDTH)
        self.command_palette.tool_palette.set_registry(self.controller.registry)
        self.command_palette.group_tool_palette.set_registry(
            self.group_controller.group_registry
        )
        self._datasheet_path = app_settings.load_datasheet_path(self._settings)
        self.command_palette.open_data_panel.set_datasheet_path(self._datasheet_path)

        self.grid_view = GridStackView(self)
        self.grid_view.op_registry = self.controller.registry
        self.grid_view.group_op_registry = self.group_controller.group_registry
        self.grid_view.set_document(self.controller.document)
        # prompt8 (p.3): output 行のプレビュー供給。View は Controller を
        # 知らないので、細いプロトコル越しに注入する。
        self.output_source = ControllerPreviewSource(self.controller)
        self.grid_view.set_output_source(self.output_source)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.addWidget(self.command_palette)
        self.guide_bar = GuideBar(self)
        self.guide_bar.set_collapsed(app_settings.load_guide_hidden(self._settings))
        self._guide_highlight = TargetHighlight(self)
        self._guide_target: QWidget | None = None
        self._guide_running: set[str] = set()
        grid_side = QWidget(self)
        column = QVBoxLayout(grid_side)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(self.grid_view, 1)
        column.addWidget(self.guide_bar, 0)
        self.splitter.addWidget(grid_side)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        palette_width = max(PALETTE_MIN_WIDTH, int(self.width() * PALETTE_WIDTH_RATIO))
        self.splitter.setSizes([palette_width, self.width() - palette_width])
        self.setCentralWidget(self.splitter)

        self.statusBar().showMessage(
            "Open/input data でデータ列を追加 → 列を選択 → Tools → "
            "Parameter settings → Go"
        )

        self.progress_dock = ProgressDock(self)
        self.statusBar().addPermanentWidget(self.progress_dock)

        self._analysis_progress_t0: float | None = None
        """実行中のグループ解析の開始時刻 (``None`` = 実行していない)。"""
        self._analysis_progress_last: tuple[int, int] | None = None
        """最後に受け取った ``(done, total)``。完了文言に出すために持つ。"""
        self._analysis_progress_painted_at: float = 0.0
        """最後に ``repaint()`` した時刻 (再描画の間引き用。§5.3)。"""

        # plan53: 実行ログのドック。信号との接続は group_controller 側 (T4)。
        self.run_log = RunLog()
        self.run_log_dock = RunLogDock(self)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.run_log_dock)
        self.run_log_dock.hide()
        self.run_log_dock.clearRequested.connect(self._on_run_log_clear)
        self._run_log_painted_at: float = 0.0
        self._run_log_sized = False
        """初回の ``resizeDocks`` を済ませたか。"""

        self._gather_windows: dict[tuple[str, str], GatherPreviewWindow] = {}
        """(block_id, stage_id) -> 開いている中間生成データのプレビュー窓。

        モードレスで、同じ Stage には**窓を 1 つだけ** (prompt18 タスク5)。
        ``WaveformWindow`` と同じく ``closed`` シグナルで登録を外す。"""

        self._section_windows: dict[str, WaveformWindow] = {}
        """block_id -> 拡大した断面の窓 (prompt21 確認事項(3))。

        同じ約束で、1 つの解析には窓を 1 つだけ。"""

        self._stage_param_dialogs: dict[tuple[str, str], StageParamsDialog] = {}
        """(block_id, stage_id) -> 開いている stage パラメータ編集ポップアップ
        (v10 p.2/p.4)。同じ Stage には 1 つだけ (prompt18 タスク5 と同じ約束)。"""

        self._dispersion_windows: dict[tuple[str, str], DispersionPickingWindow] = {}
        """(block_id, stage_id) -> 開いている分散ピッキング窓 (prompt23c)。

        ``_gather_windows`` と同じ鍵・同じ約束 —— モードレスで、同じ Stage
        には窓を 1 つだけ。中身が違う (gather 波形ではなく分散イメージ + 編集)
        ので辞書を分けてある: 同じ鍵空間に混ぜると、``◁`` ``▷`` を送るだけの
        窓と編集中の窓を取り違える。"""

        _load_edition_stage_windows()
        self._stage_providers = stage_window_registry.providers_for(self)
        """この窓ぶんの「Stage 行 -> 専用の窓」提供者 (seam S-3)。

        共通の UI はどんな解析の窓があるかを知らない —— 窓を出せる側が
        ``src/seisbricks/edition.py`` 経由で
        :mod:`~src.seisbricks.app.stage_window_registry` に登録し、ここで
        この窓ぶんの実体になる。登録が 1 つも無い edition では空タプルで、
        すべての Stage 行が gather プレビューへ落ちる。"""

        self._skip_adjust_for_block: BlockId | None = None
        self._tool_defaults: dict[str, Any] = {}
        """ツールの欄に自動で入れた値 (``_sync_tool_defaults`` が、手で変えた欄を見分ける)。"""
        """設置直後の 1 回だけ 調整モード の入口を飛ばす
        (:meth:`_select_without_adjust_mode`)."""

        self.show_blocking_error = self._show_blocking_error
        """Modal error presenter, as a **replaceable attribute**.

        ``QMessageBox.critical`` spins its own event loop even offscreen, so
        a test that let it run would hang rather than fail. Tests swap in a
        recording callable; production keeps :meth:`_show_blocking_error`."""

        self.ask_sidecar_recovery = self._ask_sidecar_recovery
        """Replaceable attribute: ``(title, text, *, offer_all) -> str``。

        壊れたサイドカー JSON をどうするか選ばせるモーダル。返り値は
        ``"abort"`` / ``"regenerate"``、``offer_all`` のとき「以降すべてに
        適用」を選べば ``"abort_all"`` / ``"regenerate_all"``。
        ``QMessageBox`` はオフスクリーンでも event loop を回すので、
        **テストは差し替える**。"""

        self.show_file_errors = self._show_file_errors
        """Replaceable attribute: ``(title, summary, details) -> None``。

        開けなかったファイルの通知。**モーダルにしない** —— 件数がいくら
        多くても操作を止めない。テストは差し替える。"""

        self._file_error_box: QMessageBox | None = None

        self._build_actions()
        self._build_toolbars()
        self._start_resource_monitor()
        self._connect()
        self.controller.document.add_listener(self._on_document_changed)
        self._on_document_changed(self.controller.document)
        self._guide_ready = True

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        """アプリ終了時の後始末 (R-10, distribution_design_report.md §4.3 の 7)。

        走行中の別プロセス (heavy ジョブ / Stage の窓が抱える裏の再計算) を
        止め、その一時 npz を消す。止めないと子プロセスと一時ファイルが
        残る。まだ撃っていない debounce 再計算も捨てる。
        """
        self._resource_timer.stop()
        self.controller.scheduler.cancel()
        self.controller.cancel_heavy_job()
        for provider in self._stage_providers:
            provider.close()
        super().closeEvent(event)

    # -- setup ---------------------------------------------------------
    def _build_actions(self) -> None:
        self.show_waveform_action = QAction("選択列の波形を表示", self)
        self.show_waveform_action.setShortcut(QKeySequence("Ctrl+W"))
        self.show_waveform_action.triggered.connect(self.show_selected_waveforms)
        self.addAction(self.show_waveform_action)

        # R11 グループ化 (p.45 の「グループ化コマンド」)
        self.make_group_action = QAction("選択列をグループ化", self)
        self.make_group_action.setShortcut(QKeySequence("Ctrl+G"))
        self.make_group_action.triggered.connect(self.make_group)
        self.addAction(self.make_group_action)

        self.save_project_action = QAction("プロジェクトを保存", self)
        self.save_project_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_project_action.triggered.connect(self.save_project_dialog)
        self.addAction(self.save_project_action)

        self.open_project_action = QAction("プロジェクトを開く", self)
        self.open_project_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_project_action.triggered.connect(self.open_project_dialog)
        self.addAction(self.open_project_action)

        # prompt17 (v3 p.4): ラベル・ツールチップ・ステータスバーの文言は
        # 「元に戻す」/「やり直す」に統一する(PDF の口語「戻る」は採らない —
        # pptx の実際のラベルも「元に戻す」)。
        self.undo_action = QAction("元に戻す", self)
        # 実測 (着手前): `QKeySequence.StandardKey.Redo` はこの環境で
        # 既に `Ctrl+Y` に解決される。`StandardKey.Undo` は全環境で `Ctrl+Z`。
        # それでも Windows 既定の `Ctrl+Y` を明示的に足しておく — 環境依存で
        # 解決が変わっても PDF の言う「やり直す (Ctrl+Y)」が必ず効くように。
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_action.triggered.connect(self.undo)
        # 実測: このバージョンの Qt では setToolTip の前後どちらに
        # setShortcut(s) を置いてもツールチップは上書きされない
        # (PDF の指摘は古い Qt の挙動)。それでも「ショートカットを先に、
        # ツールチップを後に」という安全な順序で書いておく。
        self.undo_action.setToolTip("元に戻す (Ctrl+Z)")
        self.undo_action.setStatusTip("元に戻す (Ctrl+Z)")
        self.undo_action.setIcon(
            self._standard_icon_or_none(QStyle.StandardPixmap.SP_ArrowBack)
        )
        if self.undo_action.icon().isNull():
            self.undo_action.setText("←")
        self.addAction(self.undo_action)

        self.redo_action = QAction("やり直す", self)
        # 実測: この環境では `StandardKey.Redo` が既に `Ctrl+Y` に解決される
        # ため、素朴に両方渡すと同じ `QKeySequence` が重複登録され、Qt が
        # "Ambiguous shortcut overload" として黙って握りつぶす(どちらの
        # キーも効かなくなる)。重複を除いてから渡す。
        redo_shortcuts: list[QKeySequence] = []
        for candidate in (QKeySequence.StandardKey.Redo, QKeySequence("Ctrl+Y")):
            sequence = QKeySequence(candidate)
            if sequence not in redo_shortcuts:
                redo_shortcuts.append(sequence)
        self.redo_action.setShortcuts(redo_shortcuts)
        self.redo_action.triggered.connect(self.redo)
        self.redo_action.setToolTip("やり直す (Ctrl+Y)")
        self.redo_action.setStatusTip("やり直す (Ctrl+Y)")
        self.redo_action.setIcon(
            self._standard_icon_or_none(QStyle.StandardPixmap.SP_ArrowForward)
        )
        if self.redo_action.icon().isNull():
            self.redo_action.setText("→")
        self.addAction(self.redo_action)
        self._update_history_actions()

    def _standard_icon_or_none(self, standard_pixmap) -> QIcon:
        """`QStyle` のアイコンが取れなければ空の `QIcon` を返す。

        外部の画像ファイルを増やさない (仕様の確認事項(2))。呼び出し側は
        `icon().isNull()` を見てテキスト `←`/`→` にフォールバックする。
        """
        icon = self.style().standardIcon(standard_pixmap)
        return icon if not icon.isNull() else QIcon()

    def _build_toolbars(self) -> None:
        """v3 p.4: `←`/`→` をウィンドウ上端のツールバーに載せる。

        `QSplitter` の中身には触らない —— タイトル帯の下・両ペインより上、
        という PDF p.4 の位置取りは `addToolBar` だけで満たせる。
        """
        self.history_toolbar = self.addToolBar("履歴")
        self.history_toolbar.setObjectName("history_toolbar")
        self.history_toolbar.setMovable(False)
        self.history_toolbar.setFloatable(False)
        self.history_toolbar.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonIconOnly
        )
        self.history_toolbar.addAction(self.undo_action)
        self.history_toolbar.addAction(self.redo_action)

        # CPU/メモリ使用率モニター。右端に寄せるため伸縮スペーサーを挟む。
        spacer = QWidget(self)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.history_toolbar.addWidget(spacer)
        self._resource_label = QLabel("CPU: --%  MEM: --%", self)
        self.history_toolbar.addWidget(self._resource_label)

    def _start_resource_monitor(self) -> None:
        """2秒おきにCPU/メモリ使用率を更新する (システム全体)。"""
        psutil.cpu_percent(interval=None)  # 最初の呼び出しは基準値取りのみ
        self._resource_timer = QTimer(self)
        self._resource_timer.setInterval(RESOURCE_MONITOR_INTERVAL_MS)
        self._resource_timer.timeout.connect(self._update_resource_usage)
        self._resource_timer.start()

    def _update_resource_usage(self) -> None:
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory().percent
        self._resource_label.setText(f"CPU: {cpu:.0f}%  MEM: {mem:.0f}%")

    def _connect(self) -> None:
        palette = self.command_palette
        palette.open_data_panel.filesChosen.connect(self._on_files_chosen)
        palette.open_data_panel.datasheetRequested.connect(self.choose_datasheet)
        palette.open_data_panel.groupRequested.connect(self.make_group)
        self.guide_bar.locateRequested.connect(self._on_guide_locate)
        self.guide_bar.collapsedChanged.connect(self._on_guide_collapsed)
        self.splitter.splitterMoved.connect(lambda *_: self._refresh_guide())
        palette.group_tool_palette.groupToolSelected.connect(
            lambda *_: self._refresh_guide()
        )
        palette.tool_palette.toolSelected.connect(self._on_tool_selected)
        palette.param_dock.goRequested.connect(self._on_go)
        palette.param_dock.cancelRequested.connect(self._on_cancel)
        palette.param_dock.changeRequested.connect(self._on_change)
        palette.param_dock.exitRequested.connect(self._on_exit_adjust_mode)

        self.grid_view.laneActivated.connect(self.controller.open_waveform)
        self.grid_view.laneSelectionChanged.connect(self._on_lane_selection_changed)
        # 調整モードの入口 (prompt4.md タスク6): Block を選ぶと現行値が出る
        self.grid_view.blockSelectionChanged.connect(self._on_block_selection_changed)
        # prompt14 (v3 p.1 ②): 空セルを選ぶと、そこが 設置 の宛先になる
        self.grid_view.targetSelectionChanged.connect(
            self._on_target_selection_changed
        )
        self.grid_view.extendSpanRequested.connect(self._on_extend_span)
        self.grid_view.fillSpanRequested.connect(self._on_fill_span)
        self.grid_view.moveBlockRequested.connect(self._on_move_block)
        # prompt33_4 (v12 p.4-6, T4): Tools パレットからの D&D 配置
        self.grid_view.toolDropped.connect(self._on_tool_dropped)
        # prompt45_3 (plan45 §4.8 E8): Group tools パレットからの D&D 配置
        self.grid_view.groupToolDropped.connect(self._on_group_tool_dropped)
        self.grid_view.reorderLanesRequested.connect(self._on_reorder_lanes)
        self.grid_view.deleteInThisDataRequested.connect(self._on_delete_in_this_data)
        self.grid_view.deleteInAllDataRequested.connect(self._on_delete_in_all_data)
        self.grid_view.laneRemoveRequested.connect(self._on_remove_lane)
        # prompt13 (v3 p.1 ①): ガターの [+] / 行間クリック / 行の右クリック
        self.grid_view.rowInsertRequested.connect(self._on_insert_row)
        self.grid_view.rowRemoveRequested.connect(self._on_remove_row)
        # prompt8 (p.3): サムネイルはシングルクリックで既存の WaveformWindow を
        # 開く。新種のポップアップは作らない (前提コンテキスト)。
        self.grid_view.outputPreviewActivated.connect(self._on_output_preview_activated)
        # prompt21 (v5 p.2): 解析ブロック直下の断面プレビュー。ダブルクリック
        # で拡大窓 (確認事項(3): PgToolbar が view に求めるのは plot_item と
        # view_box の 2 つだけで、ImageFrameView は両方持っている)。
        self.grid_view.set_analysis_preview_source(self.group_controller)
        self.grid_view.analysisPreviewActivated.connect(
            self._on_analysis_preview_activated
        )
        self.controller.outputsUpdated.connect(self.grid_view.refresh_outputs)
        self.controller.recomputeStarted.connect(self._on_recompute_started)

        self.controller.historyChanged.connect(self._update_history_actions)
        self.controller.errorRaised.connect(self._show_error)
        self.controller.recomputeFinished.connect(self._on_recompute_finished)

        # 重量ジョブ (cost_hint="heavy") の進捗/キャンセル (prompt5.md タスク6)
        runner = self.controller.subprocess_runner
        runner.progressChanged.connect(self.progress_dock.set_progress)
        runner.finished.connect(lambda _result: self.progress_dock.set_idle())
        runner.cancelled.connect(self.progress_dock.set_idle)
        runner.failed.connect(self._on_heavy_job_failed)
        self.progress_dock.cancelRequested.connect(self.controller.cancel_heavy_job)

        # -- prompt6: グループ / Group tools / マニュアルピッキング ---------
        self.grid_view.makeGroupRequested.connect(self._on_make_group_requested)
        self.grid_view.toggleExpandRequested.connect(self._on_toggle_expand)
        self.grid_view.groupSelectionChanged.connect(self._on_group_selection_changed)
        self.grid_view.analysisSelectionChanged.connect(
            self._on_analysis_selection_changed
        )
        self.grid_view.analysisSelectionChanged.connect(
            lambda *_: self._refresh_guide()
        )
        self.grid_view.stageSelectionChanged.connect(self._on_stage_selection_changed)
        # prompt18 (v4 p.1): Stage 行のダブルクリック / 右クリック 結果を表示
        self.grid_view.stageActivated.connect(self._on_stage_activated)
        self.grid_view.runAnalysisRequested.connect(self._on_run_analysis)
        self.grid_view.analysisRemoveRequested.connect(self._on_remove_analysis)

        palette.group_tool_palette.addAnalysisRequested.connect(self._on_add_analysis)
        palette.param_dock.runAnalysisRequested.connect(self._on_param_run_analysis)
        palette.param_dock.manualPickingRequested.connect(self._on_manual_picking)

        group = self.group_controller
        group.errorRaised.connect(self._show_error)
        group.cautionsRaised.connect(palette.caution_banner.show_cautions)
        group.analysisStarted.connect(self._on_analysis_started)
        group.analysisFinished.connect(self._on_analysis_finished)
        group.analysisProgress.connect(self._on_analysis_progress)
        group.runLogEvent.connect(self._on_run_log_event)

    # -- slots ---------------------------------------------------------
    def _on_files_chosen(self, paths: list[str]) -> None:
        """列を追加する前に位置情報・必須パラメータの状態を判定する。

        seg2 / .DAT は ``datasheet_preflight`` (plan50 T2)、``.npz`` は
        ``input_params`` (T9) が見る。``pf.check`` は ``.npz`` を
        ``OK_JSON`` で素通しするので、必須パラメータの検査はその**後**に
        挿す —— sg2 側の判定は 1 行も変えない。

        拒否されたファイルがあっても、同時に選ばれた他のファイルは追加する。
        どちらの理由で拒否されたかは別の文面になるが、**ダイアログは 1 回
        だけ**出す (sg2 と npz が同時に拒否されても 2 回出さない)。
        """
        from src.seisbricks.app import datasheet_preflight as pf
        from src.seisbricks.app import input_params as ip

        accepted: list[str] = []
        obs_ids: dict[str, str | None] = {}
        need_datasheet: list[tuple[str, str]] = []
        missing_params: list[tuple[str, str]] = []

        def accept(path: str) -> bool:
            """必須パラメータを検査し、通れば ``accepted`` に入れて True。

            ``ip.check`` は ``.npz`` 以外を「チェック対象外」として
            素通しするので、拡張子の分岐は 1 箇所 (input_params 側) に
            寄せてある。
            """
            report = ip.check(path)
            if report.verdict in (ip.InputVerdict.MISSING, ip.InputVerdict.UNREADABLE):
                missing_params.append((path, report.reason))
                return False
            accepted.append(path)
            return True

        checked = [
            (path, *pf.check(path, datasheet_path=self._datasheet_path))
            for path in paths
        ]
        # 壊れた JSON が複数あるときだけ「以降すべてに適用」を出す。
        offer_all = (
            sum(verdict is pf.Preflight.BROKEN_JSON for _p, verdict, _o, _r in checked)
            > 1
        )
        sticky_choice: str | None = None
        for path, verdict, obs_id, reason in checked:
            if verdict is pf.Preflight.OK_JSON:
                accept(path)
            elif verdict is pf.Preflight.OK_DATASHEET:
                if accept(path):
                    obs_ids[path] = obs_id
            elif verdict is pf.Preflight.BROKEN_JSON:
                choice = sticky_choice or self.ask_sidecar_recovery(
                    "サイドカー JSON が壊れています",
                    f"{os.path.basename(path)}: {reason}\n\n"
                    "読み込みを中止するか、datasheet から再生成するか選んでください。"
                    "(再生成すると既存の JSON は .json.bak に退避されます)",
                    offer_all=offer_all,
                )
                if choice.endswith("_all"):
                    sticky_choice = choice
                ok, why = self._recover_sidecar(path, obs_id, choice)
                if ok:
                    if accept(path):
                        obs_ids[path] = obs_id
                else:
                    need_datasheet.append((path, why))
            else:
                need_datasheet.append((path, reason))
        n_rejected = len(need_datasheet) + len(missing_params)
        if n_rejected:
            self._report_rejected_files(
                (
                    (pf.NEED_DATASHEET_MESSAGE, need_datasheet),
                    (ip.MISSING_PARAMS_HEADER, missing_params),
                ),
                total=len(paths),
            )
        rejected_note = f" ({n_rejected} 件は開けませんでした)" if n_rejected else ""
        if accepted:
            lanes = self.controller.add_lanes_from_paths(
                accepted, datasheet_path=self._datasheet_path, obs_id_of=obs_ids
            )
            self.statusBar().showMessage(f"{len(lanes)} 列を追加しました。{rejected_note}")
        elif n_rejected:
            self.statusBar().showMessage(f"{n_rejected} 件のファイルを開けませんでした。")

    def _report_rejected_files(
        self, groups: tuple[tuple[str, list[tuple[str, str]]], ...], *, total: int
    ) -> None:
        """開けなかったファイルを、ログへは全件・画面へは要約で知らせる。

        本文は理由ごとに先頭 :data:`REJECTED_LIST_LIMIT` 件まで (件数に依らず
        窓の大きさが一定)。全件はフルパス付きで詳細欄とログに入れる。
        """
        groups = tuple((header, group) for header, group in groups if group)
        n_rejected = sum(len(group) for _header, group in groups)
        for header, group in groups:
            for path, reason in group:
                logger.warning("開けないファイル: %s (%s)", path, reason or header)

        def line(name: str, reason: str) -> str:
            return f"・{name}" + (f" ({reason})" if reason else "")

        sections = []
        details = []
        for header, group in groups:
            shown = [line(os.path.basename(p), r) for p, r in group[:REJECTED_LIST_LIMIT]]
            if len(group) > REJECTED_LIST_LIMIT:
                shown.append(f"…ほか {len(group) - REJECTED_LIST_LIMIT} 件")
            sections.append(f"{header} ({len(group)} 件)\n\n" + "\n".join(shown))
            details.append(
                f"{header} ({len(group)} 件)\n" + "\n".join(line(p, r) for p, r in group)
            )
        summary = f"{total} 件中 {n_rejected} 件を開けませんでした。\n\n" + "\n\n".join(
            sections
        )
        from src.seisbricks.ui import diagnostics

        log = diagnostics.log_path()
        if log is not None:
            summary += f"\n\n全件はログにも記録しました: {log}"
        self.show_file_errors("データを開けません", summary, "\n\n".join(details))

    def _show_file_errors(self, title: str, summary: str, details: str) -> None:
        """The default ``show_file_errors``: a **non-modal** box with details.

        全件は「詳細を表示」の折りたたみ欄 (スクロール可) に入る。前の通知が
        開いたままなら閉じて差し替え、通知が積み重ならないようにする。
        """
        if self._file_error_box is not None:
            self._file_error_box.close()
        box = QMessageBox(
            QMessageBox.Icon.Warning,
            title,
            summary,
            QMessageBox.StandardButton.Close,
            self,
        )
        box.setDetailedText(details)
        box.setWindowModality(Qt.WindowModality.NonModal)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.finished.connect(lambda _result: setattr(self, "_file_error_box", None))
        self._file_error_box = box
        box.show()

    def _ask_sidecar_recovery(
        self, title: str, text: str, *, offer_all: bool = False
    ) -> str:
        box = QMessageBox(QMessageBox.Icon.Warning, title, text, parent=self)
        regenerate = box.addButton(
            "datasheet から再生成", QMessageBox.ButtonRole.AcceptRole
        )
        abort = box.addButton("読み込みを中止", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(abort)
        if offer_all:
            box.setCheckBox(QCheckBox("以降の壊れた JSON にも同じ選択を適用", box))
        box.exec()
        choice = "regenerate" if box.clickedButton() is regenerate else "abort"
        if offer_all and box.checkBox().isChecked():
            choice += "_all"
        return choice

    def _recover_sidecar(
        self, path: str, obs_id: str | None, choice: str
    ) -> tuple[bool, str]:
        """壊れた JSON を選択に応じて再生成する (D6: ``.bak`` へ退避してから)。

        ``choice`` は :attr:`ask_sidecar_recovery` の返り値。
        ``(続行してよいか, 拒否時の理由)`` を返す。"abort" では JSON に触れない。
        """
        if not choice.startswith("regenerate"):
            return False, "読み込みを中止しました。"
        if not self._datasheet_path or not obs_id:
            return False, "再生成には datasheet と obs_id が必要です。"

        from src.converter.json_sidecar import (
            ensure_sidecar_from_excel,
            get_sidecar_json_path,
        )

        json_path = get_sidecar_json_path(path)
        backup = json_path.with_suffix(".json.bak")
        try:
            os.replace(json_path, backup)
        except OSError as exc:
            return False, f"既存 JSON を退避できません: {exc}"
        try:
            ensure_sidecar_from_excel(
                path,
                datasheet_path=self._datasheet_path,
                obs_id=obs_id,
                expected_num_sensor=None,
            )
        except Exception as exc:  # noqa: BLE001
            try:
                os.replace(backup, json_path)
            except OSError:
                pass
            return False, f"再生成に失敗しました: {exc}"
        return True, ""

    def _datasheet_start_dir(self) -> str:
        if self._datasheet_path:
            return os.path.dirname(self._datasheet_path)
        return ""

    def choose_datasheet(self) -> str | None:
        path, _chosen = QFileDialog.getOpenFileName(
            self,
            "データシートを選択",
            self._datasheet_start_dir(),
            "データシート (*.xlsx *.xlsm *.csv);;すべてのファイル (*)",
        )
        if path:
            self.set_datasheet_path(path)
        return path or None

    def set_datasheet_path(self, path: str | None) -> None:
        self._datasheet_path = path or None
        app_settings.save_datasheet_path(self._settings, self._datasheet_path)
        self.command_palette.open_data_panel.set_datasheet_path(self._datasheet_path)
        self.statusBar().showMessage(
            f"データシートを設定しました: {self._datasheet_path}"
            if self._datasheet_path
            else "データシートの設定を解除しました。"
        )

    def _on_tool_selected(self, op_id: str) -> None:
        registry = self.controller.registry
        op = registry.get(op_id) if op_id in registry else None
        dock = self.command_palette.param_dock
        dock.set_op(op, params=self._tool_initial_params(op))
        self._tool_defaults = dock.form.values() if dock.form is not None else {}

    def _sync_tool_defaults(self, lane_ids: list) -> None:
        """置く場所を選び直したら、``axis`` などの初期値をそのデータに合わせ直す。

        ツールを先に選ぶ順序 (tool → 位置 → 設置) では、ツールを選んだ時点に
        データが決まっておらず、データに無い軸が入ったままになる。合わせ直すのは
        **自動で入った値のままの欄だけ**で、利用者が変えた欄には触らない。
        置いたブロックを編集している間 (``変更``) も何もしない。
        """
        dock = self.command_palette.param_dock
        if (
            not lane_ids
            or dock.op is None
            or dock.form is None
            or dock.is_adjusting
            or dock.is_adjusting_analysis
        ):
            return
        lane_id = LaneId(str(lane_ids[0]))
        if self.controller._result_data(lane_id) is None:
            return  # まだ計算前。軸が分からないうちに書き換えない。
        fresh = self._tool_initial_params(dock.op, lane_id=lane_id) or {}
        current = dock.form.values()
        untouched = {
            name: value
            for name, value in fresh.items()
            if name in self._tool_defaults
            and current.get(name) == self._tool_defaults[name]
        }
        if not untouched:
            return
        dock.form.set_values(untouched)
        # 欄の丸めを通った後の値を控える (次の比較で「手で変えた」と誤らない)。
        shown = dock.form.values()
        self._tool_defaults.update({name: shown[name] for name in untouched})

    def _on_tool_dropped(
        self, op_id: str, kind: str, row_position: int, slot: int, path=()
    ) -> None:
        """Tools パレットからの D&D 配置 (v12 p.4-6, T4; plan42 §4.8 D6)。

        フォームは開かず、既定値のまま置く (要件 P5)。``kind=="gap"`` は
        新しい row と block を ``CompositeCommand`` で 1 手にまとめる
        (plan33 §13 (5): row を作るのは gap に落ちたときだけ)。``path`` は
        展開したグループの子 Grid を指せる (plan42 §4.8)。
        """
        registry = self.controller.registry
        if op_id not in registry:
            self.statusBar().showMessage(f"未登録の op です: {op_id}")
            return
        op = registry.get(op_id)
        path = tuple(path or ())
        scope = self.grid_view._scope_of_path(path)
        if scope is None:
            return
        lane_id = scope.lane_at_slot(slot)
        if lane_id is None:
            return
        initial = self._tool_initial_params(op, lane_id=lane_id)
        params = default_params_for(op.param_schema, hints_for(op_id), initial)
        if kind == "row":
            row_index = self.grid_view._row_index_at(row_position, scope)
            if row_index is None:
                return
            self.controller.insert_block(op_id, params, [lane_id], row_index=row_index)
        elif kind == "gap":
            rows = sorted(scope.grid.rows, key=lambda row: row.index)
            if row_position < len(rows):
                new_index = rows[row_position].index
            else:
                new_index = max((row.index for row in rows), default=-1) + 1
            block = Block(
                id=BlockId(uuid.uuid4().hex),
                op_id=op_id,
                params=params,
                span={lane_id},
            )
            self.controller.document.apply(
                CompositeCommand(
                    [InsertRow(row_position, path), InsertBlock(new_index, block)]
                )
            )
        else:
            return
        self.statusBar().showMessage(f"{op.display_name} を配置しました。")

    def _tool_initial_params(self, op, *, lane_id=None) -> dict | None:
        """単発 Tools op の ``axis`` 既定値 = **used axis** (報告1)。

        解析ブロックの軸 (:func:`analysis_axis_for`) を最優先に、無ければ
        対象列のデータが持つ軸を z > y > x で選ぶ —— Group tool の
        ``_analysis_params_for`` と同じ規則。``lane_id`` はドロップ先の列で、
        省略時は ``_on_go`` の宛先と同じく「空セル > 列選択」の先頭を使う。
        """
        if op is None or "axis" not in op.param_schema.model_fields:
            return None
        target = self.grid_view.selected_target
        if lane_id is not None:
            lane_ids = [lane_id]
        elif target is not None:
            lane_ids = list(target[1])
        else:
            lane_ids = self.grid_view.selected_lane_ids
        data = self.controller._result_data(lane_ids[0]) if lane_ids else None
        axis = resolve_used_axis(
            analysis_axis_for(self.controller.document.all_groups()),
            valid_axes_of(data) if data is not None else (),
            allowed=_axis_choices_of(op.param_schema),
        )
        if axis is None:
            return None
        params: dict = {"axis": axis}
        if op.op_id == "core_bridge.timepick" and data is not None:
            arr = getattr(data, axis, None)
            fs = float(getattr(data, "fs", 0.0) or 0.0)
            if arr is not None and getattr(arr, "ndim", 0) == 2 and fs > 0.0:
                params["t_to"] = arr.shape[1] / fs
        return params

    def _on_go(self, op_id: str, params: dict) -> None:
        """``設置``: 宛先は「空セル > 列選択 > 未指定」の順で決まる。

        順序 A (位置 → tool → param → 設置) と順序 B (tool → param → 位置 →
        設置) が同じ実装になるのはここ —— 押した瞬間に選択とフォームが
        揃っていればよい、という 1 つの条件に還元されるので、別々の状態機械
        は作らない (prompt14「順序 A と B が同じ実装になる理由」)。
        """
        dock = self.command_palette.param_dock
        target = self.grid_view.selected_target
        row_index = target[0] if target is not None else None
        span = (
            list(target[1])
            if target is not None
            else self.grid_view.selected_lane_ids
        )
        if not span:
            # v3 p.1 項目2: モデルには一切触らない。
            dock.show_caution(dock.PLACEMENT_CAUTION)
            self.statusBar().showMessage(dock.PLACEMENT_CAUTION)
            return
        block = self.controller.insert_block(op_id, params, span, row_index=row_index)
        if block is None:
            return
        dock.clear_caution()
        row = self.controller.row_index_of(block.id)
        # 設置したら宛先は解く: 次のクリックは「隣の空セル」であることが
        # 多く、選択が残っていると何を指しているのか読めなくなる (タスク4)。
        self.grid_view.clear_target()
        self._select_without_adjust_mode(block.id)
        self.statusBar().showMessage(
            f"{self.controller.registry.get(op_id).display_name} を "
            f"row {row} の {len(span)} 列に設置しました。"
        )

    def _select_without_adjust_mode(self, block_id: BlockId) -> None:
        """設置した直後のブロックを選択状態にする —— ただし挿入モードのまま。

        タスク4 は 2 つのことを同時に要求している: 「そのブロックを選択状態
        にし」と「``Parameter settings`` のモードは prompt9 のまま(挿入モード
        のまま留まる)」。既定の配線ではブロック選択がそのまま 調整モード の
        入口 (``_on_block_selection_changed``) なので、その 1 回だけを飛ばす。

        一発限りで、選択経路そのものは共通のまま —— **次に**同じブロックを
        クリックしたときは、今までどおり 調整モード に入る。
        """
        self._skip_adjust_for_block = block_id
        try:
            self.grid_view.select_block(block_id)
        finally:
            self._skip_adjust_for_block = None

    def _on_target_selection_changed(self, row_index, lane_ids: list) -> None:
        """空セルを選んだ/解いた (v3 p.1 ②)。"""
        if row_index is None:
            return
        # 「ラベルは次に位置が選ばれた時点で消える」(prompt14 タスク3)
        self.command_palette.param_dock.clear_caution()
        self._update_param_dock_fs(lane_ids)
        self._sync_tool_defaults(lane_ids)
        self.statusBar().showMessage(
            f"設置先: row {int(row_index)} の {len(lane_ids)} 列"
        )

    def _on_recompute_started(self, generation: int) -> None:
        self.statusBar().showMessage(f"再計算中… (generation {generation})")
        # 走り始めた時点で output 行を stale (薄い旧波形) に落とす。
        self.grid_view.refresh_outputs()

    def _on_output_preview_activated(self, lane_id: str) -> None:
        """``open_waveform`` raises an existing window rather than opening a
        second one, so clicking the same thumbnail twice is a no-op."""
        self.controller.open_waveform(lane_id)

    def _on_analysis_preview_activated(self, block_id: str) -> None:
        """プレビューのダブルクリック —— 軸とカラーバー付きで開き直す。

        同じ解析には 1 つだけ。2 度目に窓が増えると、同じ断面が 2 枚並ぶ
        (``_on_stage_activated`` と同じ約束)。**解析は走らせない** ——
        窓を開くことが ``Run`` の代わりになってはいけない (prompt6)。
        """
        key = str(block_id)
        existing = self._section_windows.get(key)
        if existing is not None:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return

        views = self.group_controller.section_views_for(key)
        frame = self.group_controller.section_frame_for(key)
        if frame is None:
            # 断面を持たない解析 (後方散乱分布など) は、Stage 行の
            # 「結果を表示」と同じ窓を開く (同じ解析に 2 枚目は出さない)。
            # どの解析がそうなのかは provider の側が知っている。
            for provider in self._stage_providers:
                if provider.open_block_preview(key):
                    return
            self.statusBar().showMessage(
                self.NO_PREVIEW_MESSAGE
                if self.group_controller.has_result(key)
                else self.NOT_RUN_MESSAGE
            )
            return

        default_cmap = self._default_section_cmap(key)
        window = WaveformWindow(
            self,
            title=frame.title or "断面",
            view=ImageFrameView(cmap=default_cmap or DEFAULT_IMAGE_CMAP),
            toolbar="preview",
            section=True,
        )
        # ``MplHost`` は ``WaveformFrame`` (t_sec / spacing_array) しか描けない
        # ので、断面を映している窓では backend 切り替えを出さない。使えない
        # 選択肢が灰色で残っているより、無いほうが読める。右列は
        # ``PreviewToolbar`` (v9 p.3) になったので、隠す先はフォーム下端の
        # リストである (``pg_toolbar`` は ``None``, plan29 §12 G3)。
        window.preview_toolbar.plot_settings_dialog.backend_combo.setVisible(False)
        if len(views) > 1:
            # v10 p.6: 右列に「反射断面 / NMOスタック速度分布」を出す。
            window.preview_toolbar.set_section_views(
                [(v, self._section_view_label(key, v)) for v in views]
            )
            window.sectionViewSelected.connect(
                lambda v, k=key: self._on_section_view_selected(k, v)
            )
        if default_cmap:
            window.set_default_cmap(default_cmap)
        window.saveDataRequested.connect(lambda k=key: self._on_save_section_data(k))
        window.set_frame(frame)
        window_title = self._section_window_title(key)
        if window_title:
            # v10 p.6 / prompt31: プロット内の題 (``frame.title`` = 解析の
            # 名前) には触らず、**窓の題だけ** PDF の綴りに合わせる。
            window.setWindowTitle(window_title)
        window.set_stale(self.group_controller.is_stale(BlockId(key)))
        window.closed.connect(lambda k=key: self._section_windows.pop(k, None))
        self._section_windows[key] = window
        window.show()

    def _default_section_cmap(self, block_id: str) -> str:
        """その結果窓の既定カラーマップ (v10 p.7 / prompt31)。

        表に無い op は空文字を返す —— ``PlotDefaults.cmap`` は空を
        「従来どおり」と読むので、Rayleigh 等は ``jet`` のままになる。
        """
        return self.SECTION_DEFAULT_CMAPS.get(self._analysis_op_id(block_id), "")

    def _section_window_title(self, block_id: str) -> str:
        """その結果窓の窓枠の題 (空 = ``frame.title`` のまま)。"""
        return self.SECTION_WINDOW_TITLES.get(self._analysis_op_id(block_id), "")

    def _analysis_op_id(self, block_id: str) -> str:
        block = self.controller.document.find_analysis(BlockId(str(block_id)))
        return "" if block is None else str(block.op_id)

    def _on_section_view_selected(self, block_id: str, view: str) -> None:
        """v10 p.6: 「反射断面」⇔「NMOスタック速度分布」の切替。"""
        window = self._section_windows.get(str(block_id))
        if window is None:
            return
        frame = self.group_controller.section_frame_for(block_id, view=view)
        if frame is None:
            self.statusBar().showMessage(self.NO_PREVIEW_MESSAGE)
            return
        window.set_frame(frame)  # ラベル・色域はフレーム由来 (plan30 §13 (9))

    def _refresh_section_window(self, block_id: str) -> None:
        """開いている断面結果窓を、いまの結果で描き直す (prompt31)。

        **窓は開かない** —— 開いていなければ何もしない。見せるビューは
        右列で選ばれているものをそのまま使う (``_on_section_view_selected``
        と同じ読み方)。
        """
        window = self._section_windows.get(str(block_id))
        if window is None:
            return
        view = (
            window.preview_toolbar.current_section_view() or "reflection"
            if window.preview_toolbar is not None
            else "reflection"
        )
        frame = self.group_controller.section_frame_for(block_id, view=view)
        if frame is None:
            return
        window.set_frame(frame)
        window_title = self._section_window_title(str(block_id))
        if window_title:
            window.setWindowTitle(window_title)

    def _refresh_dispersion_windows(self, block_id: str) -> None:
        """開いている分散ピッキング窓を、いまの結果で描き直す (plan54 D-3)。

        **窓は開かない** —— 開いていなければ何もしない。``Run`` の完了
        (``_on_analysis_finished``) から呼ぶ。``変更を適用`` からは呼ばない
        (v9 p.4: 適用だけでは結果が変わっていない)。

        表示中の target は保つ。編集中 (未適用の点を持っている) の窓は
        差し替えない —— ``set_series`` が編集を捨ててしまうので、薄くして
        「古い結果」とだけ見せる (plan54 Q-3 暫定)。
        """
        for (owner, stage_id), window in list(self._dispersion_windows.items()):
            if owner != str(block_id):
                continue
            if window.is_editing:
                window.set_stale(True)
                continue
            series = self.group_controller.dispersion_series_for(owner, stage_id)
            if series is None:
                continue
            index = window.current_index
            window.set_series(series)
            if index is not None:
                window.show_index(index)
            window.set_stale(self.group_controller.is_stale(BlockId(owner)))

    def _on_save_section_data(self, block_id: str) -> None:
        """断面窓の ``データの保存``: 縦=深度・横=CMP 位置のグリッド CSV。

        窓を開いたときの ``frame`` はそのまま使わない —— 押した時点の結果を
        書くため、``section_frame_for`` を引き直す (``NOT_RUN_MESSAGE`` /
        ``NO_PREVIEW_MESSAGE`` と同じ確認)。欠測 (``NaN``) は空セルにする
        (``write_section_csv``)。**いま見えているビュー**を書く
        (v10 p.6: ビュー切替後に押したら切替後の中身を保存する)。
        """
        window = self._section_windows.get(str(block_id))
        view = (
            window.preview_toolbar.current_section_view() or "reflection"
            if window is not None and window.preview_toolbar is not None
            else "reflection"
        )
        frame = self.group_controller.section_frame_for(block_id, view=view)
        if frame is None:
            self.statusBar().showMessage(
                self.NO_PREVIEW_MESSAGE
                if self.group_controller.has_result(block_id)
                else self.NOT_RUN_MESSAGE
            )
            return
        suggested = f"{frame.title or block_id}.csv"
        path, _chosen = QFileDialog.getSaveFileName(
            window, "断面データを CSV で保存", suggested, "CSV (*.csv)"
        )
        if not path:
            return
        try:
            write_section_csv(frame, path)
        except OSError as error:
            self.statusBar().showMessage(f"断面データを保存できません: {error}")
            return
        self.statusBar().showMessage(f"断面データを保存しました: {path}")

    def _on_cancel(self) -> None:
        """``cancel``: nothing but a status message — no Command, no engine."""
        self.command_palette.tool_palette.clear_selection()
        self.statusBar().showMessage("設定を破棄しました。")

    # -- 調整モード (prompt4.md タスク6) -----------------------------------
    def _on_block_selection_changed(self, block_id) -> None:
        """Block クリック → 現行値を出す / 選択解除 → 調整モードを抜ける."""
        dock = self.command_palette.param_dock
        if (
            block_id is not None
            and self._skip_adjust_for_block is not None
            and BlockId(str(block_id)) == self._skip_adjust_for_block
        ):
            return  # 設置直後: グリッドの選択だけ移し、挿入モードのまま留まる
        if block_id is None:
            dock.exit_adjust_mode()
            return
        block = self.controller.document.find_block(BlockId(str(block_id)))
        if block is None or block.op_id not in self.controller.registry:
            dock.exit_adjust_mode()
            return
        op = self.controller.registry.get(block.op_id)
        dock.enter_adjust_mode(op, dict(block.params), block.id)
        self.statusBar().showMessage(
            f"{op.display_name} を調整中です。change で反映、Exit で終了します。"
        )

    def _on_change(self, _op_id: str, params: dict) -> None:
        dock = self.command_palette.param_dock
        block_id = dock.adjust_block_id
        if block_id is None:
            return
        if self.controller.update_block_params(block_id, params) is not None:
            self.statusBar().showMessage("パラメータを更新しました。")

    def _on_exit_adjust_mode(self) -> None:
        self.grid_view.select_block(None)
        self.statusBar().showMessage("調整モードを終了しました。")

    # -- グリッド操作 (prompt4.md タスク1/4/5) ----------------------------
    _SPAN_STOP_REASONS = {
        "block": "同じ行に別のブロックがあるため",
        "group": "グループの列は覆えないため",
        "edge": "グリッドの端のため",
    }
    """なぜ掃いた先まで届かなかったか (``GridStackView._span_resize_limit``)。

    止まるのは**正常動作**なので ``errorRaised`` は出さない (v3 p.2
    「感覚的に操作できる」)。理由だけステータスバーに添える。"""

    def _on_extend_span(self, block_id: str, lane_ids: list) -> None:
        """R5 伸張の結果を文言にする (v3 p.2 で左右両方向になった)。

        語彙は「複製」ではなく **「伸張」** —— PDF p.2 の字面は「複製」だが、
        モデル上これは 1 つの Block の span が広がっただけであり
        (prompt15 仕様の確認事項(1) 案A)、「複製」と言うと `Ctrl+Z` 1 回で
        全部戻ることの説明がつかない。prompt4 以来の語彙を保つ。
        """
        if self.controller.extend_span(block_id, lane_ids) is None:
            return
        report = self.grid_view.last_span_resize
        block = self.controller.document.find_block(BlockId(str(block_id)))
        name = self._op_display_name(block.op_id) if block is not None else "ブロック"
        if report is None:
            self.statusBar().showMessage(f"{len(lane_ids)} 列に伸張しました。")
            return
        toward = "左" if report.direction < 0 else "右"
        message = f"{name} を{toward}へ {report.n_lanes} 列 伸張しました。"
        reason = self._SPAN_STOP_REASONS.get(report.stopped_by or "")
        if reason is not None and report.stop_index is not None:
            message += f"{reason}、{report.stop_index} 列目までで止めました。"
        self.statusBar().showMessage(message)

    def _on_fill_span(self, block_id: str, lane_ids: list) -> None:
        """端グリップのダブルクリック fill の結果を文言にする (plan43 FL1/FL2/FL13)。

        モデル側の上書き・Undo は ``StudioController.fill_span`` が既に
        済ませている。ここは結果をステータスバーに出すだけ。
        """
        result = self.controller.fill_span(block_id, lane_ids)
        if result is None:
            return
        report = self.grid_view.last_span_fill
        name = self._op_display_name(result.block.op_id)
        if not result.added:
            self.statusBar().showMessage(f"{name} は既に端まで効いています。")
            return
        toward = "左" if report is not None and report.direction < 0 else "右"
        message = f"{name} を{toward}端まで {len(result.added)} 列 fill しました。"
        if result.n_overwritten:
            message += f"({result.n_overwritten} ブロックを上書き"
            if result.n_removed:
                message += f"、うち {result.n_removed} ブロックを削除"
            message += ")"
        reason = self._SPAN_STOP_REASONS.get(
            (report.stopped_by if report is not None else None) or ""
        )
        if reason is not None and report is not None and report.stop_index is not None:
            message += f"{reason}、{report.stop_index} 列目までで止めました。"
        self.statusBar().showMessage(message)

    def _on_move_block(self, block_id: str, row_index: int, lane_ids: list) -> None:
        """v3 p.3 移動の結果を文言にする。

        失敗 (INV-2 衝突・Grid またぎ) は ``StudioController`` が
        ``errorRaised`` で理由を出すので、ここは黙って戻る —— 「その位置には
        既にブロックがあるため移動できません。」 はそちら側の文言。

        成功したら選択をそのブロックへ戻す。``Block.id`` は移動でも変わらない
        ので (仕様の確認事項(3) 案A)、調整モード中だったなら
        ``ParamDock`` は同じブロックを指したまま —— そのために
        ``_select_without_adjust_mode`` を使う。選択のためだけに調整モードへ
        *入れて*しまうと、移動が 設置 と違う意味を持ってしまう。
        """
        block = self.controller.move_block(block_id, row_index, lane_ids)
        if block is None:
            return
        self._select_without_adjust_mode(block.id)
        name = self._op_display_name(block.op_id)
        self.statusBar().showMessage(
            f"{name} を row {int(row_index)} の "
            f"{self._column_caption(lane_ids)}へ移動しました。"
        )

    def _grid_caption(self, path: list | tuple | None) -> str:
        """「``Group1`` の中で 」—— root なら空文字 (prompt12 タスク4)。

        展開されたグリッドは親と見た目が似ているので、どこに効いたかを
        言葉で補う。入れ子のグループは外側から並べる。
        """
        names: list[str] = []
        for lane_id in tuple(path or ()):
            group = self.controller.document.find_group(LaneId(str(lane_id)))
            names.append(group.name if group is not None else str(lane_id))
        if not names:
            return ""
        return f"{' の '.join(names)} の中で "

    def _column_caption(self, lane_ids: list) -> str:
        """「3 列」/「3〜5 列」 —— 何列**目**へ落ちたかを PDF の数え方で。

        ヘッダの ``名前 [i/n]`` と同じ 1 始まりの通し番号 (``Grid.lanes``
        の表示順) を使う。移動は「どこへ」が主語なので、設置のときの
        「何列**分**」(``len(span)``) とは別の数え方になる。

        番号は**その列が属する Grid の中で**数える (prompt12) —— 子 Grid の
        列を root の並びで数えると、そこに無い列として ``len`` の側に
        落ちてしまう。
        """
        wanted = {LaneId(str(lane_id)) for lane_id in lane_ids}
        try:
            grid = resolve_grid(self.controller.document.grid, wanted)
        except ValueError:
            grid = self.controller.document.grid
        lanes = grid.lanes_by_order()
        indices = sorted(
            index for index, lane in enumerate(lanes, 1) if lane.id in wanted
        )
        if not indices:
            return f"{len(lane_ids)} 列"
        if len(indices) == 1:
            return f"{indices[0]} 列"
        return f"{indices[0]}〜{indices[-1]} 列"

    def _op_display_name(self, op_id: str) -> str:
        if op_id in self.controller.registry:
            return self.controller.registry.get(op_id).display_name
        return op_id

    def _on_reorder_lanes(self, new_order: dict) -> None:
        if self.controller.reorder_lanes(new_order):
            self.statusBar().showMessage("データ列を並べ替えました(再計算なし)。")

    def _on_delete_in_this_data(self, block_id: str, lane_ids: list) -> None:
        parts = self.controller.shrink_span(block_id, lane_ids)
        self.statusBar().showMessage(
            f"{len(lane_ids)} 列から削除しました(残り {len(parts)} ブロック)。"
        )

    def _on_delete_in_all_data(self, block_id: str) -> None:
        if self.controller.remove_block(block_id):
            self.statusBar().showMessage("全列からブロックを削除しました。")

    def _on_remove_lane(self, lane_ids: list) -> None:
        names = []
        for lane_id in lane_ids:
            lane = self.controller.document.find_lane(LaneId(str(lane_id)))
            names.append(str(getattr(lane.data, "name", lane_id)) if lane else str(lane_id))
        if self.controller.remove_lanes(lane_ids):
            self.statusBar().showMessage(
                f"データ列を削除しました: {'、'.join(names)}"
            )

    # -- 行の追加/削除 (prompt13, UImodify_v3.pdf p.1 ①) -------------------
    def _on_insert_row(self, position: int, path: list | None = None) -> None:
        path = list(path or ())
        if self.controller.insert_row(position, path):
            self.statusBar().showMessage(
                f"{self._grid_caption(path)}row を挿入しました(空の行)。"
            )

    def _on_remove_row(self, row_index: int, path: list | None = None) -> None:
        path = list(path or ())
        if self.controller.remove_row(row_index, path):
            self.statusBar().showMessage(
                f"{self._grid_caption(path)}空の row を削除しました。"
            )

    # -- undo / redo (prompt4.md タスク7) ---------------------------------
    def undo(self) -> None:
        if self.controller.undo():
            self.statusBar().showMessage("元に戻しました。")

    def redo(self) -> None:
        if self.controller.redo():
            self.statusBar().showMessage("やり直しました。")

    def _update_history_actions(self) -> None:
        self.undo_action.setEnabled(self.controller.can_undo)
        self.redo_action.setEnabled(self.controller.can_redo)

    def _on_lane_selection_changed(self, lane_ids: list) -> None:
        self.statusBar().showMessage(f"選択中のデータ列: {len(lane_ids)}")
        self._update_param_dock_fs(lane_ids)
        self._sync_tool_defaults(lane_ids)
        self._refresh_group_button()
        self._refresh_guide()

    def _update_param_dock_fs(self, lane_ids: list) -> None:
        """特性曲線の横軸に使う fs を選択列から注入する (prompt9.md タスク5)。"""
        fs = None
        if lane_ids:
            lane = self.controller.document.find_lane(LaneId(str(lane_ids[0])))
            if lane is not None:
                fs = resolve_fs(lane.data)
        self.command_palette.param_dock.set_sampling_rate(fs)

    def _on_recompute_finished(self, generation: int) -> None:
        run = self.controller.last_run
        recomputed = len(run.executed) if run is not None else 0
        self.statusBar().showMessage(
            f"再計算完了 (generation {generation} / 再実行ノード {recomputed})"
        )
        # 層2 の判定材料 (``_shot_fingerprints``) は ``studio.last_run`` を
        # 読むので、確定するのは再計算が終わったこの時点。古いものが
        # あればそちらを知らせる —— 「再計算完了」より優先度が高い。
        self._refresh_group_staleness()

    def _lane_selection_counts(self) -> tuple[int, int, int]:
        """``(root の列数, root で選択中, グループの中で選択中)`` (plan56 §4.3)。"""
        root = {lane.id for lane in self.controller.document.grid.lanes}
        selected = self.grid_view.selected_lane_ids
        in_root = sum(lane_id in root for lane_id in selected)
        return len(root), in_root, len(selected) - in_root

    def _refresh_group_button(self) -> None:
        n_lanes, n_selected, n_inner = self._lane_selection_counts()
        self.command_palette.open_data_panel.set_group_state(
            *group_button_hint(
                n_lanes=n_lanes, n_selected=n_selected, n_selected_in_group=n_inner
            )
        )

    def _on_document_changed(self, document: Document) -> None:
        self.command_palette.open_data_panel.set_lane_count(len(document.grid.lanes))
        self._sync_group_tools_section(document)
        self._refresh_group_staleness()
        self.command_palette.group_tool_palette.set_has_groups(
            bool(document.all_groups())
        )
        self._refresh_group_button()
        self._refresh_guide()

    def _guide_inputs(self) -> GuideInputs:
        n_lanes, n_selected, _inner = self._lane_selection_counts()
        view = self.grid_view
        gc = self.group_controller
        analysis = "none"
        block_id = view.selected_analysis_id
        if block_id is not None:
            run = gc.results.get(block_id)
            if run is None:
                analysis = "not_run"
            elif not run.ok:
                analysis = "failed"
            else:
                analysis = "completed" if gc.analysis_completed(block_id) else "stale"
        op = self.command_palette.group_tool_palette.selected_op()
        return GuideInputs(
            n_lanes=n_lanes,
            n_selected=n_selected,
            n_groups=len(self.controller.document.all_groups()),
            group_selected=view.selected_group_id is not None,
            tool_name=op.display_name if op is not None else None,
            analysis=analysis,
            running=bool(self._guide_running),
        )

    def _refresh_guide(self) -> None:
        step = next_step(self._guide_inputs())
        palette = self.command_palette
        self._guide_target = {
            "open_button": palette.open_data_panel.open_button,
            "group_button": palette.open_data_panel.group_button,
            "group_tools": palette.group_tools_section,
            "add_button": palette.group_tool_palette.add_button,
        }.get(step.target)
        self.guide_bar.set_step(step.title, step.body, can_locate=self._guide_target is not None)
        self._guide_highlight.set_target(
            None if self.guide_bar.is_collapsed else self._guide_target
        )
        self.guide_bar.point_at(self._guide_target or self.grid_view)

    def _on_guide_locate(self) -> None:
        palette = self.command_palette
        in_group_tools = (
            palette.group_tools_section,
            palette.group_tool_palette.add_button,
        )
        if self._guide_target in in_group_tools:
            palette.set_section_expanded("Group tools", True)
        if self._guide_target is not None:
            palette.reveal(self._guide_target)

    def _on_guide_collapsed(self, collapsed: bool) -> None:
        app_settings.save_guide_hidden(self._settings, collapsed)
        self._refresh_guide()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if getattr(self, "_guide_ready", False):
            self._refresh_guide()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if getattr(self, "_guide_ready", False):
            self._refresh_guide()

    def _refresh_group_staleness(self, *, announce: bool = True) -> None:
        """層2 / 層3 の可視化 (prompt12 タスク5)。

        **自動 Run はしない**。prompt6 で「Group tools は ``Run`` を押した
        ときだけ走る」と確定しており、FWI のような重い解析が編集のたびに
        走ると操作が止まる —— それに、手動ピッキングの override を抱えた
        解析を勝手に走らせると、見ていない間に結果が差し替わる。
        できるのは「古い」と見せることだけである。

        層3 (fs / 取得軸の前提) も同じ導線に乗せる。**グループは自動で
        解体しない** —— prompt11 のモーダルは「グループ化の失敗」専用。
        """
        group_controller = getattr(self, "group_controller", None)
        if group_controller is None:
            return
        stale = group_controller.stale_analysis_ids()
        self.grid_view.set_analysis_stale(stale)
        if not announce:
            return
        warnings = group_controller.precondition_warnings()
        if warnings:
            self.statusBar().showMessage(
                "グループ化の前提が崩れています —— " + " / ".join(warnings)
            )
        elif stale:
            self.statusBar().showMessage(
                "グループ内の処理が変更されました。`Run` で再実行してください。"
            )

    def _sync_group_tools_section(self, document: Document) -> None:
        """prompt10.md タスク3: グループが 0 の間は Group tools を閉じておく.

        "存在するから開く" 条件で、GroupLane の選択状態
        (``_on_group_selection_changed`` / ``set_group_selected``) とは別物。
        ユーザが手で開閉した後は、この自動制御を止める
        (``SectionFrame.was_toggled_by_user``)。
        """
        section = self.command_palette.group_tools_section
        if section.was_toggled_by_user:
            return
        section.set_expanded(bool(document.all_groups()))

    def _show_error(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def _show_blocking_error(self, title: str, text: str) -> None:
        """The default ``show_blocking_error``: a modal box (v2 p.6).

        Reserved for failures that *stop* what the user asked for. Everything
        else stays in the status bar — a recompute that fails does so on a
        debounce timer, and a dialog per failure would make the window
        unusable while the user was still typing the parameter that fixes it.
        """
        QMessageBox.critical(self, title, text)

    def _on_heavy_job_failed(self, message: str) -> None:
        self.progress_dock.set_idle()
        self._show_error(f"バックグラウンドジョブが失敗しました: {message}")

    # -- groups (prompt6.md タスク1/2, p.43-49) --------------------------
    def make_group(self) -> None:
        """R11: fold the selected columns (Ctrl+G / p.45 のコマンド)."""
        if not self.grid_view.request_make_group():
            self.statusBar().showMessage(
                "グループ化するにはデータ列を 2 つ以上選択してください。"
            )

    def _on_make_group_requested(self, lane_ids: list) -> None:
        group = self.group_controller.make_group(lane_ids)
        if group is None:
            # v2 p.6: グループプロセッサーを作れなかったときは理由を出して
            # kill する。``make_group`` は Command を出さずに ``None`` を
            # 返しているので、グリッドも選択もこの時点で無傷 — ここは
            # 「なぜ駄目だったか」を見せるだけでよい。
            precondition = self.group_controller.last_group_precondition
            reason = precondition.reason if precondition is not None else ""
            self.show_blocking_error(
                GROUP_ERROR_TITLE, f"{GROUP_ERROR_TEXT}\n理由: {reason}"
            )
            return
        self.grid_view.select_group(group.id)
        self.command_palette.reveal(self.command_palette.group_tools_section)
        self.statusBar().showMessage(
            f"{group.name} を作成しました({group.member_count()} 列)。"
        )

    def _on_toggle_expand(self, target_id: str, analysis: bool) -> None:
        self.group_controller.toggle_expanded(target_id, analysis=analysis)

    def _on_group_selection_changed(self, group_id) -> None:
        """Group tools は GroupLane を選んだときだけ有効 (タスク3)."""
        palette = self.command_palette.group_tool_palette
        palette.set_group_selected(group_id is not None)
        if group_id is not None:
            self.statusBar().showMessage(
                "Group tools からマルチショット解析を選び「解析を追加」で配置します。"
            )
        self._refresh_guide()

    # -- Group tools (タスク3, p.50-53) ----------------------------------
    def _analysis_params_for(self, op_id: str, group_id) -> dict | None:
        """Group tool の ``axis`` 既定値 = **used axis** (報告1)。

        ブロック UI 全体の解析ブロックのうち最下行・最左列の軸
        (:func:`analysis_axis_for`)、無ければグループのデータが持つ軸を
        z > y > x で。スキーマに ``axis`` が無い op (Kirchhoff 等) は ``None``。
        """
        registry = self.group_controller.group_registry
        if op_id not in registry:
            return None
        schema = registry.get(op_id).param_schema
        if "axis" not in schema.model_fields:
            return None
        axis = resolve_used_axis(
            analysis_axis_for(self.controller.document.all_groups()),
            self.group_controller.data_axes_for(group_id, USED_AXIS_DATA_PRIORITY),
            allowed=_axis_choices_of(schema),
        )
        return {"axis": axis} if axis else None

    def _resolve_auto_upstream(
        self, op_id: str, group_id, *, insert_index: int | None = None
    ) -> tuple[dict[str, tuple[str, str]], int]:
        """``auto_upstream`` を解決し、
        ``(port -> (上流ブロック id, data_type), 自動生成した個数)`` を返す
        (v11 §4.5)。

        宣言していない op では空 dict・0 個になり、配置挙動は従来と 1 ビットも
        変わらない。``insert_index`` を渡すと、``create_if_missing`` で作る
        上流ブロックをその位置から順に挿入する。呼び手は返った個数ぶん
        自分の挿入位置をずらすことで、**上流が本体より前**に並ぶ
        (plan45 §12 R5)。``None``(既定)なら従来どおり末尾に足る。
        """
        registry = self.group_controller.group_registry
        op = registry.get(op_id) if op_id in registry else None
        specs = getattr(op, "auto_upstream", ())
        if not specs:
            return {}, 0
        group = self.controller.document.find_group(group_id)
        sources: dict[str, tuple[str, str]] = {}
        created = 0
        for spec in specs:
            # plan32 §13 (6): 候補が複数あれば「並びで最後のもの」= 直近に置かれたもの。
            found = None
            for block in (group.analyses if group is not None else ()):
                if block.op_id == spec.op_id:
                    found = block
            if found is None and spec.create_if_missing:
                found = self.group_controller.insert_analysis(
                    group_id,
                    spec.op_id,
                    self._analysis_params_for(spec.op_id, group_id),
                    index=None if insert_index is None else insert_index + created,
                )
                if found is not None:
                    created += 1
            if found is not None:
                sources[spec.port] = (str(found.id), spec.data_type)
        return sources, created

    def _place_analysis(
        self, op_id: str, group_id, *, index: int | None = None
    ) -> AnalysisBlock | None:
        """Group tool を 1 つ置く。``index is None`` なら末尾 (= 従来の「解析を追加」)。

        ボタン経由とドロップ経由で**同じ形**のブロックが置かれることを、
        経路を 1 本にすることで保証する (plan45 §10 T3-5/T3-9)。
        Undo 粒度も両者で同じになる (plan45 §7)。
        """
        sources, created = self._resolve_auto_upstream(op_id, group_id, insert_index=index)
        params = self._analysis_params_for(op_id, group_id)
        block = self.group_controller.insert_analysis(
            group_id, op_id, params,
            index=None if index is None else index + created,
        )
        if block is None:
            return None
        for port, (source_id, data_type) in sources.items():
            self.group_controller.connect_analysis(
                block.id, port, source_kind="analysis",
                source_id=source_id, data_type=data_type,
            )
        self.grid_view.select_analysis(block.id)
        self.statusBar().showMessage(
            f"{self.group_controller.group_registry.get(op_id).display_name} を"
            "追加しました。Run で実行します。"
        )
        return block

    def _on_add_analysis(self, op_id: str) -> None:
        group_id = self.grid_view.selected_group_id
        if group_id is None:
            self.statusBar().showMessage("グループ列を選択してください。")
            return
        self._place_analysis(op_id, group_id)

    def _on_group_tool_dropped(
        self, op_id: str, group_lane_id: str, index: int
    ) -> None:
        """Group tools パレットからの D&D 配置 (plan45 §4.8 E8)。

        フォームは開かず、既定値のまま置く (plan45 §4.7 D8)。置かれるブロックの
        形は「解析を追加」ボタン経由と完全に同一である (`_place_analysis` を共有)。
        """
        registry = self.group_controller.group_registry
        if op_id not in registry:
            self.statusBar().showMessage(f"未登録の Group tool です: {op_id}")
            return
        group_id = LaneId(str(group_lane_id))
        if self.controller.document.find_group(group_id) is None:
            self.statusBar().showMessage(f"ドロップ先のグループが見つかりません: {group_lane_id}")
            return
        self._place_analysis(op_id, group_id, index=index)

    def _on_analysis_selection_changed(self, block_id) -> None:
        """Selecting an analysis puts its params in Parameter settings.

        This is also what makes the ``set manual picking and run analysis``
        button appear (p.59's entry point): it is only meaningful for a
        Group tool that declares a manual-picking stage.
        """
        dock = self.command_palette.param_dock
        if block_id is None:
            dock.exit_adjust_mode()
            return
        block = self.controller.document.find_analysis(BlockId(str(block_id)))
        registry = self.group_controller.group_registry
        if block is None or block.op_id not in registry:
            dock.exit_adjust_mode()
            return
        choices = None
        if hints_for(block.op_id).axis_from_data:
            group = self.controller.document.group_of_analysis(block.id)
            axes = (
                self.group_controller.data_axes_for(group.id, DATA_AXIS_PRIORITY)
                if group is not None
                else ()
            )
            choices = {"axis": axes} if axes else None
        dock.enter_analysis_mode(
            registry.get(block.op_id),
            dict(block.params),
            block.id,
            supports_manual_picking=self.group_controller.picking_stage(block)
            is not None,
            choices=choices,
        )
        # v8 p.1 のクランプ (確認事項(4)): 受信機ジオメトリ由来の下限を
        # フォームに教える。``_update_param_dock_fs`` と同じ「データ由来の
        # 値をフォームに注入する」1 手で、``depth_m`` を持たない op では
        # ``ParamDock`` 側が何もしない。
        dock.set_depth_floor(self.group_controller.depth_floor_for(block.id))

    def _on_stage_selection_changed(self, block_id, stage_id) -> None:
        """R14 (p.57): stage を選ぶと各列の波形ウィンドウにピックを重ねる.

        重ねる先は**既に開いている**窓だけ (prompt42) なので、1 枚も開いて
        いなければ黙っている —— 「0 列に表示しました」は何も起きていない
        ことの報告であって、読む人には雑音にしかならない。
        """
        attached = self.group_controller.show_stage_overlays(block_id, stage_id)
        if stage_id is not None and attached:
            self.statusBar().showMessage(
                f"ピッキングを {attached} 列の波形ウィンドウに表示しました。"
            )

    # -- prompt18: 中間生成データのプレビュー (v4 p.1-2) -------------------
    NOT_RUN_MESSAGE = "先に `Run` を押して解析を実行してください。"
    NO_PREVIEW_MESSAGE = "この解析結果はプレビューに対応していません。"

    SECTION_VIEW_LABELS = {
        "reflection": "反射断面",
        "stacking_velocity": "NMOスタック速度分布",
    }
    """v10 p.6 の右列の文言。**PDF の綴りそのまま**(中黒・空白を足さない)。"""

    SECTION_VIEW_LABELS_BY_OP = {
        "group.surface_wave_inversion": {
            "reflection": "Vs 断面",
            "wavelength": "波長–深度変換（I-A）",
        },
    }
    """解析ごとの表示名。無い op・無いビューは ``SECTION_VIEW_LABELS`` に落ちる。"""

    def _section_view_label(self, key: str, view: str) -> str:
        return self.SECTION_VIEW_LABELS_BY_OP.get(self._analysis_op_id(key), {}).get(
            view, self.SECTION_VIEW_LABELS.get(view, view)
        )

    NMO_SECTION_DEFAULT_CMAP = "gray"
    """v10 p.7:「Rayleigh Wave inversion の結果表示との差異:
    カラーマップ欄 -> default 〔gray〕」。"""

    TOMOGRAPHY_SECTION_DEFAULT_CMAP = "jet"
    """prompt31: ``Tomography Result`` の描画パレットの既定 (``jet``)。

    ``PlotSettingsDialog`` の既定は元から ``jet`` だが、断面ビューの既定は
    ``ImageFrameView.DEFAULT_CMAP`` = ``jet_r`` である。**フォームと絵で
    違う色が既定になる**のを避けるため、窓を開く側で明示する
    (``NMO correction result`` の ``gray`` と同じ 1 か所)。
    """

    KIRCHHOFF_SECTION_DEFAULT_CMAP = "gray"
    """v11 p.1 のサムネイルと、mixin の ``Kirchhoff_migration(cmap="gray")`` 既定に合わせる。

    **これは PDF に明記の無い既定案** (plan32 §13 (4))。
    """

    SECTION_DEFAULT_CMAPS = {
        "group.nmo_correction": NMO_SECTION_DEFAULT_CMAP,
        "group.traveltime_tomography": TOMOGRAPHY_SECTION_DEFAULT_CMAP,
        "group.kirchhoff_migration": KIRCHHOFF_SECTION_DEFAULT_CMAP,
        # mixin の ``FK_migration(cmap="gray")`` 既定に合わせる。
        "group.fk_migration": KIRCHHOFF_SECTION_DEFAULT_CMAP,
    }
    """op_id -> 断面結果窓の既定カラーマップ。表に無い op は空 = 従来どおり。"""

    SECTION_WINDOW_TITLES = {
        "group.nmo_correction": "NMO correction result",
        "group.traveltime_tomography": "Tomography Result",
        "group.kirchhoff_migration": "Kirchhoff Depth Migration",
        "group.fk_migration": "FK Depth Migration",
    }
    """op_id -> 結果窓の**窓枠の題**。

    プロット内の題 (``frame.title``) には触らない —— そちらは解析の名前
    であって、窓の題は PDF の綴りである (v10 p.6 で NMO に入れた区別を、
    prompt31 でそのまま踏襲した)。表に無い op は ``frame.title`` のまま。
    """

    DISPERSION_PICKING_STAGE = RayleighInversionOp.DISPERSION_PICKING_STAGE
    """分散ピッキング窓を開く stage id (prompt23c 確認事項(1))。

    ``op_id == "group.rayleigh_inversion"`` では判定しない —— 「窓に
    『Rayleigh なら』という分岐を作らない」(prompt23 今後への含み) からで、
    同じ形の分散イメージ編集を Love 波逆解析が持った日に、その op が
    同じ id の stage を宣言すれば**ここを触らずに**窓が開く。綴りは
    ``adapters/group_ops.py`` の宣言から引く (文字列を 2 か所に書かない)。
    """

    # v10 p.2 / p.4: stage ごとのパラメータ編集ポップアップの中身。
    # 表記と単位は PDF の図そのまま。型は p.1 の表に合わせる
    # (p.2 本文の "Round_target:float" は図・表・mixin の 3 つと食い違う。
    #  **int を採ることをユーザが 2026-09-05 に確定** —— plan30 §13 (10))。
    NMO_STAGE_PARAM_FIELDS: dict[str, tuple[str, tuple[ParamFieldSpec, ...]]] = {
        "cmp_gathering": (
            "CMP パラメータ編集",
            (
                ParamFieldSpec("round_targets", "round_targets", "int", 0, 12),
                ParamFieldSpec("criterion", "criterion", "int", 1, 100000),
            ),
        ),
        "nmo_correction": (
            "NMO パラメータ編集",
            (
                ParamFieldSpec("v_min", "v_min  [m/s]", "float", 0.1, 100000.0),
                ParamFieldSpec("v_max", "v_max [m/s]", "float", 0.1, 100000.0),
                ParamFieldSpec("gate_len", "gate_len [s]", "float", 0.0001, 100.0),
                ParamFieldSpec("gate_step", "gate_step [s]", "float", 0.0001, 100.0),
            ),
        ),
    }

    STAGE_SAVE_DATA_MESSAGE = "stage のデータ保存は未実装です(v10 §13 (7))。"

    def _nmo_stage_spec(
        self, block_id: str, stage_id: str
    ) -> tuple[str, str, tuple[ParamFieldSpec, ...]] | None:
        """``group.nmo_correction`` の 2 stage だけ ``(ボタン文言, 題, fields)``。

        他の op (Rayleigh の ``cmp_cc``、単体 ``CMP Gathering``) は必ず
        ``None`` に落ちる (plan30 §12 G7)。
        """
        spec = self.NMO_STAGE_PARAM_FIELDS.get(str(stage_id))
        if spec is None:
            return None
        block = self.group_controller.document.find_analysis(BlockId(str(block_id)))
        if block is None or block.op_id != "group.nmo_correction":
            return None
        title, fields = spec
        return (title.replace(" ", ""), title, fields)

    def _on_stage_activated(self, block_id: str, stage_id: str) -> None:
        """Stage 行を開く —— **解析は走らせない**。

        既に開いている窓があればそれを前に出すだけ。2 度目に窓が増えると、
        送って見るための窓が同じ target を 2 枚映すことになる。

        ``dispersion_picking`` だけは gather ではなく分散イメージの
        ピッキング窓に分岐する (prompt23c, v5 p.5-6)。prompt22 まで
        「プレビューに対応していません」が出ていたのがここである。

        それ以外の専用窓 (走時トモグラフィ、後方散乱分布) は、登録表に
        聞く (seam S-3)。窓を持つ側が自分の stage を知っているので、
        ここに解析ごとの分岐は増えない。
        """
        key = (str(block_id), str(stage_id))
        if str(stage_id) == self.DISPERSION_PICKING_STAGE:
            self._open_dispersion_window(str(block_id), str(stage_id))
            return
        for provider in self._stage_providers:
            if provider.matches(str(block_id), str(stage_id)):
                provider.open(str(block_id), str(stage_id))
                return

        existing = self._gather_windows.get(key)
        if existing is not None:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return

        series = self.group_controller.gather_series_for(block_id, stage_id)
        if series is None:
            self.statusBar().showMessage(
                self.NO_PREVIEW_MESSAGE
                if self.group_controller.has_result(block_id)
                else self.NOT_RUN_MESSAGE
            )
            return

        spec = self._nmo_stage_spec(block_id, stage_id)
        if spec is None:
            window = GatherPreviewWindow(self)
        else:
            button_label, _title, _fields = spec
            window = GatherPreviewWindow(self, toolbar="preview", section=True)
            window.preview_toolbar.set_param_edit(button_label)
            window.preview_toolbar.set_palette_display_format("waveform")
            window.parameterEditRequested.connect(
                lambda b=str(block_id), s=str(stage_id): (
                    self._open_stage_params_dialog(b, s)
                )
            )
            window.saveDataRequested.connect(
                lambda: self.statusBar().showMessage(self.STAGE_SAVE_DATA_MESSAGE)
            )
        window.set_series(series)
        # prompt12 層2: 中身が変わって古い結果なら、開いた窓でもそう見せる。
        window.set_stale(self.group_controller.is_stale(BlockId(str(block_id))))
        window.closed.connect(lambda k=key: self._gather_windows.pop(k, None))
        self._gather_windows[key] = window
        window.show()
        self.statusBar().showMessage(
            f"{series.count} 個の target をプレビューします"
            "(◁ ▷ とスクロールバーで送れます)。"
        )

    # -- v10 p.2/p.4: stage パラメータ編集ポップアップ ----------------------
    def _open_stage_params_dialog(self, block_id: str, stage_id: str) -> None:
        spec = self._nmo_stage_spec(block_id, stage_id)
        if spec is None:
            return
        _button, title, fields = spec
        block = self.group_controller.document.find_analysis(BlockId(block_id))
        if block is None:
            return
        key = (str(block_id), str(stage_id))
        existing = self._stage_param_dialogs.get(key)
        if existing is not None:
            existing.set_values(dict(block.params))  # R16-4: 開き直しで既定値を更新
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return
        dialog = StageParamsDialog(
            self, title=title, fields=fields, values=dict(block.params)
        )
        dialog.applied.connect(
            lambda patch, b=str(block_id): self._on_stage_params_applied(b, patch)
        )
        dialog.closed.connect(lambda k=key: self._stage_param_dialogs.pop(k, None))
        self._stage_param_dialogs[key] = dialog
        dialog.show()

    def _on_stage_params_applied(self, block_id: str, patch: dict) -> None:
        block = self.group_controller.document.find_analysis(BlockId(block_id))
        if block is None:
            return
        merged = dict(block.params) | patch  # 部分マージ
        self.group_controller.update_analysis_params(BlockId(block_id), merged)
        self.grid_view.refresh_analysis_previews()
        self.statusBar().showMessage(
            "パラメータを保存しました。Run で結果を更新します。"
        )

    # -- prompt23c: 分散イメージのピッキング編集 (v5 p.5-6) ----------------
    def _open_dispersion_window(self, block_id: str, stage_id: str) -> None:
        """``Dispersion Picking`` の Stage 行 → p.5 のポップアップ。

        **解析は走らせない** —— ``series`` が ``None`` なら窓は開かず、
        「先に Run」か「対応していません」を出すだけ (``_on_stage_activated``
        と同じ約束)。
        """
        key = (str(block_id), str(stage_id))
        existing = self._dispersion_windows.get(key)
        if existing is not None:
            existing.show()
            existing.raise_()
            existing.activateWindow()
            return

        series = self.group_controller.dispersion_series_for(block_id, stage_id)
        if series is None:
            self.statusBar().showMessage(
                self.NO_PREVIEW_MESSAGE
                if self.group_controller.has_result(block_id)
                else self.NOT_RUN_MESSAGE
            )
            return

        window = DispersionPickingWindow(self)
        window.set_series(series)
        # prompt12 層2: 中身が変わって古い結果なら、開いた窓でもそう見せる。
        window.set_stale(self.group_controller.is_stale(BlockId(str(block_id))))
        window.closed.connect(lambda k=key: self._dispersion_windows.pop(k, None))
        window.picksApplied.connect(
            lambda target, picks, b=block_id, s=stage_id: (
                self._on_dispersion_picks_applied(b, s, target, picks)
            )
        )
        self._dispersion_windows[key] = window
        window.show()
        self.statusBar().showMessage(
            f"{series.count} 個の target を分散ピッキングします"
            "(◁ ▷ とスクロールバーで送れます)。"
        )

    def _on_dispersion_picks_applied(
        self, block_id: str, stage_id: str, target: str, picks
    ) -> None:
        """``変更を適用`` (v9 p.4): ``Picking_res`` に入れるだけ。**Run しない**。

        ``dispersion_series_for()`` を呼び直さない(結果は変わっていない)。
        ``window.set_series(...)`` / ``show_index(...)`` も呼ばない —— 窓は
        編集した曲線を自分で描いたままでよい。**閉じない**。

        ただし窓が持つ ``series`` 自身には ``set_pick`` で編集を重ねておく
        —— しないと ◁/▷ でこの target から離れて戻ったときに、
        ``_load_pick_edit`` が ``series.picks_at()`` から古い (編集前の)
        ピックを読み直してしまう (override は正しく残っているのに、
        **表示だけ**が編集前に戻って見えるバグ)。
        """
        f, c = picks
        ok = self.group_controller.apply_dispersion_picks(block_id, stage_id, target, f, c)
        window = self._dispersion_windows.get((str(block_id), str(stage_id)))
        if not ok:
            if window is not None:
                window.refresh_apply_enabled()
            return
        if window is not None:
            if window.series is not None:
                window.series.set_pick(float(target), f, c)
            window.leave_edit_mode()
            window.refresh_apply_enabled()
        self.grid_view.refresh_analysis_previews()
        self.statusBar().showMessage(PICKING_EDITED_NOTE)
        # v5 p.2 の断面プレビューも、いまの結果に合わせて描き直す (prompt21)。
        self.grid_view.refresh_analysis_previews()

    def _on_run_analysis(self, block_id: str) -> None:
        self.group_controller.run_analysis(block_id)

    def _on_remove_analysis(self, block_id: str) -> None:
        """`ブロックを消去` (v9 p.1)。確認ダイアログは出さない (undo がある)。"""
        if self.group_controller.remove_analysis(block_id):
            window = self._section_windows.pop(str(block_id), None)
            for key in [k for k in self._dispersion_windows if k[0] == str(block_id)]:
                self._dispersion_windows.pop(key).close()
            for key in [k for k in self._gather_windows if k[0] == str(block_id)]:
                self._gather_windows.pop(key).close()
            for key in [k for k in self._stage_param_dialogs if k[0] == str(block_id)]:
                self._stage_param_dialogs.pop(key).close()
            if window is not None:
                window.close()
            self.statusBar().showMessage("解析ブロックを消去しました。")

    def _on_param_run_analysis(self, _op_id: str, params: dict) -> None:
        dock = self.command_palette.param_dock
        block_id = dock.analysis_block_id
        if block_id is None:
            return
        self.group_controller.update_analysis_params(block_id, params)
        self.group_controller.run_analysis(block_id)

    def _on_manual_picking(self, block_id: str) -> None:
        """``set manual picking and run analysis`` (p.59-63).

        One press covers the whole chain — the dialog's ``Go`` continues
        into ``ApplyOverride``, the differential recompute and the Run
        without the user pressing Run again.
        """
        lane_ids = self.grid_view.selected_lane_ids
        lane_id = lane_ids[0] if lane_ids else None
        dialog = self.group_controller.open_pick_dialog(
            block_id, lane_id, parent=self
        )
        if dialog is not None:
            self.statusBar().showMessage(
                "ピックを編集して Go を押すと、解析の実行まで続けて行われます。"
            )

    def _on_analysis_started(self, block_id: str) -> None:
        self.grid_view.set_analysis_running(block_id, True)
        self._analysis_progress_t0 = time.monotonic()
        self._analysis_progress_last = None
        self._analysis_progress_painted_at = 0.0
        self.statusBar().showMessage("グループ解析を実行中です…")
        self._guide_running.add(str(block_id))
        self._refresh_guide()
        self.guide_bar.repaint()

    PROGRESS_REPAINT_INTERVAL_S = 0.05
    """``repaint()`` の最小間隔 (§5.3: 呼び過ぎると計算そのものが遅くなる)。"""

    def _on_analysis_progress(
        self, block_id: str, done: int, total: int, desc: str
    ) -> None:
        """実行中の op からの進捗 (plan41.md §5.3)。

        ``run_analysis`` は GUI スレッドを塞いだまま走るので、
        ``showMessage`` だけでは描かれない。``processEvents()`` は
        ``ui/recompute.py`` の ``QTimer`` を再入させる恐れがあるため使わず、
        ``repaint()`` で該当ウィジェットだけを同期的に描く。
        """
        now = time.monotonic()
        if self._analysis_progress_t0 is None:
            self._analysis_progress_t0 = now
        elapsed = now - self._analysis_progress_t0
        self._analysis_progress_last = (int(done), int(total))
        self.statusBar().showMessage(
            format_tqdm_line(done, total, desc=desc, elapsed_s=elapsed)
        )
        self.progress_dock.set_progress(
            (done / total) if total > 0 else 0.0, f"{done}/{total}"
        )
        # 同期ループは中断できないので Cancel は押させない (§5.2)。
        self.progress_dock.cancel_button.setEnabled(False)
        edge = done <= 0 or (total > 0 and done >= total)
        if edge or now - self._analysis_progress_painted_at >= self.PROGRESS_REPAINT_INTERVAL_S:
            self._analysis_progress_painted_at = now
            self.statusBar().repaint()
            self.progress_dock.repaint()

    def _ensure_run_log_visible(self) -> None:
        """同期実行中でもドックを出す (plan53 D-12)。

        ``processEvents()`` は ``ui/recompute.py`` の ``QTimer`` を再入させるので使わず、
        show → raise_ → (初回) resizeDocks → layout().activate() → repaint() で配置を確定する。
        """
        dock = self.run_log_dock
        if dock.isVisible():
            return
        dock.show()
        dock.raise_()
        if not self._run_log_sized:
            self.resizeDocks(
                [dock], [RunLogDock.INITIAL_HEIGHT], Qt.Orientation.Vertical
            )
            self._run_log_sized = True
        layout = self.layout()
        if layout is not None:
            layout.activate()
        self.repaint()

    def _on_run_log_event(self, block_id: str, event) -> None:
        ops = self.run_log.apply(event)
        is_edge = isinstance(event, (RunBegin, RunEnd))
        if isinstance(event, RunBegin):
            self._ensure_run_log_visible()
        self.run_log_dock.apply_ops(ops)
        now = time.monotonic()
        must_paint = is_edge or any(op.kind == "append" for op in ops)
        if ops and (
            must_paint or now - self._run_log_painted_at >= self.PROGRESS_REPAINT_INTERVAL_S
        ):
            self._run_log_painted_at = now
            self.run_log_dock.flush_paint()

    def _on_run_log_clear(self) -> None:
        self.run_log_dock.apply_ops(self.run_log.clear())

    def _on_analysis_finished(self, block_id: str, run) -> None:
        self.grid_view.set_analysis_running(block_id, False)
        counted = self._analysis_progress_last
        self._analysis_progress_t0 = None
        self._analysis_progress_last = None
        if counted is not None:
            self.progress_dock.set_idle()
        # v5 p.2「二次元 Vs 解析が終了次第、二次元断面のプレビューを表示する」
        # —— ここが「終了次第」である。失敗した run でも呼んでよい:
        # ``section_frame_for`` が ``None`` を返すので**何も出ない**し、
        # 前回成功したときの絵があればそれは消えない (stale-while-revalidate)。
        self.grid_view.refresh_analysis_previews()
        self._guide_running.discard(str(block_id))
        self._refresh_guide()
        if run is None:
            return
        if not run.ok:
            return  # errorRaised 側が「どの段で止まったか」を出している
        # plan54: 開いている結果窓を、いまの結果で描き直す(窓は開かない)。
        self._refresh_section_window(block_id)
        self._refresh_dispersion_windows(block_id)
        stages = len(run.executed_stages)
        tally = f"{counted[0]}/{counted[1]}、" if counted and counted[1] > 0 else ""
        self.statusBar().showMessage(
            f"グループ解析が完了しました({tally}再実行ステージ {stages})。"
        )

    # -- project I/O (タスク7) -------------------------------------------
    def save_project(self, path: str) -> str:
        self.group_controller.view_state.selected_lane_ids = list(
            self.grid_view.selected_lane_ids
        )
        self.group_controller.view_state.selected_block_id = (
            self.grid_view.selected_block_id
        )
        self.group_controller.view_state.selected_analysis_id = (
            self.grid_view.selected_analysis_id
        )
        self.group_controller.view_state.selected_stage_id = (
            self.grid_view.selected_stage_id
        )
        saved = self.group_controller.save(path)
        self.statusBar().showMessage(f"プロジェクトを保存しました: {saved}")
        return saved

    def open_project(self, path: str) -> None:
        project = self.group_controller.load(path)
        self.controller.document.remove_listener(self._on_document_changed)
        self.controller.set_document(project.document)
        self.grid_view.set_document(project.document)
        project.document.add_listener(self._on_document_changed)
        self.command_palette.caution_banner.clear()
        self._on_document_changed(project.document)
        self.statusBar().showMessage(f"プロジェクトを読み込みました: {path}")

    def save_project_dialog(self) -> None:
        path, _filter = QFileDialog.getSaveFileName(
            self, "プロジェクトを保存", "", f"{app_info.APP_NAME} project (*.json)"
        )
        if path:
            self.save_project(path)

    def open_project_dialog(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, "プロジェクトを開く", "", f"{app_info.APP_NAME} project (*.json)"
        )
        if path:
            self.open_project(path)

    # -- actions -------------------------------------------------------
    def show_selected_waveforms(self) -> None:
        for lane_id in self.grid_view.selected_lane_ids:
            self.controller.open_waveform(lane_id)
