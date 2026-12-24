"""GroupController: groups, Group tools, manual picking, project I/O
(prompt6.md タスク1/3/4/5/6/7).

Split out of :mod:`ui.controller` rather than piled onto it. ``StudioController``
is about the automatic single-shot loop — edit, debounce, re-execute, push
frames — and everything here is the *other* system: an explicit ``Run``, a
modal-ish pick edit, a typed connection check. Keeping them apart means the
p.51-52 rule ("Group tools は明示 Run。単ショット処理の自動再実行とは別系統")
is enforced by construction rather than by remembering it.

The controller owns the one flow prompt6.md is most specific about
(タスク5, p.59-63) — ``set manual picking and run analysis``::

    ボタン押下
      → PickDialog を開く (対象 lane の chain 出力を波形として渡す)
      → [Go]      → ApplyOverride → 当該 stage 以降のみ差分再計算
                    → 続けて Run まで自動で実行 → 結果を反映
      → [cancel]  → 何も起きない (Command 0 件・engine 呼び出し 0 回)

and it must never leave that half-done: if the run fails, the override that
started it is rolled back and the failing stage is named
(「部分適用のまま放置しない」).
"""

from __future__ import annotations

import contextlib
import logging
import uuid
import warnings
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QWidget

from src.seisbricks.adapters.dispersion_preview import make_profile_fn
from src.seisbricks.adapters.geometry_bridge import line_coordinates
from src.seisbricks.adapters.group_ops import build_group_registry
from src.seisbricks.app.axis_resolution import (
    block_axis_for,
    resolve_preview_axis,
    valid_axes_of,
)
from src.seisbricks.app.line_frame import LineFrame
from src.seisbricks.app.dispersion_series import (
    DispersionSeries,
    build_dispersion_series,
)
from src.seisbricks.app.gather_frames import (
    DEFAULT_LABEL,
    GatherSeries,
    build_gather_series,
)
from src.seisbricks.app.group_commands import (
    ApplyOverride,
    ConnectAnalysis,
    GroupPrecondition,
    InsertAnalysisBlock,
    MakeGroup,
    RemoveAnalysisBlock,
    ToggleExpanded,
    UpdateAnalysisParams,
    check_group_precondition,
    stages_from_specs,
)
from src.seisbricks.app.output_preview import PreviewState
from src.seisbricks.app.project_io import Project
from src.seisbricks.app.project_io import load as load_project
from src.seisbricks.app.project_io import save as save_project
from src.seisbricks.app.section_frame import SectionFrame, build_section_frame
from src.seisbricks.app.view_state import ViewState
from src.seisbricks.app.waveform_frame import build_waveform_frame
from src.seisbricks.app.window_registry import WindowKey
from src.seisbricks.core.engine.group_executor import AnalysisRun, GroupExecutor
from src.seisbricks.core.model.group import AnalysisBlock, GroupLane, PortBinding
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.ops.group_registry import (
    GroupContext,
    GroupOpRegistry,
    ShotInput,
)
from src.seisbricks.core.ops.run_events import (
    PhaseEvent,
    PhaseSpec,
    RunBegin,
    RunEnd,
    WarningEvent,
    resolve_phases,
)
from src.seisbricks.ui.output.pick_dialog import PickDialog
from src.seisbricks.ui.output.pick_overlay import PickOverlay
from src.seisbricks.edition import extra_group_controller_mixins

logger = logging.getLogger(__name__)

PickDialogFactory = Callable[..., PickDialog]

PICKING_EDITED_NOTE = "ピッキングが編集されました。Runして結果を更新してください。"
"""v9 p.4: `変更を適用` 済みでまだ `Run` していないときにプレビュー下へ出す文言。"""

UNAVAILABLE_OP_NOTE = "この解析 ({name}) は、このエディションでは利用できません。"
"""保存済みのプロジェクトに、この edition に無い解析が入っていたとき (seam S-3)。

**暫定の文言**である —— 無料版で有料の解析をどう見せるかは UI の仕様で、
prompt10 (edition の表示) と合わせて確定する。
"""


def _new_id() -> str:
    return uuid.uuid4().hex


@contextlib.contextmanager
def forward_warnings(sink: Callable[[str], None]) -> Iterator[None]:
    """実行中に出た警告の文言を ``sink`` にも送る (plan53 D-21)。

    フィルタは変えない (``simplefilter`` を呼ばない)。元の
    ``warnings.showwarning`` は**必ず**呼ぶので、標準エラー・診断ログ・
    ``pytest.warns`` の記録は今までどおり。``catch_warnings()`` に入るので、
    モジュールごとの「一度出した警告」の記録は Run のたびに新しくなる。
    """
    previous = warnings.showwarning

    def _show(message, category, filename, lineno, file=None, line=None):
        try:
            sink(str(message))
        except Exception:  # noqa: BLE001 - ログの失敗で警告の本来の経路を止めない
            logger.exception("警告の実行ログへの送出に失敗しました")
        finally:
            previous(message, category, filename, lineno, file, line)

    with warnings.catch_warnings():
        warnings.showwarning = _show
        yield


class GroupControllerBase(QObject):
    """The group half of the application's wiring.

    解析の種類ごとの差 (走時トモグラフィのショット列、後方散乱分布の
    折れ線) は、この基底ではなく edition が足す mixin が持つ ——
    下の :class:`GroupController` を参照 (seam S-3)。
    """

    groupCreated = Signal(str)
    analysisInserted = Signal(str)
    analysisFinished = Signal(str, object)
    """(block_id, AnalysisRun) — a manual Run completed (success or not)."""

    analysisStarted = Signal(str)
    analysisProgress = Signal(str, int, int, str)
    """(block_id, done, total, desc) —— 実行中の op が報告した進捗。

    ``desc`` は解析ブロックの表示名 (``_analysis_name``)。**同期実行中に
    同一スレッドで飛ぶ** ので、受け手は重い処理をしてはいけない
    (``plan41.md`` §5.3)。
    """

    runLogEvent = Signal(str, object)
    """(block_id, RunLogEvent) —— 実行ログ (画面下部のドック) へ送るイベント。

    ``core/ops/run_events.py`` の ``RunBegin`` / ``StageEvent`` /
    ``PhaseEvent`` / ``WarningEvent`` / ``RunEnd``。同期実行中に同一
    スレッドで飛ぶので、受け手は重い処理をしてはいけない (plan53 D-20)。
    """

    cautionsRaised = Signal(list)
    """Messages for the CautionBanner (empty list clears it)."""

    errorRaised = Signal(str)
    overlaysChanged = Signal(object, object)
    """(block_id, stage_id) — R14 overlays were attached or removed."""

    def __init__(
        self,
        studio,
        *,
        group_registry: GroupOpRegistry | None = None,
        pick_dialog_factory: PickDialogFactory | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.studio = studio
        self.group_registry = (
            group_registry if group_registry is not None else build_group_registry()
        )
        self.executor = GroupExecutor(self.group_registry, studio.cache)
        self.pick_dialog_factory = pick_dialog_factory or PickDialog

        self.results: dict[BlockId, AnalysisRun] = {}
        """Latest run per analysis block (p.53: 内部データも一時 keep)."""

        self._picking_edited: set[BlockId] = set()
        """v9 p.4: `変更を適用` 済みでまだ `Run` していない解析。
        **保存しない**(ViewState 相当の派生表示状態, plan29 §7)。"""

        self._params_edited: set[BlockId] = set()
        """v10 p.1: パラメータを編集したがまだ ``Run`` していない解析ブロック。

        v9 の ``_picking_edited`` と**別の集合**である (plan30 §6.3) ——
        立つ契機 (パラメータ編集 / ピック編集) も、表示 (Run ボタンの不透明度 /
        プレビューの注記) も違う。片方を他方に流用しないこと。
        保存しない: プロジェクトを開き直せば結果ごと消えている。
        """

        self.last_group_precondition: GroupPrecondition | None = None
        """Why the last :meth:`make_group` did (or did not) go ahead.

        ``make_group`` reports the reason through ``errorRaised`` like every
        other failure, but ``UImodify_v2.pdf`` p.6 wants *this* failure — and
        only this one — as a modal (``MainWindow.show_blocking_error``).
        Fishing the text back out of a signal that also carries recompute
        errors would make the dialog fire on the wrong things, so the caller
        reads the precondition it belongs to instead."""

        self._overlays: dict[WindowKey, PickOverlay] = {}
        self._overlay_target: tuple[BlockId, str] | None = None
        self._open_dialogs: list[PickDialog] = []

    # -- 解析の種類ごとの差を受ける hook (seam S-3) -----------------------
    def _discard_analysis_caches(self, block_id: BlockId) -> None:
        """新しい ``Run`` が着地した —— その解析の派生キャッシュを捨てる。

        基底は何も持たない。結果から組んだ列をキャッシュする解析
        (走時トモグラフィ) が mixin 側で上書きする。
        """

    def _display_section_value(self, block_id: BlockId, value: Any) -> Any:
        """``section_frame_for`` が実際に描く値。

        基底は ``run.value`` をそのまま返す。``Run`` のあとに結果を
        差し替える解析 (1 ショットだけの裏の再計算) が mixin 側で
        上書きする。
        """
        return value

    def depth_floor_for(self, block_id: BlockId | str) -> float | None:
        """パラメータフォームの ``深度(m)`` の下限 (確認事項(4))。

        基底は ``None`` = クランプしない。データ由来の下限を持つ解析が
        mixin 側で上書きする。
        """
        return None

    def line_frame_for(self, block_id: BlockId | str) -> LineFrame | None:
        """解析結果を「1 本の折れ線」にする (断面を持たない解析のプレビュー)。

        基底は ``None`` = そういう解析を知らない。
        """
        return None

    # -- convenience ----------------------------------------------------
    @property
    def document(self):
        return self.studio.document

    @property
    def view_state(self) -> ViewState:
        """表示だけの設定。**実体は ``StudioController`` が持つ。**

        以前はこの 2 つが別々の ``ViewState`` を持っていて、
        ``AxisSpec`` を読むのはここだけだったので誰も困らなかった。
        v6 p.1 で ``StudioController`` 側も「ユーザが軸を選んだか」を
        読むようになったので、実体を 1 つにしてある —— 2 つあると
        「窓では z、output では y」という食い違いが起きる。
        """
        return self.studio.view_state

    @view_state.setter
    def view_state(self, value: ViewState) -> None:
        self.studio.view_state = value

    # ================================================================ R11
    def make_group(
        self, lane_ids: Iterable[LaneId | str], name: str | None = None
    ) -> GroupLane | None:
        """Fold lanes into a group (p.43-47), refused up front when it cannot
        work: mismatched ``fs``, or no acquisition axis common to every lane
        (``UImodify_v2.pdf`` p.6's two reasons).

        Returns ``None`` and reports *why* rather than raising: a mismatched
        selection is a normal user mistake, and the reason
        (which lanes, which sampling rates, which axes) is the useful part.
        The refused call leaves the grid exactly as it was — no Command is
        applied, so there is nothing partial to undo (v2 p.6 の kill).
        """
        lane_ids = [LaneId(str(lane_id)) for lane_id in lane_ids]
        precondition = check_group_precondition(self.document.grid, lane_ids)
        self.last_group_precondition = precondition
        if not precondition.ok:
            self.errorRaised.emit(precondition.reason)
            return None

        label = name or self._next_group_name()
        command = MakeGroup(lane_ids, label)
        self.document.apply(command)
        assert command.group is not None
        self.groupCreated.emit(str(command.group.id))
        return command.group

    def _next_group_name(self) -> str:
        return f"Group{len(self.document.all_groups()) + 1}"

    def toggle_expanded(self, target_id: str, *, analysis: bool = False) -> bool:
        try:
            self.document.apply(ToggleExpanded(str(target_id), analysis=analysis))
        except KeyError as error:
            self.errorRaised.emit(f"展開対象が見つかりません: {error}")
            return False
        return True

    # ================================================================ R12
    def insert_analysis(
        self,
        group_lane_id: LaneId | str,
        op_id: str,
        params: dict[str, Any] | None = None,
        *,
        index: int | None = None,
    ) -> AnalysisBlock | None:
        """Attach a Group tool to a group (p.51), pre-wired to its shots.

        The ``shot_gather`` port is bound to the group itself at creation
        time — that is the only sensible default (a Group tool with nothing
        plugged in can do nothing) and it makes p.70's "wire an analysis
        into another analysis" an explicit *re*-connection rather than the
        only way to get a usable block.

        ``index`` is the position in ``GroupLane.analyses`` to insert at
        (plan45 §4.7 D6); ``None`` (default) appends to the end, same as
        before this parameter existed.
        """
        group_lane_id = LaneId(str(group_lane_id))
        group = self.document.find_group(group_lane_id)
        if group is None:
            self.errorRaised.emit("グループが選択されていません。")
            return None
        if op_id not in self.group_registry:
            self.errorRaised.emit(f"未登録の Group tool です: {op_id}")
            return None

        op = self.group_registry.get(op_id)
        defaults = op.param_schema().model_dump()
        block = AnalysisBlock(
            id=BlockId(_new_id()),
            op_id=op_id,
            params={**defaults, **(params or {})},
            stages=stages_from_specs(op.stages),
            input_ports={
                name: PortBinding(
                    source_kind="group",
                    source_id=str(group_lane_id),
                    data_type="shot_gather",
                )
                for name, port in op.input_ports.items()
                if "shot_gather" in port.accepts
            },
        )
        self.document.apply(InsertAnalysisBlock(group_lane_id, block, index))
        self.analysisInserted.emit(str(block.id))
        return block

    def remove_analysis(self, block_id: BlockId | str) -> bool:
        block_id = BlockId(str(block_id))
        if self.document.find_analysis(block_id) is None:
            return False
        self.document.apply(RemoveAnalysisBlock(block_id))
        # 消えたブロックの stage 結果は二度と参照されない。``results`` から
        # 外すだけでは ``CacheStore`` 側に残り続けるので、そちらも落とす。
        self._discard_superseded(self.results.pop(block_id, None))
        # v9 p.4 留意事項: `Picking_res` が破棄されるのはここだけ
        # (override はブロックごと消える)。
        self._picking_edited.discard(block_id)
        self._params_edited.discard(block_id)
        return True

    def update_analysis_params(
        self, block_id: BlockId | str, params: dict[str, Any]
    ) -> AnalysisBlock | None:
        block_id = BlockId(str(block_id))
        block = self.document.find_analysis(block_id)
        if block is None:
            self.errorRaised.emit("解析ブロックが見つかりません。")
            return None
        if block.params == params:
            return block
        self.document.apply(UpdateAnalysisParams(block_id, params))
        self._params_edited.add(block_id)
        return block

    def connect_analysis(
        self,
        block_id: BlockId | str,
        port: str,
        *,
        source_kind: str,
        source_id: str,
        data_type: str,
    ) -> bool:
        """Wire a port (p.70). A *wrong* type is accepted here on purpose —
        p.72 wants it reported at Run time, not refused at wiring time."""
        block_id = BlockId(str(block_id))
        if self.document.find_analysis(block_id) is None:
            self.errorRaised.emit("解析ブロックが見つかりません。")
            return False
        binding = PortBinding(
            source_kind=source_kind,  # type: ignore[arg-type]
            source_id=str(source_id),
            data_type=data_type,
        )
        self.document.apply(ConnectAnalysis(block_id, port, binding))
        return True

    # ---------------------------------------------------------------- run
    def shots_for(self, group: GroupLane) -> list[ShotInput]:
        """The group's member shots as the chain left them (schema §4).

        Reads the executor's latest results rather than the raw refs, so a
        "Remove ch" upstream is reflected in both the data *and* the
        geometry handed to the group analysis.
        """
        run = self.studio.last_run
        if run is None:
            self.studio.recompute_now()
            run = self.studio.last_run

        shots: list[ShotInput] = []
        for lane_id in group.member_lane_ids():
            lane = self.document.find_lane(lane_id)
            if lane is None:
                continue
            result = run.results.get(lane_id) if run is not None else None
            if result is not None and result.data is not None:
                data, geometry = result.data, result.geometry
            else:
                data, geometry = lane.data.load(), lane.data.geometry
            shots.append(
                ShotInput(
                    lane_id=lane_id,
                    data=data,
                    geometry=geometry,
                    name=str(getattr(lane.data, "name", lane_id)),
                )
            )
        return shots

    def _shot_fingerprints(self, group: GroupLane) -> list[str]:
        run = self.studio.last_run
        fingerprints: list[str] = []
        for lane_id in group.member_lane_ids():
            result = run.results.get(lane_id) if run is not None else None
            if result is not None:
                fingerprints.append(result.fingerprint)
                continue
            lane = self.document.find_lane(lane_id)
            fingerprints.append(lane.data.fingerprint() if lane is not None else "")
        return fingerprints

    def _resolve_source(self, source_kind: str, source_id: str):
        """``(data_type, geometry)`` for whatever a port is wired to."""
        if source_kind == "group":
            return "shot_gather", None
        upstream = self.results.get(BlockId(str(source_id)))
        if upstream is None:
            block = self.document.find_analysis(BlockId(str(source_id)))
            if block is None or block.op_id not in self.group_registry:
                return None, None
            return self.group_registry.get(block.op_id).output_type, None
        return upstream.output_type, None

    def run_analysis(
        self,
        block_id: BlockId | str,
        *,
        _visiting: set[BlockId] | None = None,
    ) -> AnalysisRun | None:
        """The ``Run`` button (p.52). Manual, never automatic.

        v11 p.1/p.2 (ユーザ回答 2026-09-06): 上流に**結果が未確定な**解析ブロックが
        あれば、それも含めて回す (K17)。走るのは **``Run`` を押したブロックと
        その上流だけ**で、下流は決して自動実行しない (K18) ——
        ``input_ports`` (= 上流) しか辿らないことがそのまま実装である。
        """
        block_id = BlockId(str(block_id))
        block = self.document.find_analysis(block_id)
        group = self.document.group_of_analysis(block_id)
        if block is None or group is None:
            self.errorRaised.emit("解析ブロックが見つかりません。")
            return None
        if block.op_id not in self.group_registry:
            # この edition に登録されていない解析 (seam S-3)。保存済みの
            # プロジェクトには、別の edition で作った解析ブロックが入って
            # いることがある。**ブロックは消さない** —— 消すと、もとの
            # edition で開き直したときに結果ごと失われる。走らせられない
            # ことだけを伝えて止まる (文言は暫定)。
            self.errorRaised.emit(
                UNAVAILABLE_OP_NOTE.format(name=block.op_id)
            )
            return None

        # -- K17: 未確定の上流を先に回す (plan32 §4.5.2) --------------------
        visiting = set() if _visiting is None else _visiting
        visiting.add(block_id)
        for binding in block.input_ports.values():
            if binding.source_kind != "analysis":
                continue
            source_id = BlockId(str(binding.source_id))
            if source_id in visiting:
                continue          # 環の保険 (ConnectAnalysis 側でも禁止済み)
            if self.document.find_analysis(source_id) is None:
                continue          # 消えた上流は既存の Caution / 失敗経路に任せる
            if self.analysis_completed(source_id):
                continue          # 確定済み = 回さない
            upstream_run = self.run_analysis(source_id, _visiting=visiting)
            if upstream_run is None or upstream_run.value is None:
                self.errorRaised.emit(
                    f"上流の {self._analysis_name(source_id)} の実行に失敗しました。"
                )
                return None       # 自分は走らせない

        self.analysisStarted.emit(str(block_id))
        shots = self.shots_for(group)
        self._emit_log(
            block_id,
            RunBegin(
                analysis_name=self._analysis_name(block_id),
                group_name=str(group.name),
                n_shots=len(shots),
                phases=self._log_phases(block),
            ),
        )
        report = self.executor.check_ports(
            block,
            resolve_source=self._resolve_source,
            shot_geometries=[shot.geometry for shot in shots],
        )
        # p.72: Caution は出すが kill しない。fallback を積んでそのまま走らせる。
        self.cautionsRaised.emit(report.texts())
        setattr(block, "_has_caution", not report.ok)

        upstream_values: dict[str, Any] = {}
        upstream_fps: dict[str, str] = {}
        for port, binding in block.input_ports.items():
            if binding.source_kind != "analysis":
                continue
            upstream = self.results.get(BlockId(binding.source_id))
            if upstream is not None:
                upstream_values[port] = upstream.value
                upstream_fps[port] = upstream.fingerprint

        progress_desc = self._analysis_name(block_id)

        def _report(done: int, total: int, label: str) -> None:
            self.analysisProgress.emit(
                str(block_id), int(done), int(total), progress_desc
            )
            self._emit_log(block_id, PhaseEvent(done=int(done), total=int(total)))

        ctx = GroupContext(
            block_id=block_id,
            group_lane_id=group.id,
            shots=tuple(shots),
            upstream=upstream_values,
            report_progress=_report,
            report_event=lambda event: self._emit_log(block_id, event),
        )
        with forward_warnings(
            lambda text: self._emit_log(block_id, WarningEvent(text))
        ):
            run = self.executor.run(
                block,
                ctx,
                report=report,
                shot_fingerprints=self._shot_fingerprints(group),
                upstream_fingerprints=upstream_fps,
            )
        previous = self.results.get(block_id)
        self.results[block_id] = run
        if run.ok:
            # この解析ブロックの**前の世代**だけを捨てる (prompt: メモリ調査)。
            self._discard_superseded(previous)
        # 失敗した run でも降ろす —— 「編集済み」は「まだ Run していない」の
        # 意味であり、Run した結果が失敗なのは別の事実 (v9 p.4)。
        self._picking_edited.discard(block_id)
        if run.value is not None:
            self._params_edited.discard(block_id)
        # 新しい結果が着地したら、前の Run から組んだ派生キャッシュは
        # 捨てる —— 古い断面を新しい Run の窓に混ぜないための 1 行。
        self._discard_analysis_caches(block_id)
        if not run.ok:
            self.errorRaised.emit(self.failure_message(block, run))
        self._emit_log(
            block_id,
            RunEnd(
                ok=run.ok,
                error=run.error or "",
                failed_stage=run.failed_stage,
            ),
        )
        self.analysisFinished.emit(str(block_id), run)
        return run

    # -- 実行ログ (plan53) --------------------------------------------------
    def _emit_log(self, block_id: BlockId | str, event: Any) -> None:
        """``runLogEvent`` を送る。受け手の失敗で解析を止めない。"""
        try:
            self.runLogEvent.emit(str(block_id), event)
        except Exception:  # noqa: BLE001 - ログは解析の本筋ではない
            logger.exception("実行ログのイベント送出に失敗しました")

    def _log_phases(self, block: AnalysisBlock) -> tuple[PhaseSpec, ...]:
        """その解析ブロックの段階列。宣言が無ければ stage ごとの既定の段階。"""
        op = self.group_registry.get(block.op_id)
        declare = getattr(op, "log_phases", None)
        declared = declare() if callable(declare) else None
        return resolve_phases(declared, block.stages)

    # -- 世代交代した stage 結果の解放 -----------------------------------
    @staticmethod
    def _stage_fingerprints(run: AnalysisRun | None) -> set[str]:
        """その run が ``CacheStore`` に載せた stage の鍵。

        ``AnalysisRun.fingerprint`` は最終段の鍵と同じなので足さない ——
        失敗した run ではそれが「落ちた段」の鍵になり、そもそも cache に
        載っていない。
        """
        if run is None:
            return set()
        return {result.fingerprint for result in run.stage_results.values()}

    def _discard_superseded(self, previous: AnalysisRun | None) -> None:
        """``previous`` の stage 結果のうち、もう誰も参照しないものを捨てる。

        1 エントリが実測 24 MB (``group.cmp_gathering``, 8 ショット) あり、
        パラメータを変えて Run するたびに丸ごと 1 つ積まれていた。

        **現存する全 ``results`` の鍵を引いてから**捨てるのが要点である。
        同じグループに同じ op・同じパラメータの解析ブロックが 2 つあると
        stage の fingerprint は一致する (内容アドレスなので当然) ので、
        片方の世代交代で他方の結果を巻き添えにしないための引き算。
        """
        dead = self._stage_fingerprints(previous)
        if not dead:
            return
        for run in self.results.values():
            dead -= self._stage_fingerprints(run)
        if dead:
            self.studio.cache.discard(dead)

    # -- 中間生成データのプレビュー (prompt18 タスク5) ---------------------
    def has_result(self, block_id: BlockId | str) -> bool:
        """その解析ブロックを一度でも ``Run`` したか。"""
        return BlockId(str(block_id)) in self.results

    def gather_series_for(
        self, block_id: BlockId | str, stage_id: str | None = None
    ) -> GatherSeries | None:
        """Stage の結果を「1 枚ずつ送って見る」フレーム列にする (v4 p.1-2)。

        **ここで解析は走らせない。** Group tools が走るのは ``Run`` を押した
        ときだけ (prompt6 の確定方針) で、ポップアップを開くことがその引き金に
        なってはいけない。まだ走らせていなければ ``None`` を返し、呼び手が
        「先に Run してください」と言う。

        ``None`` はもう 1 つの意味も持つ —— 結果はあるが
        ``build_gather_series()`` が読めなかった、つまり**その解析は
        プレビュー非対応**。二つの区別が要る呼び手は :meth:`has_result` と
        併せて読む。``group.rayleigh_inversion`` の ``Dispersion Picking``
        が今それで、``RayleighRunResult`` には gather が無いので窓は開かず
        「プレビューに対応していません」に落ちる (prompt23 で変わる)。
        """
        block_id = BlockId(str(block_id))
        run = self.results.get(block_id)
        if run is None:
            return None
        value = None
        if stage_id is not None:
            result = run.stage_results.get(str(stage_id))
            if result is not None:
                value = result.value
        if value is None:
            value = run.value
        if value is None:
            return None
        return build_gather_series(
            value,
            name=self._analysis_name(block_id),
            label=self._gather_label(block_id, stage_id),
        )

    # -- 分散イメージのピッキング編集 (prompt23c タスク1, v5 p.5-6) --------
    def dispersion_series_for(
        self, block_id: BlockId | str, stage_id: str | None = None
    ) -> DispersionSeries | None:
        """Stage の結果を「1 枚ずつ送って見る」分散イメージ列にする (v5 p.5-6)。

        **ここで解析は走らせない。** :meth:`gather_series_for` と同じ約束で、
        Group tools が走るのは ``Run`` を押したときだけ (prompt6 の確定方針)。
        窓を開くことがその引き金になってはいけない。

        ``None`` の意味は 2 つ —— まだ ``Run`` していない、または結果は
        あるが :func:`build_dispersion_series` が読めなかった
        (= その解析はピッキング編集非対応)。二つの区別が要る呼び手は
        :meth:`has_result` と併せて読む。

        1D Vs プレビューの写像 (``profile_fn``) はここで注入する ——
        ``app/`` は ``src/inversion/`` を import しないので、
        ``adapters/dispersion_preview.py::make_profile_fn`` への橋渡しは
        ``adapters`` を知っているこの層の仕事である。係数は結果自身の
        ``depth_factor`` から取る (断面を作ったのと同じ係数でないと、
        右上のプレビューと断面の値がずれる)。
        """
        block_id = BlockId(str(block_id))
        run = self.results.get(block_id)
        if run is None:
            return None
        value = None
        if stage_id is not None:
            result = run.stage_results.get(str(stage_id))
            if result is not None:
                value = result.value
        if value is None:
            value = run.value
        if value is None:
            return None
        series = build_dispersion_series(
            value,
            name=self._analysis_name(block_id),
            profile_fn=self._profile_fn_for(value),
        )
        if series is not None and stage_id is not None:
            self._merge_manual_pick_overrides(series, block_id, str(stage_id))
        return series

    def _merge_manual_pick_overrides(
        self, series: DispersionSeries, block_id: BlockId, stage_id: str
    ) -> None:
        """``変更を適用`` 済みの手動ピックを ``series`` にその場で重ねる。

        :meth:`apply_dispersion_picks` は override を書くだけで ``Run``
        しない (v9 p.4) ので、直近 ``Run`` の結果から組んだ ``series`` は
        まだ手編集を知らない。ここで重ねておかないと、分散ピッキング窓を
        閉じて開き直したとき (毎回ここから作り直すため) に編集前の
        ピックへ戻って見える。:meth:`picking_res` が読むのと同じ
        ``stage.override_for`` を読む。
        """
        block = self.document.find_analysis(block_id)
        group = self.document.group_of_analysis(block_id)
        if block is None or group is None:
            return
        stage = block.find_stage(stage_id)
        if stage is None:
            return
        override = stage.override_for(LaneId(str(group.id)))
        if override is None:
            return
        for target, curve in (override.get("picks") or {}).items():
            try:
                series.set_pick(float(target), curve["f"], curve["c"])
            except (KeyError, TypeError, ValueError):
                continue

    def data_axes_for(
        self, group_lane_id: LaneId | str, priority: Sequence[str] = ("y", "z", "x")
    ) -> tuple[str, ...]:
        """グループの**全メンバー**が持つ軸を ``priority`` の順で返す。

        ``OpUiHints.axis_from_data`` のコンボの選択肢 (先頭が既定値)。
        読むのはチェーンの最新結果があればそれ、無ければ ref の
        ``valid_axes`` —— **ここで再計算は起こさない** (選択を変えるたびに
        走るため)。1 本でも読めなければ空タプルで、呼び手はスキーマの
        全選択肢に落とす。
        """
        group = self.document.find_group(LaneId(str(group_lane_id)))
        if group is None:
            return ()
        run = self.studio.last_run
        common: set[str] | None = None
        for lane_id in group.member_lane_ids():
            result = run.results.get(lane_id) if run is not None else None
            axes: Iterable[str] | None = None
            if result is not None and result.data is not None:
                axes = valid_axes_of(result.data)
            else:
                lane = self.document.find_lane(lane_id)
                if lane is not None:
                    try:
                        axes = getattr(lane.data, "valid_axes", None)
                    except Exception:  # noqa: BLE001 - 壊れた npz は候補なし扱い
                        axes = None
            if axes is None:
                return ()
            common = set(axes) if common is None else common & set(axes)
        if not common:
            return ()
        return tuple(axis for axis in priority if axis in common)

    @staticmethod
    def _profile_fn_for(value: Any):
        """結果の ``depth_factor`` から 1D プレビューの写像を作る。

        読めない / 使えない値なら ``None`` —— プレビューが出ないだけで、
        分散イメージの編集そのものは通る (``DispersionSeries.
        has_profile_fn`` が偽になる)。
        """
        depth_factor = getattr(value, "depth_factor", None)
        if depth_factor is None:
            return None
        vs_ratio = getattr(value, "vs_ratio", 0.92)
        try:
            return make_profile_fn(float(depth_factor), float(vs_ratio))
        except (TypeError, ValueError):
            return None

    def apply_dispersion_picks(
        self,
        block_id: BlockId | str,
        stage_id: str,
        target: str | float,
        f: Any,
        c: Any,
    ) -> bool:
        """``変更を適用`` (v9 p.4): override を書くだけ。**``Run`` はしない**。

        違うのは **override のキー**と patch の中身だけである:

        * キーは lane ではなく **グループの** ``lane_id``
          (``ctx.group_lane_id``、prompt23a 確認事項(2) 案A) —— 分散ピックは
          ショット lane ではなく target 単位なので、``{target: {f, c}}`` を
          patch の内側に持たせて 1 グループ分をまとめて入れ替える;
        * ``stage_id`` は呼び手が渡す。``"dispersion_picking"`` に固定
          しないのは、同じ形の編集を別の op が別の stage 名で持ったときに
          ここを触らずに済むようにするため。

        成功したら :attr:`_picking_edited` に立てる。**巻き戻す対象が
        無い**ので ``undo()`` はしない(即時再計算をやめたのが v9 p.4 の点)。
        """
        block_id = BlockId(str(block_id))
        block = self.document.find_analysis(block_id)
        group = self.document.group_of_analysis(block_id)
        if block is None or group is None or block.find_stage(stage_id) is None:
            self.errorRaised.emit("分散ピッキング対象の stage が見つかりません。")
            return False

        f_array = np.asarray(f, dtype=float).ravel()
        c_array = np.asarray(c, dtype=float).ravel()
        if f_array.shape != c_array.shape:
            self.errorRaised.emit(
                "分散ピックの周波数と位相速度の点数が一致しません。"
            )
            return False

        lane_id = LaneId(str(group.id))
        stage = block.stage(stage_id)
        existing = stage.override_for(lane_id) or {}
        picks = dict(existing.get("picks") or {})
        # 編集していない target のピックは残す —— 1 枚ずつ編集していく
        # 操作で、直前の target の編集が黙って消えてはいけない。
        picks[str(target)] = {"f": f_array.tolist(), "c": c_array.tolist()}
        patch = {"picks": picks, "source": "manual"}
        self.document.apply(ApplyOverride(block_id, stage_id, lane_id, patch))
        self._picking_edited.add(block_id)
        return True

    def apply_dispersion_picks_and_run(
        self,
        block_id: BlockId | str,
        stage_id: str,
        target: str | float,
        f: Any,
        c: Any,
    ) -> AnalysisRun | None:
        """``変更を適用`` (p.6): override → 再 ``Run`` → 失敗なら undo の一手。

        v9 p.4 以降、UI はこれを呼ばない(`変更を適用` は
        :meth:`apply_dispersion_picks` で止まる)。**公開名・シグネチャ・
        戻り値の型は保つ**(``ai_refactor.md``「公開メソッド名・戻り値構造を
        保つ」)。
        """
        block_id = BlockId(str(block_id))
        block = self.document.find_analysis(block_id)
        ok = self.apply_dispersion_picks(block_id, stage_id, target, f, c)
        if not ok:
            return None

        run = self.run_analysis(block_id)
        if run is None or not run.ok:
            self.document.undo()
            if run is not None:
                self.errorRaised.emit(
                    f"{self.failure_message(block, run)} "
                    "分散ピックは適用前に戻しました。"
                )
            return run
        return run

    def _gather_label(self, block_id: BlockId, stage_id: str | None) -> str:
        """プレビューが送っている量の呼び名を **op / stage から引く**。

        v5 p.4 の CMP-CC は ``CMP-cc target``、CMP 重合 (prompt18) は
        ``CMP target`` —— 中身が違うものが同じタイトルの窓で出ては
        読めない。分岐を窓ではなくここに置くのが prompt18 の
        「窓を CMP 専用にしない」の続きで、``GatherPreviewWindow`` は
        ``GatherSeries.label`` を読むだけでよい。

        op が何も言わなければ ``app`` 側の既定に落ちる。
        """
        block = self.document.find_analysis(block_id)
        if block is None or stage_id is None or block.op_id not in self.group_registry:
            return DEFAULT_LABEL
        op = self.group_registry.get(block.op_id)
        label = getattr(op, "gather_label", None)
        return (label and label(str(stage_id))) or DEFAULT_LABEL

    # -- 解析結果の断面プレビュー (prompt21 タスク4, v5 p.2) ---------------
    def section_frame_for(
        self, block_id: BlockId | str, *, view: str = "reflection"
    ) -> SectionFrame | None:
        """解析結果を「1 枚の 2 次元格子」にする (v5 p.2)。

        **ここで解析は走らせない。** ``gather_series_for`` と同じ約束で、
        Group tools が走るのは ``Run`` を押したときだけ (prompt6 の確定方針)。
        プレビューを描くことがその引き金になってはいけない。

        ``None`` の意味は 2 つ —— まだ ``Run`` していない、または結果はあるが
        ``build_section_frame()`` が読めなかった (断面を返さない解析)。
        呼び手 (``GridStackView``) にとってはどちらも同じで、**プレビュー枠を
        作らない**。空の枠が出ないことで「まだ何も無い」が伝わる (確認事項(1))。

        失敗した run も ``None`` になる —— ``run.value`` が無いからで、
        「失敗したのに絵が出る」ことは起きない。

        ``view`` (plan30 §13 (8), R26/R27): ``"reflection"`` (既定) は
        従来どおり ``run.value`` そのものを読む。それ以外の値は
        ``run.value.<view>_section`` を読む —— ``group.nmo_correction`` の
        ``"stacking_velocity"`` がその最初の利用例で、無ければ ``None``
        (= そのビューを出さない)。
        """
        block_id = BlockId(str(block_id))
        run = self.results.get(block_id)
        if run is None or run.value is None:
            return None
        value = run.value
        if view == "reflection":
            # ``Run`` のあとに差し替わった結果があればそちらを出す
            # (既定はそのまま。走時トモグラフィの 1 ショット再計算だけが
            #  上書きする —— ``run.value`` は Run のときのままなので、
            #  古い絵と新しい絵が混ざらない)。
            value = self._display_section_value(block_id, value)
        else:
            value = getattr(value, f"{view}_section", None)
            if value is None:
                return None
        name = self._analysis_name(block_id)
        if view == "reflection":
            diagnosis = getattr(run.value, "picking_diagnosis", None)
            if (
                isinstance(diagnosis, dict)
                and diagnosis.get("inversion_applicable") is False
            ):
                # 全線型: 1D 逆解析の前提が崩れている可能性を題に残す。
                name = f"{name}［1D 逆解析は適用外の可能性］"
        return build_section_frame(value, name=name)

    def section_views_for(self, block_id: BlockId | str) -> list[str]:
        """``block_id`` の結果が持つビュー名の一覧 (T4 が読む, plan30 §13 (8))。

        結果が無ければ空。``"reflection"`` は結果さえあれば常に含む
        (``section_frame_for`` が読めるかどうかは別問題)。
        ``stacking_velocity_section`` が ``None`` でなければ
        ``"stacking_velocity"`` を足す。
        """
        block_id = BlockId(str(block_id))
        run = self.results.get(block_id)
        if run is None or run.value is None:
            return []
        views = ["reflection"]
        if getattr(run.value, "stacking_velocity_section", None) is not None:
            views.append("stacking_velocity")
        if getattr(run.value, "wavelength_section", None) is not None:
            views.append("wavelength")
        return views

    def preview_state_for(self, block_id: BlockId | str) -> PreviewState:
        """``loading`` (未実行) / ``stale`` (中身が変わった) / ``ready``。

        ``is_stale()`` をそのまま流用する —— 解析ブロックの「要再実行」
        バッジ (prompt12 層2) とプレビューの薄い表示は、同じ 1 つの事実の
        2 つの見え方であって、別々に判定してよいものではない。

        v10 p.1: パラメータ編集も `stale` と同じ薄さで見せる。
        """
        block_id = BlockId(str(block_id))
        if block_id not in self.results:
            return "loading"
        if block_id in self._picking_edited or block_id in self._params_edited:
            return "stale"  # v9 p.4: 半透明 + コメント。判定順は編集 → is_stale
        return "stale" if self.is_stale(block_id) else "ready"

    def analysis_completed(self, block_id: BlockId | str) -> bool:
        """v10 p.1 の ``[解析完了状態]`` か。``Run`` ボタンの不透明度がこれで決まる。

        ``preview_state_for() == "ready"`` と**同値**になるように書く ——
        「完了」を 2 か所で別々に判定すると、必ず片方だけがずれる (plan30 §6.2)。
        """
        block_id = BlockId(str(block_id))
        run = self.results.get(block_id)
        if run is None or run.value is None:
            return False
        return self.preview_state_for(block_id) == "ready"

    def _analysis_name(self, block_id: BlockId) -> str:
        block = self.document.find_analysis(block_id)
        if block is None:
            return ""
        if block.op_id in self.group_registry:
            return self.group_registry.get(block.op_id).display_name
        return block.op_id

    # -- 層2: グループ解析の stale (prompt12 仕様の確認事項(3)) -----------
    def is_stale(self, block_id: BlockId | str) -> bool:
        """その解析結果が、いまの child の中身より**古い**か。

        グループの中を編集すると child のチェーンが変わり、
        ``_shot_fingerprints`` が動く。``AnalysisRun`` は自分が何で走ったかを
        控えている (prompt12) ので、突き合わせるだけで答えが出る。

        一度も走らせていないものは「古い」ではない —— まだ結果が無いだけで、
        「再実行してください」と言う相手がいない。
        """
        block_id = BlockId(str(block_id))
        run = self.results.get(block_id)
        if run is None:
            return False
        group = self.document.group_of_analysis(block_id)
        if group is None:
            return False
        return list(run.shot_fingerprints) != self._shot_fingerprints(group)

    def stale_analysis_ids(self) -> list[BlockId]:
        """いま「要再実行」の解析ブロック (どのグループのものでも)。"""
        return [
            block.id
            for group in self.document.all_groups()
            for block in group.analyses
            if self.is_stale(block.id)
        ]

    # -- 層3: グループ化の前提の再検査 (prompt12 タスク5) ------------------
    def precondition_warnings(self) -> list[str]:
        """child を編集した結果、fs / 取得軸の一致が崩れたグループの警告。

        **グループは解体しない** —— 崩れたからといって勝手にほどくと、
        利用者が組んだものが黙って消える。prompt11 のモーダルは
        「グループ化の失敗」専用なので、ここは stale と同じ導線
        (ステータスバー) に留める。
        """
        warnings: list[str] = []
        for group in self.document.all_groups():
            members = group.member_lane_ids()
            if len(members) < 2:
                continue
            result = check_group_precondition(group.child, members)
            if not result.ok:
                warnings.append(f"{group.name}: {result.reason}")
        return warnings

    def failure_message(self, block: AnalysisBlock, run: AnalysisRun) -> str:
        """"どの段で止まったか" — the stage's display name, not its id."""
        stage = (
            block.find_stage(run.failed_stage) if run.failed_stage else None
        )
        where = (
            stage.display_name or stage.id
            if stage is not None
            else (run.failed_stage or "実行前")
        )
        return f"解析が「{where}」で失敗しました: {run.error}"

    # ============================================================ R14/R15
    def picking_stage(self, block: AnalysisBlock) -> str | None:
        """The stage ``PickDialog`` writes into (``accepts_manual_picks``).

        Looked up from the op's declaration rather than by name so a Group
        tool that calls its picking step something else still works.
        """
        if block.op_id not in self.group_registry:
            return None
        for spec in self.group_registry.get(block.op_id).stages:
            if spec.accepts_manual_picks:
                return spec.id
        return None

    def picking_res(
        self, block_id: BlockId | str, stage_id: str | None = None
    ) -> dict[str, dict[str, list[float]]] | None:
        """v9 p.4 の ``Picking_res`` —— いま次の Run が使うピッキング結果。

        override があればそれを、無ければ直近 ``Run`` の自動ピック結果を
        target ごとに返す (plan29 §6.2)。**配列を二重に持たない**ので、
        「Run のたびに初期化する」は「読めば自動ピックが返る」で満たす。

        override の重ね込みは :meth:`dispersion_series_for`
        (``_merge_manual_pick_overrides``) が既に済ませているので、
        ここでは重ねた ``series`` をそのまま dict に写すだけでよい。
        """
        block_id = BlockId(str(block_id))
        block = self.document.find_analysis(block_id)
        group = self.document.group_of_analysis(block_id)
        if block is None or group is None:
            return None
        if stage_id is None:
            stage_id = self.picking_stage(block)
        if stage_id is None:
            return None
        if block.find_stage(stage_id) is None:
            return None
        series = self.dispersion_series_for(block_id, stage_id)
        if series is None:
            return None
        result: dict[str, dict[str, list[float]]] = {}
        for index, target in enumerate(series.targets):
            f, c = series.picks_at(index)
            result[str(float(target))] = {"f": f.tolist(), "c": c.tolist()}
        return result

    def picking_edited(self, block_id: BlockId | str) -> bool:
        """v9 p.4: `変更を適用` 済みでまだ `Run` していないか。"""
        return BlockId(str(block_id)) in self._picking_edited

    def picking_edit_note(self, block_id: BlockId | str) -> str:
        """v9 p.4 のコメント (編集済みでなければ空文字)。"""
        return PICKING_EDITED_NOTE if self.picking_edited(block_id) else ""

    def show_stage_overlays(
        self, block_id: BlockId | str | None, stage_id: str | None
    ) -> int:
        """R14 (p.57): draw the stage's picks **in each lane's WaveformWindow**.

        **窓は開かない。** stage を選んだだけで、そのグループが読んだ npz の
        数だけ波形窓が連続で湧くのをやめた (prompt42)。波形を見たい列は
        output プレビューのサムネイルをクリックすれば開く —— あちらも
        ``Controller.open_waveform(lane_id)`` を同じ ``WindowKey`` で呼ぶので、
        **ここで開いていたのと完全に同じ窓**である。気になった列だけ個別に
        見に行けるほうが読める。

        したがってここは「既に開いている窓にだけ重ねる」。窓が 1 枚も
        開いていなければ ``0`` を返し、重ねる先は増えない。
        """
        self.clear_overlays()
        if block_id is None or stage_id is None:
            return 0
        block_id = BlockId(str(block_id))
        block = self.document.find_analysis(block_id)
        group = self.document.group_of_analysis(block_id)
        if block is None or group is None or block.find_stage(stage_id) is None:
            return 0

        picks = self._stage_picks(block_id, stage_id)
        attached = 0
        for lane_id in group.member_lane_ids():
            # 開いている窓を引くだけ —— 無ければ黙って飛ばす (窓は開かない)。
            window = self.studio.window_registry.get(WindowKey(lane_id))
            if window is None:
                continue
            frame = window.frame
            if frame is None:
                continue
            times = picks.get(str(lane_id))
            if times is None:
                stage = block.stage(stage_id)
                patch = stage.override_for(lane_id)
                if patch is None:
                    continue
                times = np.asarray(patch.get("pick_times", []), dtype=float)
            times = np.asarray(times, dtype=float)
            if times.shape[0] != frame.n_traces:
                continue
            overlay = PickOverlay(window.view.plot_item, editable=False)
            overlay.set_picks(frame.spacing_array, times)
            self._overlays[WindowKey(lane_id)] = overlay
            attached += 1

        self._overlay_target = (block_id, stage_id)
        self.overlaysChanged.emit(str(block_id), stage_id)
        return attached

    def _stage_picks(self, block_id: BlockId, stage_id: str) -> dict[str, Any]:
        """Picks from the last run of ``stage_id``, if there was one."""
        run = self.results.get(block_id)
        if run is None:
            return {}
        result = run.stage_results.get(stage_id)
        if result is None or not isinstance(result.value, dict):
            return {}
        picks = result.value.get("pick_times")
        return picks if isinstance(picks, dict) else {}

    def clear_overlays(self) -> None:
        """Stage の選択解除でオーバーレイを外す (タスク4)."""
        for overlay in self._overlays.values():
            overlay.remove()
        self._overlays.clear()
        if self._overlay_target is not None:
            self._overlay_target = None
            self.overlaysChanged.emit(None, None)

    @property
    def overlay_count(self) -> int:
        return len(self._overlays)

    @property
    def overlay_target(self) -> tuple[BlockId, str] | None:
        return self._overlay_target

    # -- set manual picking and run analysis (p.59-63) ------------------
    def open_pick_dialog(
        self,
        block_id: BlockId | str,
        lane_id: LaneId | str | None = None,
        *,
        parent: QWidget | None = None,
    ) -> PickDialog | None:
        """The ``set manual picking and run analysis`` button's entry point.

        ``lane_id=None`` means "the first member lane" — the mock's
        "on data 1st" (p.59) — which is what pressing the button with only
        the block selected should do.
        """
        block_id = BlockId(str(block_id))
        block = self.document.find_analysis(block_id)
        group = self.document.group_of_analysis(block_id)
        if block is None or group is None:
            self.errorRaised.emit("解析ブロックが見つかりません。")
            return None

        stage_id = self.picking_stage(block)
        if stage_id is None:
            self.errorRaised.emit(
                f"{block.op_id} はマニュアルピッキングに対応していません。"
            )
            return None

        members = group.member_lane_ids()
        if not members:
            self.errorRaised.emit("グループにデータ列がありません。")
            return None
        lane_id = LaneId(str(lane_id)) if lane_id is not None else members[0]
        if lane_id not in members:
            self.errorRaised.emit("選択したデータ列はこのグループに属していません。")
            return None

        frame = self._frame_for(lane_id)
        if frame is None:
            self.errorRaised.emit("波形を取得できないためピッキングを開けません。")
            return None

        stage = block.stage(stage_id)
        patch = stage.override_for(lane_id)
        seeded = None
        if patch is not None:
            seeded = np.asarray(patch.get("pick_times", []), dtype=float)
        else:
            computed = self._stage_picks(block_id, stage_id).get(str(lane_id))
            if computed is not None:
                seeded = np.asarray(computed, dtype=float)
        if seeded is not None and seeded.shape[0] != frame.n_traces:
            seeded = None

        geometry = self._pick_geometry(lane_id)
        dialog = self.pick_dialog_factory(
            parent,
            lane_id=str(lane_id),
            frame=frame,
            pick_times=seeded,
            data_index=members.index(lane_id) + 1,
            n_data=len(members),
            source_x=geometry["source"],
            sensor_x=geometry["x"],
            sensor_z=geometry["z"],
        )
        dialog.picksAccepted.connect(
            lambda lid, picks, b=block_id, s=stage_id: self.apply_picks_and_run(
                b, s, LaneId(str(lid)), picks
            )
        )
        self._open_dialogs.append(dialog)
        dialog.finished.connect(lambda _r, d=dialog: self._forget_dialog(d))
        dialog.show()
        return dialog

    def _forget_dialog(self, dialog: PickDialog) -> None:
        if dialog in self._open_dialogs:
            self._open_dialogs.remove(dialog)

    def apply_picks_and_run(
        self,
        block_id: BlockId | str,
        stage_id: str,
        lane_id: LaneId | str,
        pick_times: Any,
    ) -> AnalysisRun | None:
        """``Go`` (p.60-63): override, recompute downstream, and Run — one go.

        If the run fails, the ``ApplyOverride`` is undone before reporting.
        Leaving it applied would mean the grid shows a manual pick that no
        result was ever produced from — the "部分適用のまま放置" prompt6.md
        forbids — and the next Run would silently use it.
        """
        block_id = BlockId(str(block_id))
        lane_id = LaneId(str(lane_id))
        block = self.document.find_analysis(block_id)
        if block is None or block.find_stage(stage_id) is None:
            self.errorRaised.emit("ピッキング対象の stage が見つかりません。")
            return None

        times = np.asarray(pick_times, dtype=float)
        patch = {"pick_times": times.tolist(), "source": "manual"}
        command = ApplyOverride(block_id, stage_id, lane_id, patch)
        self.document.apply(command)

        run = self.run_analysis(block_id)
        if run is None or not run.ok:
            # 失敗したら override を巻き戻して、モデルと結果を食い違わせない。
            self.document.undo()
            if run is not None:
                self.errorRaised.emit(
                    f"{self.failure_message(block, run)} "
                    "マニュアルピックは適用前に戻しました。"
                )
            return run

        # 更新後のピックを、対応する WaveformWindow に in-place で反映する。
        if self._overlay_target is not None:
            self.show_stage_overlays(*self._overlay_target)
        return run

    # -- helpers --------------------------------------------------------
    def _frame_for(self, lane_id: LaneId):
        run = self.studio.last_run
        if run is None or lane_id not in run.results:
            self.studio.recompute_now()
            run = self.studio.last_run
        result = run.results.get(lane_id) if run is not None else None
        if result is None or result.data is None:
            return None
        spec = self.view_state.axis_for(lane_id)
        # ``AxisSpec.axis`` が ``None`` (= まだ誰も選んでいない) のときだけ
        # 自動選択に落とす (v6 p.1)。ユーザが選んだ軸はそのまま尊重する。
        axis = resolve_preview_axis(
            valid_axes_of(result.data),
            requested=spec.axis,
            block_axis=block_axis_for(self.document.grid, lane_id),
        )
        if axis is None:
            return None  # 有効な軸が無い: 窓もピックも開けない。
        try:
            return build_waveform_frame(
                result.data,
                axis=axis,
                geometry=result.geometry,
                t=spec.t_range,
            )
        except (AttributeError, ValueError) as error:
            self.errorRaised.emit(f"波形を組み立てられません: {error}")
            return None

    def _pick_geometry(self, lane_id: LaneId) -> dict[str, Any]:
        """The tomography grid's rule (``resolve_line_geometry``), on a ``SensorGeometry``.

        Receivers and the source come out in one coordinate system: horizontal
        when the geometry is horizontal or carries elevations (``channels.z``),
        arc length only for a flat line. See ``geometry_bridge.line_coordinates``.
        """
        run = self.studio.last_run
        result = run.results.get(lane_id) if run is not None else None
        geometry = result.geometry if result is not None else None
        if geometry is None:
            lane = self.document.find_lane(lane_id)
            geometry = lane.data.geometry if lane is not None else None
        if geometry is None:
            return {"x": None, "z": None, "source": None}
        return line_coordinates(geometry)

    # =============================================================== タスク7
    def save(self, path: str) -> str:
        return save_project(path, self.document, self.view_state)

    def load(self, path: str) -> Project:
        """Restore a project into the running application.

        The Document object is *replaced*, so every listener has to be
        re-attached; that is the studio controller's job (it owns the
        listener), which is why this hands the project back rather than
        wiring it here.
        """
        project = load_project(path)
        self.view_state = project.view_state
        self.results.clear()
        self.clear_overlays()
        return project

    def close_dialogs(self) -> None:
        for dialog in list(self._open_dialogs):
            dialog.close()
        self._open_dialogs.clear()


class GroupController(*extra_group_controller_mixins(), GroupControllerBase):
    """``GroupControllerBase`` + この edition が足す mixin (seam S-3)。

    ``SingleProcesser`` / ``GroupProcesser`` と同じ案 (ii') である ——
    有料・研究用の module を名指しするのは ``src/seisbricks/edition.py``
    だけで、無料版では mixin が 0 個、つまり基底そのものになる。
    """


def group_tool_ids(registry: GroupOpRegistry) -> Sequence[str]:
    return sorted(op.op_id for op in registry)
