"""StudioController: wires palette -> command -> engine -> waveform windows
(prompt3.md タスク6, R4 + R9 簡易版).

The flow the prompt specifies, in one place:

    列選択 → Tools でツール選択 → Parameter settings で設定 → Go
      → InsertBlock (app/commands.py)
      → Document.notify()
      → 開いている波形ウィンドウを stale にする
      → RecomputeScheduler (debounce 300ms, generation++)
      → Executor.run() — fingerprint が一致する lane は cache hit で再実行 0
      → WindowRegistry を引いて該当ウィンドウだけ in-place 更新

The controller is the only place allowed to mutate the Document, and it
only does so through Commands. ``cancel`` reaches it as nothing at all —
``ParamDock`` clears its own form and emits ``cancelRequested``, which the
controller does not act on, so no command is created and the engine is
never touched (受け入れ条件).
"""

from __future__ import annotations

import logging
import os
import uuid
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog, QWidget

from src.seisbricks.adapters.geometry_bridge import from_single_processer
from src.seisbricks.adapters.shot_data import NpzShotDataRef, SyntheticShotDataRef
from src.seisbricks.app.axis_resolution import (
    block_axis_for,
    resolve_preview_axis,
    valid_axes_of,
)
from src.seisbricks.app.commands import (
    CompositeCommand,
    ExtendSpan,
    GridPath,
    InsertBlock,
    InsertRow,
    MoveBlock,
    RemoveBlock,
    RemoveLane,
    RemoveRow,
    ReorderLanes,
    ShrinkSpan,
    UpdateParams,
    resolve_grid,
    resolve_path,
)
from src.seisbricks.app.document import Document
from src.seisbricks.app.geometry_frame import build_geometry_frame
from src.seisbricks.app.op_catalog import build_default_registry
from src.seisbricks.app.output_preview import PreviewState
from src.seisbricks.app.plot_settings import PlotSettings
from src.seisbricks.app.row_alignment import RowPlacement, plan_row_for
from src.seisbricks.app.view_state import ViewState
from src.seisbricks.app.waveform_frame import WaveformFrame, build_waveform_frame
from src.seisbricks.app.window_registry import WindowKey, WindowRegistry
from src.seisbricks.core.engine.cache import CacheStore
from src.seisbricks.core.engine.executor import ExecutionRun, Executor
from src.seisbricks.core.engine.subprocess_runner import SubprocessRunner
from src.seisbricks.core.model.grid import Block, Lane
from src.seisbricks.core.model.ids import BlockId, LaneId
from src.seisbricks.core.model.shot_data import ShotDataRef
from src.seisbricks.core.ops.registry import OpRegistry
from src.seisbricks.ui.output.waveform_window import WaveformWindow
from src.seisbricks.ui.recompute import (
    DEFAULT_DEBOUNCE_MS,
    RecomputeScheduler,
    Runner,
)

logger = logging.getLogger(__name__)

SAVE_OVER_SOURCE_MESSAGE = (
    "元のデータと同じファイルには保存できません。別の名前にしてください。"
)
"""``データの保存`` の保存先が、開いている元データそのものだったときの文。"""

WindowFactory = Callable[[QWidget | None, str], WaveformWindow]


def _new_lane_id() -> LaneId:
    return LaneId(uuid.uuid4().hex)


def _new_block_id() -> BlockId:
    return BlockId(uuid.uuid4().hex)


def _default_window_factory(parent: QWidget | None, title: str) -> WaveformWindow:
    """単ショットの output プレビュー窓 —— v6 p.2 の右列で開く。

    ``toolbar="preview"`` を指定するのは**ここだけ**である
    (prompt25 確認事項(1))。``GatherPreviewWindow`` は既定の ``"pg"`` の
    ままで、v4 p.2 が描いている従来の ``PgToolbar`` を出し続ける。
    """
    return WaveformWindow(parent, title=title, toolbar="preview")


@dataclass(frozen=True)
class FillSpanResult:
    """1 回の fill が何をしたか(ステータスバーとテスト用)。

    ``block`` の ``id`` は fill を通しても変わらない(``ExtendSpan`` は
    span を広げるだけ)。上書きされた側は ``ShrinkSpan`` で lane を奪われ、
    残りが空なら消え、残りがあれば**新しい id の断片**に置き換わる。
    """

    block: Block
    added: frozenset
    n_overwritten: int
    n_removed: int
    n_split: int


class StudioController(QObject):
    """Application wiring: model + engine + open waveform windows."""

    laneAdded = Signal(str)
    blockInserted = Signal(str)
    blockChanged = Signal(str)
    """A block's span or params were edited (prompt4 gestures)."""

    lanesReordered = Signal()
    historyChanged = Signal()
    """Undo/redo availability moved — the menu actions re-read it."""

    recomputeStarted = Signal(int)
    recomputeFinished = Signal(int)
    errorRaised = Signal(str)

    outputsUpdated = Signal()
    """Chain outputs changed — the grid's output row (prompt8) re-reads them.

    Emitted at the *end* of ``_publish()``, after every open window has its
    new frame. The other order would show a moment where a thumbnail is
    newer than the window it opens.
    """

    def __init__(
        self,
        *,
        document: Document | None = None,
        registry: OpRegistry | None = None,
        cache: CacheStore | None = None,
        window_parent: QWidget | None = None,
        window_factory: WindowFactory | None = None,
        debounce_ms: int = DEFAULT_DEBOUNCE_MS,
        runner: Runner | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.document = document if document is not None else Document()
        self.registry = registry if registry is not None else build_default_registry()
        self.cache = cache if cache is not None else CacheStore()
        self.executor = Executor(
            self.registry, self.cache, geometry_extractor=from_single_processer
        )
        self.window_registry = WindowRegistry()
        self.window_parent = window_parent
        self.window_factory = window_factory or _default_window_factory

        self.scheduler = RecomputeScheduler(
            self._execute, debounce_ms=debounce_ms, runner=runner, parent=self
        )
        self.scheduler.started.connect(self._on_recompute_started)
        self.scheduler.started.connect(self.recomputeStarted)
        self.scheduler.completed.connect(self._on_recompute_completed)

        self.last_run: ExecutionRun | None = None
        self._last_error = ""
        # prompt8 タスク2: output 行の状態。``_recomputing`` is set on the GUI
        # thread by ``started`` and cleared by ``completed`` — with
        # ``ThreadPoolRunner`` both hops land on the GUI thread (the pool
        # delivers through a queued signal), so the order is always
        # started -> (work) -> completed and never interleaves.
        self._recomputing = False
        self._last_run_failed = False
        self._frames: dict[LaneId, tuple[str, WaveformFrame]] = {}
        self._live_fingerprints: set[str] = set()
        """直前の成功した実行から到達できた ``CacheStore`` の鍵 (:meth:`_sweep_cache`)。"""

        self.view_state = ViewState()
        """表示だけの設定 (``AxisSpec`` ほか)。**DAG には載らない。**

        実体をここに置いたのは、``AxisSpec.axis`` の既定が ``None``
        (= 自動選択) になった v6 p.1 から、**プレビューを組む側**が
        「ユーザが軸を選んだか」を知る必要が出たためである。
        ``GroupController.view_state`` はこれを指すプロパティで、
        ViewState の実体はアプリ全体で 1 つだけ。
        """
        self._valid_axes: dict[LaneId, tuple[str, ...]] = {}
        """レーンごとの「描ける軸」。実行結果 (``result.data``) から採る。

        ヘッダのチップが ``ShotDataRef`` (= 読み込んだ生データ) から
        採るのに対し、こちらは**これから描こうとしている当のデータ**を
        見る。判定はどちらも ``core/model/axes.valid_axes_of`` の 1 つ。
        """
        self._invalid_axes: set[LaneId] = set()
        """描ける軸が 1 本も無かったレーン (= output は ⚠)。"""
        self.document.add_listener(self._on_document_changed)

        # cost_hint="heavy" ops (prompt5.md タスク2/6): out-of-process so a
        # long job never blocks the GUI thread, with real cancel/progress.
        self.subprocess_runner = SubprocessRunner(parent=self)

    def run_heavy_job(self, job_type: str, params: dict[str, Any]) -> None:
        """Launch a ``cost_hint="heavy"`` job (``worker.py``'s registry)."""
        self.subprocess_runner.start(job_type, params)

    def cancel_heavy_job(self) -> None:
        self.subprocess_runner.cancel()

    # -- lanes ---------------------------------------------------------
    def add_lane(self, data: ShotDataRef) -> Lane:
        lane = Lane(id=_new_lane_id(), data=data, order=self.document.next_lane_order())
        self.document.add_lane(lane)
        self.laneAdded.emit(str(lane.id))
        return lane

    def add_lanes_from_paths(
        self,
        paths: Iterable[str],
        *,
        datasheet_path: str | None = None,
        obs_id_of: Mapping[str, str | None] | None = None,
    ) -> list[Lane]:
        """One lane per path, numbered in the order given (タスク5).

        ``datasheet_path`` / ``obs_id_of`` (path -> obs_id) は seg2 の
        サイドカー生成用 (plan50 T2)。既存の列には後から効かない。"""
        obs_id_of = obs_id_of or {}
        return [
            self.add_lane(
                NpzShotDataRef(
                    path, datasheet_path=datasheet_path, obs_id=obs_id_of.get(path)
                )
            )
            for path in paths
        ]

    def add_synthetic_lane(self, **kwargs: Any) -> Lane:
        kwargs.setdefault("name", f"synth{len(self.document.grid.lanes) + 1}")
        return self.add_lane(SyntheticShotDataRef(**kwargs))

    # -- blocks --------------------------------------------------------
    def plan_row(self, span: Iterable[LaneId]) -> RowPlacement:
        """Where ``Go`` would put a block over ``span`` (R6, 行整列).

        行整列は span を持つ **Grid の中で**閉じる (prompt12) —— 子 Grid の
        行番号は root と独立なので、root で数えた答えは子には使えない。
        またいだ span は ``resolve_grid`` が ``ValueError`` にする; ここは
        「どこに置かれるか」を尋ねるだけの口なので握り潰さず呼び手に返す。
        """
        lane_ids = {LaneId(str(s)) for s in span}
        return plan_row_for(resolve_grid(self.document.grid, lane_ids), lane_ids)

    def insert_block(
        self,
        op_id: str,
        params: dict[str, Any],
        span: Iterable[LaneId],
        *,
        row_index: int | None = None,
    ) -> Block | None:
        """``設置``: put one block over ``span``.

        ``row_index=None`` keeps the R6 行整列 rule (``plan_row_for``: the
        first Row after the chain's tip). A given ``row_index`` **bypasses**
        it and puts the block exactly there — that is v3 p.1 項目2's whole
        point, and it is also how the user changes a lane's op order, since
        ``Row.index`` の大小 = ``Grid.chains()`` の実行順 (prompt14 前提).

        The row is checked against INV-2 *before* the Command runs, only so
        the user gets a reason. ``Document.apply``'s ``validate()`` is still
        the last line of defence and is not touched.
        """
        lane_ids = {LaneId(str(lane_id)) for lane_id in span}
        if not lane_ids:
            self.errorRaised.emit("データ列を選択してください。")
            return None
        if op_id not in self.registry:
            self.errorRaised.emit(f"未登録の op です: {op_id}")
            return None
        block = Block(
            id=_new_block_id(), op_id=op_id, params=dict(params), span=set(lane_ids)
        )
        try:
            target = resolve_grid(self.document.grid, block.span)
        except ValueError:
            # INV-7: 折り畳みは lane を子 Grid へ *移す* ので、内と外に
            # またがった span は「どちらの Grid の行か」に答えが無い。
            # root 限定の今は発火しないが、翻訳する口だけ用意しておく。
            self.errorRaised.emit(
                "グループの内と外にまたがるブロックは作れません。"
            )
            return None
        if row_index is None:
            row_index = plan_row_for(target, block.span).row_index
        elif self._row_is_occupied(target, row_index, block.span):
            self.errorRaised.emit("その位置には既にブロックがあります。")
            return None
        self.document.apply(InsertBlock(row_index, block))
        self.blockInserted.emit(str(block.id))
        return block

    @staticmethod
    def _row_is_occupied(grid, row_index: int, span: set[LaneId]) -> bool:
        """INV-2 の事前確認: その Row に ``span`` の lane を含むブロックが居るか。

        まだ存在しない Row は空 —— ``InsertBlock`` がその Row を作る。
        """
        try:
            grid.row(row_index)
        except KeyError:
            return False
        return any(grid.cell(lane_id, row_index) is not None for lane_id in span)

    def row_index_of(self, block_id: BlockId | str) -> int | None:
        """``Row.index`` the block sits in (どの Grid でも), or ``None``.

        Status text needs it: 「どの row のどこに入れたか」 is the only way
        the user can tell an explicit placement from R6's automatic one.
        """
        target = BlockId(str(block_id))
        for grid in self.document.all_grids():
            for row in grid.rows:
                if any(block.id == target for block in row.blocks):
                    return row.index
        return None

    def extend_span(
        self, block_id: BlockId | str, lanes: Iterable[LaneId | str]
    ) -> Block | None:
        """R5 横伸張: one drag -> one ``ExtendSpan``.

        Only the newly covered lanes miss the cache — the lanes already in
        the span keep an identical chain, hence an identical fingerprint
        (see ``core/engine/executor.py``'s dirty-propagation note 2).
        """
        block_id = BlockId(str(block_id))
        lane_ids = {LaneId(str(lane_id)) for lane_id in lanes}
        block = self.document.find_block(block_id)
        if block is None:
            self.errorRaised.emit("対象のブロックが見つかりません。")
            return None
        # 展開したグループの中のブロックも伸張できる (prompt12) ので、
        # 既知の列は root だけでは足りない。``lane_ids()`` は root 限定の
        # ままにしてある (``next_lane_order`` など採番側がそれを要る)。
        lane_ids &= self.document.all_lane_ids()
        new_lanes = lane_ids - block.span
        if not new_lanes:
            return block
        if self._row_of(block_id) is None:
            return None
        if self._collides_in_row(block_id, new_lanes):
            self.errorRaised.emit(
                "同じ行に別のブロックがあるため、これ以上伸張できません。"
            )
            return None
        self.document.apply(ExtendSpan(block_id, lanes=new_lanes))
        self.blockChanged.emit(str(block_id))
        return block

    def fill_span(
        self, block_id: BlockId | str, lanes: Iterable[LaneId | str]
    ) -> FillSpanResult | None:
        """ダブルクリックでの fill: 行の端まで、他ブロックを上書きしてでも伸ばす。

        ``extend_span`` と違い、同じ行に別ブロックが居ても ``errorRaised``
        して拒否しない —— 相手の span から奪う(``ShrinkSpan``)。
        1 回の fill を ``Ctrl+Z`` 1 回で戻すため、奪う分の ``ShrinkSpan`` と
        自分を伸ばす ``ExtendSpan`` を ``CompositeCommand`` にまとめて
        ``apply`` は 1 回だけ呼ぶ。
        """
        block_id = BlockId(str(block_id))
        lane_ids = {LaneId(str(lane_id)) for lane_id in lanes}
        block = self.document.find_block(block_id)
        if block is None:
            self.errorRaised.emit("対象のブロックが見つかりません。")
            return None
        lane_ids &= self.document.all_lane_ids()
        new_lanes = lane_ids - block.span
        row = self._row_of(block_id)
        if row is None:
            return None
        if not new_lanes:
            return FillSpanResult(block, frozenset(), 0, 0, 0)

        # FL5: 同じ行の「他の」ブロックから、fill 範囲の lane を先に抜く。
        # victims は row.blocks のスナップショット —— ShrinkSpan.do が
        # row.blocks を破壊的に置換するため、ループ中に読み直さない。
        commands: list = []
        n_removed = 0
        n_split = 0
        victims = [b for b in row.blocks if b.id != block_id and b.span & new_lanes]
        for victim in victims:
            taken = victim.span & new_lanes
            commands.append(ShrinkSpan(victim.id, taken))
            if victim.span - taken:
                n_split += 1
            else:
                n_removed += 1
        commands.append(ExtendSpan(block_id, lanes=new_lanes))  # 必ず最後

        self.document.apply(CompositeCommand(commands))
        self.blockChanged.emit(str(block_id))
        return FillSpanResult(
            block, frozenset(new_lanes), len(victims), n_removed, n_split
        )

    def move_block(
        self,
        block_id: BlockId | str,
        row_index: int,
        lanes: Iterable[LaneId | str],
    ) -> Block | None:
        """v3 p.3 移動: one inner drag -> one ``MoveBlock``.

        The block keeps its ``Block.id`` (仕様の確認事項(3) 案A), which is
        what lets 調整モード and the grid's selection keep pointing at the
        same thing across the move — nothing here has to re-target them.

        The three refusals are checked *before* the Command so the user gets
        a reason instead of an ``InvariantViolation`` traceback;
        ``Document.apply``'s ``validate()`` stays the last line of defence,
        exactly as in ``insert_block``.
        """
        block_id = BlockId(str(block_id))
        lane_ids = {LaneId(str(lane_id)) for lane_id in lanes}
        block = self.document.find_block(block_id)
        if block is None:
            self.errorRaised.emit("移動するブロックが見つかりません。")
            return None
        if not lane_ids:
            self.errorRaised.emit("移動先のデータ列がありません。")
            return None
        try:
            target = resolve_grid(self.document.grid, lane_ids)
        except ValueError:
            self.errorRaised.emit(
                "グループの内と外にまたがる移動はできません。"
            )
            return None
        if self._occupied_by_others(target, int(row_index), block_id, lane_ids):
            self.errorRaised.emit(
                "その位置には既にブロックがあるため移動できません。"
            )
            return None
        if block.span == lane_ids and self.row_index_of(block_id) == int(row_index):
            return block  # 同じ場所へのドロップ: Command は出さない
        try:
            self.document.apply(MoveBlock(block_id, row_index, lane_ids))
        except ValueError:
            # MoveBlock が「Grid をまたぐ」と判断した場合 (prompt12 で child
            # Grid が触れるようになったときの防壁 — root 限定の今は届かない)。
            self.errorRaised.emit(
                "グループの内と外にまたがる移動はできません。"
            )
            return None
        self.blockChanged.emit(str(block_id))
        return block

    @staticmethod
    def _occupied_by_others(
        grid, row_index: int, block_id: BlockId, span: set[LaneId]
    ) -> bool:
        """INV-2 の事前確認 —— ただし**動かす本人は数えない**。

        ``_row_is_occupied`` との違いはそこだけ: 1 列右へずらすような移動は
        自分の今の場所と重なるので、本人を障害物に数えると短い移動が全部
        「既にブロックがあります」になってしまう。
        """
        try:
            row = grid.row(row_index)
        except KeyError:
            return False
        return any(
            block.id != block_id and block.span & span for block in row.blocks
        )

    def shrink_span(
        self, block_id: BlockId | str, lanes: Iterable[LaneId | str]
    ) -> list[Block]:
        """R8「Delete in this data」: drop ``lanes``, split the remainder.

        Returns the Blocks the split produced (empty when the whole span
        was selected, which removes the block outright).
        """
        block_id = BlockId(str(block_id))
        lane_ids = {LaneId(str(lane_id)) for lane_id in lanes}
        block = self.document.find_block(block_id)
        if block is None or not lane_ids & block.span:
            return []
        command = ShrinkSpan(block_id, lane_ids & block.span)
        self.document.apply(command)
        self.blockChanged.emit(str(block_id))
        return list(command.result_blocks)

    def remove_block(self, block_id: BlockId | str) -> bool:
        """R8「Delete in all data」: drop the block from every lane."""
        block_id = BlockId(str(block_id))
        if self.document.find_block(block_id) is None:
            return False
        self.document.apply(RemoveBlock(block_id))
        self.blockChanged.emit(str(block_id))
        return True

    def update_block_params(
        self, block_id: BlockId | str, params: dict[str, Any]
    ) -> Block | None:
        """調整モードの ``change``: rewrite one block's parameters.

        Everything downstream of it in the *span's* lanes re-runs and
        nothing else does, because the fingerprint chain only changes from
        this node on (executor dirty-propagation note 1).
        """
        block_id = BlockId(str(block_id))
        block = self.document.find_block(block_id)
        if block is None:
            self.errorRaised.emit("調整対象のブロックが見つかりません。")
            return None
        if block.params == params:
            return block
        self.document.apply(UpdateParams(block_id, params))
        self.blockChanged.emit(str(block_id))
        return block

    def _row_of(self, block_id: BlockId):
        """その block が居る ``Row`` —— どの深さの Grid でも (prompt12)。

        root だけを見ていると、展開したグループの中のブロックが
        「行に居ない」と判定され、伸張が黙って ``None`` を返していた。
        """
        for grid in self.document.all_grids():
            for row in grid.rows:
                if any(block.id == block_id for block in row.blocks):
                    return row
        return None

    def _collides_in_row(self, block_id: BlockId, lanes: set[LaneId]) -> bool:
        """INV-2: another block in the same row already owns one of ``lanes``."""
        row = self._row_of(block_id)
        if row is None:
            return False
        return any(
            block.id != block_id and block.span & lanes for block in row.blocks
        )

    # -- rows (prompt13, UImodify_v3.pdf p.1 ①) --------------------------
    def insert_row(self, position: int, path: GridPath = ()) -> bool:
        """Put an empty row before display rank ``position`` (v3 p.1 ①).

        No ``request_recompute()`` here, unlike ``remove_lanes``: an empty
        Row is skipped by ``Grid.chains()``, so not one lane's fingerprint
        moves and the executor has nothing to run. ``Document.apply`` still
        notifies, and ``_on_document_changed`` still asks the scheduler for a
        run — that request is harmless and is what keeps the *one* code path
        for "the model changed"; what matters is that the run executes zero
        nodes (受け入れ条件「空 row を作っても再計算が走らない」).
        """
        try:
            grid = resolve_path(self.document.grid, path)
        except KeyError:
            self.errorRaised.emit("行を挿入する Grid が見つかりません。")
            return False
        if not 0 <= position <= len(grid.rows):
            self.errorRaised.emit(f"行を挿入できない位置です: {position}")
            return False
        self.document.apply(InsertRow(position, path))
        return True

    def remove_row(self, row_index: int, path: GridPath = ()) -> bool:
        """Drop the **empty** row ``row_index`` (仕様確認事項(3))。

        Refusing a non-empty row is reported rather than raised: the menu
        entry is already disabled for one, so reaching here means a keyboard
        or programmatic caller, and taking the GUI down for it would be a
        worse answer than saying why nothing happened.
        """
        try:
            resolve_path(self.document.grid, path)
        except KeyError:
            self.errorRaised.emit("行を削除する Grid が見つかりません。")
            return False
        command = RemoveRow(row_index, path)
        try:
            self.document.apply(command)
        except KeyError:
            self.errorRaised.emit(f"row {row_index} が見つかりません。")
            return False
        except ValueError:
            self.errorRaised.emit(
                "ブロックのある行は削除できません(ブロック側の 削除 を使ってください)。"
            )
            return False
        return True

    # -- lanes (reorder) -----------------------------------------------
    def reorder_lanes(self, new_order: dict[LaneId | str, int]) -> bool:
        """R10 並べ替え: display order only — no chain, no re-execution.

        ``Lane.order`` enters neither ``Grid.chains()`` nor the executor's
        fingerprint (INV-6), so every node is a cache hit afterwards. The
        test asserts that as ``run.executed == []``.
        """
        mapping = {
            LaneId(str(lane_id)): int(order)
            for lane_id, order in new_order.items()
        }
        known = self.document.lane_ids()
        mapping = {lid: order for lid, order in mapping.items() if lid in known}
        if not mapping:
            return False
        current = {lane.id: lane.order for lane in self.document.grid.lanes}
        if all(current.get(lid) == order for lid, order in mapping.items()):
            return False
        self.document.apply(ReorderLanes(mapping))
        self.lanesReordered.emit()
        return True

    def remove_lanes(self, lane_ids: Iterable[LaneId | str]) -> int:
        """Delete one or more data columns as **one** Undo step (タスク4/5).

        Missing lane_ids are silently skipped (idempotent) — a lane that
        was already removed by a previous command in the same gesture, or a
        stale id from a race with a rebuild, is not an error. Returns the
        number actually removed; ``0`` raises no ``errorRaised`` (deleting
        nothing is not a failure, just a no-op).
        """
        wanted = [LaneId(str(lane_id)) for lane_id in lane_ids]
        existing = [lid for lid in wanted if self.document.find_lane(lid) is not None]
        if not existing:
            return 0

        for lane_id in existing:
            for key in self.window_registry.keys_for_lane(lane_id):
                handle = self.window_registry.unregister(key)
                if handle is not None:
                    handle.close()

        self.document.apply(CompositeCommand([RemoveLane(lid) for lid in existing]))
        self.request_recompute()
        return len(existing)

    # -- undo / redo ---------------------------------------------------
    def undo(self) -> bool:
        """prompt4.md タスク7: every Command above is undoable."""
        done = self.document.undo() is not None
        self.historyChanged.emit()
        return done

    def redo(self) -> bool:
        done = self.document.redo() is not None
        self.historyChanged.emit()
        return done

    @property
    def can_undo(self) -> bool:
        return self.document.can_undo

    @property
    def can_redo(self) -> bool:
        return self.document.can_redo

    # -- re-execution --------------------------------------------------
    def _on_document_changed(self, _document: Document) -> None:
        # 消えたレーンのウィンドウを閉じてから stale マーク (タスク6)。
        # prompt6: グループ化は lane を*消さず*子グリッドへ移すだけなので
        # (INV-7)、判定にはルートだけでなく全階層の lane を使う。root だけで
        # 見ると、列をグループ化した瞬間にその波形ウィンドウが閉じてしまう。
        self.window_registry.prune_lanes(self.document.all_lane_ids())
        self.window_registry.set_stale(True)
        self.historyChanged.emit()
        self.scheduler.request()

    def set_document(self, document: Document) -> None:
        """Swap in a restored project's Document (prompt6.md タスク7).

        The cache is deliberately *not* cleared: identical fingerprints are
        the whole point of the round trip, so a reopened project should hit
        every entry the previous session left behind.
        """
        self.document.remove_listener(self._on_document_changed)
        self.document = document
        self.document.add_listener(self._on_document_changed)
        self.last_run = None
        self._frames.clear()
        # 掃き出しの基準も一緒に落とす: 別の Document の鍵を「前世代」として
        # 数えると、開き直した直後の 1 回目の実行が前のプロジェクトの結果を
        # 掃いてしまう。上の「cache は敢えて clear しない」と同じ理由である。
        self._live_fingerprints.clear()
        self._last_run_failed = False
        self.window_registry.prune_lanes(self.document.all_lane_ids())
        self.historyChanged.emit()

    def request_recompute(self) -> None:
        self.scheduler.request()

    def recompute_now(self) -> ExecutionRun | None:
        """Skip the debounce and run immediately.

        Returns ``None`` when the scheduler's Runner defers the work (a
        test's ``DeferredRunner``): the run is queued, not finished.
        """
        self.scheduler.flush()
        return self.last_run

    def _execute(self) -> ExecutionRun | None:
        """Run the engine, converting an op failure into a reported error.

        Ops are arbitrary analysis code driven by user-supplied parameters
        (a filter band that makes no sense for the data, an op pointed at a
        chain output that lacks the method it needs, …). A raise here would
        otherwise travel up through the debounce timer's callback and take
        the run — and any useful message — with it. Catching broadly is the
        point: the GUI must survive *any* op failure, report it, and leave
        the last good waveform on screen.
        """
        try:
            return self.executor.run(self.document.grid)
        except Exception as error:  # noqa: BLE001 - see docstring
            # The user sees one line in the status bar; the traceback goes to
            # the log file (ui/diagnostics.py, R-07).
            logger.exception("recompute failed")
            self._last_error = f"{type(error).__name__}: {error}"
            return None

    def _on_recompute_started(self, _generation: int) -> None:
        self._recomputing = True

    def _on_recompute_completed(
        self, generation: int, run: ExecutionRun | None
    ) -> None:
        self._recomputing = False
        if run is None:
            # 失敗しても古い波形は消さない (stale のまま残す)
            self._last_run_failed = True
            self.errorRaised.emit(f"再計算に失敗しました: {self._last_error}")
            # 見た目は stale のままだが、output 行にも「もう走っていない」を
            # 知らせる (prompt8: 失敗しても [load] には戻さない)。
            self.outputsUpdated.emit()
            self.recomputeFinished.emit(generation)
            return
        self._last_run_failed = False
        self.last_run = run
        self._sweep_cache(run)
        self._publish(run)
        self.recomputeFinished.emit(generation)

    def _sweep_cache(self, run: ExecutionRun) -> None:
        """前回の実行が作り、今回からは参照されない結果を ``CacheStore`` から落とす。

        パラメータを 1 つ動かすと fingerprint は内容アドレスなので新しい鍵に
        なり、古い鍵のエントリは誰からも参照されないまま残る。1 エントリが
        ショット丸ごとの ``deepcopy`` なので、これが「調整して再 Run」を
        繰り返すほどメモリも 1 回あたりの実行時間も悪化させていた
        (実測 24 列 × 5 段: 10 回の調整で +481 → +1199 MB、1 調整 115 ms。
        掃くと +481 MB 横ばい・55 ms。遅さの正体は GC ではなく、滞留で
        アロケータが空きを再利用できず毎回 OS から新しいページを取りに
        行っていたこと —— minor fault 30k → 17k 回/Run)。

        落とす集合を **自分の前回の実行**との差に限っているのが要点である。
        「今回の run が触らなかった鍵」を落とすと、``CacheStore`` を
        共有している ``GroupController`` の結果 (明示 Run のときしか触られ
        ない。``group.rayleigh_inversion`` の ``cmp_cc`` は分単位) を、
        単ショットの自動再計算が走るたびに捨ててしまう。差分の出所を
        自分の前回実行に限れば、他サブシステムの鍵には構造上届かない。

        失敗した実行では呼ばれない (呼び手が成功経路にだけ置いてある) ——
        ``run is None`` のとき基準を更新すると、次に成功した実行が
        「前世代」を見失う。
        """
        self.cache.discard(self._live_fingerprints - run.fingerprints)
        self._live_fingerprints = set(run.fingerprints)

    def _publish(self, run: ExecutionRun) -> None:
        """Push results into the windows that are showing them, in place."""
        self._refresh_frames(run)
        for key, handle in self.window_registry.items():
            frame = self.frame_for_lane(key.lane_id)
            if frame is None:
                # 結果が無いレーンは古い波形を残したままにする
                # (stale-while-revalidate: 消さない)
                continue
            handle.set_frame(frame)
            self._sync_preview_toolbar(key.lane_id, handle, frame)
        # ウィンドウへの配布を済ませてから。逆にするとサムネイルだけ新しく
        # ウィンドウが古い瞬間が見える (prompt8.md タスク2)。
        self.outputsUpdated.emit()

    def _refresh_frames(self, run: ExecutionRun) -> None:
        """Rebuild the per-lane frame cache from ``run``.

        Keyed by the executor's fingerprint so an untouched lane keeps the
        *same* ``WaveformFrame`` object across runs — which is what lets
        ``ThumbnailCache`` skip re-rasterizing 29 unchanged columns when
        one column's parameters change. Lanes missing from ``run`` keep
        their previous frame (stale-while-revalidate).
        """
        for lane_id, result in run.results.items():
            if result.data is None:
                continue
            axis = self._resolve_axis(lane_id, result.data)
            if axis is None:
                # 有効な軸が無い列: フレームは作らず ⚠ にする。
                # ``errorRaised`` は**出さない** —— 25 列のうち 1 列が
                # 3 軸持ちでないことはエラーダイアログの用事ではない
                # (v6 p.1 タスク5)。
                self._frames.pop(lane_id, None)
                continue
            cached = self._frames.get(lane_id)
            if cached is not None and cached[0] == self._frame_key(result, axis):
                continue
            try:
                frame = build_waveform_frame(
                    result.data, axis=axis, geometry=result.geometry
                )
            except (AttributeError, ValueError) as error:
                self.errorRaised.emit(f"波形を組み立てられません: {error}")
                continue
            self._frames[lane_id] = (self._frame_key(result, axis), frame)
        live = self.document.all_lane_ids()
        for lane_id in [lid for lid in self._frames if lid not in live]:
            del self._frames[lane_id]
        for lane_id in [lid for lid in self._valid_axes if lid not in live]:
            del self._valid_axes[lane_id]
        self._invalid_axes &= set(live)

    # -- 表示する軸の解決 (v6 p.1) -------------------------------------
    @staticmethod
    def _frame_key(result: Any, axis: str) -> str:
        """フレームのキャッシュキー = executor の fingerprint + 表示軸。

        軸を fingerprint に混ぜるのは**キャッシュのキーとしてだけ**で、
        ``ExecutionResult.fingerprint`` 自体には触らない (``AxisSpec``
        は ViewState であって DAG には載らない、prompt6 タスク7)。
        軸を分けないと、同じ結果を別の軸で描き直したときに古いフレーム
        が「まだ新しい」と誤判定される。
        """
        return f"{result.fingerprint}|{axis}"

    def _resolve_axis(self, lane_id: LaneId, data: Any) -> str | None:
        """この列のプレビューが描く 1 本 (無ければ ``None`` = ⚠)。

        ``requested`` (ユーザが選んだ軸) → 最下段ブロックの ``対象軸``
        → ``z > y > x > ax1 > ax2``。副作用として ``valid_axes`` と
        「⚠ かどうか」を控える —— ``state_for_lane`` はそれを読む。
        """
        valid = valid_axes_of(data)
        self._valid_axes[lane_id] = valid
        axis = resolve_preview_axis(
            valid,
            requested=self.view_state.axis_for(lane_id).axis,
            block_axis=block_axis_for(self.document.grid, lane_id),
        )
        if axis is None:
            self._invalid_axes.add(lane_id)
        else:
            self._invalid_axes.discard(lane_id)
        return axis

    def valid_axes_for_lane(self, lane_id: LaneId | str) -> tuple[str, ...] | None:
        """最後の実行で判った「描ける軸」。まだ実行していなければ ``None``。"""
        return self._valid_axes.get(LaneId(str(lane_id)))

    def preview_axis_for_lane(self, lane_id: LaneId | str) -> str | None:
        """この列のプレビューが今描いている軸 (``None`` = ⚠ / 未実行)。"""
        lane_id = LaneId(str(lane_id))
        valid = self._valid_axes.get(lane_id)
        if valid is None:
            return None
        return resolve_preview_axis(
            valid,
            requested=self.view_state.axis_for(lane_id).axis,
            block_axis=block_axis_for(self.document.grid, lane_id),
        )

    # -- 右列 (v6 p.2 の PreviewToolbar) --------------------------------
    def _sync_preview_toolbar(
        self, lane_id: LaneId, handle: Any, frame: WaveformFrame | None
    ) -> None:
        """窓の軸ボタンと ``データの保存`` の可否を今の結果に合わせる。

        ``"pg"`` の右列 (gather 窓・断面窓) には :meth:`set_axes` も
        :meth:`set_save_data_enabled` も無害な no-op として生えているが、
        ``WindowRegistry`` は ``WaveformWindowHandle`` (3 メソッド) しか
        約束していないので、持っていない相手には触らない。
        """
        if not hasattr(handle, "set_axes"):
            return
        handle.set_axes(
            self._valid_axes.get(lane_id, ()),
            current=frame.axis if frame is not None else None,
        )
        data = self._result_data(lane_id)
        # スペクトル (v7 p.1) はチェーンの出力そのものから計算する ——
        # ``WaveformFrame`` は時間スライス済みの**描画用**であり、
        # ``_spectra_core`` を持っていない (``データの保存`` と同じ理由で
        # 窓には結果ではなくデータ 1 つだけを渡す, 確認事項(2))。
        if hasattr(handle, "set_spectrum_source"):
            handle.set_spectrum_source(data)
        # ジオメトリ (prompt51) もチェーン出力から作る。lane.data へは落とさない
        # (未実行時に GUI スレッドで npz を読むことになる。実行完了で _publish が届ける)。
        if hasattr(handle, "set_geometry_frame"):
            handle.set_geometry_frame(build_geometry_frame(data))
        # 合成データ (``SyntheticShot``) には ``save()`` が無い。押せる
        # ように見せてから失敗させず、最初から disabled にする
        # (prompt25 確認事項(3))。
        can_save = data is not None and hasattr(data, "save")
        handle.set_save_data_enabled(
            can_save,
            reason=(
                "波形処理済みデータを npz で保存する"
                if can_save
                else "このデータは npz で保存できません (save() を持ちません)"
            ),
        )

    def _result_data(self, lane_id: LaneId) -> Any:
        """このレーンのチェーン出力そのもの (``SingleProcesser`` 相当)。

        ``WaveformFrame`` ではない —— あちらは描画用に時間スライス済みで
        あり、``データの保存`` が要求しているのは**チェーンの出力**である
        (prompt25 確認事項(3))。
        """
        if self.last_run is None:
            return None
        result = self.last_run.results.get(LaneId(str(lane_id)))
        return getattr(result, "data", None)

    def set_preview_axis(self, lane_id: LaneId | str, axis: str) -> None:
        """軸ボタンが押された: ``AxisSpec`` に書いて**そのレーンだけ**組み直す。

        :meth:`recompute_now` は**呼ばない**。``AxisSpec`` は ViewState で
        あって DAG ではないので、軸を変えても executor の fingerprint は
        変わらない (prompt6 タスク7 / prompt25 確認事項(2))。ここで再実行が
        走ったら実装が間違っている。

        ``outputsUpdated`` は出す —— output 行のサムネイルが窓と別の軸を
        映していたら、v6 p.1 の「プレビューに表示する波形」と食い違う。
        """
        lane_id = LaneId(str(lane_id))
        spec = self.view_state.axis_for(lane_id)
        if spec.axis == axis:
            return
        self.view_state.set_axis(lane_id, replace(spec, axis=axis))
        run = self.last_run
        if run is None:
            return
        frame = self._frame_for(WindowKey(lane_id), run)
        if frame is None:
            return
        for key, handle in self.window_registry.items():
            if key.lane_id != lane_id:
                continue
            # 同じデータの別成分なので、拡大して見比べている最中に
            # レンジが飛ばないよう退避・復元する
            # (``GatherPreviewWindow.show_index`` と同じ手)。
            keep = handle.view_range() if hasattr(handle, "view_range") else None
            handle.set_frame(frame)
            if keep is not None:
                handle.set_view_range(keep)
            self._sync_preview_toolbar(lane_id, handle, frame)
        self.outputsUpdated.emit()

    def set_display_format(self, lane_id: LaneId | str, fmt: str) -> None:
        """表示形式ボタンが押された: ``AxisSpec.display`` に書く (v7 p.1)。

        **絵は窓が既に差し替えている**。ここがするのは保存対象の ViewState
        を更新することだけで、:meth:`recompute_now` は**呼ばない** ——
        表示形式は DAG に載らないので、スペクトルに切り替えても executor の
        fingerprint は 1 ビットも動かない (確認事項(5))。

        ``outputsUpdated`` も出さない —— output 行のサムネイルは
        ``WaveformFrame`` を描いており (``app/output_preview.py``)、窓の
        表示形式は映していない (``set_plot_settings`` と同じ理由)。
        """
        lane_id = LaneId(str(lane_id))
        spec = self.view_state.axis_for(lane_id)
        if spec.display == fmt:
            return
        self.view_state.set_axis(lane_id, replace(spec, display=fmt))

    def set_plot_settings(self, lane_id: LaneId | str, settings: PlotSettings) -> None:
        """描画パレットの設定を ``AxisSpec.plot`` に書き戻す (v6 p.3)。

        **絵は窓が既に変えている**。ここがするのは保存対象の ViewState を
        更新することだけで、:meth:`recompute_now` は呼ばない ——
        描画設定は DAG に載らないので、タイトルを変えても executor の
        fingerprint は 1 ビットも動かない (prompt6 タスク7)。

        ``outputsUpdated`` も出さない —— サムネイル
        (``app/output_preview.py``) は ``WaveformFrame`` を描いており、
        窓のラベルやレンジは映していない。出せば 25 列ぶんの再描画が
        タイトルを 1 文字打つたびに走る。
        """
        lane_id = LaneId(str(lane_id))
        spec = self.view_state.axis_for(lane_id)
        if spec.plot == settings:
            return
        self.view_state.set_axis(lane_id, replace(spec, plot=settings))

    def save_lane_data(self, lane_id: LaneId | str, path: str) -> bool:
        """このレーンのチェーン出力を ``path`` へ npz で書く (v6 p.2)。

        書き込みは既存の ``TraceEditor.save(dir, savename)`` そのもので、
        ``strict=False`` の**既定のまま**呼ぶ —— その docstring いわく
        「これらは *再計算可能な解析成果物* であって元データではない」/
        「dataclass を pickle して npz に入れると、``load_npz`` が
        ``allow_pickle=True`` で全キーを読むため、クラス定義をリネーム/
        移動しただけでその npz 全体が読めなくなる」ので、npz 化できない
        属性は警告付きでスキップして波形と取得パラメータの保存を優先する。

        失敗は ``QMessageBox`` ではなく :attr:`errorRaised` に流す
        (既存の流儀)。
        """
        lane_id = LaneId(str(lane_id))
        data = self._result_data(lane_id)
        if data is None or not hasattr(data, "save"):
            self.errorRaised.emit("このデータは npz で保存できません。")
            return False
        directory, filename = os.path.split(str(path))
        # 外すのは ``.npz`` だけ。``776.filtered`` の後ろを削ると ``776.npz`` =
        # 元データへ書いてしまう。
        stem = filename[: -len(".npz")] if filename.lower().endswith(".npz") else filename
        if not stem:
            self.errorRaised.emit("保存先のファイル名がありません。")
            return False
        if self._is_open_source(os.path.join(directory or ".", f"{stem}.npz")):
            self.errorRaised.emit(SAVE_OVER_SOURCE_MESSAGE)
            return False
        try:
            data.save(directory or ".", stem)
        except Exception as error:  # noqa: BLE001 - 握り潰さず利用者に出す
            self.errorRaised.emit(f"データを保存できません: {error}")
            return False
        return True

    def _is_open_source(self, path: str) -> bool:
        """``path`` が、いま開いているどれかの列の元データと同じファイルか。"""
        if not os.path.exists(path):
            return False
        for lane_id in self.document.all_lane_ids():
            lane = self.document.find_lane(lane_id)
            source = getattr(getattr(lane, "data", None), "path", None)
            if source and os.path.exists(source) and os.path.samefile(source, path):
                return True
        return False

    def _on_save_data_requested(self, lane_id: LaneId, window: Any) -> None:
        """``データの保存``: 保存先を訊いてから :meth:`save_lane_data`。

        ダイアログは窓から出す (親は窓) が、書くのはこちら —— 窓は
        ``ExecutionResult`` を持っていない (prompt25 確認事項(3))。
        """
        data = self._result_data(lane_id)
        suggested = f"{getattr(data, 'name', '') or lane_id}_processed.npz"
        path, _chosen = QFileDialog.getSaveFileName(
            window, "波形処理済みデータを npz で保存", suggested, "npz (*.npz)"
        )
        if not path:
            return
        self.save_lane_data(lane_id, path)

    def _frame_for(self, key: WindowKey, run: ExecutionRun) -> WaveformFrame | None:
        """One window's frame. ``run`` is the authority; the cache is a
        memo of it, so a run that predates the cache still wins."""
        result = run.results.get(key.lane_id)
        if result is None or result.data is None:
            return None
        axis = self._resolve_axis(key.lane_id, result.data)
        if axis is None:
            return None  # ⚠ (v6 p.1)。エラーダイアログは出さない。
        cached = self._frames.get(key.lane_id)
        if cached is not None and cached[0] == self._frame_key(result, axis):
            return cached[1]
        try:
            frame = build_waveform_frame(
                result.data, axis=axis, geometry=result.geometry
            )
        except (AttributeError, ValueError) as error:
            self.errorRaised.emit(f"波形を組み立てられません: {error}")
            return None
        self._frames[key.lane_id] = (self._frame_key(result, axis), frame)
        return frame

    # -- output previews (prompt8.md タスク2) ---------------------------
    def frame_for_lane(self, lane_id: LaneId | str) -> WaveformFrame | None:
        """This lane's chain output — the same frame its window would get.

        Never cleared by a failure: the last good frame is still the best
        answer available, and the output row dims it rather than dropping
        back to ``[load]`` (stale-while-revalidate).
        """
        lane_id = LaneId(str(lane_id))
        cached = self._frames.get(lane_id)
        if cached is not None:
            return cached[1]
        if self.last_run is None:
            return None
        return self._frame_for(WindowKey(lane_id), self.last_run)

    def revision_for_lane(self, lane_id: LaneId | str) -> str | None:
        """The executor fingerprint of this lane's chain tip.

        Content-addressed already (``core/engine/executor.py``), so it is a
        free, exact cache key for the rendered thumbnail — no need to hash
        megabytes of samples on every refresh.
        """
        lane_id = LaneId(str(lane_id))
        cached = self._frames.get(lane_id)
        return cached[0] if cached is not None else None

    def state_for_lane(self, lane_id: LaneId | str) -> PreviewState:
        """``loading`` / ``ready`` / ``stale`` / ``invalid`` for one cell."""
        lane_id = LaneId(str(lane_id))
        frame = self.frame_for_lane(lane_id)
        if lane_id in self._invalid_axes:
            # 「結果はあるが描ける軸が無い」(v6 p.1)。``loading`` に
            # 混ぜると永久に回り続ける ⟳ になって理由が伝わらない。
            return "invalid"
        if frame is None:
            return "loading"
        if self._recomputing or self.scheduler.is_pending:
            return "stale"
        if self._last_run_failed:
            return "stale"
        return "ready"

    @property
    def is_recomputing(self) -> bool:
        return self._recomputing

    # -- waveform windows ----------------------------------------------
    def open_waveform(
        self, lane_id: LaneId | str, block_id: BlockId | str | None = None
    ) -> WaveformWindow | None:
        """Open (or raise) the waveform window for a lane's chain output.

        Opening the *same* target twice must not spawn a second window —
        that is what the registry is for (受け入れ条件: 新規ウィンドウが
        増えない).
        """
        key = WindowKey(
            LaneId(str(lane_id)),
            BlockId(str(block_id)) if block_id is not None else None,
        )
        existing = self.window_registry.get(key)
        if existing is not None:
            existing.show()
            existing.raise_()
            return existing

        if self.last_run is None or key.lane_id not in self.last_run.results:
            self.recompute_now()
        run = self.last_run

        # 折り畳まれた列 (INV-7) も対象: 展開中は画面に出ているし、R14 の
        # オーバーレイはまさにその列のウィンドウへ描く。
        lane = self.document.find_lane(key.lane_id)
        if lane is None:
            self.errorRaised.emit("データ列が見つかりません。")
            self.window_registry.unregister(key)
            return None
        title = str(getattr(lane.data, "name", key.lane_id))
        window = self.window_factory(self.window_parent, title)
        self.window_registry.register(key, window)
        window.closed.connect(lambda w=window: self._on_window_closed(w))

        # v6 p.2 の右列。窓は「押された」と言うだけで、``AxisSpec`` への
        # 書き込みも npz の書き出しもこちらでやる (確認事項(2)(3))。
        # ``toolbar="pg"`` の窓ではどちらの signal も一度も飛ばない。
        if hasattr(window, "axisSelected"):
            window.axisSelected.connect(
                lambda axis, lid=key.lane_id: self.set_preview_axis(lid, axis)
            )
            window.saveDataRequested.connect(
                lambda lid=key.lane_id, w=window: self._on_save_data_requested(lid, w)
            )
            # v6 p.3 の描画パレット。窓が絵を変え、こちらは ``AxisSpec`` に
            # 書き戻すだけ —— **``recompute_now()`` は呼ばない**
            # (描画設定は ViewState であって DAG ではない, prompt26 タスク5)。
            window.plotSettingsChanged.connect(
                lambda settings, lid=key.lane_id: self.set_plot_settings(lid, settings)
            )
            # v7 p.1 の表示形式。こちらも ``AxisSpec`` に書くだけで
            # **再実行はしない** (表示形式は ViewState, 確認事項(5))。
            window.displayFormatSelected.connect(
                lambda fmt, lid=key.lane_id: self.set_display_format(lid, fmt)
            )

        # ``run`` can still be None if the Runner deferred the work; the
        # window then opens empty and the next completion fills it in.
        frame = self._frame_for(key, run) if run is not None else None
        if frame is not None:
            window.set_frame(frame)
        self._sync_preview_toolbar(key.lane_id, window, frame)
        # 保存済みの描画設定を戻す (v6 p.3)。``set_frame`` の**後**である
        # 必要がある —— ``WiggleView.set_frame`` がラベルもレンジも書き直す
        # ため (prompt26 確認事項(7))。
        if hasattr(window, "set_plot_settings"):
            plot = self.view_state.axis_for(key.lane_id).plot
            if not plot.is_default:
                window.set_plot_settings(plot)
        # 保存済みの表示形式も同じところで戻す (v7 タスク8)。``plot`` の
        # **あと**である必要がある —— スペクトルの周波数範囲は
        # ``PlotSettings`` の Y 軸から来るため (確認事項(4))。
        if hasattr(window, "set_display_format"):
            display = self.view_state.axis_for(key.lane_id).display
            if display != "waveform":
                window.set_display_format(display)
        window.show()
        return window

    def _on_window_closed(self, window: WaveformWindow) -> None:
        self.window_registry.unregister_handle(window)

    def open_window_count(self) -> int:
        return len(self.window_registry)


class ControllerPreviewSource:
    """Adapts a :class:`StudioController` to ``OutputPreviewSource``.

    ``GridStackView`` must not import the controller (prompt8.md
    前提コンテキスト), so it is injected with this instead —
    ``MainWindow`` owns the wiring, and the view only ever sees the
    protocol's three questions.
    """

    def __init__(self, controller: StudioController) -> None:
        self.controller = controller

    def frame_for(self, lane_id: LaneId | str) -> WaveformFrame | None:
        return self.controller.frame_for_lane(lane_id)

    def state_for(self, lane_id: LaneId | str) -> PreviewState:
        return self.controller.state_for_lane(lane_id)

    def revision_for(self, lane_id: LaneId | str) -> str | None:
        return self.controller.revision_for_lane(lane_id)
