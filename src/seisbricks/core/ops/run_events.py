"""グループ解析の実行ログのイベント型 (plan53 §5.2)。

executor (core)・adapters (op)・ui の 3 者が共有する、Qt・numpy に依存しない
dataclass だけを置く。イベントから表示行を作るのは ``app/run_log.py``。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class PhaseSpec:
    key: str  # 段階の識別子 ("cmp_cc" / "picking" / "inversion" / 既定は stage id)
    title: str  # 段階行の題名 ("CMP-CC 重合" など)
    stage_id: str  # この段階を含む stage の id
    desc: str  # tqdm 行の左端の短い名前 ("ピッキング" など)


@dataclass(frozen=True)
class RunBegin:
    analysis_name: str
    group_name: str
    n_shots: int
    phases: tuple[PhaseSpec, ...]


@dataclass(frozen=True)
class StageEvent:
    stage_id: str
    status: Literal["start", "cached", "done"]


@dataclass(frozen=True)
class PhaseEvent:
    done: int
    total: int  # 0 以下 = 総数不明
    key: str | None = None  # None = いまの段階
    postfix: str = ""
    title: str | None = None  # 段階行を出す前に限り、題名を差し替える
    summary: tuple[str, ...] = ()  # 段階の終わりに出す要約 (後から来たもので置き換え)


@dataclass(frozen=True)
class WarningEvent:
    text: str


@dataclass(frozen=True)
class RunEnd:
    ok: bool
    error: str = ""
    failed_stage: str | None = None


RunLogEvent = RunBegin | StageEvent | PhaseEvent | WarningEvent | RunEnd


def default_phases(stages) -> tuple[PhaseSpec, ...]:
    """stage ごとに 1 段階。key=stage.id、title=desc=(stage.display_name or stage.id)、stage_id=stage.id。"""
    phases = []
    for stage in stages:
        name = getattr(stage, "display_name", "") or stage.id
        phases.append(PhaseSpec(key=stage.id, title=name, stage_id=stage.id, desc=name))
    return tuple(phases)


def resolve_phases(declared, stages) -> tuple[PhaseSpec, ...]:
    """declared が None・空・または stage_id がどれか stages に無い → default_phases(stages)。それ以外は declared。"""
    if not declared:
        return default_phases(stages)
    stage_ids = {stage.id for stage in stages}
    if any(phase.stage_id not in stage_ids for phase in declared):
        return default_phases(stages)
    return tuple(declared)
