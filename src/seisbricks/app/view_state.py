"""AxisSpec / ViewState: what the *view* remembers (prompt6.md タスク7).

prompt6.md タスク7 is explicit that the axis settings are **ViewState and
must not go on the DAG**. That is not a filing preference — it is what
keeps the cache honest. The executor fingerprints a node from its op, its
params and its upstream; if a display axis range joined that hash, panning
a plot would invalidate every downstream result and re-run the analysis to
produce a byte-identical answer.

So: ``AxisSpec`` is saved in the project file (the user expects their view
back) and is *never* read by ``core/engine/``. The round-trip test asserts
both halves — the spec comes back, and the fingerprints are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from src.seisbricks.app.plot_settings import PlotSettings
from src.seisbricks.core.model.ids import BlockId, LaneId

DisplayFormat = Literal["waveform", "spectrum", "fk"]
"""p.1 の 3 ボタン。既定は ``"waveform"`` (p.1 左欄「デフォルトは『波形』を
選択状態にする」)。

**表示形式も ViewState である** —— ``AxisSpec`` ごと DAG には載らないので、
波形とスペクトルを行き来しても executor の fingerprint は 1 ビットも動かない
(prompt27 確認事項(5))。スペクトルは ``_spectra_core`` / ``_fk_core`` を
その場で呼ぶ**表示**であって、解析チェーンの節ではない。
"""

DISPLAY_FORMATS: tuple[DisplayFormat, ...] = ("waveform", "spectrum", "fk")

DISPLAY_FORMAT_NAMES: Mapping[DisplayFormat, str] = {
    "waveform": "波形",
    "spectrum": "周波数スペクトル",
    "fk": "fkスペクトル",
}
"""ボタンの字面 (p.1) と断る理由文に使う日本語名。UI 表示言語は日本語なので、
英語の ``DisplayFormat`` を画面へ出す前に必ずここを通す。"""


@dataclass
class AxisSpec:
    """One plot's axis configuration (ui_compsition.pdf 2 枚目 の ``axis``)."""

    axis: str | None = None
    """Which waveform channel is displayed ('x' / 'y' / 'z' / 'ax1' / 'ax2').

    ``None`` = 「ユーザはまだ選んでいない → 自動選択に任せる」
    (v6 p.1、``app/axis_resolution.resolve_preview_axis``)。文字列は
    「ユーザが選んだ (prompt25 の軸ボタン) → それを使う」。

    既定が ``"y"`` だった間は**自動選択が一度も効かなかった** ——
    常に「明示指定 ``y`` がある」ことになるからである。既に保存済みの
    プロジェクトファイルには ``"y"`` が入っているので、開き直せば
    従来どおり ``y`` が出る (保存済みの見た目は変わらない)。
    """

    t_min: float | None = None
    t_max: float | None = None
    """**データの切り出し**である (表示レンジではない)。

    ``build_waveform_frame(..., t=axis.t_range)`` が実際にサンプルを捨てる
    (``app/waveform_frame.py``)。p.3 の 上端/下端 は表示のレンジなので、
    ここではなく :attr:`plot` に入る (prompt26 確認事項(6))。
    """

    x_min: float | None = None
    x_max: float | None = None
    """現状どこからも読まれていない (``to_dict`` / ``from_dict`` のみ)。

    prompt26 は**触らない** —— ここで消すと旧いプロジェクトの読み込みだけが
    壊れて、得るものが無いため (確認事項(6))。
    """

    backend: str = "pyqtgraph"

    plot: PlotSettings = field(default_factory=PlotSettings)
    """描画パレットの「タイトル / X 軸 / Y 軸」(v6 p.3, prompt26)。

    ``t_*`` と違って**表示のレンジ**であり、``WaveformFrame`` の中身を
    変えない。したがって executor の fingerprint も動かない ——
    ``AxisSpec`` ごと ViewState であることの意味はそこにある。
    """

    display: DisplayFormat = "waveform"
    """p.1 の表示形式 (波形 / 周波数スペクトル / fkスペクトル)。

    既定は ``"waveform"`` —— **今までどおりの見た目が既定**である
    (p.1 左欄)。:attr:`plot` と同じくここも ViewState で、切り替えても
    再計算は起きない (prompt27 確認事項(5))。
    """

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "t_min": self.t_min,
            "t_max": self.t_max,
            "x_min": self.x_min,
            "x_max": self.x_max,
            "backend": self.backend,
            # 入れ子にする (確認事項(6))。キーが無い旧いプロジェクトは
            # ``PlotSettings.from_dict({})`` = 全部自動で開ける。
            "plot": self.plot.to_dict(),
            # キーが無い旧いプロジェクトは ``waveform`` で開く
            # (prompt27 確認事項(5))。
            "display": self.display,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AxisSpec":
        axis = payload.get("axis")
        return cls(
            # キーが無ければ ``None`` (= 自動選択)。``null`` が書いて
            # あっても同じ —— ``to_dict`` はそのまま ``null`` を書く。
            axis=None if axis is None else str(axis),
            t_min=_optional_float(payload.get("t_min")),
            t_max=_optional_float(payload.get("t_max")),
            x_min=_optional_float(payload.get("x_min")),
            x_max=_optional_float(payload.get("x_max")),
            backend=str(payload.get("backend", "pyqtgraph")),
            plot=PlotSettings.from_dict(payload.get("plot")),
            display=_display_format(payload.get("display")),
        )

    @property
    def t_range(self) -> tuple[float, float] | None:
        if self.t_min is None or self.t_max is None:
            return None
        return (self.t_min, self.t_max)


@dataclass
class ViewState:
    """Everything the project file restores that the engine ignores."""

    axes: dict[LaneId, AxisSpec] = field(default_factory=dict)
    selected_lane_ids: list[LaneId] = field(default_factory=list)
    selected_block_id: BlockId | None = None
    selected_analysis_id: BlockId | None = None
    selected_stage_id: str | None = None

    def axis_for(self, lane_id: LaneId) -> AxisSpec:
        return self.axes.setdefault(LaneId(str(lane_id)), AxisSpec())

    def set_axis(self, lane_id: LaneId, spec: AxisSpec) -> None:
        self.axes[LaneId(str(lane_id))] = spec

    def to_dict(self) -> dict[str, Any]:
        return {
            "axes": {
                str(lane_id): spec.to_dict() for lane_id, spec in sorted(
                    self.axes.items(), key=lambda item: str(item[0])
                )
            },
            "selected_lane_ids": [str(lane_id) for lane_id in self.selected_lane_ids],
            "selected_block_id": (
                str(self.selected_block_id)
                if self.selected_block_id is not None
                else None
            ),
            "selected_analysis_id": (
                str(self.selected_analysis_id)
                if self.selected_analysis_id is not None
                else None
            ),
            "selected_stage_id": self.selected_stage_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ViewState":
        analysis_id = payload.get("selected_analysis_id")
        block_id = payload.get("selected_block_id")
        return cls(
            axes={
                LaneId(str(lane_id)): AxisSpec.from_dict(spec)
                for lane_id, spec in (payload.get("axes") or {}).items()
            },
            selected_lane_ids=[
                LaneId(str(lane_id))
                for lane_id in (payload.get("selected_lane_ids") or [])
            ],
            selected_block_id=BlockId(str(block_id)) if block_id else None,
            selected_analysis_id=BlockId(str(analysis_id)) if analysis_id else None,
            selected_stage_id=payload.get("selected_stage_id"),
        )


def _display_format(value: Any) -> DisplayFormat:
    """``"display"`` を読む。**キーが無い旧形式も、腐った値も ``waveform``**。

    知らない字面で開けなくなるより、今までどおりの絵で開くほうが害が少ない
    (``AxisSettings.from_dict`` の ``scale`` と同じ手)。
    """
    return value if value in DISPLAY_FORMATS else "waveform"


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
