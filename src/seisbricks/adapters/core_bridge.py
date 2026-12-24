"""ProcessingOp implementations wrapping existing mixin methods
(prompt2.md タスク6).

Every op here follows the same three-step shape:

    1. ``copy.deepcopy(data)`` — existing methods (``TraceEditor``,
       ``Filter``) write to ``self.y`` / ``self.analysis_y`` /
       ``self.distance`` / … in place, and the executor's cache is
       content-addressed, so the very same object may be the cached
       upstream result for another lane's chain. A shallow copy would still
       share the ndarrays being mutated — see
       ``specs/ui/sensor_geometry_schema.md`` and prompt2.md タスク6.
    2. call the existing destructive method on the copy.
    3. return the copy.

``src/processor/single_processor.py`` (and the mixins it pulls in) has
import-time side effects — ``warnings.filterwarnings("ignore")``,
``plt.style.use("fast")``, and ``matplotlib.pyplot`` imports. These ops
never import ``SingleProcesser`` at all: ``data`` arrives already
constructed (typically via ``ShotDataRef.load()``) and every op here only
calls methods on the deep-copied instance it's handed, so this module stays
import-clean without needing a lazy import.

UI channel numbers are 1-based (schema §5); ``TraceEditor.remove``'s
``remove_chs`` are plain 0-based ``np.delete`` positions despite its
docstring's "1-indexed" wording (verified against the source — no ``-1`` is
applied internally, unlike ``TraceEditor._pickup``, which genuinely is
1-indexed). The ``ui_ch - 1`` conversion happens once, here, at the adapter
boundary; ``TraceEditor.remove`` itself is not touched.
"""

from __future__ import annotations

import copy
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.seisbricks.core.ops.registry import OpContext, OpRegistry

Axis = Literal["x", "y", "z"]


class SortDistanceParams(BaseModel):
    model_config = {"extra": "forbid"}


class SortDistanceOp:
    op_id = "core_bridge.sort_distance"
    display_name = "距離順ソート"
    param_schema = SortDistanceParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    # x_distance / z_distance の並びが変わる (TraceEditor.sort_distance)
    mutates_geometry = True
    # 読込時に NpzShotDataRef.load() が常に並べるので、ツール一覧には出さない。
    # 保存済みプロジェクトのブロックを実行できるよう登録だけは残す。
    palette_hidden = True

    def apply(self, data: Any, params: SortDistanceParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        out.sort_distance()
        return out


class RemoveChannelsParams(BaseModel):
    model_config = {"extra": "forbid"}

    # axis は TraceEditor.remove() が全軸一括除去になったため未使用。
    # 保存済みプロジェクトとの後方互換のためにフィールドだけ残している。
    axis: Axis = "y"
    ui_channels: list[int] = Field(default_factory=list)


class RemoveChannelsOp:
    op_id = "core_bridge.remove_channels"
    display_name = "チャンネル削除"
    param_schema = RemoveChannelsParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = True

    def apply(self, data: Any, params: RemoveChannelsParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        zero_based = [ui_ch - 1 for ui_ch in params.ui_channels]
        # axis は remove() では未使用 (全軸から一括除去される)
        out.remove(zero_based)
        return out


class MuteNearOffsetParams(BaseModel):
    model_config = {"extra": "forbid"}

    # axis は持たない。TraceEditor.mute_near_offset は remove() と同じく
    # 全軸一括除去なので、対象軸という概念が無い (このため
    # MainWindow._tool_initial_params の {usedaxis} 注入も素通りし、
    # app.axis_resolution.block_axis_for の走査対象にもならない)。
    offset: float = 1.0


class MuteNearOffsetOp:
    op_id = "core_bridge.mute_near_offset"
    display_name = "近オフセットミュート"
    param_schema = MuteNearOffsetParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    # distance / x_distance / z_distance / Num_sensor が縮む
    mutates_geometry = True

    def apply(self, data: Any, params: MuteNearOffsetParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        out.mute_near_offset(params.offset)
        return out


class TraceAmpRegularizeParams(BaseModel):
    model_config = {"extra": "forbid"}

    axis: Axis = "y"
    amp: float = float(2**24)


class TraceAmpRegularizeOp:
    op_id = "core_bridge.trace_amp_regularize"
    display_name = "振幅正規化"
    param_schema = TraceAmpRegularizeParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = False

    def apply(self, data: Any, params: TraceAmpRegularizeParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        out.trace_amp_regularize(params.axis, params.amp)
        return out


class GainAgcParams(BaseModel):
    model_config = {"extra": "forbid"}

    axis: Axis = "y"
    batchsize: int = 100
    clip: int = 10


class GainAgcOp:
    op_id = "core_bridge.gain_agc"
    display_name = "AGC ゲイン"
    param_schema = GainAgcParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = False

    def apply(self, data: Any, params: GainAgcParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        out.gain_AGC(params.axis, params.batchsize, params.clip)
        return out


class _FilterParams(BaseModel):
    model_config = {"extra": "forbid"}

    axis: Axis = "y"
    # int | float, not just float: the history-string suffix embeds these
    # values verbatim (f"_Hp(p{fpass}-s{fstop}Hz)"), and the existing
    # analysis_<axis> convention's examples are unit-less integers
    # ("_Hp(p200-s800Hz)") — coercing everything to float would render as
    # "200.0" and drift from that format for no reason.
    fpass: int | float
    fstop: int | float
    gpass: int | float = 3
    gstop: int | float = 40


class HighpassParams(_FilterParams):
    pass


class HighpassOp:
    op_id = "core_bridge.highpass"
    display_name = "ハイパスフィルタ"
    param_schema = HighpassParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = False

    def apply(self, data: Any, params: HighpassParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        out.highpass(params.axis, params.fpass, params.fstop, params.gpass, params.gstop)
        return out


class LowpassParams(_FilterParams):
    pass


class LowpassOp:
    op_id = "core_bridge.lowpass"
    display_name = "ローパスフィルタ"
    param_schema = LowpassParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = False

    def apply(self, data: Any, params: LowpassParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        out.lowpass(params.axis, params.fpass, params.fstop, params.gpass, params.gstop)
        return out


class BandpassParams(BaseModel):
    model_config = {"extra": "forbid"}

    axis: Axis = "y"
    fpass_low: float
    fpass_high: float
    fstop_low: float
    fstop_high: float
    gpass: float = 3
    gstop: float = 40


class BandpassOp:
    op_id = "core_bridge.bandpass"
    display_name = "バンドパスフィルタ"
    param_schema = BandpassParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = False

    def apply(self, data: Any, params: BandpassParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        # show=False: this engine is headless (prompt2.md 目的); the plot
        # popup Filter.bandpass(show=True) can trigger belongs to the
        # WaveformWindow UI in a later prompt, not this adapter.
        out.bandpass(
            params.axis,
            [params.fpass_low, params.fpass_high],
            [params.fstop_low, params.fstop_high],
            params.gpass,
            params.gstop,
            show=False,
        )
        return out


class TimePickParams(BaseModel):
    model_config = {"extra": "forbid"}

    axis: Axis = "y"
    t_from: float = 0.0
    t_to: float = 0.0


class TimePickOp:
    op_id = "core_bridge.timepick"
    display_name = "時刻切り取り"
    param_schema = TimePickParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = False

    def apply(self, data: Any, params: TimePickParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        t_to = params.t_to
        if t_to <= 0.0:  # plan33 §6.3: 「未指定」= データ終端
            arr = getattr(out, params.axis, None)
            fs = float(getattr(out, "fs", 0.0) or 0.0)
            if arr is not None and getattr(arr, "ndim", 0) == 2 and fs > 0.0:
                t_to = arr.shape[1] / fs
        out.timepick(params.axis, params.t_from, t_to)
        return out


class MuteInitialParams(BaseModel):
    model_config = {"extra": "forbid"}

    axis: Axis = "y"
    velocity: float = 1000.0
    offset_time: float = 0.0
    taper_sample: int = 0  # 0 = 自動 (伝播サンプル数に比例、従来と同じ挙動)


class MuteInitialOp:
    op_id = "core_bridge.mute_initial"
    display_name = "初動前ミュート"
    param_schema = MuteInitialParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = False

    def apply(self, data: Any, params: MuteInitialParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        fs = float(getattr(out, "fs", 0.0) or 0.0)
        offset = int(params.offset_time * fs)
        out.mute_initial(
            params.axis, params.velocity, offset, taper_sample=params.taper_sample or None
        )
        return out


class MuteSubsequentParams(BaseModel):
    model_config = {"extra": "forbid"}

    axis: Axis = "y"
    velocity: float = 1000.0
    offset_time: float = 0.0
    taper_sample: int = 0  # 0 = 自動 (伝播サンプル数に比例)


class MuteSubsequentOp:
    op_id = "core_bridge.mute_subsequent"
    display_name = "後続波ミュート"
    param_schema = MuteSubsequentParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = False

    def apply(self, data: Any, params: MuteSubsequentParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        fs = float(getattr(out, "fs", 0.0) or 0.0)
        offset = int(params.offset_time * fs)
        out.mute_subsequent(
            params.axis, params.velocity, offset, taper_sample=params.taper_sample or None
        )
        return out


class FkMuteParams(BaseModel):
    model_config = {"extra": "forbid"}

    axis: Axis = "y"
    v_min: float = 10.0
    v_max: float = 1000.0
    f_min: float = 1.0
    f_max: float = 100.0
    gain: float = 0.0


class FkMuteOp:
    op_id = "core_bridge.fk_filter"
    display_name = "fk ミュート"
    param_schema = FkMuteParams
    cost_hint: Literal["light", "heavy"] = "light"
    input_ports: dict[str, Any] = {"data": "SingleProcesser"}
    mutates_geometry = False

    def apply(self, data: Any, params: FkMuteParams, ctx: OpContext) -> Any:
        out = copy.deepcopy(data)
        out.fk_filter(
            params.axis,
            v_range=[params.v_min, params.v_max],
            f_range=[params.f_min, params.f_max],
            gain=params.gain,
        )
        return out


def register_core_bridge_ops(registry: OpRegistry) -> None:
    for op in (
        SortDistanceOp(),
        RemoveChannelsOp(),
        MuteNearOffsetOp(),
        TraceAmpRegularizeOp(),
        GainAgcOp(),
        HighpassOp(),
        LowpassOp(),
        BandpassOp(),
        TimePickOp(),
        MuteInitialOp(),
        MuteSubsequentOp(),
        FkMuteOp(),
    ):
        registry.register(op)
