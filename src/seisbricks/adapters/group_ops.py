"""The Group tools palette's op set (prompt6.md タスク3, p.50-52).

One ``GroupOp`` per ``src/mixins/group/*.py`` mixin, declaring the ports and
fallbacks that ``core/ops/ports.py`` checks. The mapping is mechanical —
each op names the ``GroupProcesser`` method it delegates to — with one
exception, ``group.traveltime_tomography``, which is decomposed into the
three stages ``Seismo_UI.pdf`` p.55 shows so that manual picking has a
stage to write its overrides into.

Nothing in this module imports ``GroupProcesser`` at module scope:
``src/processor/group_processor.py`` runs ``warnings.filterwarnings`` and
``plt.style.use("fast")`` at import time, and importing it here would fire
those the moment the Tools palette is built. Every call site imports it
inside the function, exactly as ``adapters/shot_data.py`` does.

Two fallback strategies exist, both of them the mock's own words (p.72):

``homogeneous_ground_model``
    "Reflection には均質地盤モデルを用います" — an op that wanted a velocity
    model and got something else uses a constant-velocity model instead.
``uniform_geometry``
    an op that needs sensor positions and has none lays the channels out on
    an even ``interval`` spacing (``waveform_frame._resolve_spacing_array``'s
    rule), which is what the existing plotting path already falls back to.
"""

from __future__ import annotations

import logging
import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, model_validator

from src.seisbricks.core.ops.group_registry import (
    GroupContext,
    GroupOpRegistry,
    StageSpec,
)
from src.seisbricks.core.ops.ports import DataType, FallbackSpec, PortSpec
from src.seisbricks.core.ops.run_events import PhaseEvent, PhaseSpec
from src.seisbricks.edition import register_extra_group_ops

logger = logging.getLogger(__name__)


HOMOGENEOUS = FallbackSpec(
    strategy="homogeneous_ground_model",
    message="均質地盤モデルを用いて解析を継続します。",
)
UNIFORM_GEOMETRY = FallbackSpec(
    strategy="uniform_geometry",
    message="チャンネル等間隔のジオメトリを仮定して解析を継続します。",
)
SKIP = FallbackSpec(
    strategy="skip",
    message="この入力を除外して解析を継続します。",
)


def _port(
    name: str,
    accepts: tuple[DataType, ...],
    *,
    geometry: bool = False,
    required: bool = True,
    fallback: FallbackSpec | None = None,
) -> PortSpec:
    return PortSpec(
        name=name,
        accepts=accepts,
        requires_geometry=geometry,
        required=required,
        fallback=fallback,
    )


@dataclass(frozen=True)
class AutoUpstreamSpec:
    """解析ブロックを配置したときに自動で繋ぐ上流 (``UImodify_v11.pdf`` p.1-p.3)。

    ``gather_label`` / ``stage_title`` と同じ「任意の口、``getattr`` で読む」流儀。
    宣言していない op の配置挙動は 1 ビットも変わらない ——
    ``MainWindow._resolve_auto_upstream`` は ``getattr(op, "auto_upstream", ())`` で読む。

    ``create_if_missing`` が真のときだけ、上流が無ければ**先に**その op を
    配置する (「解析を追加」は末尾追加、ドロップは挿入位置 ``index`` に置き、
    本体を作った個数ぶん後ろにずらすので、どちらでも自分の「直前」に並ぶ。
    plan45 §12 R5)。**自動生成したブロックを Run はしない** ——
    v11 p.1「解析ブロック配置時、Run しない」。
    """

    port: str
    """自分のどの入力ポートに繋ぐか。"""

    op_id: str
    """どの Group tool の結果を繋ぐか。"""

    data_type: str
    """``PortBinding`` に載せる型 (= 相手の ``output_type``)。"""

    create_if_missing: bool = False
    """同じグループに相手が無いとき、先に配置するか。"""


class CmpGatheringParams(BaseModel):
    axis: Literal["x", "y", "z"] = Field(default="z", description="取得軸")
    integrate: bool = False
    average: bool = True


class InversionParams(BaseModel):
    """``group.love_inversion`` 用。

    ``group.love_inversion`` 廃止(plan40)に伴い現在は未使用。

    ``group.rayleigh_inversion`` は prompt20 で
    :class:`RayleighInversionParams` に分かれた —— PDF (v5 p.1) が
    Rayleigh 側だけを指定しており、Love 側の記述は無いため、共用をやめて
    こちらは現状維持にしてある。
    """

    n_layers: int = Field(default=5, ge=1)
    max_depth: float = 20.0


class SurfaceWaveInversionParams(BaseModel):
    """``group.surface_wave_inversion`` のパラメータ (``UImodify_v5.pdf`` p.1、plan40)。

    p.1 の要求は「立ち上げ時に指定する引数は **解析最大深度 [m] のみ**」。
    それを実現しているのはこのスキーマではなく
    ``OP_UI_HINTS["group.surface_wave_inversion"]`` の
    ``advanced_fields`` / ``hidden_fields`` で、**スキーマには全部残す**
    (prompt20 確認事項(5) 案A)。理由は ``Block.params`` が fingerprint に
    入ること —— プロジェクトを保存して開き直したとき、何で走ったかが
    params に残っているほうが再現性が高い。

    ``df`` / ``dc`` / ``picking_mode`` / ``cmp_mode`` は
    「advanced にも載せません。ユーザーには触らせない引数です」(p.1)。
    ``picking_mode`` は ``recommended`` / ``ridge`` / ``ridge_cmp`` / ``auto``
    の 4 値で、新しいブロックの既定は ``recommended``。保存済みの ``auto`` は
    従来の最大振幅ピックとして再現する。``"manual"`` は型で拒否する:
    渡すと mixin が ``plt.show(block=True)`` の matplotlib GUI を Qt の
    イベントループの中で開いてしまう (``ui/output/pick_dialog.py`` 冒頭と
    同じ理由)。手動ピッキングは Qt 側に別途作る。

    Rayleigh (``axis='z'``) / Love (``axis='y'``) は plan40 で
    ``Surface Wave Inversion`` 1 本に統合された。``axis`` は基本欄の
    最上段に置かれ、選べるのは ``z`` / ``y`` のみ(``x`` は
    :meth:`_reject_unsupported_axis` が和文エラーで弾く)。
    """

    # -- 基本 (最上段: 対象軸 / 続けて解析最大深度) --------------------
    axis: Literal["z", "y"] = Field(
        default="z", description="解析軸 (z=Rayleigh / y=Love)"
    )
    max_depth: float = Field(default=20.0, description="解析する最大深度 [m]")

    # -- advanced ------------------------------------------------------
    vel_min: float = Field(default=10.0, description="位相速度の下限 [m/s]")
    vel_max: float = Field(default=500.0, description="位相速度の上限 [m/s]")
    freq_min: float = Field(default=1.0, description="分散解析の下限周波数 [Hz]")
    freq_max: float = Field(default=100.0, description="分散解析の上限周波数 [Hz]")
    depth_factor: float = Field(
        default=2.5, description="波長から深度への換算係数 (z = (c/f)/係数)"
    )
    method: Literal["recommended", "wavelength", "haskell"] = Field(
        default="recommended",
        description=(
            "断面の作り方。recommended はレポート p83 の推奨手順 (側方不均質の判定に"
            "応じた横方向拘束逆解析、波長–深度変換を併記)、wavelength は逆解析を行わず"
            "必ず読める断面、haskell は CMP ごとの独立 1D 逆解析"
        ),
    )
    forward: Literal["thomson_haskell", "toy"] = Field(
        default="thomson_haskell",
        description="順解析ソルバ (解析手法が haskell のときだけ使う)",
    )
    engine: Literal["damped_lsq", "grid_search", "niching_pso"] = Field(
        default="damped_lsq",
        description="逆解析エンジン (解析手法が haskell のときだけ使う)",
    )
    n_layers: int = Field(
        default=10, description="初期モデルの層数 (解析手法が haskell のときだけ使う)"
    )
    init_vs_rule: Literal["third_wavelength", "linear"] = Field(
        default="third_wavelength",
        description=(
            "初期 Vs の作り方 (解析手法が recommended のときだけ使う)。third_wavelength は"
            " CMP ごとの分散曲線を 1/3 波長則で深さに写す、linear は代表 CMP の曲線から直線で置いて全 CMP に配る"
        ),
    )
    vp_rule: Literal["ratio", "empirical", "fixed"] = Field(
        default="ratio",
        description=(
            "Vp と密度の扱い (解析手法が recommended のときだけ使う)。ratio は Vp/Vs 比と"
            "密度を保つ、empirical は Vs からの経験式 (地下水面が浅い地盤向け)、"
            "fixed は初期値のまま"
        ),
    )
    trim_picks: bool = Field(
        default=True,
        description=(
            "自動ピックの両端から、波長がほぼ一定の偽の線と急な跳びを除く (解析手法が"
            " recommended のときだけ使う。手動で直したピックには掛けない)"
        ),
    )
    pavement_thickness: Optional[float] = Field(
        default=None,
        gt=0.0,
        description=(
            "舗装の厚さ [m] (空欄＝舗装なし。舗装の Vs と組で入れる。推定せず固定し、その下の"
            "地盤だけを解く)。分からないときの目安は、交通量の多い道 0.25、生活道路 0.10"
        ),
    )
    pavement_vs: Optional[float] = Field(
        default=None,
        gt=0.0,
        description=(
            "舗装の Vs [m/s] (空欄＝舗装なし。舗装の厚さと組で入れる)。分からないときの目安は、"
            "交通量の多い道 1300、生活道路 800"
        ),
    )
    layer_boundaries: str = Field(
        default="",
        description=(
            "層の境目の深さ [m]。地表から浅い順に「2, 5」のように入れる (空欄＝指定なし。解析手法が"
            " recommended のときだけ使う)。ボーリングや貫入試験で分かっているときに使う"
        ),
    )
    love_n_layers: int = Field(default=10, description="初期モデルの層数 (Love)")
    love_higher_mode_max: int = Field(default=4, description="高次モード上限 (Love)")
    love_pso_n_runs: int = Field(default=10, description="PSO 試行回数 (Love)")
    love_pso_max_iter: int = Field(default=200, description="PSO 反復上限 (Love)")
    love_sensitivity_cutoff: float = Field(
        default=0.1, description="感度カットオフ (Love)"
    )

    # -- 非表示 (フォームには出さないが params には残す) ----------------
    df: float = Field(default=0.1, description="分散画像の周波数刻み [Hz]")
    dc: float = Field(default=1.0, description="分散画像の位相速度刻み [m/s]")
    picking_mode: Literal["recommended", "ridge", "ridge_cmp", "auto"] = Field(
        default="recommended",
        description=(
            "分散ピッキング法 (UI からは変えない。保存済みの auto は従来の最大振幅"
            "ピックとして再現)"
        ),
    )
    basement_vs: Optional[float] = Field(
        default=None,
        gt=0.0,
        description=(
            "基盤 Vs [m/s] (空欄＝分散像から自動で概算。概算は側方不均質の判定にだけ"
            "使い、基盤 Vs の推定値ではない)"
        ),
    )
    cmp_mode: Literal["cmp_cc"] = Field(
        default="cmp_cc", description="分散解析に使う gather (UI からは CMP-CC 固定)"
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_unsupported_axis(cls, data: Any) -> Any:
        """``axis='x'`` を Literal の型エラーより先に和文で弾く (R6)。

        コンボには ``z`` / ``y`` しか出さない (plan40 §13 U1) ので、
        ここに ``x`` が来る経路は「保存済みプロジェクト」「params の直接指定」
        「API 経由」の 3 つ。どれも英語の型エラーでは原因が読めない。
        """
        if isinstance(data, dict) and str(data.get("axis", "")) == "x":
            raise ValueError(
                "対象軸 'x' の表面波逆解析は現状整備されていません。"
                "'z' (Rayleigh) または 'y' (Love) を選択してください。"
            )
        return data

    @model_validator(mode="after")
    def _check_ranges(self) -> "SurfaceWaveInversionParams":
        """``GroupExecutor.run()`` の「パラメータが不正です」に出る検証。

        大小関係をここで弾けるのが、``vel_range`` を 1 本の list ではなく
        ``vel_min`` / ``vel_max`` の 2 スカラに割った理由でもある。
        """
        if self.max_depth <= 0:
            raise ValueError("解析最大深度は正の値にしてください。")
        if self.depth_factor <= 0:
            raise ValueError("深度換算係数は正の値にしてください。")
        if self.vel_min >= self.vel_max:
            raise ValueError(
                "位相速度範囲は 下限 < 上限 にしてください "
                f"(下限={self.vel_min}, 上限={self.vel_max})。"
            )
        if self.freq_min >= self.freq_max:
            raise ValueError(
                "周波数範囲は 下限 < 上限 にしてください "
                f"(下限={self.freq_min}, 上限={self.freq_max})。"
            )
        if self._uses_pavement() and self.pavement_thickness >= self.max_depth:
            raise ValueError("解析最大深度は舗装の厚さより深くしてください。")
        self._boundary_depths()
        return self

    def _boundary_depths(self) -> list[float]:
        """「層の境目の深さ」の欄を数の並びにする。空欄と、欄が効かない設定では空。

        読めない文字を黙って捨てると違う深さで解いてしまうので、必ずエラーにする。
        """
        text = self.layer_boundaries.strip()
        if not text or self.axis != "z" or self.method != "recommended":
            return []
        for mark in "，、;":
            text = text.replace(mark, ",")
        try:
            depths = [float(v) for v in text.rstrip(", ").split(",")]
        except ValueError:
            raise ValueError(
                "層の境目の深さは、「2, 5」のように数字をコンマで区切って入れてください"
                f" (入力={self.layer_boundaries!r})。"
            ) from None
        top = float(self.pavement_thickness) if self._uses_pavement() else 0.0
        if not all(np.isfinite(depths)) or any(
            b <= a for a, b in zip([top, *depths], depths)
        ):
            raise ValueError(
                "層の境目の深さは、浅い順に、0 (舗装があるときは舗装の厚さ) より深い値で"
                f"入れてください (入力={self.layer_boundaries!r})。"
            )
        return depths

    def _uses_pavement(self) -> bool:
        """舗装の層を固定して解くか。片方だけの入力と、使えない組み合わせは弾く。

        レイリー波の逆解析 (recommended / haskell) 以外では欄が効かないので、
        値が残っていても無視する。
        """
        if self.axis != "z" or self.method == "wavelength":
            return False
        given = (self.pavement_thickness is not None, self.pavement_vs is not None)
        if not any(given):
            return False
        if not all(given):
            raise ValueError(
                "舗装の厚さと舗装の Vs は、両方を入力するか、両方を空欄にしてください。"
            )
        if self.method == "haskell" and self.forward != "thomson_haskell":
            raise ValueError(
                "舗装の設定は、順解析ソルバが thomson_haskell のときだけ使えます。"
            )
        return True


RayleighInversionParams = SurfaceWaveInversionParams


# ---------------------------------------------------------------- ops


def _inversion_label(method: Any, mode: Any) -> str:
    """逆解析の段階行に出す手法名 (plan53 D-23)。ピッキング方式は出さない。"""
    if method == "wavelength":
        return "波長-深度変換"
    names = {
        "independent": "Haskell・独立 1D",
        "lci": "Haskell・LCI",
        "lci_damped": "Haskell・減衰 LCI",
    }
    return names.get(str(mode), f"Haskell・{mode}")


def _lci_progress_event(done: int, total: int, info: dict[str, Any]) -> PhaseEvent:
    """LCI の反復中・終了の通知を ``PhaseEvent`` に直す (plan55 §5.4)。

    ``total`` は反復の上限。早く止まるのが普通なので、終了時はバーを実際の
    反復数で 100% にそろえ、上限は要約行に出す。
    """
    rms = info.get("joint_rms")
    rms_text = ""
    if rms is not None and math.isfinite(float(rms)):
        rms_text = f"RMS {float(rms):.2f} m/s"
    if not info.get("finished"):
        return PhaseEvent(done=done, total=total, key="inversion", postfix=rms_text)

    tail = f"、{rms_text}" if rms_text else ""
    if info.get("converged"):
        line = f"→ 収束（{done} 反復・上限 {total} 回{tail}）"
    elif done >= total:
        line = f"→ 上限 {total} 回に到達（収束せず{tail}）"
    else:
        line = f"→ {done} 反復で終了（収束せず・上限 {total} 回{tail}）"
    # total=0 は RunLog が 1/1 に置き換えるので、0 反復のときは上限のまま残す
    return PhaseEvent(
        done=done,
        total=done if done >= 1 else total,
        key="inversion",
        summary=(line,),
    )


def _translate_progress(
    phase: str,
    done: int,
    total: int,
    info: dict[str, Any],
    *,
    manual_count: int,
    drop_inversion: bool,
) -> PhaseEvent | None:
    """ライブラリの ``progress(phase, done, total, **info)`` を ``PhaseEvent`` に直す。"""
    if phase == "cmp_cc":
        summary: tuple[str, ...] = ()
        if info.get("n_targets") is not None:
            summary = (f"→ CMP-CC ターゲット {int(info['n_targets'])} 点",)
        return PhaseEvent(done=done, total=total, key="cmp_cc", summary=summary)
    if phase == "picking":
        qc_passed = info.get("qc_passed")
        n_targets = info.get("n_targets")
        postfix = ""
        if qc_passed is not None and done < total:
            postfix = f"QC通過 {int(qc_passed)}"
        summary = ()
        if qc_passed is not None and n_targets is not None:
            lines = [f"→ QC 通過 {int(qc_passed)} / {int(n_targets)}"]
            if manual_count > 0:
                lines.append(f"→ 手動ピック {int(manual_count)} ターゲットを反映")
            summary = tuple(lines)
        return PhaseEvent(
            done=done, total=total, key="picking", postfix=postfix, summary=summary
        )
    if phase == "inversion":
        if drop_inversion:
            return None
        if info.get("finished") or "joint_rms" in info:
            return _lci_progress_event(done, total, info)
        title = None
        if info.get("method") is not None:
            title = f"逆解析（{_inversion_label(info['method'], info.get('mode'))}）"
        return PhaseEvent(done=done, total=total, key="inversion", title=title)
    return None


def mixin_progress(
    ctx: GroupContext,
    *,
    axis: str = "z",
    manual_count: int = 0,
    drop_inversion: bool = False,
) -> Callable[..., None]:
    """ライブラリの ``progress`` 通知を ``ctx.report_event`` へ送る callback を作る (plan53 D-23)。

    ``ctx.report_event`` が None なら何もしない callback を返す。callback の
    中の例外は ``logger.exception`` に出すだけで、解析を止めない。
    ``axis`` は受け取るだけで使わない (Love 波かどうかは ``drop_inversion``
    で渡る)。
    """
    report = getattr(ctx, "report_event", None)
    if report is None:
        return lambda phase, done, total, **info: None

    def _progress(phase: str, done: int, total: int, **info: Any) -> None:
        try:
            event = _translate_progress(
                phase,
                int(done),
                int(total),
                info,
                manual_count=manual_count,
                drop_inversion=drop_inversion,
            )
            if event is not None:
                report(event)
        except Exception:  # noqa: BLE001 - ログの失敗で解析を止めない
            logger.exception("実行ログへの進捗通知に失敗しました (phase=%s)", phase)

    return _progress


def _love_progress(ctx: GroupContext) -> Callable[..., None]:
    """``love_vs_inversion_profile`` の通知を、逆解析の段階 (題名 Love 波 PSO) に送る。"""
    report = getattr(ctx, "report_event", None)
    if report is None:
        return lambda phase, done, total, **info: None

    def _progress(phase: str, done: int, total: int, **info: Any) -> None:
        if phase != "inversion":
            return
        try:
            report(
                PhaseEvent(
                    done=int(done),
                    total=int(total),
                    key="inversion",
                    title="逆解析（Love 波 PSO）",
                )
            )
        except Exception:  # noqa: BLE001 - ログの失敗で解析を止めない
            logger.exception("実行ログへの進捗通知に失敗しました (phase=%s)", phase)

    return _progress


class _MixinGroupOp:
    """A Group tool that forwards to one ``GroupProcesser`` method.

    Single-stage by default: the mixins are monolithic, so there is nothing
    honest to decompose them into. ``group.traveltime_tomography`` overrides
    this because the mock (p.55) *does* show its three internal steps and
    manual picking has to target the first of them.
    """

    cost_hint = "heavy"

    def __init__(
        self,
        *,
        op_id: str,
        display_name: str,
        method: str,
        param_schema: type[BaseModel],
        input_ports: dict[str, PortSpec],
        output_type: DataType,
        stages: tuple[StageSpec, ...] | None = None,
        log_phases: tuple[PhaseSpec, ...] = (),
    ) -> None:
        self.op_id = op_id
        self.display_name = display_name
        self.method = method
        self.param_schema = param_schema
        self.input_ports = input_ports
        self.output_type = output_type
        self.stages = stages or (
            StageSpec(id="run", op_id=method, display_name=display_name),
        )
        self._log_phases = tuple(log_phases)

    def log_phases(self) -> tuple[PhaseSpec, ...]:
        """実行ログの段階の宣言 (plan53 D-22)。空なら stage ごとの既定の段階になる。"""
        return self._log_phases

    def build_processor(self, ctx: GroupContext) -> Any:
        """``GroupProcesser`` over this group's chain-output shots.

        Built from the *chain outputs*, not the raw refs
        (specs/ui/sensor_geometry_schema.md §4: ジオメトリはチェーン途中で
        変わる)。``GroupProcesser.__init__`` re-checks fs consistency and
        raises on a mismatch; the controller has already ruled that out via
        ``check_group_precondition``, so a raise here is a genuine bug and
        is allowed to surface as a failed stage.
        """
        from src.processor.group_processor import GroupProcesser

        return GroupProcesser([shot.data for shot in ctx.shots], name=self.op_id)

    def run_stage(
        self,
        stage_id: str,
        params: BaseModel,
        stage_params: dict[str, Any],
        upstream: Any,
        ctx: GroupContext,
    ) -> Any:
        processor = self.build_processor(ctx)
        method = getattr(processor, self.method)
        kwargs = self.call_kwargs(params, ctx)
        if self.method == "cmp_cc" and ctx.report_event is not None:
            # progress は call_kwargs に入れない (既存テストが戻り値を比べる)。
            # 聞き手がいないときは従来どおり渡さない。
            kwargs["progress"] = mixin_progress(ctx)
        return method(**kwargs)

    def call_kwargs(self, params: BaseModel, ctx: GroupContext) -> dict[str, Any]:
        return {"axis": getattr(params, "axis", "z"), "show": False}

    # -- プレビューの表示文字列 (prompt22 確認事項(4)) --------------------
    def gather_label(self, stage_id: str) -> str | None:
        """その stage の gather プレビューで、送っている量を何と呼ぶか。

        ``None`` = ``app/gather_frames.py`` の既定 (``"CMP target"``)。
        ここが op 側にあるのは、``GatherPreviewWindow`` を CMP 専用に
        しないための prompt18 の約束による —— 窓は ``GatherSeries.label``
        を読むだけで、「CMP-CC なら」という分岐を持たない。

        ``adapters`` から ``app`` は import しない (依存方向
        ``ui → app → core → adapters``) ので、既定値そのものは持たず
        ``None`` を返す。埋めるのは ``ui/group_controller.py``。
        """
        return None


@dataclass(frozen=True)
class CmpGatherResult:
    """``group.cmp_gathering`` の結果。**この 7 属性が契約である。**

    ``src/mixins/group/cmp_gathering.py::cmp_gathering()`` は ``return`` 文を
    持たない —— 結果は処理器のインスタンス属性に載る —— ので、
    ``_MixinGroupOp.run_stage()`` をそのまま使うと ``AnalysisRun.value`` は
    ``None`` のままになる (prompt18 仕様の確認事項(1) の実測)。mixin 側は
    既存の呼び出し元が ``None`` 前提で動いている可能性があるため変更せず、
    :class:`CmpGatheringOp` がメソッド呼び出しの**後に**属性を回収して
    この型に詰める。

    ``app/`` はこの型を import しない (依存方向は ``ui → app → core →
    adapters``)。``app/gather_frames.py::build_gather_series`` は
    **duck typing** で下の 7 属性だけを読む —— つまりここに挙げた

        ``targets`` / ``cmp`` / ``offsets`` / ``fs`` / ``interval`` /
        ``axis`` / ``analysis_name``

    が ``adapters`` と ``app`` の唯一の契約であり、名前を変えれば
    プレビューは黙って「非対応」に落ちる。属性を増やすのは自由だが、
    **この 7 つは名前も意味も変えないこと**。
    """

    targets: np.ndarray
    """(n_targets,) CMP ターゲット位置 [m]。**昇順・一意**を保証する。"""

    cmp: dict[float, np.ndarray]
    """target -> (n_traces, n_samples) の重合波形。"""

    offsets: dict[float, np.ndarray]
    """target -> (n_traces,) のハーフオフセット [m]。"""

    fs: float
    interval: float
    axis: str
    analysis_name: str


def collect_cmp_gather(processor: Any) -> CmpGatherResult:
    """``cmp_gathering()`` を呼んだ後の処理器から結果を回収する。

    numpy 配列はコピーしない (81 target 分の重合波形はキャッシュにも載る)。
    dict だけは浅くコピーして、処理器を再利用しても結果が書き換わらない
    ようにする。``targets`` の昇順・一意はここで確定させる —— mixin 側の
    ``merge_close_targets`` が返す順序に ``app/`` を依存させない。
    """
    missing = [
        name
        for name in ("targets", "cmp", "offsets", "fs", "interval", "axis")
        if not hasattr(processor, name)
    ]
    if missing:
        raise AttributeError(
            "cmp_gathering の結果を回収できません "
            f"({type(processor).__name__} に {', '.join(missing)} がありません)"
        )
    return CmpGatherResult(
        targets=np.unique(np.asarray(processor.targets, dtype=float)),
        cmp=dict(processor.cmp),
        offsets=dict(processor.offsets),
        fs=float(processor.fs),
        interval=float(processor.interval),
        axis=str(processor.axis),
        analysis_name=str(getattr(processor, "analysis_name", "")),
    )


@dataclass(frozen=True)
class CmpCcResult:
    """``group.rayleigh_inversion`` の ``cmp_cc`` stage の結果 (v5 p.4)。

    **prompt18 の 7 属性 (``targets`` / ``cmp`` / ``offsets`` / ``fs`` /
    ``interval`` / ``axis`` / ``analysis_name``) が契約である。** 名前を
    変えると ``app/gather_frames.py::build_gather_series`` が黙って
    ``None`` を返し、p.4 のポップアップが「プレビュー非対応」に落ちる。
    ``CmpGatherResult`` と**同じ名前で同じ意味**にしてあるので、
    ``GatherPreviewWindow`` は 1 行も足さずにこの結果を開ける —— それが
    p.4 の「トレースの表示は、cmp 重合時の波形表示の形式を踏襲する」の
    実装そのものである。

    中身の出どころは ``src/mixins/group/cmp_cc.py`` の ``cmp_cc_*``
    名前空間 (``cmp_cc_targets`` / ``cmp_cc_gathers`` / ``cmp_cc_offsets``
    / ``fs`` / ``cmp_cc_interval`` / ``cmp_cc_meta["axis"]``)。

    .. warning::
       ``offsets`` は **フルオフセット** [m] である。``CmpGatherResult``
       の同名属性は震源-受振器 midpoint からの**ハーフオフセット**で、
       CMP-CC は受振器ペアの相互相関なので仮想震源から仮想受振器までの
       距離がそのまま入る。軸ラベルはどちらも「オフセット [m]」でよいが、
       ``interval`` を含めて**値の意味が違う**。

    ``src/mixins/group/cmp_cc.py`` にも同名の ``CmpCcResult`` があるが、
    別物である —— あちらは mixin の戻り値 (``gathers`` / ``fold`` /
    ``meta``) で、こちらは prompt18 の 7 属性に**綴りを合わせた** UI 側の
    契約。``adapters`` が両者を橋渡しする。
    """

    # -- prompt18 の契約 (名前も意味も変えないこと) --------------------
    targets: np.ndarray
    """(n_targets,) CMP-CC の midpoint [m]。**昇順・一意**を保証する。"""

    cmp: dict[float, np.ndarray]
    """target -> (n_traces, n_lag) のスタック済み CC トレース。

    ``lag_side="causal"`` (``cmp_cc.py:288-301``) なので**ラグは非負のみ**
    ——``GatherSeries`` が使う ``t_sec = arange(n_lag) / fs`` が CMP 重合と
    同じ意味になる。
    """

    offsets: dict[float, np.ndarray]
    """target -> (n_traces,) の**フルオフセット** [m] (上の warning を参照)。"""

    fs: float
    interval: float
    """``cmp_cc_interval`` —— pseudo gather のオフセット間隔の中央値 [m]。"""

    axis: str
    analysis_name: str

    # -- CC 固有 (契約の外。読み手が増えても 7 属性は動かさない) --------
    fold: dict[float, np.ndarray]
    """target -> (n_traces,) 各 CC トレースが何ペアの重合か。"""

    meta: dict
    """``cmp_cc()`` に効いたパラメータ一式 (``cmp_cc_meta``)。"""

    qc: dict
    """target -> 無効トレース除外の記録 (``cmp_cc_qc``)。

    書き込むのは ``dispersion_curve(gather="cc")`` = **stage 2** なので、
    stage 1 の時点では空である。空のまま持つのは、prompt23 が「stage 1 の
    結果だけ見て何本落ちたか言えない」ことを型の上で示すため。
    """


_CMP_CC_ATTRS = (
    "cmp_cc_gathers",
    "cmp_cc_offsets",
    "cmp_cc_targets",
    "cmp_cc_fold",
    "cmp_cc_interval",
    "cmp_cc_meta",
)
"""``_resolve_targets()`` を黙らせるのに要る 6 つ (確認事項(1))。

``cmp_cc_qc`` は入らない —— 書くのは stage 2 側 (``dispersion.py:411`` が
``getattr(self, "cmp_cc_qc", None) is None`` で自分で初期化する)。
"""


def _cc_axis(processor: Any, fallback: str = "") -> str:
    """CC gather の入力チャネル。

    実測 (prompt22 確認事項(3)): ``cmp_cc()`` は ``self.axis`` を**立てない**
    —— 立てるのは ``cmp_gathering()`` のほうだった。したがって順に
    ``processor.axis`` → ``cmp_cc_meta["axis"]`` → 呼び手が渡した
    params の ``axis`` を見る。
    """
    axis = str(getattr(processor, "axis", "") or "")
    if axis:
        return axis
    meta = getattr(processor, "cmp_cc_meta", None)
    if isinstance(meta, dict):
        axis = str(meta.get("axis", "") or "")
        if axis:
            return axis
    return str(fallback or "")


def _cc_analysis_name(processor: Any, axis: str) -> str:
    """``filter(hp)_CMP-CC`` —— ``cmp_gathering`` の綴りに CC 版を合わせる。

    ``cmp_gathering()`` は ``self.analysis_name = <analysis>_CMP`` を立てる
    (``cmp_gathering.py:156-157``) が、``cmp_cc()`` は何も立てない (実測)。
    ここで組み立てる —— ``app/waveform_frame.py:139`` が単ショットで
    ``analysis_{axis}`` を読むのと同じ規則で 1 本目から取る。
    """
    datalist = list(getattr(processor, "datalist", None) or [])
    if not datalist:
        return "CMP-CC"
    base = str(getattr(datalist[0], f"analysis_{axis}", "") or "")
    return f"{base}_CMP-CC" if base else "CMP-CC"


def collect_cmp_cc(processor: Any, *, axis: str = "") -> CmpCcResult:
    """``cmp_cc()`` を呼んだ後の処理器から結果を回収する。

    ``collect_cmp_gather()`` と同型: numpy 配列はコピーせず (37 target ×
    (12, 16384) の float32 はキャッシュにも載る)、dict だけ浅くコピーして
    処理器を再利用しても結果が書き換わらないようにする。``targets`` の
    昇順・一意はここで確定させる —— ``app/`` を mixin 側の並び順に
    依存させない。

    ``axis`` は ``processor`` から読めなかったときのフォールバック
    (呼び手の ``params.axis``)。
    """
    missing = [
        name
        for name in ("cmp_cc_gathers", "cmp_cc_offsets", "cmp_cc_targets", "fs")
        if not hasattr(processor, name)
    ]
    if missing:
        raise AttributeError(
            "cmp_cc の結果を回収できません "
            f"({type(processor).__name__} に {', '.join(missing)} がありません)"
        )
    resolved_axis = _cc_axis(processor, axis)
    return CmpCcResult(
        targets=np.unique(np.asarray(processor.cmp_cc_targets, dtype=float)),
        cmp=dict(processor.cmp_cc_gathers),
        offsets=dict(processor.cmp_cc_offsets),
        fs=float(processor.fs),
        interval=float(getattr(processor, "cmp_cc_interval", 0.0) or 0.0),
        axis=resolved_axis,
        analysis_name=_cc_analysis_name(processor, resolved_axis),
        fold=dict(getattr(processor, "cmp_cc_fold", None) or {}),
        meta=dict(getattr(processor, "cmp_cc_meta", None) or {}),
        qc=dict(getattr(processor, "cmp_cc_qc", None) or {}),
    )


def apply_cmp_cc(processor: Any, result: CmpCcResult) -> None:
    """stage 1 の結果を stage 2 の処理器に書き戻す (確認事項(1))。

    ``_MixinGroupOp.build_processor()`` は stage ごとに**新しい処理器**を
    作る (ステートを持ち回ると、キャッシュから復元したときと計算した
    ときで挙動が変わる)。そこで注入するのは「stage 1 が返した値」だけに
    する —— キャッシュ由来でも計算由来でも同じものが入る。

    効く根拠 (実測): ``rayleigh_inversion._resolve_targets()`` は
    ``getattr(self, "cmp_cc_targets", None)`` が空でなければ ``cmp_cc()``
    を**呼ばない** (``rayleigh_inversion.py:946``)。未注入では 1 回呼ばれて
    ``"CMP-CC gathers are not built yet"`` の警告が出るが、注入後は
    呼び出し 0 回・警告なしになる。つまり stage 2 はピッキングと逆解析
    だけを行う。

    **配列はコピーしない** —— gather は 1 target あたり数百 kB あり、
    ここは「同じものを指させる」のが目的である。``src/mixins/`` の
    ファイルには一切触らず、処理器のインスタンス属性を立てるだけ。
    """
    processor.cmp_cc_gathers = result.cmp
    processor.cmp_cc_offsets = result.offsets
    processor.cmp_cc_targets = result.targets
    processor.cmp_cc_fold = result.fold
    processor.cmp_cc_interval = result.interval
    processor.cmp_cc_meta = result.meta


@dataclass(frozen=True)
class SurfaceWaveRunResult:
    """``group.surface_wave_inversion`` の結果。**既存 12 属性が契約である。**

    ``CmpGatherResult`` と同じ立場のもので、v5 の後続プロンプト全部が
    ここから読む:

    * prompt21 は ``section`` を二次元断面プレビューに出す
      (``section is None`` は「プレビュー非対応」= 単一 target / LCI);
    * prompt23 は ``res_maps`` / ``f_meshes`` / ``c_meshes`` / ``picks``
      を分散イメージのピッキング編集に使う。

    ``app/`` はこの型を import しない (依存方向は ``ui → app → core →
    adapters``) —— **duck typing で属性名だけを読む**。したがって
    ここに挙げた名前は意味ごと固定であり、変えればプレビューは黙って
    「非対応」に落ちる。属性を増やすのは自由。

    ``cmp_x`` / ``picks`` / ``qc`` / ``res_maps`` / ``f_meshes`` /
    ``c_meshes`` は **すべて長さ K の並列配列**で、同じ添字が同じ CMP を
    指す。この不変条件は :func:`collect_rayleigh_result` が保証する
    (揃わなければ短いほうに切り詰めて警告する) —— 断面は出ているのに
    プレビューだけ開かない、という状態を作らないため。
    """

    section: Any
    """``Pseudo2DVsSection`` | ``None``。二次元 Vs 断面 (prompt21 の入力)。"""

    cmp_x: np.ndarray
    """(K,) CMP 位置 [m]、mixin が返す順 (= 昇順)。"""

    picks: list[Any]
    """(K,) ``PickedDispersionCurve``。``cmp_x`` と並列。"""

    qc: list[Any]
    """(K,) ``DispersionPickQCResult``。``cmp_x`` と並列。"""

    res_maps: list[Any]
    """(K,) 分散エネルギー像 (n_f, n_c)。prompt23 の背景画像。"""

    f_meshes: list[Any]
    """(K,) 周波数グリッド [Hz]。``res_maps`` と同じ形。"""

    c_meshes: list[Any]
    """(K,) 位相速度グリッド [m/s]。``res_maps`` と同じ形。"""

    method: str
    depth_factor: float
    freq_range: tuple[float, float]
    vel_range: tuple[float, float]
    analysis_name: str
    wave: str = "rayleigh"
    """``"rayleigh"`` | ``"love"``。plan40 で `axis` から分岐した波の種類。"""

    vs_ratio: float = 0.92
    """1D プレビュー写像 ``Vs = c / vs_ratio``。Rayleigh=0.92、Love=1.0 (plan40 §13 U2)。"""

    wavelength_section: Any = None
    """I-A (波長–深度変換断面)。推奨手順で逆解析の断面と併記する。無ければ ``None``。"""

    picking_diagnosis: Any = None
    """ピッキングの診断情報 (型、該当 CMP、``message_ja`` など)。無ければ ``None``。"""

    rms_summary: Any = None
    """残差 RMS の要約 ``{"cmp_x", "rms", "median", "max"}`` [m/s]。無ければ ``None``。"""

    theory_curves: Any = None
    """(K,) 逆解析モデルの理論分散曲線。``cmp_x`` と並列で、各要素は
    ``{"f", "c", "converged"}`` か ``None``。1 本も無ければ全体が ``None``
    (:func:`_theory_curves`)。"""


RayleighRunResult = SurfaceWaveRunResult

_PARALLEL_FIELDS = ("cmp_x", "picks", "qc", "res_maps", "f_meshes", "c_meshes")


def collect_surface_wave_result(
    intermediate: dict[str, Any],
    *,
    params: SurfaceWaveInversionParams,
    processor: Any = None,
    wave: str = "rayleigh",
    vs_ratio: float = 0.92,
) -> SurfaceWaveRunResult:
    """``rayleigh_inversion(return_intermediate=True)`` の dict を型に詰める。

    切り詰めは例外にしない: 断面 (``section``) はすでに出ているのに
    並列配列が 1 本だけ短い、という状態で解析全体を失敗させると、
    「読める結果があるのに何も表示されない」になる。短いほうに揃えた
    うえで ``RuntimeWarning`` を出し、揃った分だけプレビューに渡す。
    """
    if not isinstance(intermediate, dict):
        raise TypeError(
            "rayleigh_inversion の結果を回収できません "
            f"(return_intermediate=True の dict を期待しましたが {type(intermediate).__name__} でした)"
        )

    lanes = {name: list(intermediate.get(name) or []) for name in _PARALLEL_FIELDS}
    lengths = {name: len(values) for name, values in lanes.items()}
    if len(set(lengths.values())) > 1:
        k = min(lengths.values())
        warnings.warn(
            "rayleigh_inversion の中間結果で並列配列の長さが揃っていません ("
            + ", ".join(f"{name}={length}" for name, length in lengths.items())
            + f")。短いほう ({k}) に切り詰めます。",
            RuntimeWarning,
            stacklevel=2,
        )
        lanes = {name: values[:k] for name, values in lanes.items()}

    cmp_x = np.asarray(lanes["cmp_x"], dtype=float)
    return SurfaceWaveRunResult(
        section=intermediate.get("section"),
        cmp_x=cmp_x,
        picks=lanes["picks"],
        qc=lanes["qc"],
        res_maps=lanes["res_maps"],
        f_meshes=lanes["f_meshes"],
        c_meshes=lanes["c_meshes"],
        method=str(params.method),
        depth_factor=float(params.depth_factor),
        freq_range=(float(params.freq_min), float(params.freq_max)),
        vel_range=(float(params.vel_min), float(params.vel_max)),
        analysis_name=str(
            getattr(processor, "analysis_name", "")
            or getattr(processor, "name", "")
            or ""
        ),
        wave=wave,
        vs_ratio=vs_ratio,
        wavelength_section=intermediate.get("wavelength_section"),
        picking_diagnosis=intermediate.get("picking_diagnosis"),
        rms_summary=intermediate.get("rms_summary"),
        theory_curves=_theory_curves(intermediate, cmp_x, lanes["picks"]),
    )


collect_rayleigh_result = collect_surface_wave_result


def _per_cmp_results(
    intermediate: dict[str, Any],
) -> tuple[np.ndarray, list[Any]] | None:
    """逆解析結果を ``(CMP 位置, CMP ごとの結果)`` に開く。**duck typing のみ**。

    ``result`` (Love と手動ピック後の組み直しでは差し替え済み) を優先し、
    無ければ ``section`` を見る。型ごとの開き方は mixin の
    ``_run_with_dispersion_fit_plot`` と同じ:

    * ``Pseudo2DVsSection`` : ``cmpx`` / ``percmpresults``;
    * ``LCIProfileResult``  : ``per_cmp_results`` を ``intermediate["cmp_x"]`` 順で;
    * ``RayleighInversionResult`` : 単一 CMP (``cmp_x[0]``)。
    """
    result = intermediate.get("result")
    if result is None:
        result = intermediate.get("section")
    if result is None:
        return None
    if hasattr(result, "percmpresults") and hasattr(result, "cmpx"):
        return np.asarray(result.cmpx, dtype=float).ravel(), list(result.percmpresults)
    raw_x = np.asarray(intermediate.get("cmp_x") or [], dtype=float).ravel()
    if hasattr(result, "per_cmp_results"):
        results = list(result.per_cmp_results)
        n = min(raw_x.size, len(results))
        return raw_x[:n], results[:n]
    if hasattr(result, "predicted_c") and raw_x.size:
        return raw_x[:1], [result]
    return None


def _theory_curves(
    intermediate: dict[str, Any], cmp_x: np.ndarray, picks: list[Any]
) -> list[Any] | None:
    """``cmp_x`` と並列の理論分散曲線 ``{"f", "c", "converged"}``。

    ``predicted_c`` はピック済み曲線の周波数点で計算された値なので、
    ``f`` は同じ CMP のピックから取る (mixin の ``_run_with_dispersion_fit_plot``
    と同じ対応)。``method="wavelength"`` の合成結果 (``metadata["synthetic"]``)
    は ``predicted_c`` が観測曲線そのものなので理論曲線にしない ——「完璧に
    合っている」という誤読を招く。収束しなかった CMP も描く: 断面は
    best-rms のモデルで描かれており、そのモデルの曲線である。
    """
    opened = _per_cmp_results(intermediate)
    if opened is None:
        return None
    result_x, results = opened
    if result_x.size == 0:
        return None
    curves: list[Any] = []
    for x, pick in zip(cmp_x, picks):
        nearest = int(np.argmin(np.abs(result_x - float(x))))
        if not np.isclose(result_x[nearest], float(x), rtol=1e-9, atol=1e-6):
            curves.append(None)
            continue
        curves.append(_theory_curve(results[nearest], pick))
    return curves if any(curve is not None for curve in curves) else None


def _theory_curve(result: Any, pick: Any) -> dict[str, Any] | None:
    if result is None or pick is None:
        return None
    metadata = getattr(result, "metadata", None)
    if isinstance(metadata, dict) and metadata.get("synthetic"):
        return None
    predicted = getattr(result, "predicted_c", None)
    f = getattr(pick, "f", None)
    if predicted is None or f is None:
        return None
    c = np.asarray(predicted, dtype=float).ravel()
    f = np.asarray(f, dtype=float).ravel()
    if c.size == 0 or c.shape != f.shape:
        return None
    ok = np.isfinite(f) & np.isfinite(c)
    if not np.any(ok):
        return None
    return {
        "f": f[ok],
        "c": c[ok],
        "converged": bool(getattr(result, "converged", False)),
    }


_DEPTH_RANGE_MARK = "does not overlap the depth range"
_DATA_SPAN = re.compile(r"\[([^\[\]]+)\]\s*m\s*$")


def _translate_depth_range_error(error: Exception, max_depth: float) -> Exception:
    """``WavelengthDepthSectionBuilder.build()`` の非交差 ValueError を和訳する。

    ``src/inversion/rayleigh/section_wavelength.py:236`` は英語で
    「does not overlap the depth range supported by the data [a, b] m」と
    投げる。``GroupExecutor.run()`` はこれをそのまま ``run.error`` に
    詰めて失敗表示に出すので、ユーザに見える文にしておく。
    元の例外は ``raise ... from error`` で残す。

    それ以外の ``ValueError`` はそのまま返す —— 和訳できないものを
    無理に言い換えると、原因が消える。
    """
    text = str(error)
    if _DEPTH_RANGE_MARK not in text:
        return error
    match = _DATA_SPAN.search(text)
    span = f"[{match.group(1)}] m" if match else "データが支持する深度範囲"
    return ValueError(
        f"解析最大深度 {max_depth:g} m はデータが支持する深度範囲 {span} と"
        "重なりません。より深い値を指定してください。"
    )


def _nearest_target_index(cmp_x: np.ndarray, value: float) -> int:
    """昇順 ``cmp_x`` 上で ``value`` [m] に最も近い target の index。

    ``app/gather_frames.py`` の ``index_of_nearest`` と同じ二分探索の
    左右比較 —— 間隔が不均一な CMP 並びでも割り算ではなくこちらが正しい。
    """
    position = int(np.searchsorted(cmp_x, float(value)))
    if position <= 0:
        return 0
    if position >= cmp_x.size:
        return int(cmp_x.size) - 1
    left, right = cmp_x[position - 1], cmp_x[position]
    return position - 1 if (value - left) <= (right - value) else position


def _mixin_default_n_layers() -> int:
    """``rayleigh_inversion()`` の ``n_layers`` 既定値。

    ``call_kwargs()`` は ``method="wavelength"`` では ``n_layers`` を
    **渡さない** (mixin で無視される引数を実引数に出さない方針) ので、
    断面グリッドのセル数には mixin のシグネチャ既定が効いている。
    手動ピック後の断面組み直しを元の走行と同じグリッドで行うには、
    その既定をこちらも使う必要がある。読めなければ現行値の 10 に落ちる。
    """
    try:
        import inspect

        from src.mixins.group.rayleigh_inversion import RayleighInversion

        return int(
            inspect.signature(RayleighInversion.rayleigh_inversion)
            .parameters["n_layers"]
            .default
        )
    except Exception:  # pragma: no cover - 防御的フォールバック
        return 10


class SurfaceWaveInversionOp(_MixinGroupOp):
    """``group.surface_wave_inversion`` (``UImodify_v5.pdf`` p.1、plan40)。

    plan40 で ``Rayleigh Wave Inversion`` と ``Love Wave Inversion`` を
    1 本に統合したもの。``params.axis`` (``z``=Rayleigh / ``y``=Love) で
    逆解析だけを分岐させる。入口から CMP-CC スタック → 分散曲線ピッキング
    までは両者で完全に同じ経路を通る (plan40 §5.2)。``axis='y'`` の逆解析
    本体は本タスク (T1) の範囲外で :meth:`_dispersion_picking` が
    ``NotImplementedError`` で明示的に止める (T2 = prompt40_2 が実装する)。

    ``_MixinGroupOp`` を素で使っていた頃の実測 (prompt20 確認事項(1)):
    ``call_kwargs()`` が ``{"axis", "show"}`` しか返さないため、
    ``n_layers`` も ``max_depth`` も ``rayleigh_inversion()`` に**渡って
    いなかった**。``CmpGatheringOp`` と同じやり方でここを override する
    ——``src/mixins/`` は変更しない。

    宣言で変えたのは 2 点:

    ``input_ports``
        ``dispersion: dispersion_curve`` → ``gather: shot_gather``
        (確認事項(4)、ユーザ確認済み)。``rayleigh_inversion()`` は
        ``cmp_mode="cmp_cc"`` で CMP-CC の作成から分散ピッキングまで
        自分でやるので、必要な入力は**グループの生波形**である。
        旧宣言では ``ui/group_controller.py`` が ``shot_gather`` の
        ポートしか結線しないため、グループに置いた瞬間に必ず
        「入力ポート「dispersion」に接続がありません」の caution が出ていた。
    ``method`` の既定
        ライブラリ既定は ``"haskell"`` だが、UI は PDF どおり
        ``"wavelength"`` (確認事項(2)、ユーザ確認済み)。``call_kwargs()``
        は ``method`` を**常に明示的に渡す**ので、この食い違いが
        黙って効くことはない。

    ``output_type`` は ``"ground_model"`` のまま —— 返るのは
    ``Pseudo2DVsSection`` = 速度モデルで、下流 NMO の ``velocity``
    ポートが受けられる型である。

    **prompt22 (v5 p.3-4) で 2 stage に割った。** ``rayleigh_inversion()``
    は CMP-CC の作成から断面まで一気通貫だが、p.3 は解析ブロックを展開した
    ときに ``CMP-CC`` と ``Dispersion Picking`` の 2 カテゴリーを見せろと
    言っている。割り方は「stage 1 が作った CMP-CC を stage 2 に書き戻し、
    二度計算させない」(:func:`apply_cmp_cc`):

    ``cmp_cc``
        ``cmp_cc(axis=..., show=False)`` を呼び、``cmp_cc_*`` を
        :class:`CmpCcResult` に回収する。渡す引数が ``axis`` と ``show``
        だけなのは、PDF が CMP-CC のパラメータを 1 つも表に出していない
        ため —— 残りは mixin の既定に任せる。
    ``dispersion_picking``
        新しい処理器に stage 1 の結果を注入してから
        ``rayleigh_inversion(cmp_mode="cmp_cc")`` を呼ぶ。返るのは
        従来どおり :class:`RayleighRunResult` で、prompt21 の断面も
        prompt23 の分散イメージもここから読む。

    見た目のためだけの分割ではない: :meth:`stage_param_scope` が
    ``cmp_cc`` の fingerprint を ``axis`` だけに絞るので、``max_depth`` を
    変えて再実行しても **CMP-CC は cache hit のまま** ``dispersion_picking``
    だけが走る。

    どちらの stage も ``accepts_manual_picks`` は ``False`` のまま
    (確認事項(6))。``StageSpec.accepts_manual_picks`` は「初動ピッキングの
    ``PickDialog`` が書き込む stage」の意味で使われており、ここで立てると
    ``set manual picking and run analysis`` ボタンが生えて、押すと f-c 平面
    とは無関係な波形の初動ピック窓が開く。分散ピックの受け口は prompt23 が
    別の仕組みとして作る。

    **prompt23a で ``dispersion_picking`` に手動ピックの反映を足した。**
    編集窓 (prompt23b) が書き込んだ override を
    ``ctx.stage_overrides["dispersion_picking"]`` から読み、自動ピックの
    うち該当 target の曲線だけを差し替えてから断面を組み直す
    (:meth:`_apply_manual_picks`)。override のキーは **グループの**
    ``lane_id`` (``ctx.group_lane_id``) —— 分散ピックはショット lane
    ではなく target 単位なので、patch の内側に ``{target: {"f", "c"}}``
    を持たせ、外側のキーでは 1 グループの編集をまとめて入れ替えられる
    ようにする暫定措置である (案A、prompt23a 確認事項(2)、
    ユーザ確認済み)。
    """

    CMP_CC_STAGE = "cmp_cc"
    DISPERSION_PICKING_STAGE = "dispersion_picking"

    def __init__(self) -> None:
        super().__init__(
            op_id="group.surface_wave_inversion",
            display_name="Surface Wave Inversion",
            method="rayleigh_inversion",
            param_schema=SurfaceWaveInversionParams,
            input_ports={
                "gather": _port(
                    "gather", ("shot_gather",), geometry=True, fallback=UNIFORM_GEOMETRY
                )
            },
            output_type="ground_model",
            stages=(
                # 綴りは PDF (v5 p.3) のまま —— Stage 行にそのまま出る文字列。
                StageSpec(
                    id=self.CMP_CC_STAGE,
                    op_id="rayleigh.cmp_cc",
                    display_name="CMP-CC",
                ),
                StageSpec(
                    id=self.DISPERSION_PICKING_STAGE,
                    op_id="rayleigh.dispersion_picking",
                    display_name="Dispersion Picking",
                ),
            ),
            log_phases=(
                PhaseSpec("cmp_cc", "CMP-CC 重合", self.CMP_CC_STAGE, "CMP-CC 重合"),
                PhaseSpec(
                    "picking",
                    "分散曲線ピッキング",
                    self.DISPERSION_PICKING_STAGE,
                    "ピッキング",
                ),
                PhaseSpec(
                    "inversion", "逆解析", self.DISPERSION_PICKING_STAGE, "逆解析"
                ),
            ),
        )

    # -- 差分再計算の単位 (確認事項(1)) ---------------------------------
    _CMP_CC_PARAMS = ("axis",)
    """``cmp_cc()`` に渡す実引数は ``axis`` と ``show`` だけ。

    ``show`` はパラメータではないので、fingerprint に入るのは ``axis``
    ひとつ。ここを絞ることが「``max_depth`` を変えても CMP-CC は
    cache hit」の実体である。
    """

    def stage_param_scope(self, stage_id: str) -> tuple[str, ...] | None:
        """``GroupExecutor`` が stage ごとに畳み込むパラメータ名。

        ``None`` = 全部 (既定)。``cmp_cc`` だけを絞る —— 逆に
        ``dispersion_picking`` は ``axis`` を含む全パラメータを読むので
        絞らない。
        """
        if stage_id == self.CMP_CC_STAGE:
            return self._CMP_CC_PARAMS
        return None

    def gather_label(self, stage_id: str) -> str | None:
        """``CMP-cc target = 1.1875`` (確認事項(4)、ユーザ確認済み)。

        p.4 の図は ``CMP target`` と書いてあるが v4 からの流用と読み、
        p.5 (prompt23) の ``CMP-cc target`` に統一する。理由は
        ``group.cmp_gathering`` のポップアップ (prompt18) と**同じタイトルに
        なってはいけない**こと —— 中身は CMP 重合ではなく CMP-CC の
        pseudo gather で、``offsets`` はハーフではなくフルオフセットである。
        """
        if stage_id == self.CMP_CC_STAGE:
            return "CMP-cc target"
        return None

    def call_kwargs(self, params: BaseModel, ctx: GroupContext) -> dict[str, Any]:
        """フォームの値を ``rayleigh_inversion()`` の実引数へ写す。

        ``max_depth`` は ``target_depth`` と ``depth_range`` の**両方**に
        落ちる (確認事項(3)): 前者は初期モデルの最深部
        (``method="haskell"`` で効く)、後者は断面グリッドの生成範囲
        (両方で効く)。どちらも「解析する最大深度」という 1 つの意味の
        別の側面であり、食い違わせる理由が無い。

        ``method="wavelength"`` のときは ``forward`` / ``engine`` /
        ``n_layers`` を**渡さない**。mixin 側で無視される引数なので
        結果は同じだが、渡さないほうが「効いていない引数」が実引数に
        現れず、ログとキャッシュキーが読める。
        """
        kwargs: dict[str, Any] = {
            "axis": params.axis,
            "show": False,
            "freq_range": (float(params.freq_min), float(params.freq_max)),
            "vel_range": (float(params.vel_min), float(params.vel_max)),
            "df": float(params.df),
            "dc": float(params.dc),
            "depth_factor": float(params.depth_factor),
            "method": params.method,
            "target_depth": float(params.max_depth),
            "depth_range": np.array([0.0, float(params.max_depth)], dtype=float),
            "cmp_mode": params.cmp_mode,
            "picking_mode": params.picking_mode,
            # prompt21 / prompt23 が要る材料は中間結果にしか無い。
            "return_intermediate": True,
        }
        if params.basement_vs is not None:
            kwargs["basement_vs"] = float(params.basement_vs)
        if params.method == "recommended":
            # 推奨手順は mixin の haskell 経路 + mode="auto" (判定に応じた I-C)。
            kwargs["method"] = "haskell"
            kwargs["mode"] = "auto"
            kwargs["forward"] = "thomson_haskell"
            kwargs["n_layers"] = int(params.n_layers)
            # この 3 つは減衰 LCI と組で確かめた設定。独立 1D には渡さない
            # (鉛直の平滑化が無く、除去するとかえって Vs の誤差が増える)。
            kwargs["init_vs_rule"] = params.init_vs_rule
            kwargs["vp_rule"] = params.vp_rule
            kwargs["trim_picks"] = bool(params.trim_picks)
            if params._boundary_depths():
                kwargs["layer_boundaries"] = params._boundary_depths()
        elif params.method == "haskell":
            kwargs["forward"] = params.forward
            kwargs["engine"] = params.engine
            kwargs["n_layers"] = int(params.n_layers)
            # mixin の既定が "auto" になったので、独立 1D の意味を保つ。
            kwargs["mode"] = "independent"
        if params._uses_pavement():
            kwargs["pavement_thickness"] = float(params.pavement_thickness)
            kwargs["pavement_vs"] = float(params.pavement_vs)
        if str(params.axis) == "y":
            # Love 分岐: mixin にはピッキングまでを走らせ、断面は捨てる (plan40 §5.2)。
            kwargs["method"] = "wavelength"
            kwargs.pop("init_vs_rule", None)
            kwargs.pop("vp_rule", None)
            kwargs.pop("trim_picks", None)
            kwargs.pop("layer_boundaries", None)
            kwargs.pop("forward", None)
            kwargs.pop("engine", None)
            kwargs.pop("n_layers", None)
            kwargs.pop("mode", None)
        return kwargs

    def run_stage(
        self,
        stage_id: str,
        params: BaseModel,
        stage_params: dict[str, Any],
        upstream: Any,
        ctx: GroupContext,
    ) -> Any:
        if stage_id == self.CMP_CC_STAGE:
            return self._cmp_cc(params, ctx)
        if stage_id == self.DISPERSION_PICKING_STAGE:
            return self._dispersion_picking(params, upstream, ctx)
        raise KeyError(f"unknown stage: {stage_id!r}")

    # -- stages ---------------------------------------------------------
    def _cmp_cc(self, params: BaseModel, ctx: GroupContext) -> CmpCcResult:
        """v5 p.4: 「Group 波形から算出された cmp-cc の各トレース」。

        ``show=False`` は交渉の余地がない —— ``cmp_cc()`` の描画は
        matplotlib で、Qt のイベントループの中で開いてはいけない。
        """
        processor = self.build_processor(ctx)
        cc_kwargs: dict[str, Any] = {"axis": params.axis, "show": False}
        if ctx.report_event is not None:
            # 聞き手がいないときは従来どおり progress を渡さない。
            cc_kwargs["progress"] = mixin_progress(ctx)
        processor.cmp_cc(**cc_kwargs)
        return collect_cmp_cc(processor, axis=params.axis)

    def _dispersion_picking(
        self, params: BaseModel, upstream: Any, ctx: GroupContext
    ) -> SurfaceWaveRunResult:
        """stage 1 の CMP-CC を注入してから分散ピッキング + 逆解析。

        ``upstream`` が :class:`CmpCcResult` でないとき (保存された古い
        プロジェクトを開いた、単一 stage 時代の run が残っている、等) は
        **注入せずにそのまま走らせる** —— mixin が自分で ``cmp_cc()`` を
        呼ぶので結果は出る。落とさないほうを選ぶ。

        最後に :meth:`_apply_manual_picks` が ``stage_overrides`` の
        手動ピックを反映する (prompt23a)。override が無ければ
        intermediate はそのまま ``collect_surface_wave_result()`` に渡る。

        ``axis='y'`` (Love) では :meth:`call_kwargs` が ``method="wavelength"``
        を強制するため、CMP-CC → 分散ピッキングまでは ``axis='z'`` と
        **完全に同じ呼び出し**を通る (plan40 §5.2・§4.4)。手動ピック適用後、
        :meth:`_love_section` が ``intermediate["section"]`` を
        ``love_vs_inversion_profile()`` の結果に差し替える —— 逆解析だけを
        分岐させる実体はここである。
        """
        processor = self.build_processor(ctx)
        if isinstance(upstream, CmpCcResult):
            apply_cmp_cc(processor, upstream)
        kwargs = self.call_kwargs(params, ctx)
        picks_override = self._picks_override_for_mixin(params, ctx)
        if picks_override:
            kwargs["picks_override"] = picks_override
        # progress は call_kwargs に入れない (D-22)。ここで別に渡す。
        if ctx.report_event is not None:
            kwargs["progress"] = mixin_progress(
                ctx,
                axis=str(params.axis),
                manual_count=self._manual_pick_count(ctx),
                drop_inversion=(str(params.axis) == "y"),
            )
        try:
            intermediate = getattr(processor, self.method)(**kwargs)
        except ValueError as error:
            translated = _translate_depth_range_error(error, float(params.max_depth))
            if translated is error:
                raise
            raise translated from error
        intermediate = self._apply_manual_picks(intermediate, params, ctx)
        if str(params.axis) == "y":
            intermediate = self._love_section(
                intermediate, params, processor, ctx=ctx
            )
            intermediate = self._love_wavelength_section(intermediate, params)
            return collect_surface_wave_result(
                intermediate,
                params=params,
                processor=processor,
                wave="love",
                vs_ratio=1.0,
            )
        return collect_surface_wave_result(
            intermediate,
            params=params,
            processor=processor,
            wave="rayleigh",
            vs_ratio=0.92,
        )

    def _love_section(
        self,
        intermediate: dict[str, Any],
        params: BaseModel,
        processor: Any,
        ctx: GroupContext | None = None,
    ) -> dict[str, Any]:
        """Rayleigh の波長-深度断面を Love の PSO 断面で差し替える。

        ピック済み曲線 (``intermediate["picks"]``、:meth:`_apply_manual_picks`
        適用後のもの) を ``love_vs_inversion_profile()`` にそのまま渡す。
        CMP-CC → 分散ピッキングの経路は Rayleigh と共有済みで、ここが
        「逆解析だけを分岐させる」実体である。

        ``love_inversion()`` ではなく ``love_vs_inversion_profile()`` を呼ぶ:
        ``love_inversion()`` は ``cmp_gathering`` + ``gather="cmp"`` を通るので
        CMP-CC 経路を共有できず、``res_maps`` / ``f_meshes`` / ``c_meshes`` も
        捨てている (plan40 §4.3)。
        """
        cmp_x = np.asarray(intermediate.get("cmp_x") or [], dtype=float)
        picks = list(intermediate.get("picks") or [])
        if cmp_x.size == 0 or len(picks) != cmp_x.size:
            raise RuntimeError(
                "Love 波逆解析に渡せる分散曲線がありません。"
                "分散ピッキングの QC をすべて通らなかった可能性があります。"
            )
        love_kwargs: dict[str, Any] = {}
        if ctx is not None and ctx.report_event is not None:
            love_kwargs["progress"] = _love_progress(ctx)
        section = processor.love_vs_inversion_profile(
            cmp_x,
            picks,
            n_layers=int(params.love_n_layers),
            higher_mode_max=int(params.love_higher_mode_max),
            sensitivitycutoff=float(params.love_sensitivity_cutoff),
            maxdepthfactor=float(params.depth_factor),
            n_runs=int(params.love_pso_n_runs),
            max_iter=int(params.love_pso_max_iter),
            **love_kwargs,
        )
        edited = dict(intermediate)
        edited["section"] = section
        edited["result"] = section
        return edited

    def _love_wavelength_section(
        self, intermediate: dict[str, Any], params: BaseModel
    ) -> dict[str, Any]:
        """Love の I-A (``vs_ratio=1.0``) と、未検証の注記つき診断情報を足す (D-21、RK-8)。

        mixin の診断情報 dict は書き換えず、複製の ``message_ja`` に注記を足す。
        """
        edited = dict(intermediate)
        cmp_x = np.asarray(intermediate.get("cmp_x") or [], dtype=float)
        picks = list(intermediate.get("picks") or [])
        if cmp_x.size and len(picks) == cmp_x.size:
            edited["wavelength_section"] = self._rebuild_wavelength_section(
                params, cmp_x, picks, vs_ratio=1.0
            )
        diagnosis = intermediate.get("picking_diagnosis")
        if isinstance(diagnosis, dict):
            note = dict(diagnosis)
            note["message_ja"] = f"{diagnosis.get('message_ja', '')}（Love 波では未検証）"
            edited["picking_diagnosis"] = note
        return edited

    @staticmethod
    def _effective_method(params: BaseModel) -> str:
        """実際に mixin に渡る ``method``。

        ``axis='y'`` では :meth:`call_kwargs` が ``"wavelength"`` を強制するので、
        フォームの ``params.method`` を見ると食い違う (plan40 §6 末尾)。
        """
        if str(getattr(params, "axis", "z")) == "y":
            return "wavelength"
        return str(getattr(params, "method", "wavelength"))

    def _picks_override_for_mixin(
        self, params: BaseModel, ctx: GroupContext
    ) -> dict[float, dict[str, Any]] | None:
        """wavelength 以外の method で、検証を通した手動ピックを mixin 用に返す (D-26)。

        読み方と検証は :meth:`_apply_manual_picks` と同じ (2 点以上・f/c 同長)。
        wavelength のときは ``None`` (従来どおり後から差し替える)。
        """
        if self._effective_method(params) == "wavelength":
            return None
        overrides = ctx.stage_overrides.get(self.DISPERSION_PICKING_STAGE, {})
        patch = overrides.get(ctx.group_lane_id)
        if not isinstance(patch, dict):
            return None
        curves = patch.get("picks") or {}
        if not isinstance(curves, dict):
            return None
        valid: dict[float, dict[str, Any]] = {}
        for key, curve in curves.items():
            if not isinstance(curve, dict):
                continue
            f = np.asarray(curve.get("f", []), dtype=float).ravel()
            c = np.asarray(curve.get("c", []), dtype=float).ravel()
            if f.size < 2 or f.shape != c.shape:
                warnings.warn(
                    f"target {key}: 手動ピックは 2 点以上・f/c 同長である"
                    "必要があります。適用をスキップしました。",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            valid[float(key)] = {"f": f.tolist(), "c": c.tolist()}
        return valid or None

    def _manual_pick_count(self, ctx: GroupContext) -> int:
        """検証を通る手動ピックの曲線数 (実行ログの要約用。method によらず数える)。

        検証は :meth:`_picks_override_for_mixin` と同じ (2 点以上・f/c 同長)。
        こちらは数えるだけで、警告は出さない。
        """
        overrides = ctx.stage_overrides.get(self.DISPERSION_PICKING_STAGE, {})
        patch = overrides.get(ctx.group_lane_id)
        if not isinstance(patch, dict):
            return 0
        curves = patch.get("picks") or {}
        if not isinstance(curves, dict):
            return 0
        count = 0
        for curve in curves.values():
            if not isinstance(curve, dict):
                continue
            f = np.asarray(curve.get("f", []), dtype=float).ravel()
            c = np.asarray(curve.get("c", []), dtype=float).ravel()
            if f.size >= 2 and f.shape == c.shape:
                count += 1
        return count

    # -- マニュアルピックの反映 (prompt23a タスク4) -------------------------
    def _apply_manual_picks(
        self, intermediate: dict[str, Any], params: BaseModel, ctx: GroupContext
    ) -> dict[str, Any]:
        """``stage_overrides`` の手動ピックで自動ピックを差し替える。

        読む場所: ``ctx.stage_overrides["dispersion_picking"][ctx.group_lane_id]``
        —— キーは **グループの** ``lane_id`` (案A)。分散ピックはショット
        lane ではなく target 単位なので、patch の内側に target ごとの
        曲線を持つ::

            {"picks": {target: {"f": [...], "c": [...]}}, "source": "manual"}

        target のキーは float のほか、プロジェクト保存で JSON を通った
        あとの文字列も受け取る。``cmp_x`` に完全一致しないキーは
        **最近傍の target** に吸着する (UI は ``DispersionSeries`` の
        ``targets`` から取った値を書くので、実運用では一致する)。

        差し替えは ``picks`` だけでなく **断面にも効く**:
        ``method="wavelength"`` では mixin が内部で呼ぶのと同じ
        ``WavelengthDepthSectionBuilder.build()`` を組み直す
        (:meth:`_rebuild_wavelength_section`)。``recommended`` / ``haskell``
        は再逆解析が要るので、mixin を呼ぶ前に :meth:`_picks_override_for_mixin`
        が ``picks_override`` として渡し (D-26)、ここでは何もしない。
        """
        if self._effective_method(params) != "wavelength":
            # recommended・haskell は picks_override として mixin に渡済み (D-26)。
            return intermediate
        overrides = ctx.stage_overrides.get(self.DISPERSION_PICKING_STAGE, {})
        patch = overrides.get(ctx.group_lane_id)
        if not isinstance(patch, dict):
            return intermediate
        curves = patch.get("picks") or {}
        if not isinstance(curves, dict) or not curves:
            return intermediate

        cmp_x = np.asarray(intermediate.get("cmp_x") or [], dtype=float)
        picks = list(intermediate.get("picks") or [])
        if cmp_x.size == 0 or len(picks) != cmp_x.size:
            return intermediate

        from src.inversion.rayleigh.model import PickedDispersionCurve

        edited = dict(intermediate)
        replaced = 0
        for key, curve in curves.items():
            if not isinstance(curve, dict):
                continue
            f = np.asarray(curve.get("f", []), dtype=float).ravel()
            c = np.asarray(curve.get("c", []), dtype=float).ravel()
            if f.size < 2 or f.shape != c.shape:
                warnings.warn(
                    f"target {key}: 手動ピックは 2 点以上・f/c 同長である"
                    "必要があります。適用をスキップしました。",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            index = _nearest_target_index(cmp_x, float(key))
            # 手動ピックに per-point の c_std は無い (既存 matplotlib GUI の
            # manual path と同じ)。mode は差し替え前の曲線を引き継ぐ。
            mode = int(getattr(picks[index], "mode", 0) or 0)
            picks[index] = PickedDispersionCurve(f=f, c=c, mode=mode)
            replaced += 1
        if replaced == 0:
            return intermediate
        edited["picks"] = picks

        edited["section"] = self._rebuild_wavelength_section(params, cmp_x, picks)
        if edited.get("result") is intermediate.get("section"):
            edited["result"] = edited["section"]
        return edited

    def _rebuild_wavelength_section(
        self,
        params: BaseModel,
        cmp_x: np.ndarray,
        picks: list[Any],
        vs_ratio: float = 0.92,
    ) -> Any:
        """差し替え後のピックで wavelength 断面を組み直す。

        mixin が ``rayleigh_inversion()`` の内部で呼ぶのと**同じ引数**で
        ``WavelengthDepthSectionBuilder.build()`` を呼ぶ。``n_depth``
        だけは ``call_kwargs()`` が wavelength では ``n_layers`` を渡さない
        (= mixin のシグネチャ既定が効く) ため、既定値をシグネチャから
        読んで合わせる (:func:`_mixin_default_n_layers`)。
        ``vp_vs_ratio`` / ``rho`` は mixin・builder 両方の既定が一致して
        いるため渡さない。

        組み直しで深度範囲の非交差 ValueError が起きた場合も、mixin 経由
        のときと同じ和訳 (``_translate_depth_range_error``) を掛ける。
        """
        from src.inversion.rayleigh.section_wavelength import (
            WavelengthDepthSectionBuilder,
        )

        try:
            return WavelengthDepthSectionBuilder.build(
                cmpx=np.asarray(cmp_x, dtype=float),
                picked_curves=picks,
                depth_factor=float(params.depth_factor),
                n_depth=_mixin_default_n_layers(),
                depth_range=np.array([0.0, float(params.max_depth)], dtype=float),
                vs_ratio=float(vs_ratio),
            )
        except ValueError as error:
            translated = _translate_depth_range_error(error, float(params.max_depth))
            if translated is error:
                raise
            raise translated from error


RayleighInversionOp = SurfaceWaveInversionOp


LEGACY_GROUP_OP_ALIASES: dict[str, tuple[str, ...]] = {
    "group.surface_wave_inversion": (
        "group.rayleigh_inversion",
        "group.love_inversion",
    ),
}
"""正規 op_id -> 旧 op_id 群 (plan40 §9 T1-1)。保存済みプロジェクトが
旧 ``op_id`` のまま焼かれていても :meth:`GroupOpRegistry.get` が解決できる
ようにする。"""


def _mixin_ops() -> list[_MixinGroupOp]:
    """The free ``src/mixins/group/`` ops (prompt6.md 既存コード実測メモ)."""
    return [
        _MixinGroupOp(
            op_id="group.cmp_cc",
            display_name="CMP Cross-correlation",
            method="cmp_cc",
            param_schema=CmpGatheringParams,
            input_ports={
                "gather": _port(
                    "gather", ("shot_gather",), geometry=True, fallback=UNIFORM_GEOMETRY
                )
            },
            output_type="cmp_gather",
            log_phases=(PhaseSpec("cmp_cc", "CMP-CC 重合", "run", "CMP-CC 重合"),),
        ),
        SurfaceWaveInversionOp(),
    ]


def register_group_ops(registry: GroupOpRegistry) -> GroupOpRegistry:
    """Register the free Group ops. The edition's extra ops (paid, research)
    are added by :func:`build_group_registry` via ``edition``."""
    for op in _mixin_ops():
        registry.register(op, aliases=LEGACY_GROUP_OP_ALIASES.get(op.op_id, ()))
    return registry


def build_group_registry(*, include_synthetic: bool = False) -> GroupOpRegistry:
    """The Group tools list (p.50: "マルチショットの解析ツールが追加される").

    ``include_synthetic`` adds ``synthetic_group_ops.py``'s pure-numpy op,
    on for tests — the real ops need ``GroupProcesser``, which needs real
    ``SingleProcesser`` records — and off for the shipped palette. Whether
    the edition honours it is up to ``edition.register_extra_group_ops``.
    """
    registry = GroupOpRegistry()
    register_group_ops(registry)
    register_extra_group_ops(registry, include_synthetic=include_synthetic)
    return registry
