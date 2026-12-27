"""RayleighInversion mixin for GroupProcesser.

Step2 の責務 (既存):
  - inversion core (src/inversion/rayleigh/) を呼び出すための薄い orchestration layer
  - 文字列 -> クラス解決 (forward / misfit / engine の registry)
  - default 初期モデル生成の委譲
  - GroupProcesser 文脈で使えるよう public method を 1 つ提供

Step3 の追加 (既存挙動は変更しない):
  - rayleigh_vs_inversion_profile: 複数 CMP の 1D 逆解析 + Pseudo2DSectionBuilder

  [LOG-1] Step ?-3 で rayleigh_vs_inversion_profile の picks を
  dict[float, PickedDispersionCurve] から
  List[PickedDispersionCurve] に変更した。
  cmp_x と同じ順序で対応する並列配列として扱う。

NaN 断面対策スライスでの追加:
  - method="wavelength": 逆解析を経ない波長-深度変換断面
    (WavelengthDepthSectionBuilder) への分岐
  - engine="grid_search": 微分不要の全探索エンジン
  - confidence_normalization / target_depth の受け渡し
  - sensitivitycutoff 既定を 0.1 -> None に変更
    (旧 global 正規化と組み合わさると断面の 99.8% を NaN にしていたため)
  - 初期モデルのテンプレートを picks_list[0] ではなく lambda_max 最大の
    CMP から採るよう変更
  - QC へ正規化前振幅を渡し、energy QC を機能させる

CMP-CC 統合スライスでの追加 (逆解析の数式は不変。入力 gather の経路のみ):
  - rayleigh_inversion(cmp_mode=...) を追加。既定 "cmp_cc" (受振器ペア
    相互相関 pseudo gather)、"cmp" で従来の CMP gather (legacy / 補助)。
  - _resolve_targets / _collect_picks_with_qc が cmp_mode を受け、
    それぞれ self.cmp_cc_targets / self.targets、
    dispersion_curve(gather="cc") / (gather="cmp") に振り分ける。
  - QC / Nyquist 帯の dx・N は選択した gather の幾何から取る
    (CMP-CC は full offset 間隔、CMP は half-offset 由来の従来値)。

推奨手順 (レポート p83) を既定にしたスライスでの追加
(archive/finished_tasks/rayleigh_recommended_picking/ prompt5):
  - picking_mode の既定を "recommended" にし、"ridge" / "ridge_cmp" を追加。
    新しい 3 値は _collect_picks_recommended (走査 → 型の判定 → P-C / P-E) を通る。
    "auto" / "manual" は _collect_picks_with_qc のままで、"auto" は従来と bit-for-bit。
  - mode の既定を "auto" にし、"lci_damped" (DampedLCIEngine) を追加。
    "auto" は判定の型に応じて減衰 LCI か independent に解決する。
  - I-A (波長-深度変換断面)・残差 RMS・診断情報を常に返し、picks_override で
    手動ピックの差し替えを受ける。

inversion core (model / forward / misfit / engine / init_model) は
本ファイルから一切編集していない。本ファイルはあくまで wiring layer。

将来的な Vs section plotting の接続のため PlotterWrapperMixin を継承するが、
本スライスでは plotting メソッドを呼ばない (One slice per path)。
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from src.inversion.rayleigh.engine.base import InversionEngine
from src.inversion.rayleigh.engine.damped_lsq import DampedLeastSquaresEngine
from src.inversion.rayleigh.forward.base import RayleighForwardSolver
from src.inversion.rayleigh.forward.fixed_top import FixedTopLayerSolver
from src.inversion.rayleigh.forward.toy import ToyForwardSolver
from src.inversion.rayleigh.init_model import (
    INIT_VS_RULES,
    apply_third_wavelength_vs,
    build_default_init_model,
    split_at_boundaries,
    suppress_lateral_outliers,
)
from src.inversion.rayleigh.vp_rho import VP_RULES, attach_vp_rule
from src.inversion.rayleigh.misfit.base import DispersionMisfit
from src.inversion.rayleigh.misfit.weighted_l2 import WeightedL2Misfit
from src.inversion.rayleigh.model import (
    LayeredEarthModel,
    PickedDispersionCurve,
    RayleighInversionResult,
)
from src.inversion.rayleigh.model import LCIProfileResult, Pseudo2DVsSection
from src.inversion.rayleigh.lateral_diagnosis import (
    CLASS_FULL_LINE,
    CLASS_LOCALIZED,
    CLASS_NONE,
    CLASS_UNKNOWN,
    LAMBDA_H_RATIO_BY_CLASS,
    classify_lateral_heterogeneity,
    estimate_basement_vs,
    scan_high_velocity_argmax,
)
from src.inversion.rayleigh.picking_fk import fixed_k_ridge
from src.inversion.rayleigh.picking_qc import (
    DispersionPickQCResult,
    nyquist_band_limits,
    quality_control_dispersion_pick,
)
from src.inversion.rayleigh.picking_ridge import (
    RidgeBranch,
    energetic_band,
    enforce_cmp_consistency,
    follows_segment,
    slower_below,
    slowest_segment,
    track_fundamental,
    trim_steep_ends,
)
from src.inversion.rayleigh.section import Pseudo2DSectionBuilder
from src.plotters.manual_pick_plotter import piecewise_linear_extrapolate
from src.mixins.group.progress import ProgressCallback, notify
from src.plotting.wrapper import PlotterWrapperMixin


_MISFIT_REGISTRY = {"weighted_l2": WeightedL2Misfit}


def _mask_outside_nyquist_band(
    f: np.ndarray,
    c: np.ndarray,
    *,
    dx: Optional[float],
    n_receivers: Optional[int],
    c_range: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Nyquist 帯外 / 速度グリッド外の位相速度を NaN にした配列を返す。

    空間波数有効域は ``nyquist_band_limits`` と同一の定義
    (c_min(f) = 2*f*dx, c_max(f) = f*(N-1)*dx) を用いる。

    ``dx`` / ``n_receivers`` のいずれかが None の場合、波数帯マスクは
    スキップされる (``quality_control_dispersion_pick`` の後方互換モードと同じ扱い)。

    NaN は orchestration 層の内部表現であり、``PickedDispersionCurve`` へは
    持ち込まない。呼び出し側が有効点のみで再構築すること。
    """
    c_masked = np.asarray(c, dtype=float).copy()
    f_arr = np.asarray(f, dtype=float)

    if dx is not None and n_receivers is not None:
        c_min, c_max = nyquist_band_limits(f_arr, dx, n_receivers)
        with np.errstate(invalid="ignore"):
            outside = (c_masked < c_min) | (c_masked > c_max)
        c_masked[outside] = np.nan

    if c_range is not None:
        lo, hi = float(c_range[0]), float(c_range[1])
        with np.errstate(invalid="ignore"):
            out_of_grid = (c_masked < lo) | (c_masked > hi)
        c_masked[out_of_grid] = np.nan

    return c_masked


def _longest_true_run(mask: np.ndarray) -> np.ndarray:
    """bool mask の最長 True 連続区間のみを True にした mask を返す。

    帯マスクで生じた NaN の穴を跨いで ``np.interp`` が橋渡ししてしまうのを
    防ぐために使う。True が 1 つも無い場合は入力をそのまま返す。
    同じ長さの run が複数ある場合は最初のものを採る。
    """
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return mask

    best_start = best_len = 0
    run_start = -1
    for i, flag in enumerate(mask):
        if flag and run_start < 0:
            run_start = i
        elif not flag and run_start >= 0:
            if i - run_start > best_len:
                best_start, best_len = run_start, i - run_start
            run_start = -1
    if run_start >= 0 and mask.size - run_start > best_len:
        best_start, best_len = run_start, mask.size - run_start

    out = np.zeros_like(mask)
    out[best_start : best_start + best_len] = True
    return out


def _lazy_lci_damped_engine_cls():
    """DampedLCIEngine を遅延 import で返す (scipy.sparse 依存の遅延読込のため)。

    研究側 ``research_rayleigh2d`` の減衰 LCI の 1 対 1 の写し
    (``src/inversion/rayleigh/engine/lci_damped.py``)。旧 ``LCIEngine`` は
    減衰なしで早期停止する欠陥があるため、``"lci"`` を含むすべての LCI の
    mode / engine 名でこちらを使う。
    """
    from src.inversion.rayleigh.engine.lci_damped import DampedLCIEngine
    return DampedLCIEngine


def _lazy_grid_search_engine_cls():
    """GridSearchEngine を遅延 import で返す。

    微分不要の全探索エンジン。Jacobian を解かないため、データ点数が層数に
    比して少なく正規方程式がほぼ特異になる状況 (本リポの実測で cond(J) が
    1e6〜1e7) でも破綻しない。低次元モデル (3〜5 層) 専用。
    """
    from src.inversion.rayleigh.engine.grid_search import GridSearchEngine
    return GridSearchEngine


def _lazy_niching_pso_engine_cls():
    """NichingPSOEngine を遅延 import で返す。

    Niching PSO は wave 種別に依存しない multimodal optimizer であり、
    Rayleigh / Love 両方の inversion で再利用される。本 registry へは
    Love wave inversion 導入時 (Phase: Love wave inversion Slice L5) に
    追加されたが、既存 ``damped_lsq`` / ``lci`` の挙動には影響しない。

    Reference: Zhang, K. et al. (2023). DOI:10.1093/gji/ggac380.
    """
    from src.inversion.rayleigh.engine.pso import NichingPSOEngine
    return NichingPSOEngine


_ENGINE_REGISTRY = {
    "damped_lsq": DampedLeastSquaresEngine,
    "lci": _lazy_lci_damped_engine_cls,  # callable (lazy)。計算は lci_damped と同じ
    "lci_damped": _lazy_lci_damped_engine_cls,  # callable (lazy)
    "niching_pso": _lazy_niching_pso_engine_cls,  # callable (lazy)
    "grid_search": _lazy_grid_search_engine_cls,  # callable (lazy)
}

#: engine ごとに転送してよい engine_opts のキー。
#: damped_lsq 以外は lambda0 等の Marquardt 固有オプションを受けないため、
#: 一元化 API 側で機械的に転送すると TypeError になる。
_ENGINE_OPT_KEYS = {
    "damped_lsq": ("max_iter", "rms_tol", "lambda0"),
    "lci": ("max_iter", "rms_tol"),
    "lci_damped": ("max_iter", "rms_tol", "alpha_v", "lambda_h_ratio"),
    "niching_pso": ("max_iter",),
    "grid_search": (),
}

#: rayleigh_inversion の picking_mode の値 (D-2)。
#: "recommended" (既定) は型の判定に応じて "ridge" / "ridge_cmp" を選ぶ。
_PICKING_MODES = ("recommended", "ridge", "ridge_cmp", "auto", "manual")

#: rayleigh_inversion の ridge_scan の値 (D-33)。"f" は P-C、"k" は P-K (固定 k の稜線追跡)。
_RIDGE_SCANS = ("f", "k")

#: rayleigh_inversion の mode の値 (D-10)。
_INVERSION_MODES = ("auto", "independent", "lci_damped")

#: layer_boundaries を渡したとき、鉛直の平滑化 alpha_v に掛ける係数。層が境目で区切られて
#: いるので、層と層の Vs の差をならす必要がない (計算波形 12 通りで決めた)。
BOUNDARY_SMOOTHING_FACTOR = 0.03

#: 使う境目の深さの上限 (最長波長の中央値に対する比)。
BOUNDARY_MAX_DEPTH_RATIO = 0.75

#: 旧名 "lci" を使ったときの警告。計算は同じなので読み替えて続ける。
_LCI_ALIAS_MESSAGE = (
    "'lci' は 'lci_damped' に統合されました。'lci_damped' を使ってください"
)

#: mode="auto" で減衰 LCI に解決する型 (insufficient は independent)。
_LCI_CLASSES = (CLASS_NONE, CLASS_LOCALIZED, CLASS_FULL_LINE, CLASS_UNKNOWN)


def _median_max_wavelength(picks_list: Sequence[PickedDispersionCurve]) -> float:
    """CMP ごとの最長波長 [m] の中央値。"""
    return float(np.median([np.max(p.c / p.f) for p in picks_list]))


def _rms_summary(
    inv_result: Union[Pseudo2DVsSection, RayleighInversionResult, LCIProfileResult],
    cmp_x_list: List[float],
) -> Dict[str, Any]:
    """CMP ごとの残差 RMS [m/s] の要約 (D-13)。

    ``Pseudo2DVsSection.percmpresults`` / ``LCIProfileResult.per_cmp_results`` /
    単一の ``RayleighInversionResult`` から ``rms`` を集める。
    有限の値が無ければ ``median`` / ``max`` は None。
    """
    if isinstance(inv_result, Pseudo2DVsSection):
        results = list(inv_result.percmpresults)
    elif isinstance(inv_result, LCIProfileResult):
        results = list(inv_result.per_cmp_results)
    else:
        results = [inv_result]
    rms = [float(r.rms) for r in results]
    finite = np.asarray([v for v in rms if np.isfinite(v)], dtype=float)
    return {
        "cmp_x": [float(x) for x in cmp_x_list[: len(rms)]],
        "rms": rms,
        "median": float(np.median(finite)) if finite.size else None,
        "max": float(np.max(finite)) if finite.size else None,
    }


def _diagnosis_message_ja(diag: Dict[str, Any]) -> str:
    """診断情報の 1 行の要約 (UI がそのまま出す。plan.md §9.3、D-32)。

    該当 CMP が無ければ x の括弧を、減衰 LCI でなければ λ の部分を、
    基盤 Vs が無ければ基盤 Vs の部分を省く。
    """
    msg = f"{diag['label_ja']}：該当 {diag['n_hit_cmp']}/{diag['n_cmp']} CMP"
    if diag["hit_cmp_x"]:
        msg += f"（x = {min(diag['hit_cmp_x']):g}–{max(diag['hit_cmp_x']):g} m）"
    msg += f"／ピッキング {diag['picking_used']}"
    if diag["mode_resolved"] == "lci_damped" and diag["lambda_h_ratio"] is not None:
        msg += f"／I-C λh/λv = {diag['lambda_h_ratio']:g}"
    source = diag["basement_vs_source"]
    if source is not None and diag["basement_vs"] is not None:
        label = "入力" if source == "user" else "概算"
        msg += f"／基盤 Vs {round(diag['basement_vs']):g} m/s（{label}）"
    return msg


def _resolve_forward(spec: Union[str, RayleighForwardSolver]) -> RayleighForwardSolver:
    """文字列なら registry 経由で実体化、インスタンスならそのまま返す。

    ThomsonHaskellSolver は disba 依存のため遅延 import。
    """
    if isinstance(spec, RayleighForwardSolver):
        return spec
    if not isinstance(spec, str):
        raise TypeError(
            f"forward must be str or RayleighForwardSolver, got {type(spec).__name__}"
        )
    if spec == "toy":
        return ToyForwardSolver()
    if spec == "thomson_haskell":
        # disba 不在時はここで案内付き ImportError が上がる
        from src.inversion.rayleigh.forward.thomson_haskell import ThomsonHaskellSolver
        return ThomsonHaskellSolver()
    raise ValueError(
        f"unknown forward name {spec!r}; available: ['toy', 'thomson_haskell']"
    )


def _resolve_misfit(spec: Union[str, DispersionMisfit]) -> DispersionMisfit:
    if isinstance(spec, DispersionMisfit):
        return spec
    if not isinstance(spec, str):
        raise TypeError(
            f"misfit must be str or DispersionMisfit, got {type(spec).__name__}"
        )
    cls = _MISFIT_REGISTRY.get(spec)
    if cls is None:
        raise ValueError(
            f"unknown misfit name {spec!r}; available: {sorted(_MISFIT_REGISTRY)}"
        )
    return cls()


def _resolve_engine_cls(spec: Union[str, InversionEngine, type]):
    """engine は class または instance または str を許す。

    str registry のエントリは class または class を返す callable factory のいずれか。
    factory 形式は scipy.sparse 等の重い依存を遅延 import するためのもの。
    """
    if isinstance(spec, InversionEngine):
        return ("instance", spec)
    if isinstance(spec, type) and issubclass(spec, InversionEngine):
        return ("class", spec)
    if isinstance(spec, str):
        entry = _ENGINE_REGISTRY.get(spec)
        if entry is None:
            raise ValueError(
                f"unknown engine name {spec!r}; available: {sorted(_ENGINE_REGISTRY)}"
            )
        if isinstance(entry, type) and issubclass(entry, InversionEngine):
            return ("class", entry)
        if callable(entry):
            cls = entry()
            if not (isinstance(cls, type) and issubclass(cls, InversionEngine)):
                raise TypeError(
                    f"engine factory for {spec!r} did not return an InversionEngine subclass"
                )
            return ("class", cls)
        raise TypeError(f"engine registry entry for {spec!r} is invalid: {entry!r}")
    raise TypeError(
        f"engine must be str, InversionEngine subclass, or instance; "
        f"got {type(spec).__name__}"
    )


class RayleighInversion(PlotterWrapperMixin):
    """GroupProcesser に Rayleigh-wave Vs 1D 逆解析メソッドを提供する mixin。"""

    def rayleigh_vs_inversion_1d(
        self,
        target,
        picked: PickedDispersionCurve,
        *,
        init_model: Optional[LayeredEarthModel] = None,
        forward: Union[str, RayleighForwardSolver] = "thomson_haskell",
        misfit: Union[str, DispersionMisfit] = "weighted_l2",
        engine: Union[str, InversionEngine, type] = "damped_lsq",
        n_layers: int = 10,
        **engine_opts,
    ) -> RayleighInversionResult:
        """1 CMP 分の Rayleigh-wave Vs 逆解析を実行する。

        Parameters
        ----------
        target : Any
            CMP 識別子 (metadata タグとしてのみ保持)。
            self.cmp[target] へのアクセスは行わない。
        picked : PickedDispersionCurve
            観測ピッキング済み分散曲線。逆解析の入力データ。
        init_model : LayeredEarthModel, optional
            初期モデル。None の場合 build_default_init_model() で生成。
        forward, misfit, engine : str or instance
            inversion core への dispatch。文字列 registry または instance を受ける。
            forward 既定 "thomson_haskell" (Step ?-1b の disba ラッパー)。
            engine は class でも instance でも str でも可。
        n_layers : int
            init_model 自動生成時の層数 (init_model 明示時は無視)。
        **engine_opts
            engine class に転送する option (lambda0 / max_iter / rms_tol 等)。
            engine が instance の場合は **無視** される (再構成しない)。

        Returns
        -------
        RayleighInversionResult
            metadata に cmp_target / forward_name / misfit_name / engine_name を付与。
        """
        fwd_obj = _resolve_forward(forward)
        mis_obj = _resolve_misfit(misfit)
        engine_kind, engine_arg = _resolve_engine_cls(engine)

        if engine_kind == "instance":
            eng = engine_arg
        else:
            eng = engine_arg(forward=fwd_obj, misfit=mis_obj, **engine_opts)

        if init_model is None:
            init_model = build_default_init_model(picked, n_layers=n_layers)

        result = eng.run_single(picked, init_model)

        result.metadata["cmp_target"] = target
        result.metadata["forward_name"] = (
            forward if isinstance(forward, str) else type(fwd_obj).__name__
        )
        result.metadata["misfit_name"] = (
            misfit if isinstance(misfit, str) else type(mis_obj).__name__
        )
        result.metadata["engine_name"] = (
            engine if isinstance(engine, str) else type(eng).__name__
        )
        return result

    def rayleigh_vs_inversion_profile(
        self,
        cmp_x: np.ndarray,
        picks: List[PickedDispersionCurve],
        initmodels: Optional[List[LayeredEarthModel]] = None,
        *,
        forward: Union[str, RayleighForwardSolver] = "thomson_haskell",
        misfit: Union[str, DispersionMisfit] = "weighted_l2",
        engine: Union[str, InversionEngine, type] = "damped_lsq",
        n_layers: int = 10,
        sensitivitycutoff: Optional[float] = None,
        maxdepthfactor: float = 2.5,
        **engine_opts,
    ) -> Pseudo2DVsSection:
        """複数 CMP の Rayleigh-wave Vs 1D 逆解析を実行し、pseudo-2D section を返す。

        各 CMP に対して rayleigh_vs_inversion_1d を呼び出し、
        結果を Pseudo2DSectionBuilder で pseudo-2D section に組み立てる。

        initmodels を省略した場合、最初の CMP の picks から共通初期モデルを
        生成し全 CMP で共有する (層構造 h の整合を保証するため)。
        各 CMP には独立したコピーが渡される (同じオブジェクト参照にはならない)。

        Parameters
        ----------
        cmp_x : ndarray, shape=(K,)
            CMP x 位置 [m]。
        picks : list[PickedDispersionCurve], length K
            各 CMP の観測ピッキング済み分散曲線。
            cmp_x と同じ順序で対応する並列配列として扱う。
        initmodels : list[LayeredEarthModel] or None, length K
            各 CMP の初期モデル。None の場合 build_default_init_model で
            最初の CMP の picks から共通モデルを生成し、各 CMP に独立コピーを渡す。
        forward, misfit, engine : str or instance
            rayleigh_vs_inversion_1d に転送。
        n_layers : int
            initmodels 省略時の初期モデル層数。
            init_model が自動生成される場合にのみ使用される。
        sensitivitycutoff : float or None
            Pseudo2DSectionBuilder に転送。vsgrid の低感度セルを NaN マスクする閾値。
        maxdepthfactor : float
            Pseudo2DSectionBuilder に転送。半空間深さ推定の係数。
        **engine_opts
            engine に転送。

        Returns
        -------
        Pseudo2DVsSection
            per-CMP 1D inversion 結果を深度グリッドに写像した pseudo-2D section。

        Raises
        ------
        ValueError
            cmp_x と picks の長さが不一致。
            initmodels と picks の長さが不一致。
        """
        K = len(picks)
        cmp_x = np.asarray(cmp_x, dtype=float)
        if cmp_x.shape[0] != K:
            raise ValueError(
                f"cmp_x length ({cmp_x.shape[0]}) != picks length ({K})"
            )
        if K == 0:
            raise ValueError("picks must contain at least one PickedDispersionCurve")
        if initmodels is not None and len(initmodels) != K:
            raise ValueError(
                f"initmodels length ({len(initmodels)}) != picks length ({K})"
            )

        # [BUG-2 FIX] 独立コピーで渡す。同一オブジェクト参照を回避。
        # initmodels が省略された場合、最初の CMP の picks から共通初期モデルを生成。
        # 各 CMP に独立コピーが渡され、engine が model.vs を in-place 変更しても
        # 他の CMP は汚染されない。
        if initmodels is None:
            init_model_template = build_default_init_model(picks[0], n_layers=n_layers)
            initmodels = [
                init_model_template.copy_with_vs(init_model_template.vs.copy())
                for _ in range(K)
            ]

        results: List[RayleighInversionResult] = []
        for i in range(K):
            target = float(cmp_x[i])
            # [DESIGN-3] init_model を明示的に渡しているため、
            # n_layers は rayleigh_vs_inversion_1d 側で無視される。
            # n_layers は init_model が未指定の場合にのみ使用されるパラメータである。
            result = self.rayleigh_vs_inversion_1d(
                target,
                picks[i],
                init_model=initmodels[i],
                forward=forward,
                misfit=misfit,
                engine=engine,
                **engine_opts,
            )
            results.append(result)

        return Pseudo2DSectionBuilder.build(
            cmpx=cmp_x,
            results=results,
            sensitivitycutoff=sensitivitycutoff,
            maxdepthfactor=maxdepthfactor,
        )

    def rayleigh_vs_inversion_lci(
        self,
        cmp_x: np.ndarray,
        picks: List[PickedDispersionCurve],
        init_models: Optional[List[LayeredEarthModel]] = None,
        *,
        lambda_v: Optional[float] = None,
        lambda_h: Optional[float] = None,
        forward: Union[str, RayleighForwardSolver] = "thomson_haskell",
        misfit: Union[str, DispersionMisfit] = "weighted_l2",
        n_layers: int = 10,
        sensitivitycutoff: Optional[float] = None,  # noqa: ARG002 (kept for API parity)
        engine: str = "lci_damped",
        exclude: Sequence[int] = (),
        progress: Optional[ProgressCallback] = None,
        **engine_opts,
    ) -> LCIProfileResult:
        """全 K CMP の同時逆解析 (Laterally Constrained Inversion)。

        rayleigh_vs_inversion_profile (各 CMP 独立 1D inversion) とは別に、
        本メソッドは DampedLCIEngine を用いて全 CMP を結合した目的関数を解く。
        隣接 CMP 間の Vs 列方向への滑らかさ拘束により、
        地質学的整合性のとれた 2D 構造を得る。

        Parameters
        ----------
        cmp_x : ndarray, shape=(K,)
            CMP x 位置 [m]。
        picks : list[PickedDispersionCurve], length K
            各 CMP のピッキング済み分散曲線。
        init_models : list[LayeredEarthModel] or None
            各 CMP の初期モデル。None の場合 picks[0] から共通モデルを生成し
            各 CMP に独立コピーを渡す (層厚 h の整合を保証するため)。
        lambda_v : float or None, default None
            垂直ラフネス正則化重み (>= 0)。None なら自動 (``alpha_v`` と
            ヤコビアンのノルムから決める)。
        lambda_h : float or None, default None
            横方向 (CMP 間) スムージング正則化重み (>= 0)。None なら自動
            (自動の λv の ``lambda_h_ratio`` 倍)。
            0 に近づけると独立 1D inversion (DampedLSQ pseudo-2D) と同等になる。
        forward, misfit : str or instance
            inversion core への dispatch。
        n_layers : int
            init_models 省略時の初期モデル層数。
        sensitivitycutoff : float or None
            API 互換のためのみ受ける (LCI は section を直接返さない)。
        engine : "lci_damped"
            ``DampedLCIEngine`` (減衰 LCI)。重みは ``engine_opts`` の ``alpha_v`` /
            ``lambda_h_ratio`` からヤコビアンのノルムで無次元化して自動で決める。
            旧名 ``"lci"`` も受けるが、同じ計算なので警告する。
        exclude : sequence of int, default ()
            解かずに除く CMP の番号。結果は ``metadata["excluded"]`` が True で、
            モデルは初期モデルのまま。
        progress : callable or None, default None
            外側反復が受理されるたびに
            ``progress("inversion", it, max_iter, joint_rms=...)`` を呼ぶ。
            既定 ``None`` では呼ばない。callback の例外は握りつぶさない。
        **engine_opts
            engine に転送する option (max_iter, rms_tol, use_sparse,
            alpha_v, lambda_h_ratio 等)。

        Returns
        -------
        LCIProfileResult
            per_cmp_results / joint_rms_history / lambda_v / lambda_h /
            converged / n_iter / metadata を含む。
        """
        del sensitivitycutoff  # API parity のため受けるが本メソッドでは未使用

        K = len(picks)
        cmp_x = np.asarray(cmp_x, dtype=float)
        if cmp_x.shape[0] != K:
            raise ValueError(
                f"cmp_x length ({cmp_x.shape[0]}) != picks length ({K})"
            )
        if K == 0:
            raise ValueError("picks must contain at least one PickedDispersionCurve")
        if init_models is not None and len(init_models) != K:
            raise ValueError(
                f"init_models length ({len(init_models)}) != picks length ({K})"
            )

        if init_models is None:
            tmpl = build_default_init_model(picks[0], n_layers=n_layers)
            init_models = [
                tmpl.copy_with_vs(tmpl.vs.copy()) for _ in range(K)
            ]

        if engine == "lci":
            warnings.warn(_LCI_ALIAS_MESSAGE, FutureWarning, stacklevel=2)
            engine = "lci_damped"
        if engine != "lci_damped":
            raise ValueError(f"engine must be 'lci_damped'; got {engine!r}")

        fwd_obj = _resolve_forward(forward)
        mis_obj = _resolve_misfit(misfit)
        _, engine_cls = _resolve_engine_cls(engine)

        eng = engine_cls(
            forward=fwd_obj,
            misfit=mis_obj,
            lambda_v=lambda_v,
            lambda_h=lambda_h,
            **engine_opts,
        )
        run_kwargs = {}
        if progress is not None:
            run_kwargs["on_iter"] = lambda it, total, **info: notify(
                progress, "inversion", it, total, **info
            )
        result = eng.run_profile(
            cmp_x=cmp_x,
            picks=list(picks),
            init_models=list(init_models),
            exclude=exclude,
            **run_kwargs,
        )
        result.metadata["forward_name"] = (
            forward if isinstance(forward, str) else type(fwd_obj).__name__
        )
        result.metadata["misfit_name"] = (
            misfit if isinstance(misfit, str) else type(mis_obj).__name__
        )
        result.metadata["cmp_x"] = cmp_x.tolist()
        return result

    # =================================================================
    #  Unified one-shot API
    # =================================================================

    def rayleigh_inversion(
        self,
        target: Union[None, float, Sequence[float], Literal["all"]] = "all",
        *,
        axis: str = "z",
        freq_range: Tuple[float, float] = (1.0, 300.0),
        vel_range: Tuple[float, float] = (1.0, 400.0),
        df: float = 0.5,
        dc: float = 1.0,
        qc_min_energy_ratio: float = 0.05,
        qc_continuity_rel_jump: float = 0.15,
        qc_max_secondary_peak_ratio: float = 0.85,
        qc_min_valid_points: int = 8,
        n_freq_resample: Optional[int] = 50,
        init_model: Optional[LayeredEarthModel] = None,
        n_layers: int = 10,
        vp_vs_ratio: float = float(np.sqrt(3.0)),
        rho: float = 2000.0,
        mode: Literal["auto", "independent", "lci_damped"] = "auto",
        method: Literal["haskell", "wavelength"] = "haskell",
        forward: Union[str, RayleighForwardSolver] = "thomson_haskell",
        misfit: Union[str, DispersionMisfit] = "weighted_l2",
        engine: Union[str, InversionEngine, type] = "damped_lsq",
        max_iter: int = 50,
        rms_tol: float = 0.5,
        lambda0: float = 1e-3,
        lambda_v: Optional[float] = None,
        lambda_h: Optional[float] = None,
        sensitivitycutoff: Optional[float] = None,
        confidence_normalization: str = "per_cmp",
        depth_fraction: float = 0.5,
        depth_range: Optional[np.ndarray] = None,
        target_depth: Optional[float] = None,
        depth_factor: float = 2.5,
        cmp_mode: Literal["cmp_cc", "cmp"] = "cmp_cc",
        cmp_kwargs: Optional[dict] = None,
        show: bool = False,
        save_name: Optional[str] = None,
        plot_dispersion_fit: bool = False,
        dispersion_fit_dir: Optional[str] = None,
        return_intermediate: bool = False,
        picking_mode: str = "recommended",
        cut_nyquist: Optional[bool] = None,
        lambda_h_ratio: Optional[float] = None,
        alpha_v: float = 0.1,
        picks_override: Optional[Dict[float, Dict[str, Any]]] = None,
        basement_vs: Optional[float] = None,
        ridge_scan: Literal["f", "k"] = "f",
        progress: Optional[ProgressCallback] = None,
        vp_rule: Literal["fixed", "ratio", "empirical"] = "fixed",
        init_vs_rule: Literal["linear", "third_wavelength"] = "linear",
        trim_picks: Optional[bool] = None,
        pavement_thickness: Optional[float] = None,
        pavement_vs: Optional[float] = None,
        layer_boundaries: Optional[Sequence[float]] = None,
    ) -> Union[
        Pseudo2DVsSection,
        RayleighInversionResult,
        Dict[str, Any],
    ]:
        """Rayleigh 波 Vs 逆解析を 1 メソッドで完結させる一元化 API。

        既存の cmp_gathering / dispersion_curve / QC / 初期モデル生成 /
        rayleigh_vs_inversion_* の各ステップを内部で自動オーケストレーションする。

        =================================================================
        順解析ソルバ / 逆解析エンジンの選択 (``method`` / ``forward`` / ``engine``)
        =================================================================
        詳細な原理・ロバスト性・適用条件は ``docs/methods/rayleigh_inversion.md``
        の「順解析ソルバと逆解析エンジンの選択」章を参照。以下は選択の要約。

        ``method`` — 断面をどう作るか (最上位の分岐)
          ``"haskell"`` (既定)
              分散曲線を Thomson-Haskell 順解析に渡して 1D Vs を推定し、
              CMP 方向に並べる。分解能は高いが、曲線が水平成層モデルで
              説明できない形だと解が意味を成さない。
          ``"wavelength"``
              **逆解析を行わず**、各ピック点を z = (c/f)/depth_factor、
              Vs = c/0.92 に直接写像する (波長-深度変換)。反復・行列解・
              根探索を含まないため ``f>0, c>0`` である限り NaN を原理的に
              生成しない。層境界はぼけるが、``"haskell"`` が破綻する条件
              (点数不足・非単調曲線・帯域不足) でも必ず読める断面が出る。
              ``forward`` / ``engine`` / ``n_layers`` は無視される。

        ``forward`` — 位相速度 c(f) の計算法 (``method="haskell"`` のときのみ)
          ``"thomson_haskell"`` (既定)
              disba の Thomson-Haskell + Dunkin reduced delta-matrix。
              本番用。単調増加 Vs モデルでの forward 失敗率は実測 0/200、
              低速度層を含むモデルでは 8/200 (基本モードの根が存在しない)。
          ``"toy"``
              指数重み付き Vs 平均による疑似 forward。**フィールドデータに
              使ってはならない**。engine / misfit の単体検証専用。

        ``engine`` — モデル空間の探索法 (``method="haskell"`` のときのみ)
          ``"damped_lsq"`` (既定)
              Marquardt 減衰ガウス-ニュートン。速いが Jacobian を要し、
              データ点数が層数に比して少ないと正規方程式がほぼ特異になる
              (実測: 10 点/10 層で cond(J) ~ 1e6〜1e7、15 点で特異)。
              目安として **層数 <= ピック点数 / 2** で使うこと。
          ``"grid_search"``
              離散 Vs 格子の全探索。微分不要・反復なしで、forward が失敗した
              候補は捨てるだけなので探索自体は破綻しない。低次元モデル
              (3〜5 層) 専用。``metadata["ensemble_vs_std"]`` に上位解のばらつき
              が入るので、解の非一意性をそのまま読める。
          ``"niching_pso"``
              Niching PSO (Zhang et al. 2023)。多峰性に強く微分不要だが、
              1 CMP あたり数百〜数千回の forward を要するため最も遅い。
              複数の等価解を明示的に取り出したいときに使う。
          ``mode`` が ``"lci_damped"`` に解決したとき (``mode="auto"`` の既定を
          含む) は ``engine`` を無視して ``DampedLCIEngine`` を使う (警告あり)。

        =================================================================
        逆解析の方式 (``mode``。``method="haskell"`` のときのみ)
        =================================================================
        ``"auto"`` (**既定**)
            複数 target・ピック 3 本以上で、推奨ピッキングの判定の型が
            none / localized / full_line / unknown なら ``"lci_damped"``、
            それ以外 (``picking_mode="auto"`` / ``"manual"`` で判定が無い、
            単一 target、型が insufficient) は ``"independent"`` に解決する
            (plan.md D-10)。λh/λv は ``lambda_h_ratio`` があればそれ、
            無ければ型の対応 (none 0.1、localized 1、full_line 10、unknown 1)。
        ``"lci_damped"``
            減衰 LCI (``DampedLCIEngine``。研究側の写し)。λh/λv は
            ``lambda_h_ratio``、None なら 1.0。単一 target では ``ValueError``
            (1 点だけなら ``"independent"``)。``lambda_v`` / ``lambda_h`` で重みを
            物理単位のまま指定できる (None なら自動)。
            CMP ごとの結果を ``Pseudo2DSectionBuilder`` で断面にして
            ``Pseudo2DVsSection`` を返す (independent と同じ引数。D-11)。
            LCI の要約は ``section.metadata["lci"]``。
        ``"independent"``
            CMP ごとに独立な 1D 逆解析 (従来の既定)。
        旧名 ``"lci"`` は ``"lci_damped"`` に読み替えて警告する (計算も戻り値も同じ)。

        推奨する使い分け:
          - まず ``method="wavelength"`` で「データが何を支持しているか」を見る
          - ピックが 20 点以上・帯域が十分なら ``method="haskell"`` +
            ``engine="damped_lsq"`` + ``n_layers <= 点数/2``
          - ピックが 10 点前後なら ``engine="grid_search"`` + ``n_layers=3〜5``
          - 解の一意性を疑うときは ``engine="niching_pso"``

        =================================================================
        gather の選択 (``cmp_mode``)
        =================================================================
        ``cmp_mode="cmp_cc"`` (**既定**)
            受振器ペアの相互相関から作った CMP-CC pseudo gather
            (``cmp_cc()`` / ``self.cmp_cc_*``) を分散解析の入力にする。
            オフセットは **フルオフセット** (受振器ペア間距離) であり、
            ``dispersion_curve(gather="cc")`` が scale=1.0 で扱う。
            未計算なら ``cmp_cc(axis=axis, **cmp_kwargs)`` を自動実行する
            (警告を 1 度出す)。``self.cmp`` / ``self.offsets`` /
            ``self.targets`` は **一切参照も上書きもしない**。
        ``cmp_mode="cmp"`` (legacy / 補助)
            従来の震源-受振器中点 + ハーフオフセットの CMP gather
            (``cmp_gathering()`` / ``self.cmp`` / ``self.offsets`` /
            ``self.targets``) を使う。挙動は従来と bit-for-bit 同一。

        いずれのモードでも QC / Nyquist 帯 (``c_min = 2*f*dx``,
        ``c_max = f*(N-1)*dx``) は **そのモードの gather 幾何**
        (dx = オフセット間隔, N = gather のトレース数) から計算される。
        CMP-CC では dx は ``self.cmp_cc_interval`` (全 pseudo gather 通しの
        オフセット間隔中央値)、N は ``len(self.cmp_cc_gathers[target])``。

        target の解決:
          - None / "all"      : 当該モードの全 CMP
                                (cmp_cc: self.cmp_cc_targets / cmp: self.targets。
                                 未設定ならそれぞれ cmp_cc / cmp_gathering を自動実行)
          - float             : 単一 CMP (最近傍の CMP 位置にスナップ)
          - Sequence[float]   : 指定 CMP 群 (各値を最近傍にスナップ)

        分散ピッキングモード (レポート p83 の推奨手順。plan.md D-2、D-9):
          - ``picking_mode="recommended"`` (**既定**): 分散像を走査して側方不均質の
            型を判定し (``lateral_diagnosis``)、型に応じて ``"ridge"`` か
            ``"ridge_cmp"`` を選ぶ (none / insufficient → ridge、localized /
            full_line / unknown → ridge_cmp)。
          - ``picking_mode="ridge"``: P-C。震源エネルギー帯の中で、振幅最大の
            周波数から基本モードの稜線を両側へ辿る (``track_fundamental``)。
          - ``picking_mode="ridge_cmp"``: P-C + P-E。全 CMP の稜線を CMP 方向の
            移動中央値と照合し、外れた点を落とす (``enforce_cmp_consistency``)。
            CMP が 3 本未満なら P-E を飛ばす。点が残らなくなった CMP は除外する。
          新しい 3 値では判定 (走査・型・基盤 Vs) を常に行い、診断情報を返す
          (下の「診断情報と I-A」)。
          ``ridge_scan`` (新しい 3 値のときだけ有効。plan.md D-33、D-34) は最終ピックの
          稜線の求め方を選ぶ。``"f"`` (既定) は P-C (周波数を固定して c の方向に探す)、
          ``"k"`` は P-K (``picking_fk.fixed_k_ridge``。波数を固定して f の方向に最小 f の
          極大を探し、群速度の上下限 0.1c ≤ U ≤ 1.5c のもとで k を動かしてたどる)。
          ``"k"`` でも判定 (走査) と基盤 Vs の概算は P-C の稜線で行い、P-E と最終ピックだけが
          P-K の稜線を使う。P-K が採れない CMP (受振 6 本未満、起点なし、5 点未満) は P-C に戻し、
          理由を ``qc.metadata["pk_fallback"]`` に残す。auto / manual で ``"k"`` は ValueError。
          - ``picking_mode="auto"``: 従来の auto-pick (argmax) + QC を
            そのまま使い、GUI は起動しない。従来の既定と bit-for-bit 同一
            (``mode`` を省略しても判定が無いので independent に解決する)。
          - ``picking_mode="manual"``: auto-pick + QC の結果を初期曲線として
            各 CMP ごとに対話的 GUI を起動し、ユーザーが調整/cleanup する。
            GUI は dispersion image を背景 (cmap=seismic) に表示し、初期曲線を
            yellow dashed line + yellow markers で描く。左クリックで最近傍
            グリッド点へスナップした点の追加/移動、右クリックで削除。
            ``Go`` (n_points >= 2) で確定して次 CMP へ、``Cancel`` で当該 CMP
            を skip (warn) する。Title: ``Dispersion picking [i/N]  |  tgt=<x> m``。
            manual では auto-pick + QC が ``qc_min_valid_points`` に満たず
            ``picked=None`` になった CMP でも GUI を起動する (初期曲線は QC の
            ``c_filtered`` から NaN を除いたもの)。確定した 2 点以上のアンカーは
            ``f_mesh`` 上に区分線形補間 + 端 2 点による線形補外で densify される。

        Nyquist 帯外の扱い:
          分散画像の生成では ``cut_nyquist`` に従って空間波数帯外をゼロ化するか
          否かを切り替えるが、**pick / inversion で帯外を無効化する処理は
          ``cut_nyquist`` とは独立に常に適用される**。
          具体的には、ピック曲線のうち c_min(f) = 2*f*dx 〜 c_max(f) = f*(N-1)*dx
          (および速度グリッド範囲) を外れた区間を NaN とみなして除外し、
          有効点のみで ``PickedDispersionCurve`` を再構築する。
          NaN は本メソッド内部の一時表現に留まり、forward / engine には渡らない。
          帯外が落ちることで lambda_max = max(c/f) が縮み、
          ``Pseudo2DSectionBuilder`` の有効探査深度マスクを通じて
          2D Vs section の対応部分が NaN として出力される。

        診断情報と I-A (レポート p83 (1)(3)。plan.md D-12〜D-15):
          - 診断情報 ``picking_diagnosis`` (plan.md §9.3 の固定キー。型、該当 CMP、
            使ったピッキング、P-E で落ちた CMP、λh/λv、解決した mode、基盤 Vs と
            その出どころ・概算の内訳、1 行の要約 ``message_ja``)。新しい 3 値の
            picking_mode でだけ作り、auto / manual では None。型が full_line なら
            ``message_ja`` を ``RuntimeWarning`` で 1 回出す。
          - 基盤 Vs (判定のしきい値): ``basement_vs`` があればその値、無ければ
            分散像からの概算 (``estimate_basement_vs``。判定用で、基盤 Vs の推定値
            ではない。層のある地盤では低めに出る)、それも無ければ型は unknown。
          - I-A (波長-深度変換断面 ``wavelength_section``) を最終ピックから常に作る
            (``method="wavelength"`` と同じ引数)。``method="haskell"`` で作れなければ
            警告して None。
          - 残差 RMS ``rms_summary`` = ``{"cmp_x", "rms", "median", "max"}`` [m/s]
            (``method="wavelength"`` では None)。
          ``return_intermediate=False`` のときは、結果に dict の ``metadata`` があれば
          ``metadata["picking_diagnosis"]`` と ``metadata["wavelength_section"]`` に入れる。

        分散フィット画像 (任意・既定 OFF):
          plot_dispersion_fit=True かつ (show または dispersion_fit_dir) のとき、
          各 CMP の位相速度ー周波数エネルギー像にピッキング結果を重畳した
          分散フィット画像を描画する。観測ピックは最適化の成功・失敗に関わらず
          常に埋め込まれ、理論曲線は当該 CMP が収束した場合のみ重畳される。
          dispersion_fit_dir を指定すると各 CMP を disp_cmp_<x>m.png として保存する。

        Parameters (抜粋)
        ----------
        cmp_mode : str, default "cmp_cc"
            分散解析に用いる gather の種別。``"cmp_cc"`` (既定, 推奨) は
            受振器ペア相互相関 gather、``"cmp"`` は従来の CMP gather。
            未知値は ``ValueError`` を送出する。詳細は上の「gather の選択」章。
        cmp_kwargs : dict or None, default None
            gather 構築メソッドへ転送する追加 kwargs。
            ``cmp_mode="cmp_cc"`` では ``cmp_cc()`` へ
            (``offset_range`` / ``round_midpoint`` / ``min_fold`` 等)、
            ``cmp_mode="cmp"`` では ``cmp_gathering()`` へ渡る。
            gather が既に構築済みの場合は使われない。
        picking_mode : str, default "recommended"
            ``"recommended"`` (既定) / ``"ridge"`` / ``"ridge_cmp"`` / ``"auto"`` /
            ``"manual"``。上の「分散ピッキングモード」を参照。
            ``"auto"`` は auto-pick + QC のみで GUI を起動しない (従来の既定)。
            ``"manual"`` は各 CMP で対話的分散ピッキング GUI を起動する
            (初期曲線 = auto-pick + QC 結果)。
            未知値は ``ValueError`` を送出する。
        mode : str, default "auto"
            ``"auto"`` (既定) / ``"lci_damped"`` / ``"independent"``。
            上の「逆解析の方式」を参照。未知値は ``ValueError``。
        cut_nyquist : bool or None, default None
            分散画像生成時に空間波数帯外の成分をゼロ化するか
            (``dispersion_curve(cut_nyquist=...)`` へ転送)。
            ``None`` (既定) は ``picking_mode`` に応じて解決する:
            ``"auto"`` → ``True`` (従来どおり)、それ以外 (``"manual"`` と
            新しい 3 値) → ``False``
            (画像は切らず、帯外の無効化は pick 側の NaN マスクに任せる)。
            bool を明示指定した場合はその値がどのモードでも優先される。
            この引数は **画像生成のみ** を制御し、pick / inversion 側の
            Nyquist 帯マスクの有無には影響しない。
        plot_dispersion_fit : bool, default False
            True で per-CMP 分散フィット画像 (ピック重畳) を描画する。
            既定 False では従来挙動 (vs_section のみ) を維持する。
        dispersion_fit_dir : str or None, default None
            分散フィット画像の保存先ディレクトリ。指定時は exist_ok で作成し
            各 CMP を disp_cmp_<x>m.png として保存する。None なら保存しない
            (show=True なら画面表示のみ)。
        sensitivitycutoff : float or None, default None
            ``confidencegrid < sensitivitycutoff`` のセルを NaN にマスクする
            閾値 (0 < cutoff <= 1)。``None`` (既定) でマスクしない。

            既定は以前 ``0.1`` だったが、当時の confidence がグローバル正規化
            (全 CMP 通しの最大列ノルム 1 個で割る) だったため、実データで
            断面の 99.8% を NaN にする「全消しスイッチ」として機能していた。
            正規化を per-CMP に変えた現在は 0.1 でも実用的なマスクになるが、
            既定は「まず値を見る」ために ``None`` としている。
        confidence_normalization : str, default "per_cmp"
            ``Pseudo2DSectionBuilder`` に転送。``"per_cmp"`` は CMP ごとの
            最大列ノルムで、``"global"`` は全 CMP 通しの最大列ノルムで
            confidencegrid を正規化する。``"global"`` は感度の絶対値が
            CMP 間で桁違いのとき感度の低い CMP を丸ごと沈めるため非推奨。
        depth_range : ndarray or None, default None
            Vs section の **描画レンジのクリップ専用** [z_min, z_max] [m]。
            shape=(2,) の 1D ndarray。``None`` (既定) でクリップしない。

            **層厚には一切影響しない。** レンジ外のセルを NaN 化するだけで
            あり、``z_max`` にモデル最深部より深い値を与えてもモデルは深く
            ならない (その場合は警告が出る)。以前は depthz が z_max に届くよう
            層厚を等倍スケールしていたが、Vs は元の層厚で推定されているため
            「推定した深さ」と「描画される深さ」がずれていた
            (実データで 5.84 倍)。目標深度まで解きたい場合は ``target_depth``
            を使うこと。
        target_depth : float or None, default None
            初期モデルの最深部 [m]。``build_default_init_model`` に転送する。
            ``None`` (既定) では、全 CMP の ``lambda_max`` の最大値から
            ``lambda_max / 2.5`` で自動決定する。

            データが支持する深度 (おおよそ ``lambda_max * 0.5``) を大きく
            超える値を与えても、深部はデータに拘束されず初期値付近に留まる。
        depth_factor : float, default 2.5
            ``method="wavelength"`` のときの ``z = lambda / depth_factor``。
            2.5 は ``build_default_init_model`` の感度深度係数と同じ。
            Tokimatsu 系の保守的な見積もりに寄せるなら 3.0。
        lambda_h_ratio : float or None, default None
            減衰 LCI の横方向の平滑化の強さ λh/λv (正)。与えれば型の対応より優先。
            ``mode="lci_damped"`` で None なら 1.0。
        alpha_v : float, default 0.1
            減衰 LCI の鉛直方向の平滑化の重み (ヤコビアンのノルムで無次元化。正)。
        picks_override : dict or None, default None
            ``{target_x: {"f": [...], "c": [...]}}``。最終ピックのうち最近傍の
            target を差し替えてから逆解析と I-A を行う (UI の手動ピック編集用。
            D-17)。キーは float か数値の文字列。2 点未満・形が違う曲線は警告して
            飛ばす。差し替えた曲線の ``c_std`` は None。判定は差し替えの影響を
            受けない。差し替えた x は ``picking_diagnosis["overridden_cmp_x"]``
            (診断情報が無いときは intermediate の ``"overridden_cmp_x"``)。
        basement_vs : float or None, default None
            判定に使う基盤 Vs [m/s] (正)。None なら分散像から概算する (D-31)。
        progress : callable or None, default None
            ``progress(phase, done, total, **info)`` を呼ぶ。既定 ``None`` では呼ばない。
            ``"cmp_cc"`` (上流の CMP-CC が無いときの内部実行)、``"picking"`` (CMP ターゲット
            単位。終了時に ``qc_passed``・``n_targets``。ピック 0 件の ``RuntimeError`` より前)、
            ``"inversion"`` (開始時に ``method``・``mode``。total は wavelength=1、independent=
            ピック数、lci_damped=``max_iter``。独立 1D は CMP ごと、終了時に ``(t, t)``。
            lci_damped は外側反復の受理ごとに ``(it, max_iter, joint_rms=…)``、終了時に
            ``(n_iter, max_iter, finished=True, converged=…, joint_rms=…)``)。
            callback の例外は握りつぶさない。
        vp_rule : str, default "fixed"
            反復ごとに Vp・密度を Vs に合わせて決め直す規則
            (``src/inversion/rayleigh/vp_rho.py``)。未知値は ``ValueError``。
            ``"fixed"`` (既定) は初期値のまま。``"ratio"`` は層ごとに初期の Vp/Vs
            比を保つ (乾いた地盤向け)。``"empirical"`` は狐崎ほか (1990) と
            Ludwig et al. (1970) の経験式を使う (地下水面が浅い地盤向け。
            Vp > 1290 m/s となるため、地下水面より上の層には合わない)。
            ``"empirical"`` では ``vp_vs_ratio``・``rho`` と ``init_model`` の
            Vp・密度は使われない。残差の小ささだけで規則を選ばないこと
            (残差が小さくても Vs が偏ることがある)。使った規則は結果の
            ``metadata["vp_rule"]`` に入る。``method="wavelength"`` では無効。
        init_vs_rule : str, default "linear"
            自動で作る初期モデルの Vs の決め方。未知値は ``ValueError``。
            ``"linear"`` (既定) は代表 CMP の曲線から深さ方向に直線で置き、全 CMP に
            同じ値を配る。``"third_wavelength"`` は CMP ごとの曲線を 1/3 波長則
            (``z = c / (3 f)``、``Vs = c / 0.92``) で写す。層厚はどちらも全 CMP 共通で、
            Vs と探索範囲 (初期 Vs の 0.5〜2 倍) だけが CMP ごとに変わる。
            外れたピックのある CMP では、その値が初期 Vs に入る。
            ``vp_rule="fixed"`` と組み合わせると、残差は減っても Vs が過大に
            なりうるので警告する。使った規則は ``metadata["init_vs_rule"]`` に入る。
            ``init_model`` を指定したとき (``metadata`` は ``"explicit"``) と
            ``method="wavelength"`` では無効。
        trim_picks : bool or None, default None
            最終ピックの両端から、位相速度が周波数とともに急に上がる部分
            (``d ln c / d ln f > 0.7``。波長がほぼ一定の偽の線など) を除く
            (``picking_ridge.trim_steep_ends``)。側方不均質の判定には影響しない。
            除くと点が足りなくなる CMP は、ピックを除かずに残して警告する。減衰 LCI では、
            その CMP を逆解析から外し、断面では NaN にする (``metadata["lci"]["excluded_cmp_x"]``)。
            誤った曲線が共通の目的関数を占めて、ほかの CMP の当てはめまで止めるため。
            ``picks_override`` で直した CMP は外さない。全 CMP が該当するときも外さない。
            除いた点数は
            ``qc.metadata`` の ``trim_n_low`` / ``trim_n_high`` に入る (下の最も遅い
            区間を選ぶ段階で落ちた点は数えない)。
            ``None`` (既定) は、減衰 LCI で解くとき (``method="haskell"``、
            ``mode`` が ``"auto"`` か ``"lci_damped"``、target が複数) だけ除く。
            CMP ごとに独立に解くときは、鉛直の平滑化が無く、除くと Vs の誤差が
            増えることがあるため。
            ``picking_mode`` が ``"auto"`` / ``"manual"`` のときと
            ``picks_override`` の曲線には掛けない。

            除くとき、``ridge_scan="f"`` なら、最終ピックは分散像の最大点の列のうち最も遅い
            区間から取る (``picking_ridge.slowest_segment``)。見つからない CMP と、より低い
            周波数により遅い稜線がある CMP では、稜線をそのまま使う。振幅が最大の周波数から
            たどる稜線は、軟らかい地盤や舗装の上で、途中で止まったり高次モードに乗ったりする
            ため。稜線と区間が食い違った CMP は警告し、``qc.metadata["slowest_segment"]`` を
            True にする。
        pavement_thickness, pavement_vs : float or None, default None
            舗装の厚さ [m] と Vs [m/s]。両方を指定すると、その層を地表に固定し、
            下の層だけを推定する (``forward/fixed_top.py``。ポアソン比 0.40、
            密度 2100 kg/m^3)。None (既定) なら舗装の無い地盤として解く。
            目安は、交通量の多い道で 0.25 m・1300 m/s、生活道路で 0.10 m・800 m/s
            (Gribler et al. 2020)。

            ``method="haskell"`` かつ ``forward="thomson_haskell"`` のときだけ使える。
            ``n_layers`` と ``init_model`` は舗装の下の層を指し、``target_depth`` は地表からの
            深さのまま。結果のモデルは舗装を先頭に含む (``n_layers + 1`` 層)。断面の舗装の行は、
            推定値ではないので NaN にする。使った値は ``metadata["pavement"]`` に入る。
        layer_boundaries : sequence of float or None, default None
            ボーリングや貫入試験で分かっている層の境目の深さ [m] (地表から、浅い順)。
            指定すると、層をその深さだけで区切り、鉛直の平滑化を ``alpha_v`` の
            ``BOUNDARY_SMOOTHING_FACTOR`` 倍に弱める (横方向の拘束の強さは変えない)。
            None (既定) なら、``n_layers`` 層のなめらかなモデルで解く。

            最長波長の中央値の ``BOUNDARY_MAX_DEPTH_RATIO`` 倍より深い境目は、ピックから
            下の層の Vs を決められないので、使わずに警告する。1 つも残らなければ None と同じ。
            使った深さは ``metadata["layer_boundaries"]`` に入る。

            ``method="haskell"`` のときだけ使える。``init_model`` とは同時に指定できず、
            ``n_layers`` は使わない。深さは測線全体で 1 組で、境目が大きく変わる測線には
            向かない。減衰 LCI で確かめた設定で、独立 1D には鉛直の平滑化が無い。

        Returns
        -------
        method="wavelength"                         → Pseudo2DVsSection
            (target が単一 float でも K=1 の section を返す。逆解析を
             行わないため RayleighInversionResult に相当するものが無い)
        target が単一 float                         → RayleighInversionResult
        target が複数 + mode が "independent" に解決 → Pseudo2DVsSection
        target が複数 + mode が "lci_damped" に解決  → Pseudo2DVsSection
            (``metadata["lci"]`` に LCI の要約。既定の呼び出しの型は従来と同じ)
        return_intermediate=True                    → 中間物を含む dict
            (method="wavelength" では init_models は空リスト)
            (cmp_x / picks / qc / init_models に加え、各 CMP の分散エネルギー像
             res_maps / f_meshes / c_meshes を並列リストで含む。
             さらに picking_diagnosis / wavelength_section / rms_summary /
             mode_resolved / picking_mode_resolved。lci_result は減衰 LCI の
             ときに LCIProfileResult)
        """
        is_single = isinstance(target, (int, float)) and not isinstance(target, bool)

        if picking_mode not in _PICKING_MODES:
            raise ValueError(
                f"picking_mode must be one of {list(_PICKING_MODES)}; "
                f"got {picking_mode!r}"
            )
        if ridge_scan not in _RIDGE_SCANS:
            raise ValueError(
                f"ridge_scan must be one of {list(_RIDGE_SCANS)}; got {ridge_scan!r}"
            )
        if ridge_scan == "k" and picking_mode in ("auto", "manual"):
            raise ValueError(
                "ridge_scan='k' needs picking_mode 'recommended', 'ridge' or "
                f"'ridge_cmp'; got picking_mode={picking_mode!r}"
            )
        if mode == "lci":
            warnings.warn(_LCI_ALIAS_MESSAGE, FutureWarning, stacklevel=2)
            mode = "lci_damped"
        if mode not in _INVERSION_MODES:
            raise ValueError(
                f"mode must be one of {list(_INVERSION_MODES)}; got {mode!r}"
            )
        if method not in ("haskell", "wavelength"):
            raise ValueError(
                f"method must be 'haskell' or 'wavelength'; got {method!r}"
            )
        if cmp_mode not in ("cmp_cc", "cmp"):
            raise ValueError(
                f"cmp_mode must be 'cmp_cc' or 'cmp'; got {cmp_mode!r}"
            )
        if lambda_h_ratio is not None and not float(lambda_h_ratio) > 0:
            raise ValueError(
                f"lambda_h_ratio must be None or positive; got {lambda_h_ratio!r}"
            )
        if not float(alpha_v) > 0:
            raise ValueError(f"alpha_v must be positive; got {alpha_v!r}")
        if basement_vs is not None and not float(basement_vs) > 0:
            raise ValueError(
                f"basement_vs must be None or positive; got {basement_vs!r}"
            )
        if vp_rule not in VP_RULES:
            raise ValueError(
                f"vp_rule must be one of {list(VP_RULES)}; got {vp_rule!r}"
            )
        if vp_rule != "fixed" and method == "wavelength":
            warnings.warn(
                "vp_rule is ignored when method='wavelength' (no inversion is run)",
                stacklevel=2,
            )
        elif vp_rule == "empirical" and (
            init_model is not None
            or float(vp_vs_ratio) != float(np.sqrt(3.0))
            or float(rho) != 2000.0
        ):
            warnings.warn(
                "vp_rule='empirical' derives Vp and density from Vs; vp_vs_ratio, "
                "rho and the Vp / density of init_model are not used. Vp is always "
                "above 1290 m/s, which does not suit layers above the water table",
                stacklevel=2,
            )
        if init_vs_rule not in INIT_VS_RULES:
            raise ValueError(
                f"init_vs_rule must be one of {list(INIT_VS_RULES)}; "
                f"got {init_vs_rule!r}"
            )
        if init_vs_rule != "linear":
            if method == "wavelength":
                warnings.warn(
                    "init_vs_rule is ignored when method='wavelength' "
                    "(no inversion is run)",
                    stacklevel=2,
                )
            elif init_model is not None:
                warnings.warn(
                    "init_vs_rule is ignored because init_model is given",
                    stacklevel=2,
                )
            elif vp_rule == "fixed":
                warnings.warn(
                    "init_vs_rule='third_wavelength' with vp_rule='fixed' can "
                    "overestimate Vs even though the residual gets smaller, "
                    "especially below a shallow water table; consider "
                    "vp_rule='ratio' or 'empirical'",
                    stacklevel=2,
                )
        if mode == "lci_damped" and is_single:
            raise ValueError(
                "mode='lci_damped' needs multiple targets (laterally constrained "
                "inversion couples neighbouring CMPs); got a single target. "
                "Use mode='independent' for one target"
            )

        if (pavement_thickness is None) != (pavement_vs is None):
            raise ValueError(
                "pavement_thickness and pavement_vs must be given together"
            )
        fixed_top = None
        if pavement_thickness is not None:
            if method != "haskell" or forward != "thomson_haskell":
                raise ValueError(
                    "pavement_thickness / pavement_vs need method='haskell' and "
                    f"forward='thomson_haskell'; got method={method!r}, "
                    f"forward={forward!r}"
                )
            fixed_top = FixedTopLayerSolver(pavement_thickness, pavement_vs)
            if target_depth is not None:
                if float(target_depth) <= fixed_top.thickness:
                    raise ValueError(
                        f"target_depth ({target_depth!r}) must be deeper than the "
                        f"pavement ({pavement_thickness!r} m)"
                    )
                # モデルの深さ 0 は舗装の下面。地表から測った最深部を保つ
                target_depth = float(target_depth) - fixed_top.thickness

        if layer_boundaries is not None:
            layer_boundaries = [float(v) for v in layer_boundaries]
            if method != "haskell":
                raise ValueError("layer_boundaries needs method='haskell'")
            if init_model is not None:
                raise ValueError(
                    "layer_boundaries and init_model cannot be given together"
                )
            top = 0.0 if fixed_top is None else fixed_top.thickness
            if not (
                layer_boundaries
                and np.all(np.isfinite(layer_boundaries))
                and np.all(np.diff([top, *layer_boundaries]) > 0.0)
            ):
                raise ValueError(
                    "layer_boundaries must be finite depths in increasing order, "
                    f"deeper than {top:g} m; got {layer_boundaries!r}"
                )

        # cut_nyquist=None は picking_mode に応じて解決する (D-3)。
        # auto は従来どおり True (既存挙動を bit-for-bit 維持)、
        # manual と新しい 3 値は画像を切らずに帯外を pick 側の NaN マスクへ委ねる。
        cut_nyquist_resolved = (
            (picking_mode == "auto") if cut_nyquist is None else bool(cut_nyquist)
        )

        cmp_targets = self._resolve_targets(
            target,
            axis=axis,
            cmp_kwargs=cmp_kwargs,
            cmp_mode=cmp_mode,
            progress=progress,
        )

        collect_kwargs = dict(
            freq_range=freq_range,
            vel_range=vel_range,
            df=df,
            dc=dc,
            qc_min_energy_ratio=qc_min_energy_ratio,
            qc_continuity_rel_jump=qc_continuity_rel_jump,
            qc_max_secondary_peak_ratio=qc_max_secondary_peak_ratio,
            qc_min_valid_points=qc_min_valid_points,
            n_freq_resample=n_freq_resample,
            picking_mode=picking_mode,
            cut_nyquist=cut_nyquist_resolved,
            cmp_mode=cmp_mode,
        )
        diagnosis: Optional[Dict[str, Any]] = None
        if picking_mode in ("auto", "manual"):
            # 従来経路 (D-7)。_collect_picks_with_qc は変更しない。
            (
                cmp_x_list,
                picks_list,
                qc_results,
                res_maps,
                f_meshes,
                c_meshes,
            ) = self._collect_picks_with_qc(
                cmp_targets, progress=progress, **collect_kwargs
            )
        else:
            (
                cmp_x_list,
                picks_list,
                qc_results,
                res_maps,
                f_meshes,
                c_meshes,
                diagnosis,
            ) = self._collect_picks_recommended(
                cmp_targets,
                basement_vs=basement_vs,
                ridge_scan=ridge_scan,
                trim_picks=(
                    bool(trim_picks)
                    if trim_picks is not None
                    else method == "haskell" and mode != "independent" and not is_single
                ),
                progress=progress,
                **collect_kwargs,
            )

        notify(
            progress,
            "picking",
            len(cmp_targets),
            len(cmp_targets),
            qc_passed=len(picks_list),
            n_targets=len(cmp_targets),
        )

        if len(picks_list) == 0:
            raise RuntimeError(
                "No valid dispersion picks survived QC. "
                "Loosen QC thresholds (qc_*) or widen freq_range/vel_range."
            )

        # 手動ピック編集の差し替え (D-17)。判定 (diagnosis) は差し替えの影響を受けない。
        overridden_cmp_x: List[float] = []
        if picks_override:
            overridden_cmp_x = self._apply_picks_override(
                picks_override, cmp_x_list, picks_list, qc_results
            )

        mode_resolved, lambda_h_ratio_resolved = self._resolve_inversion_mode(
            mode,
            method=method,
            is_single=is_single,
            n_picks=len(picks_list),
            diagnosis_class=diagnosis["class"] if diagnosis is not None else None,
            lambda_h_ratio=lambda_h_ratio,
        )

        if method == "wavelength":
            _inv_total = 1
        elif mode_resolved == "independent":
            _inv_total = len(picks_list)
        else:
            _inv_total = int(max_iter)
        notify(
            progress,
            "inversion",
            0,
            _inv_total,
            method=method,
            mode=mode_resolved,
        )

        from src.inversion.rayleigh.section_wavelength import (
            WavelengthDepthSectionBuilder,
        )

        lci_damped_result: Optional[LCIProfileResult] = None
        if method == "wavelength":
            # 逆解析を行わない経路。初期モデルも forward solver も使わない。
            init_models = []
            inv_result = WavelengthDepthSectionBuilder.build(
                cmpx=np.asarray(cmp_x_list, dtype=float),
                picked_curves=picks_list,
                depth_factor=depth_factor,
                n_depth=n_layers,
                depth_range=depth_range,
                vp_vs_ratio=vp_vs_ratio,
                rho=rho,
            )
            wavelength_section: Optional[Pseudo2DVsSection] = inv_result
            notify(progress, "inversion", 1, 1)
        else:
            # 誤ったピックを除けなかった CMP は、共通の目的関数から外す (手で直した CMP は使う)
            skip: List[int] = []
            if mode_resolved == "lci_damped":
                skip = [
                    k
                    for k, (x, q) in enumerate(zip(cmp_x_list, qc_results))
                    if q.metadata.get("trim_fallback") and x not in overridden_cmp_x
                ]
                if len(skip) == len(picks_list):
                    skip = []
            solved = [k for k in range(len(picks_list)) if k not in set(skip)]
            solved_picks = [picks_list[k] for k in solved]
            if skip:
                warnings.warn(
                    f"{len(skip)} CMP(s) with untrimmed picks are left out of the "
                    "inversion and blank in the section: "
                    f"x = {', '.join(f'{cmp_x_list[k]:g}' for k in skip)} m. "
                    "Edit these picks by hand to include them",
                    stacklevel=2,
                )

            cell_bottom: Optional[float] = None
            if layer_boundaries is not None:
                layer_boundaries = self._usable_boundaries(
                    layer_boundaries, solved_picks
                )
            if layer_boundaries:
                bottom = (
                    top + target_depth
                    if target_depth is not None
                    else _median_max_wavelength(solved_picks) / 2.5
                )
                cell_bottom = max(float(bottom), 1.2 * layer_boundaries[-1])
                # λh/λv を同じ割合で上げ、横方向の拘束の強さを保つ
                alpha_v = float(alpha_v) * BOUNDARY_SMOOTHING_FACTOR
                if lambda_h_ratio_resolved is not None:
                    lambda_h_ratio_resolved /= BOUNDARY_SMOOTHING_FACTOR

            init_models = self._build_init_models(
                solved_picks,
                init_model=init_model,
                n_layers=n_layers,
                vp_vs_ratio=vp_vs_ratio,
                rho=rho,
                target_depth=target_depth,
                vp_rule=vp_rule,
                init_vs_rule=init_vs_rule,
                boundaries=(
                    [v - top for v in layer_boundaries] if layer_boundaries else None
                ),
            )
            if skip:
                # 外した CMP にも、並びをそろえるために隣の初期モデルを置く
                near = [
                    int(np.argmin(np.abs(np.asarray(solved) - k)))
                    for k in range(len(picks_list))
                ]
                init_models = [
                    init_models[j].copy_with_vs(init_models[j].vs.copy()) for j in near
                ]

            if mode_resolved == "lci_damped":
                if engine != "damped_lsq":
                    warnings.warn(
                        "engine argument is ignored when mode resolves to "
                        "'lci_damped' (DampedLCIEngine is fixed)",
                        stacklevel=2,
                    )
                inv_result, lci_damped_result = self._run_lci_damped_section(
                    cmp_x_list=cmp_x_list,
                    picks_list=picks_list,
                    init_models=init_models,
                    forward=forward if fixed_top is None else fixed_top,
                    misfit=misfit,
                    lambda_h_ratio=lambda_h_ratio_resolved,
                    alpha_v=alpha_v,
                    lambda_v=lambda_v,
                    lambda_h=lambda_h,
                    max_iter=max_iter,
                    rms_tol=rms_tol,
                    sensitivitycutoff=sensitivitycutoff,
                    confidence_normalization=confidence_normalization,
                    depth_fraction=depth_fraction,
                    depth_range=depth_range,
                    exclude=skip,
                    cell_bottom=cell_bottom,
                    progress=progress,
                )
                # 重みの明示指定があれば、実際に使った比に直っている
                lambda_h_ratio_resolved = inv_result.metadata["lci"]["lambda_h_ratio"]
            else:
                inv_result = self._run_inversion(
                    cmp_x_list=cmp_x_list,
                    picks_list=picks_list,
                    init_models=init_models,
                    is_single=is_single,
                    forward=forward if fixed_top is None else fixed_top,
                    misfit=misfit,
                    engine=engine,
                    max_iter=max_iter,
                    rms_tol=rms_tol,
                    lambda0=lambda0,
                    sensitivitycutoff=sensitivitycutoff,
                    confidence_normalization=confidence_normalization,
                    depth_fraction=depth_fraction,
                    depth_range=depth_range,
                    cell_bottom=cell_bottom,
                    progress=progress,
                )

            if mode_resolved == "lci_damped":
                _lci = lci_damped_result
                notify(
                    progress,
                    "inversion",
                    int(_lci.n_iter),
                    int(max_iter),
                    finished=True,
                    converged=bool(_lci.converged),
                    joint_rms=float(_lci.joint_rms_history[-1]),
                )
            else:
                _inv_done = max(_inv_total, 1)
                notify(progress, "inversion", _inv_done, _inv_done)

            # 規則が付いた init_model を渡された場合もあるので、実際のモデルから読む
            _rule = init_models[0].vp_rule
            inv_result.metadata["vp_rule"] = "fixed" if _rule is None else _rule.name
            inv_result.metadata["init_vs_rule"] = (
                init_vs_rule if init_model is None else "explicit"
            )
            inv_result.metadata["layer_boundaries"] = layer_boundaries or None
            if fixed_top is not None:
                inv_result.metadata["pavement"] = {
                    "thickness": fixed_top.thickness,
                    "vs": fixed_top.vs,
                    "vp": fixed_top.vp,
                    "rho": fixed_top.rho,
                }
                init_models = [fixed_top.full_model(m) for m in init_models]

            # I-A (波長-深度変換断面) は常に作る (D-12)。method="wavelength" と同じ引数。
            try:
                wavelength_section = WavelengthDepthSectionBuilder.build(
                    cmpx=np.asarray(cmp_x_list, dtype=float),
                    picked_curves=picks_list,
                    depth_factor=depth_factor,
                    n_depth=n_layers,
                    depth_range=depth_range,
                    vp_vs_ratio=vp_vs_ratio,
                    rho=rho,
                )
            except ValueError as e:
                warnings.warn(
                    f"wavelength-depth section (I-A) could not be built ({e}); "
                    "returning None for it",
                    stacklevel=2,
                )
                wavelength_section = None

        rms_summary = (
            None if method == "wavelength" else _rms_summary(inv_result, cmp_x_list)
        )

        if diagnosis is not None:
            diagnosis["lambda_h_ratio"] = lambda_h_ratio_resolved
            diagnosis["mode_resolved"] = mode_resolved
            diagnosis["overridden_cmp_x"] = overridden_cmp_x
            diagnosis["message_ja"] = _diagnosis_message_ja(diagnosis)
            if diagnosis["class"] == CLASS_FULL_LINE:
                warnings.warn(diagnosis["message_ja"], RuntimeWarning, stacklevel=2)

        if (show or save_name) and isinstance(inv_result, Pseudo2DVsSection):
            self._run_with_plot(inv_result, show=show, save_name=save_name)

        if plot_dispersion_fit and (show or dispersion_fit_dir):
            self._run_with_dispersion_fit_plot(
                cmp_x_list=cmp_x_list,
                qc_results=qc_results,
                res_maps=res_maps,
                f_meshes=f_meshes,
                c_meshes=c_meshes,
                inv_result=inv_result,
                show=show,
                dispersion_fit_dir=dispersion_fit_dir,
            )

        if return_intermediate:
            out: Dict[str, Any] = {
                "result": inv_result,
                "section": inv_result if isinstance(inv_result, Pseudo2DVsSection) else None,
                "lci_result": lci_damped_result,
                "single_result": (
                    inv_result if isinstance(inv_result, RayleighInversionResult) else None
                ),
                "cmp_x": cmp_x_list,
                "picks": picks_list,
                "qc": qc_results,
                "init_models": init_models,
                "res_maps": res_maps,
                "f_meshes": f_meshes,
                "c_meshes": c_meshes,
                "picking_diagnosis": diagnosis,
                "wavelength_section": wavelength_section,
                "rms_summary": rms_summary,
                "mode_resolved": mode_resolved,
                "picking_mode_resolved": picking_mode,
            }
            if diagnosis is None:
                # 診断情報が無い経路 (auto / manual) でも差し替えた target を残す
                out["overridden_cmp_x"] = overridden_cmp_x
            return out

        meta = getattr(inv_result, "metadata", None)
        if isinstance(meta, dict):
            meta["picking_diagnosis"] = diagnosis
            if wavelength_section is not inv_result:
                meta["wavelength_section"] = wavelength_section
        return inv_result

    # -----------------------------------------------------------------
    #  Internal helpers for rayleigh_inversion()
    # -----------------------------------------------------------------

    def _resolve_targets(
        self,
        target: Union[None, float, Sequence[float], Literal["all"]],
        *,
        axis: str,
        cmp_kwargs: Optional[dict],
        cmp_mode: Literal["cmp_cc", "cmp"] = "cmp_cc",
        progress: Optional[ProgressCallback] = None,
    ) -> List[float]:
        """target 引数を CMP x 位置のリストに正規化する。

        ``cmp_mode="cmp_cc"`` (既定):
            ``self.cmp_cc_targets`` を CMP 位置集合として使う。未計算なら
            ``cmp_cc(axis=axis, **cmp_kwargs)`` を自動実行する (警告あり)。
            ``cmp_gathering`` は **呼ばない** (幾何を混ぜないため)。
        ``cmp_mode="cmp"`` (legacy):
            従来どおり ``self.targets`` を使い、未設定なら ``cmp_gathering``
            を自動実行する。

        float / Sequence[float] は当該モードの CMP 位置への最近傍スナップを行い、
        スナップ差が CMP 間隔の半分を超える場合は警告を出す。
        """
        if cmp_mode == "cmp_cc":
            existing = getattr(self, "cmp_cc_targets", None)
            if existing is None or len(np.asarray(existing).ravel()) == 0:
                defaults = dict(
                    axis=axis,
                    show=False,
                    save_name=None,
                )
                # promote_to_cmp は既定 False のまま。CMP-CC は自前の
                # self.cmp_cc_* 名前空間に留め、self.cmp を上書きしない。
                if cmp_kwargs:
                    defaults.update(cmp_kwargs)
                warnings.warn(
                    "cmp_mode='cmp_cc': CMP-CC gathers are not built yet; "
                    f"running cmp_cc(axis={defaults.get('axis')!r}) with default "
                    "parameters. Call cmp_cc(...) explicitly beforehand to control "
                    "pair selection / binning / normalization.",
                    stacklevel=3,
                )
                self.cmp_cc(**defaults, progress=progress)

            all_targets = np.asarray(self.cmp_cc_targets, dtype=float)
            if all_targets.size == 0:
                raise RuntimeError(
                    "self.cmp_cc_targets is empty; cmp_cc produced no CMP-CC "
                    "pseudo gathers (loosen min_fold / min_traces / offset_range)"
                )
        elif cmp_mode == "cmp":
            if not hasattr(self, "targets"):
                defaults = dict(
                    axis=axis,
                    closs_corr=False,
                    integrate=False,
                    average=True,
                    show=False,
                    save_name=None,
                )
                if cmp_kwargs:
                    defaults.update(cmp_kwargs)
                self.cmp_gathering(**defaults)

            all_targets = np.asarray(self.targets, dtype=float)
            if all_targets.size == 0:
                raise RuntimeError(
                    "self.targets is empty; cmp_gathering produced no CMPs"
                )
        else:
            raise ValueError(
                f"cmp_mode must be 'cmp_cc' or 'cmp'; got {cmp_mode!r}"
            )

        if target is None or (isinstance(target, str) and target == "all"):
            return [float(t) for t in all_targets]

        cmp_interval = (
            float(np.median(np.diff(all_targets))) if all_targets.size >= 2 else 0.0
        )
        snap_tol = 0.5 * cmp_interval if cmp_interval > 0 else float("inf")

        def _snap(x: float) -> float:
            idx = int(np.argmin(np.abs(all_targets - x)))
            snapped = float(all_targets[idx])
            if abs(snapped - x) > snap_tol:
                warnings.warn(
                    f"target={x} snapped to nearest CMP {snapped} "
                    f"(distance {abs(snapped - x):.3f} > half CMP interval {snap_tol:.3f})",
                    stacklevel=3,
                )
            return snapped

        if isinstance(target, (int, float)) and not isinstance(target, bool):
            return [_snap(float(target))]

        if isinstance(target, Sequence) and not isinstance(target, str):
            return [_snap(float(x)) for x in target]

        raise TypeError(
            f"target must be None / 'all' / float / Sequence[float]; "
            f"got {type(target).__name__}"
        )

    def _collect_picks_with_qc(
        self,
        cmp_targets: List[float],
        *,
        freq_range: Tuple[float, float],
        vel_range: Tuple[float, float],
        df: float,
        dc: float,
        qc_min_energy_ratio: float,
        qc_continuity_rel_jump: float,
        qc_max_secondary_peak_ratio: float,
        qc_min_valid_points: int,
        n_freq_resample: Optional[int],
        picking_mode: str = "auto",
        cut_nyquist: bool = True,
        cmp_mode: Literal["cmp_cc", "cmp"] = "cmp_cc",
        progress: Optional[ProgressCallback] = None,
    ) -> Tuple[
        List[float],
        List[PickedDispersionCurve],
        List[DispersionPickQCResult],
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
    ]:
        """各 target に dispersion_curve + QC を適用し、有効ピックのみ蓄積する。

        n_freq_resample が非 None の場合、QC 後の picked.f/c を均等周波数グリッドに
        線形リサンプリングする (高周波帯で QC により疎になったピックを正規化)。

        cmp_x_list / picks_list / qc_results に加え、各 CMP の分散エネルギー像
        res_maps と対応する周波数・速度軸 f_meshes / c_meshes を並列リストで返す。
        これらは分散フィット画像 (rayleigh_dispersion_fit_image) の入力として用いる。
        4 リストは同一の有効 CMP 順で整合する。

        gather の選択 (``cmp_mode``):
          ``"cmp_cc"`` (既定) は ``dispersion_curve(gather="cc")`` を呼び、
          CMP-CC pseudo gather (フルオフセット) を入力にする。
          ``"cmp"`` は ``gather="cmp"`` (ハーフオフセット) で従来どおり。
          QC / Nyquist 帯に渡す dx・N は当該 gather の幾何から取る:
          CMP-CC では dx = ``self.cmp_cc_interval`` (全 pseudo gather 通しの
          オフセット間隔中央値) を優先し、取れない場合のみ
          ``dispersion_curve`` が返した当該 gather の平均オフセット間隔に
          フォールバックする。N は常に ``dispersion_curve`` が返す
          gather のトレース数。

        Nyquist 帯マスク (auto / manual 共通):
          ピック曲線のうち c_min(f) 〜 c_max(f) および速度グリッド範囲を外れた点を
          NaN 化し、最長の連続有効区間のみを残して ``PickedDispersionCurve`` を
          再構築する。``cut_nyquist=True`` の auto path では QC の Step B2 が既に
          帯外を落としているためほぼ no-op になる。NaN は本メソッド内部に留まる。

        manual mode:
          ``qc.picked`` が None (QC が min_valid_points に満たなかった) でも GUI を
          起動する。確定した 2 点以上のアンカーは ``piecewise_linear_extrapolate``
          で f_mesh 上に densify される (内側は区分線形、外側は端 2 点の傾きで外挿)。
        """
        cmp_x_list: List[float] = []
        picks_list: List[PickedDispersionCurve] = []
        qc_results: List[DispersionPickQCResult] = []
        res_maps: List[np.ndarray] = []
        f_meshes: List[np.ndarray] = []
        c_meshes: List[np.ndarray] = []

        # gather 種別。"cc" は CMP-CC pseudo gather (full offset, scale=1.0)、
        # "cmp" は従来の CMP gather (half offset, scale=2.0)。
        gather_type = "cc" if cmp_mode == "cmp_cc" else "cmp"
        # CMP-CC の代表オフセット間隔 (全 pseudo gather 通しの中央値)。
        # QC / Nyquist 帯の dx として per-target 値より優先する。
        cc_interval = None
        if gather_type == "cc":
            _cc_iv = getattr(self, "cmp_cc_interval", None)
            if _cc_iv is not None and np.isfinite(_cc_iv) and float(_cc_iv) > 0:
                cc_interval = float(_cc_iv)
        cc_dx_mismatch_warned = False

        for cmp_idx, tgt in enumerate(cmp_targets):
            notify(
                progress,
                "picking",
                cmp_idx,
                len(cmp_targets),
                qc_passed=len(picks_list),
            )
            # return_amplitude=True では 6-tuple が返る。ただし
            # dispersion_curve を差し替えている呼び出し側 (テストダブル等) が
            # 旧 5-tuple を返す可能性があるため、両方を受ける。
            _disp = self.dispersion_curve(
                tgt,
                freq=list(freq_range),
                c=list(vel_range),
                df=df,
                dc=dc,
                show=False,
                cut_nyquist=cut_nyquist,
                zeropadding = 16384*8,
                return_amplitude=True,
                gather=gather_type,
            )
            res, f_mesh, c_mesh, dx_cmp, n_sensors_cmp = _disp[:5]
            amp_cmp = _disp[5] if len(_disp) > 5 else None
            if res is None:
                warnings.warn(
                    f"CMP {tgt}: dispersion_curve failed (insufficient traces); skipped",
                    stacklevel=3,
                )
                continue

            dx_arg = dx_cmp if (not np.isnan(dx_cmp) and dx_cmp > 0) else None

            # CMP-CC では QC / Nyquist の dx を CMP-CC 幾何 (全 pseudo gather 通しの
            # オフセット間隔中央値) に揃える。dispersion_curve が返す
            # per-target 値は当該 gather の平均間隔であり、オフセット分布が
            # 疎な gather では外れ値になりうる。
            if cc_interval is not None:
                if (
                    dx_arg is not None
                    and not cc_dx_mismatch_warned
                    and abs(dx_arg - cc_interval) > 0.5 * cc_interval
                ):
                    cc_dx_mismatch_warned = True
                    warnings.warn(
                        f"CMP-CC: gather offset spacing at CMP {tgt} "
                        f"({dx_arg:.4g} m) deviates from self.cmp_cc_interval "
                        f"({cc_interval:.4g} m) by more than 50%; using "
                        "self.cmp_cc_interval for the Nyquist band. Check the "
                        "offset binning (round_offset / offset_tol) if this is "
                        "unexpected. (warned once per call)",
                        stacklevel=3,
                    )
                dx_arg = cc_interval

            nr_arg = (
                int(n_sensors_cmp)
                if (n_sensors_cmp is not None and n_sensors_cmp > 0)
                else None
            )

            qc = quality_control_dispersion_pick(
                res,
                f_mesh,
                c_mesh,
                dx=dx_arg,
                n_receivers=nr_arg,
                min_energy_ratio=qc_min_energy_ratio,
                continuity_rel_jump=qc_continuity_rel_jump,
                max_secondary_peak_ratio=qc_max_secondary_peak_ratio,
                min_valid_points=qc_min_valid_points,
                # 正規化前振幅を渡し、energy QC を「その周波数に震源エネルギーが
                # あるか」で判定させる。位相シフト法の像は周波数ごとに単位振幅へ
                # 正規化されており、像だけでは信号帯とノイズ帯を区別できない。
                amplitude_spectrum=amp_cmp,
            )

            # auto では QC が有効点を作れなければ従来どおり skip。
            # manual では GUI でゼロから引き直せるため、picked=None でも続行する。
            if qc.picked is None and picking_mode != "manual":
                warnings.warn(
                    f"CMP {tgt}: QC produced no valid points; skipped",
                    stacklevel=3,
                )
                continue

            f_grid = np.asarray(f_mesh, dtype=float).ravel()
            c_grid = np.asarray(c_mesh, dtype=float).ravel()
            pick_mode_id = qc.picked.mode if qc.picked is not None else 0

            # manual mode: auto-pick + QC の結果を初期曲線として GUI 起動
            if picking_mode == "manual":
                n_total = len(cmp_targets)
                init_f, init_c = self._manual_initial_curve(qc, f_grid)
                try:
                    picked_f, picked_c = self.rayleigh_manual_pick_gui(
                        res,
                        f_mesh,
                        c_mesh,
                        initial_f=init_f,
                        initial_c=init_c,
                        data_index=cmp_idx + 1,
                        n_data=n_total,
                        tgt=tgt,
                        min_valid_points=qc_min_valid_points,
                        c_min_valid=qc.c_min_valid,
                        c_max_valid=qc.c_max_valid,
                    )
                except ValueError as e:
                    warnings.warn(
                        f"CMP {tgt}: manual dispersion picking "
                        f"cancelled/failed ({e}); skipped",
                        stacklevel=3,
                    )
                    continue

                # アンカー (>=2 点) を f_mesh 上へ densify。
                # 内側は区分線形補間、外側は端 2 点の傾きによる線形補外。
                try:
                    f_dense = f_grid
                    c_dense = piecewise_linear_extrapolate(
                        picked_f, picked_c, f_dense
                    )
                except ValueError as e:
                    warnings.warn(
                        f"CMP {tgt}: manual picks could not be interpolated "
                        f"({e}); skipped",
                        stacklevel=3,
                    )
                    continue
                # アンカーは手動なので QC 由来の per-point c_std は持たない。
                # QC が c_std を作れていた場合のみ f_dense 上へ内挿して引き継ぐ。
                c_std_dense = self._interp_c_std(qc.picked, f_dense)
            else:
                f_dense = np.asarray(qc.picked.f, dtype=float)
                c_dense = np.asarray(qc.picked.c, dtype=float)
                c_std_dense = (
                    np.asarray(qc.picked.c_std, dtype=float)
                    if qc.picked.c_std is not None
                    else None
                )

            # --- Nyquist 帯マスク (auto / manual 共通) ---
            # 帯外 / 速度グリッド外を NaN 化し、最長の連続有効区間のみを残す。
            # 穴を跨いだ後段 np.interp の橋渡しを防ぐため run 抽出まで行う。
            c_dense = _mask_outside_nyquist_band(
                f_dense,
                c_dense,
                dx=dx_arg,
                n_receivers=nr_arg,
                c_range=(
                    (float(c_grid[0]), float(c_grid[-1]))
                    if c_grid.size >= 2
                    else None
                ),
            )
            valid = (
                np.isfinite(f_dense)
                & np.isfinite(c_dense)
                & (f_dense > 0)
                & (c_dense > 0)
            )
            valid = _longest_true_run(valid)
            if int(np.count_nonzero(valid)) < 2:
                warnings.warn(
                    f"CMP {tgt}: fewer than 2 dispersion points remain inside the "
                    "Nyquist band after masking; skipped",
                    stacklevel=3,
                )
                continue

            # NaN を落として PickedDispersionCurve を再構築 (常に NaN-free)。
            qc.picked = PickedDispersionCurve(
                f=f_dense[valid],
                c=c_dense[valid],
                c_std=c_std_dense[valid] if c_std_dense is not None else None,
                mode=pick_mode_id,
            )
            # 帯外を含む densify 前後の曲線を診断用に退避しておく
            # (fit image / デバッグ側は np.isfinite guard 済み)。
            qc.metadata["dense_f"] = f_dense
            qc.metadata["dense_c"] = c_dense
            qc.metadata["nyquist_masked_points"] = int(
                np.count_nonzero(~np.isfinite(c_dense))
            )
            # どの gather 幾何で QC / Nyquist を掛けたかを診断用に残す。
            qc.metadata["cmp_mode"] = cmp_mode
            qc.metadata["gather"] = gather_type
            qc.metadata["qc_dx"] = dx_arg
            qc.metadata["qc_n_receivers"] = nr_arg

            if n_freq_resample is not None:
                f_raw = np.asarray(qc.picked.f, dtype=float)
                c_raw = np.asarray(qc.picked.c, dtype=float)
                n_rs = min(int(n_freq_resample), f_raw.size)
                f_rs = np.linspace(f_raw[0], f_raw[-1], n_rs)
                c_rs = np.interp(f_rs, f_raw, c_raw)
                cstd_rs = (
                    np.interp(f_rs, f_raw, qc.picked.c_std)
                    if qc.picked.c_std is not None
                    else None
                )
                qc.picked = PickedDispersionCurve(
                    f=f_rs, c=c_rs, c_std=cstd_rs, mode=qc.picked.mode
                )

            # 最終ガード: 空ピック / 非正周波数 / 非正速度 は forward で
            # ZeroDivisionError を起こすため inversion 対象から外す。
            pf = np.asarray(qc.picked.f, dtype=float)
            pc = np.asarray(qc.picked.c, dtype=float)
            if pf.size == 0 or pc.size == 0:
                warnings.warn(
                    f"CMP {tgt}: picked dispersion curve is empty "
                    "after QC/resample; skipped",
                    stacklevel=3,
                )
                continue
            nonpos = (
                np.any(pf <= 0)
                | np.any(pc <= 0)
                | np.any(~np.isfinite(pf))
                | np.any(~np.isfinite(pc))
            )
            if nonpos:
                fm = float(np.min(pf)) if pf.size else float("nan")
                cm = float(np.min(pc)) if pc.size else float("nan")
                warnings.warn(
                    f"CMP {tgt}: picked dispersion curve contains "
                    "non-positive or non-finite points "
                    f"(f_min={fm:.6g}, c_min={cm:.6g}); skipped",
                    stacklevel=3,
                )
                continue

            cmp_x_list.append(float(tgt))
            picks_list.append(qc.picked)
            qc_results.append(qc)
            res_maps.append(res)
            f_meshes.append(f_mesh)
            c_meshes.append(c_mesh)

        return cmp_x_list, picks_list, qc_results, res_maps, f_meshes, c_meshes

    def _collect_picks_recommended(
        self,
        cmp_targets: List[float],
        *,
        freq_range: Tuple[float, float],
        vel_range: Tuple[float, float],
        df: float,
        dc: float,
        qc_min_energy_ratio: float,
        qc_continuity_rel_jump: float,
        qc_max_secondary_peak_ratio: float,
        qc_min_valid_points: int,
        n_freq_resample: Optional[int],
        picking_mode: str,
        cut_nyquist: bool,
        cmp_mode: Literal["cmp_cc", "cmp"] = "cmp_cc",
        basement_vs: Optional[float] = None,
        ridge_scan: Literal["f", "k"] = "f",
        trim_picks: bool = False,
        progress: Optional[ProgressCallback] = None,
    ) -> Tuple[
        List[float],
        List[PickedDispersionCurve],
        List[DispersionPickQCResult],
        List[np.ndarray],
        List[np.ndarray],
        List[np.ndarray],
        Dict[str, Any],
    ]:
        """レポート p83 の推奨手順でピッキングする (picking_mode="recommended"/"ridge"/"ridge_cmp")。

        ``_collect_picks_with_qc`` の auto / manual 経路は変えずに、別のメソッドとして
        2 段で処理する (D-7)。

        1 段目 (CMP ごと):
          ``dispersion_curve`` の呼び方・dx と N の決め方・QC の引数は
          ``_collect_picks_with_qc`` と同じ。QC は ``c_raw`` / 有効域 / ``c_std`` を
          得るために呼ぶ (``qc.picked`` が None でも飛ばさない)。エネルギー帯
          ``energetic_band(amp, qc_min_energy_ratio)`` の内側で P-C
          (``track_fundamental``、帯内の ``argmax(amp)`` を起点) を作る。
          ``amp`` が無ければ全帯域・中央を起点にし、警告を 1 回出す (D-5)。
          dx か N が取れない CMP は警告して飛ばす。
          ``ridge_scan="k"`` なら、同じ波形 (``_get_data`` と cc のトレース除外) を読み直して
          P-K (``fixed_k_ridge``) の稜線も作り、``pick_ridge`` に入れる (採れなければ P-C)。
          ``"f"`` なら ``pick_ridge`` は P-C の稜線そのもの (D-33、D-34)。

        基盤 Vs (D-31):
          ``basement_vs`` があればその値 (出どころ "user")、無ければ
          ``estimate_basement_vs`` の概算 ("estimated")、それも無ければ None
          (型は "unknown")。概算は利用者の値があっても計算して診断情報に残す。

        判定とピッキング:
          CMP ごとに ``scan_high_velocity_argmax``、全体で
          ``classify_lateral_heterogeneity``。走査は ``ridge_scan`` によらず P-C の稜線を使う。
          "recommended" は型に応じて
          "ridge" (P-C) か "ridge_cmp" (P-C + P-E) を選ぶ (D-9)。P-E
          (``enforce_cmp_consistency``) は CMP が 3 本以上のときだけ掛け、
          落ちた CMP は除外して警告 1 回と ``pe_dropped_cmp_x`` に残す (D-16)。

        2 段目 (CMP ごと):
          分枝の f / c を ``_collect_picks_with_qc`` と同じ順序・同じ条件で後処理する
          (帯マスク → 最長区間 → 再構築 → metadata → n_freq_resample → 最終ガード)。
          ``trim_picks`` なら最長区間のあとに ``trim_steep_ends`` を掛ける。
          分枝は ``pick_ridge`` (P-E を掛けたあと)。
          ``c_std`` は QC ピックから内挿する (D-6)。``qc.picked`` は P-C / P-E の
          ピックで置き換え、``qc.c_raw`` などは QC のまま残す。metadata には既存の
          キーに加えて ``picking_method``、``energetic_band`` ([f_lo, f_hi] Hz)、
          ``high_c_hits`` ({"f": [...], "c": [...]}) を入れる。``ridge_scan="k"`` のときだけ
          ``ridge_scan``、``pk_seed`` ("dominant" / "sharpest" / None)、``pk_fallback``
          (None / "n_receivers" / "no_seed" / "too_short" / "no_traces")、``pk_energy_band_hz``
          ([f_lo, f_hi] Hz か None)、``pk_n_raw`` も入れる (``"f"`` では足さない)。

        Returns
        -------
        ``_collect_picks_with_qc`` と同じ 6 リストに、診断情報の dict
        (plan.md §9.3 のキー。``lambda_h_ratio`` / ``mode_resolved`` /
        ``overridden_cmp_x`` / ``message_ja`` は呼び出し側で埋める) を足した 7 個。
        """
        cmp_x_list: List[float] = []
        picks_list: List[PickedDispersionCurve] = []
        qc_results: List[DispersionPickQCResult] = []
        res_maps: List[np.ndarray] = []
        f_meshes: List[np.ndarray] = []
        c_meshes: List[np.ndarray] = []

        gather_type = "cc" if cmp_mode == "cmp_cc" else "cmp"
        cc_interval = None
        if gather_type == "cc":
            _cc_iv = getattr(self, "cmp_cc_interval", None)
            if _cc_iv is not None and np.isfinite(_cc_iv) and float(_cc_iv) > 0:
                cc_interval = float(_cc_iv)
        cc_dx_mismatch_warned = False
        amp_missing_warned = False

        # ---------------- 1 段目: 分散像・QC・P-C を全 CMP 分そろえる ----------------
        stage1: List[Dict[str, Any]] = []
        switched_x: List[float] = []
        for _pk_idx, tgt in enumerate(cmp_targets):
            notify(progress, "picking", _pk_idx, len(cmp_targets))
            _disp = self.dispersion_curve(
                tgt,
                freq=list(freq_range),
                c=list(vel_range),
                df=df,
                dc=dc,
                show=False,
                cut_nyquist=cut_nyquist,
                zeropadding = 16384*8,
                return_amplitude=True,
                gather=gather_type,
            )
            res, f_mesh, c_mesh, dx_cmp, n_sensors_cmp = _disp[:5]
            amp_cmp = _disp[5] if len(_disp) > 5 else None
            if res is None:
                warnings.warn(
                    f"CMP {tgt}: dispersion_curve failed (insufficient traces); skipped",
                    stacklevel=3,
                )
                continue

            dx_arg = dx_cmp if (not np.isnan(dx_cmp) and dx_cmp > 0) else None
            if cc_interval is not None:
                if (
                    dx_arg is not None
                    and not cc_dx_mismatch_warned
                    and abs(dx_arg - cc_interval) > 0.5 * cc_interval
                ):
                    cc_dx_mismatch_warned = True
                    warnings.warn(
                        f"CMP-CC: gather offset spacing at CMP {tgt} "
                        f"({dx_arg:.4g} m) deviates from self.cmp_cc_interval "
                        f"({cc_interval:.4g} m) by more than 50%; using "
                        "self.cmp_cc_interval for the Nyquist band. Check the "
                        "offset binning (round_offset / offset_tol) if this is "
                        "unexpected. (warned once per call)",
                        stacklevel=3,
                    )
                dx_arg = cc_interval

            nr_arg = (
                int(n_sensors_cmp)
                if (n_sensors_cmp is not None and n_sensors_cmp > 0)
                else None
            )

            qc = quality_control_dispersion_pick(
                res,
                f_mesh,
                c_mesh,
                dx=dx_arg,
                n_receivers=nr_arg,
                min_energy_ratio=qc_min_energy_ratio,
                continuity_rel_jump=qc_continuity_rel_jump,
                max_secondary_peak_ratio=qc_max_secondary_peak_ratio,
                min_valid_points=qc_min_valid_points,
                amplitude_spectrum=amp_cmp,
            )

            if dx_arg is None or nr_arg is None:
                warnings.warn(
                    f"CMP {tgt}: gather offset spacing or receiver count is not "
                    "available; ridge picking needs both; skipped",
                    stacklevel=3,
                )
                continue

            f_grid = np.asarray(f_mesh, dtype=float).ravel()
            c_grid = np.asarray(c_mesh, dtype=float).ravel()
            # 向きを (n_f, n_c) にそろえる (QC の Step A と同じ判定: (n_f, n_c) を優先)
            res_fc = np.asarray(res, dtype=float)
            if res_fc.shape != (f_grid.size, c_grid.size):
                res_fc = res_fc.T

            amp_arr = None
            if amp_cmp is not None:
                amp_arr = np.asarray(amp_cmp, dtype=float).ravel()
                if amp_arr.shape != (f_grid.size,):
                    amp_arr = None
            if amp_arr is None:
                if not amp_missing_warned:
                    amp_missing_warned = True
                    warnings.warn(
                        "dispersion_curve returned no amplitude spectrum; ridge "
                        "picking uses the whole frequency band and starts from its "
                        "centre (warned once per call)",
                        stacklevel=3,
                    )
                i0, i1 = 0, int(f_grid.size)
                start_index = None
            else:
                i0, i1 = energetic_band(amp_arr, qc_min_energy_ratio)
                start_index = int(np.argmax(amp_arr[i0:i1]))

            ridge = track_fundamental(
                res_fc[i0:i1],
                f_grid[i0:i1],
                c_grid,
                dx=dx_arg,
                n_receivers=nr_arg,
                c_max_limit=float(c_grid[-1]),
                start_index=start_index,
            )
            pick_ridge = ridge
            pk_meta = None
            if ridge_scan == "k":
                pick_ridge, pk_meta = self._fixed_k_pick_ridge(
                    tgt, gather_type, f_grid, c_grid,
                    dx=dx_arg, nr=nr_arg, amp=amp_arr, res_fc=res_fc,
                    band=(int(i0), int(i1)),
                )
                if pick_ridge is None:
                    pick_ridge = ridge
            elif trim_picks and amp_arr is not None:
                # 最終ピックは最も遅い区間から取る。見つからない CMP だけ ridge を使う。
                # 判定 (走査・型・基盤 Vs) に使う ridge は替えない。
                segment = slowest_segment(
                    res_fc, f_grid, c_grid, amp_arr, dx=dx_arg, n_receivers=nr_arg,
                    energy_ratio=qc_min_energy_ratio,
                )
                if segment is not None and not (
                    ridge.n > 0
                    and slower_below(
                        ridge, segment,
                        f_start=self._trim_start_frequency(
                            f_grid[i0:i1], amp_arr[i0:i1], ridge.f
                        ),
                    )
                ):
                    pick_ridge = segment
                    if not follows_segment(ridge, segment):
                        switched_x.append(float(tgt))
            stage1.append(
                dict(
                    tgt=float(tgt), res=res, res_fc=res_fc, f_mesh=f_mesh,
                    c_mesh=c_mesh, f_grid=f_grid, c_grid=c_grid, amp=amp_arr,
                    band=(int(i0), int(i1)), ridge=ridge, qc=qc,
                    dx=dx_arg, nr=nr_arg, pick_ridge=pick_ridge, pk_meta=pk_meta,
                )
            )

        xs = [s["tgt"] for s in stage1]

        # ---------------- 基盤 Vs の解決 (D-31) ----------------
        estimate = None
        with_ridge = [s for s in stage1 if s["ridge"].n > 0]
        if with_ridge:
            f0, c0 = with_ridge[0]["f_grid"], with_ridge[0]["c_grid"]
            same_grid = [
                s for s in with_ridge
                if np.array_equal(s["f_grid"], f0) and np.array_equal(s["c_grid"], c0)
            ]
            if len(same_grid) < len(with_ridge):
                warnings.warn(
                    "dispersion images do not share one (f, c) grid; the basement Vs "
                    f"estimate uses {len(same_grid)} of {len(with_ridge)} CMPs",
                    stacklevel=3,
                )
            estimate = estimate_basement_vs(
                [s["res_fc"] for s in same_grid],
                f0,
                c0,
                [s["amp"] for s in same_grid],
                [s["ridge"] for s in same_grid],
                cmp_x=[s["tgt"] for s in same_grid],
            )
        if basement_vs is not None:
            bvs, bvs_source = float(basement_vs), "user"
        elif estimate is not None and estimate.value is not None:
            bvs, bvs_source = float(estimate.value), "estimated"
        else:
            bvs, bvs_source = None, None

        # ---------------- 走査と判定 ----------------
        hits = []
        for s in stage1:
            amp_scan = s["amp"] if s["amp"] is not None else np.ones(s["f_grid"].size)
            hits.append(
                scan_high_velocity_argmax(
                    s["res_fc"],
                    s["f_grid"],
                    s["c_grid"],
                    amp_scan,
                    cmp_x=s["tgt"],
                    dx=s["dx"],
                    n_receivers=s["nr"],
                    basement_vs=bvs,
                    ridge=s["ridge"],
                    energy_ratio=qc_min_energy_ratio,
                )
            )
        diag = classify_lateral_heterogeneity(hits, basement_vs=bvs)

        picking_used = (
            diag.recommended_picking() if picking_mode == "recommended" else picking_mode
        )

        # ---------------- P-E (D-16) ----------------
        ridges: List[Optional[RidgeBranch]] = [s["pick_ridge"] for s in stage1]
        pe_dropped: List[float] = []
        if picking_used == "ridge_cmp":
            if len(stage1) >= 3:
                pe_out, _ = enforce_cmp_consistency(ridges, xs)
                pe_dropped = [
                    x for x, before, after in zip(xs, ridges, pe_out)
                    if after is None and before is not None and before.n > 0
                ]
                ridges = pe_out
                if pe_dropped:
                    warnings.warn(
                        f"CMP consistency check (P-E) dropped {len(pe_dropped)} CMP(s): "
                        f"x = {', '.join(f'{x:g}' for x in pe_dropped)} m",
                        stacklevel=3,
                    )
            else:
                warnings.warn(
                    f"CMP consistency check (P-E) needs 3 or more CMPs "
                    f"(got {len(stage1)}); skipped and ridge picking is used",
                    stacklevel=3,
                )
                picking_used = "ridge"

        # ---------------- 2 段目: 後処理 (_collect_picks_with_qc と同じ順序・条件) ----------------
        trim_fallback_x: List[float] = []
        for s, ridge, hit in zip(stage1, ridges, hits):
            tgt = s["tgt"]
            if ridge is None:
                if tgt in pe_dropped:
                    continue
                ridge = RidgeBranch(f=np.empty(0), c=np.empty(0), amp=np.empty(0))
            qc = s["qc"]
            dx_arg, nr_arg = s["dx"], s["nr"]
            f_grid, c_grid = s["f_grid"], s["c_grid"]

            pick_mode_id = qc.picked.mode if qc.picked is not None else 0
            f_dense = np.asarray(ridge.f, dtype=float)
            c_dense = np.asarray(ridge.c, dtype=float)
            c_std_dense = self._interp_c_std(qc.picked, f_dense)

            c_dense = _mask_outside_nyquist_band(
                f_dense,
                c_dense,
                dx=dx_arg,
                n_receivers=nr_arg,
                c_range=(
                    (float(c_grid[0]), float(c_grid[-1]))
                    if c_grid.size >= 2
                    else None
                ),
            )
            valid = (
                np.isfinite(f_dense)
                & np.isfinite(c_dense)
                & (f_dense > 0)
                & (c_dense > 0)
            )
            valid = _longest_true_run(valid)
            if int(np.count_nonzero(valid)) < 2:
                warnings.warn(
                    f"CMP {tgt}: fewer than 2 dispersion points remain inside the "
                    "Nyquist band after masking; skipped",
                    stacklevel=3,
                )
                continue

            i0, i1 = s["band"]
            if trim_picks:
                idx = np.flatnonzero(valid)
                keep, fell_back = trim_steep_ends(
                    f_dense[idx],
                    c_dense[idx],
                    f_start=self._trim_start_frequency(
                        f_grid[i0:i1],
                        s["amp"][i0:i1] if s["amp"] is not None else None,
                        f_dense[idx],
                    ),
                )
                kept = np.flatnonzero(keep)
                valid[idx[~keep]] = False
                qc.metadata["trim_n_low"] = int(kept[0])
                qc.metadata["trim_n_high"] = int(idx.size - 1 - kept[-1])
                qc.metadata["trim_fallback"] = bool(fell_back)
                qc.metadata["slowest_segment"] = float(tgt) in switched_x
                if fell_back:
                    trim_fallback_x.append(float(tgt))

            qc.picked = PickedDispersionCurve(
                f=f_dense[valid],
                c=c_dense[valid],
                c_std=c_std_dense[valid] if c_std_dense is not None else None,
                mode=pick_mode_id,
            )
            qc.metadata["dense_f"] = f_dense
            qc.metadata["dense_c"] = c_dense
            qc.metadata["nyquist_masked_points"] = int(
                np.count_nonzero(~np.isfinite(c_dense))
            )
            qc.metadata["cmp_mode"] = cmp_mode
            qc.metadata["gather"] = gather_type
            qc.metadata["qc_dx"] = dx_arg
            qc.metadata["qc_n_receivers"] = nr_arg
            qc.metadata["picking_method"] = picking_used
            qc.metadata["energetic_band"] = [float(f_grid[i0]), float(f_grid[i1 - 1])]
            qc.metadata["high_c_hits"] = {
                "f": [float(v) for v in hit.f],
                "c": [float(v) for v in hit.c],
            }
            if s["pk_meta"] is not None:
                pk_meta = s["pk_meta"]
                qc.metadata["ridge_scan"] = ridge_scan
                qc.metadata["pk_seed"] = pk_meta["seed"]
                qc.metadata["pk_fallback"] = pk_meta["fallback"]
                qc.metadata["pk_energy_band_hz"] = pk_meta["energy_band_hz"]
                qc.metadata["pk_n_raw"] = int(pk_meta["n_raw"])

            if n_freq_resample is not None:
                f_raw = np.asarray(qc.picked.f, dtype=float)
                c_raw = np.asarray(qc.picked.c, dtype=float)
                n_rs = min(int(n_freq_resample), f_raw.size)
                f_rs = np.linspace(f_raw[0], f_raw[-1], n_rs)
                c_rs = np.interp(f_rs, f_raw, c_raw)
                cstd_rs = (
                    np.interp(f_rs, f_raw, qc.picked.c_std)
                    if qc.picked.c_std is not None
                    else None
                )
                qc.picked = PickedDispersionCurve(
                    f=f_rs, c=c_rs, c_std=cstd_rs, mode=qc.picked.mode
                )

            pf = np.asarray(qc.picked.f, dtype=float)
            pc = np.asarray(qc.picked.c, dtype=float)
            if pf.size == 0 or pc.size == 0:
                warnings.warn(
                    f"CMP {tgt}: picked dispersion curve is empty "
                    "after QC/resample; skipped",
                    stacklevel=3,
                )
                continue
            nonpos = (
                np.any(pf <= 0)
                | np.any(pc <= 0)
                | np.any(~np.isfinite(pf))
                | np.any(~np.isfinite(pc))
            )
            if nonpos:
                fm = float(np.min(pf)) if pf.size else float("nan")
                cm = float(np.min(pc)) if pc.size else float("nan")
                warnings.warn(
                    f"CMP {tgt}: picked dispersion curve contains "
                    "non-positive or non-finite points "
                    f"(f_min={fm:.6g}, c_min={cm:.6g}); skipped",
                    stacklevel=3,
                )
                continue

            cmp_x_list.append(float(tgt))
            picks_list.append(qc.picked)
            qc_results.append(qc)
            res_maps.append(s["res"])
            f_meshes.append(s["f_mesh"])
            c_meshes.append(s["c_mesh"])

        if switched_x:
            warnings.warn(
                "the ridge traced from the strongest frequency does not follow the "
                "slowest segment, which is taken as the fundamental mode and picked "
                f"instead at {len(switched_x)} CMP(s): "
                f"x = {', '.join(f'{x:g}' for x in switched_x)} m. This happens on soft "
                "ground and on a stiff surface layer such as pavement; if the surface "
                "is paved, set pavement_thickness and pavement_vs",
                stacklevel=3,
            )
        if trim_fallback_x:
            warnings.warn(
                "dispersion picks rise too steeply with frequency (nearly constant "
                "wavelength) but trimming would leave too few points; picks are "
                f"left untrimmed at {len(trim_fallback_x)} CMP(s): "
                f"x = {', '.join(f'{x:g}' for x in trim_fallback_x)} m. Check these picks",
                stacklevel=3,
            )

        # plan.md §9.3 のキー順。lambda_h_ratio / mode_resolved / overridden_cmp_x /
        # message_ja は rayleigh_inversion が逆解析の方式を決めてから埋める。
        diagnosis: Dict[str, Any] = {
            "rule_id": diag.rule_id,
            "rule_params": dict(diag.rule_params),
            "basement_vs": diag.basement_vs,
            "class": diag.cls,
            "label_ja": diag.label_ja,
            "n_cmp": int(diag.n_cmp),
            "n_hit_cmp": int(diag.n_hit_cmp),
            "hit_fraction": float(diag.hit_fraction),
            "hit_cmp_x": [float(x) for x in diag.hit_cmp_x],
            "picking_used": picking_used,
            "ridge_scan": ridge_scan,
            "pe_dropped_cmp_x": pe_dropped,
            "lambda_h_ratio": None,
            "mode_resolved": None,
            "inversion_applicable": bool(diag.inversion_applicable),
            "overridden_cmp_x": [],
            "basement_vs_source": bvs_source,
            "basement_vs_estimate": estimate.to_dict() if estimate is not None else None,
            "message_ja": "",
        }
        return (
            cmp_x_list, picks_list, qc_results, res_maps, f_meshes, c_meshes, diagnosis
        )

    @staticmethod
    def _trim_start_frequency(
        f_band: np.ndarray, amp_band: Optional[np.ndarray], f_pick: np.ndarray
    ) -> float:
        """``trim_steep_ends`` の起点。ピックの範囲で震源の振幅が最大の周波数 (無ければ中央)。"""
        inside = (f_band >= f_pick[0]) & (f_band <= f_pick[-1])
        if amp_band is None or not inside.any():
            return float(f_pick[f_pick.size // 2])
        return float(f_band[inside][int(np.argmax(amp_band[inside]))])

    def _fixed_k_pick_ridge(
        self,
        tgt: float,
        gather_type: str,
        f_grid: np.ndarray,
        c_grid: np.ndarray,
        *,
        dx: float,
        nr: int,
        amp: Optional[np.ndarray],
        res_fc: np.ndarray,
        band: Tuple[int, int],
    ) -> Tuple[Optional[RidgeBranch], Dict[str, Any]]:
        """P-K の稜線 (plan.md §8.8)。``dispersion_curve`` と同じ波形を読み直して ``fixed_k_ridge`` に渡す。

        波形は ``_get_data(tgt, [0, 1.7])`` (``dispersion_curve`` の既定の t)、cc なら既定の閾値で
        ``_apply_cc_trace_filter`` を通す (``dispersion_curve`` で 1 度出た警告は繰り返さない)。
        ``d`` は ``dispersion_curve`` が位相に使う値をそのまま使う (scale を掛けない)。
        ``n_fft`` は ``dispersion_curve`` 呼び出しの zeropadding (16384*8) を足した長さ。
        """
        tr, d, _, _ = self._get_data(tgt, [0, 1.7], gather=gather_type)
        if gather_type == "cc":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tr, d = self._apply_cc_trace_filter(
                    tgt, tr, d, absolute_threshold=0.0, relative_threshold=1e-12
                )
        tr = np.asarray(tr, dtype=float)
        if tr.ndim != 2 or tr.shape[0] == 0:
            return None, {
                "seed": None, "fallback": "no_traces", "energy_band_hz": None, "n_raw": 0
            }
        return fixed_k_ridge(
            tr,
            np.asarray(d, dtype=float),
            float(self.fs),
            f_grid,
            c_grid,
            dx=dx,
            n_receivers=nr,
            n_fft=int(tr.shape[1]) + 16384 * 8,
            amp=amp,
            res_fc=res_fc,
            band=band,
        )

    @staticmethod
    def _apply_picks_override(
        picks_override: Dict[Any, Dict[str, Any]],
        cmp_x_list: List[float],
        picks_list: List[PickedDispersionCurve],
        qc_results: List[DispersionPickQCResult],
    ) -> List[float]:
        """手動ピック編集 ``{target_x: {"f": [...], "c": [...]}}`` を最終ピックに当てる (D-17)。

        キー (float か数値の文字列) は最近傍の target に吸着する。2 点未満・f と c の
        形が違う・有限の正の値でない曲線は警告して飛ばす。差し替えた曲線の
        ``c_std`` は None、``mode`` は差し替え前を引き継ぐ。``qc.picked`` も同じ
        曲線に置き換える。差し替えた target の x を返す (重複なし、差し替え順)。
        """
        xs = np.asarray(cmp_x_list, dtype=float)
        replaced: List[float] = []
        for key, curve in picks_override.items():
            try:
                x_key = float(key)
            except (TypeError, ValueError):
                warnings.warn(
                    f"picks_override key {key!r} is not a number; skipped",
                    stacklevel=3,
                )
                continue
            try:
                f = np.asarray(curve["f"], dtype=float)
                c = np.asarray(curve["c"], dtype=float)
            except (TypeError, KeyError, ValueError):
                warnings.warn(
                    f"picks_override[{key!r}] must be a dict with 'f' and 'c'; skipped",
                    stacklevel=3,
                )
                continue
            if f.ndim != 1 or f.shape != c.shape or f.size < 2:
                warnings.warn(
                    f"picks_override[{key!r}] needs 1-D 'f' and 'c' of the same "
                    f"length with 2 or more points (got {f.shape}, {c.shape}); skipped",
                    stacklevel=3,
                )
                continue
            if not (
                np.all(np.isfinite(f)) and np.all(np.isfinite(c))
                and np.all(f > 0) and np.all(c > 0)
            ):
                warnings.warn(
                    f"picks_override[{key!r}] contains non-positive or non-finite "
                    "points; skipped",
                    stacklevel=3,
                )
                continue
            idx = int(np.argmin(np.abs(xs - x_key)))
            new_pick = PickedDispersionCurve(
                f=f, c=c, c_std=None, mode=picks_list[idx].mode
            )
            picks_list[idx] = new_pick
            qc_results[idx].picked = new_pick
            if float(xs[idx]) not in replaced:
                replaced.append(float(xs[idx]))
        return replaced

    @staticmethod
    def _resolve_inversion_mode(
        mode: str,
        *,
        method: str,
        is_single: bool,
        n_picks: int,
        diagnosis_class: Optional[str],
        lambda_h_ratio: Optional[float],
    ) -> Tuple[str, Optional[float]]:
        """mode と λh/λv を解決する (D-10)。``(mode_resolved, lambda_h_ratio)`` を返す。

        - ``"auto"``: ``method="haskell"``、複数 target、ピック 3 本以上、診断情報があり
          型が none / localized / full_line / unknown のとき ``"lci_damped"``、
          それ以外は ``"independent"``。λh/λv は ``lambda_h_ratio`` が与えられれば
          それ、無ければ型の対応 (none 0.1、localized 1、full_line 10、unknown 1)。
        - ``"lci_damped"``: λh/λv は ``lambda_h_ratio``、None なら 1.0。
        - ``"independent"``: そのまま (λh/λv は None)。
        ``method="wavelength"`` では逆解析を行わないので λh/λv は None
        (``"auto"`` は ``"independent"`` に解決する)。
        """
        if method != "haskell":
            return ("independent" if mode == "auto" else mode), None
        if mode == "auto":
            if (
                not is_single
                and n_picks >= 3
                and diagnosis_class in _LCI_CLASSES
            ):
                ratio = (
                    float(lambda_h_ratio)
                    if lambda_h_ratio is not None
                    else float(LAMBDA_H_RATIO_BY_CLASS[diagnosis_class])
                )
                return "lci_damped", ratio
            return "independent", None
        if mode == "lci_damped":
            return "lci_damped", (
                float(lambda_h_ratio) if lambda_h_ratio is not None else 1.0
            )
        return mode, None

    def _run_lci_damped_section(
        self,
        *,
        cmp_x_list: List[float],
        picks_list: List[PickedDispersionCurve],
        init_models: List[LayeredEarthModel],
        forward: Union[str, RayleighForwardSolver],
        misfit: Union[str, DispersionMisfit],
        lambda_h_ratio: float,
        alpha_v: float,
        lambda_v: Optional[float] = None,
        lambda_h: Optional[float] = None,
        max_iter: int,
        rms_tol: float,
        sensitivitycutoff: Optional[float],
        depth_fraction: float,
        depth_range: Optional[np.ndarray] = None,
        confidence_normalization: str = "per_cmp",
        exclude: Sequence[int] = (),
        cell_bottom: Optional[float] = None,
        progress: Optional[ProgressCallback] = None,
    ) -> Tuple[Pseudo2DVsSection, LCIProfileResult]:
        """減衰 LCI を解き、CMP ごとの結果を Pseudo2DVsSection にする (D-11)。

        断面化の引数は independent (``_run_inversion``) と同じ。LCI の要約は
        ``section.metadata["lci"]`` に入れ、``LCIProfileResult`` も返す。
        ``exclude`` の CMP は解かず、断面では NaN にする。
        """
        cmpx = np.asarray(cmp_x_list, dtype=float)
        lci = self.rayleigh_vs_inversion_lci(
            cmp_x=cmpx,
            picks=picks_list,
            init_models=init_models,
            forward=forward,
            misfit=misfit,
            engine="lci_damped",
            alpha_v=alpha_v,
            lambda_h_ratio=lambda_h_ratio,
            lambda_v=lambda_v,
            lambda_h=lambda_h,
            max_iter=max_iter,
            rms_tol=rms_tol,
            exclude=exclude,
            progress=progress,
        )
        if isinstance(forward, FixedTopLayerSolver):
            lci.per_cmp_results = [
                forward.to_full_result(r) for r in lci.per_cmp_results
            ]
        section = Pseudo2DSectionBuilder.build(
            cmpx=cmpx,
            results=lci.per_cmp_results,
            sensitivitycutoff=sensitivitycutoff,
            picked_curves=picks_list,
            depth_fraction=depth_fraction,
            depth_range=depth_range,
            confidence_normalization=confidence_normalization,
            cell_bottom=cell_bottom,
        )
        ratio_used: Optional[float] = float(lambda_h_ratio)
        if lambda_v is not None or lambda_h is not None:
            # 明示した重みでは無次元の設定値が実際と合わないので、実値から求める
            ratio_used = lci.lambda_h / lci.lambda_v if lci.lambda_v > 0 else None
        section.metadata["lci"] = {
            "engine": "lci_damped",
            "lambda_h_ratio": ratio_used,
            "alpha_v": float(alpha_v) if lambda_v is None else None,
            "lambda_v": lci.lambda_v,
            "lambda_h": lci.lambda_h,
            "n_iter": lci.n_iter,
            "converged": lci.converged,
            "joint_rms_history": list(lci.joint_rms_history),
            "replaced_init_cmp_x": list(lci.metadata.get("replaced_init_cmp_x", [])),
            "excluded_cmp_x": list(lci.metadata.get("excluded_cmp_x", [])),
        }
        for k, r in enumerate(lci.per_cmp_results):
            if r.metadata.get("excluded"):
                # 解いていない CMP の初期モデルを、結果のように見せない
                section.vsgrid[:, k] = np.nan
        if isinstance(forward, FixedTopLayerSolver):
            section.vsgrid[section.depthz < forward.thickness] = np.nan  # 入力した値を、推定結果のように見せない
        return section, lci

    @staticmethod
    def _manual_initial_curve(
        qc: DispersionPickQCResult,
        f_grid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """manual GUI に渡す初期曲線 (f, c) を決める。

        ``qc.picked`` があればそれを使う (従来どおり)。QC が
        ``min_valid_points`` に満たず ``picked=None`` になった場合は、
        f_grid 整列の ``qc.c_filtered`` (無効点は NaN) から NaN を除いたものを
        フォールバックとして使う。どちらも取れない場合は空配列を返し、
        ユーザーがゼロから引けるようにする。
        """
        if qc.picked is not None:
            return (
                np.asarray(qc.picked.f, dtype=float),
                np.asarray(qc.picked.c, dtype=float),
            )

        c_filtered = np.asarray(qc.c_filtered, dtype=float).ravel()
        if c_filtered.size != f_grid.size:
            return np.empty(0, dtype=float), np.empty(0, dtype=float)

        ok = (
            np.isfinite(f_grid)
            & np.isfinite(c_filtered)
            & (f_grid > 0)
            & (c_filtered > 0)
        )
        return f_grid[ok], c_filtered[ok]

    @staticmethod
    def _interp_c_std(
        picked: Optional[PickedDispersionCurve],
        f_target: np.ndarray,
    ) -> Optional[np.ndarray]:
        """QC 由来の c_std を f_target 上へ内挿する (取れなければ None)。

        manual では GUI が返すアンカー数と QC の点数が一致しないため、
        QC の c_std をそのまま流用すると shape 不整合になる。ここで
        f_target 上へ内挿し直すことで整合を保つ。端は np.interp の
        クランプに従う (外挿はしない)。
        """
        if picked is None or picked.c_std is None:
            return None
        f_src = np.asarray(picked.f, dtype=float)
        s_src = np.asarray(picked.c_std, dtype=float)
        if f_src.size == 0 or s_src.size != f_src.size:
            return None
        interpolated = np.interp(np.asarray(f_target, dtype=float), f_src, s_src)
        # c_std は厳密に正である必要がある (PickedDispersionCurve の契約)
        if not np.all(np.isfinite(interpolated)) or np.any(interpolated <= 0):
            return None
        return interpolated

    @staticmethod
    def _usable_boundaries(
        boundaries: List[float], picks_list: List[PickedDispersionCurve]
    ) -> List[float]:
        """ピックの波長が届く境目だけを返す。使わない境目は警告する。"""
        limit = BOUNDARY_MAX_DEPTH_RATIO * _median_max_wavelength(picks_list)
        used = [v for v in boundaries if v <= limit]
        if len(used) < len(boundaries):
            unused = ", ".join(f"{v:g}" for v in boundaries[len(used) :])
            warnings.warn(
                f"layer boundaries at {unused} m are too deep for the picked "
                f"wavelengths (limit {limit:.1f} m) and are not used"
                + ("" if used else "; solving without layer_boundaries"),
                stacklevel=3,
            )
        return used

    def _build_init_models(
        self,
        picks_list: List[PickedDispersionCurve],
        *,
        init_model: Optional[LayeredEarthModel],
        n_layers: int,
        vp_vs_ratio: float,
        rho: float,
        target_depth: Optional[float] = None,
        vp_rule: str = "fixed",
        init_vs_rule: str = "linear",
        boundaries: Optional[Sequence[float]] = None,
    ) -> List[LayeredEarthModel]:
        """全 CMP 分の独立した初期モデル配列を構築する。

        - init_model 指定あり: そのモデルを各 CMP に独立コピー
        - init_model 未指定 : picks からテンプレートを生成し、vp_vs_ratio / rho を
                                適用したうえで各 CMP に独立コピー
        - vp_rule            : "fixed" 以外なら、配る前のモデルに規則を付ける
        - init_vs_rule       : "third_wavelength" なら、層厚はテンプレートのまま
                                Vs と vs_bounds だけを各 CMP の曲線から作り直し、
                                隣の CMP と比べて孤立した外れ値を中央値で除く
        - boundaries         : 渡すと、最後に層をこの深さ (モデルの上面から) で区切り直す
        各コピーは Vs / Vp / rho / h / vs_bounds が独立配列となり、engine の
        in-place 更新による相互汚染を防ぐ。

        テンプレートの選び方 (変更点):
          以前は ``picks_list[0]`` (= 測線端の CMP になりやすい) だけから
          層厚を決めていたため、そこの観測波長が短いと **全 CMP** が浅い
          モデルで解かれていた。

          かといって ``lambda_max`` が最大の CMP を採るのも誤りである。
          ピックに 1 本でもノイズ由来の低周波点が残ると、その CMP だけ
          ``lambda_max = c/f`` が桁違いに大きくなり、共有される深度グリッドが
          データの支持しない深さまで伸びる。実測では 74 CMP 中 1 本の
          ``lambda_max = 25 m`` (中央値 3.55 m) が全 CMP の深度グリッドを
          103 m まで引き伸ばし、有効探査深度マスクで断面の 84.6% が NaN に
          なった。

          そこで **``lambda_max`` の中央値に最も近い CMP** を代表とする。
          外れ値に鈍感で、かつ「半数の CMP はグリッド全体をカバーできる」
          深さになる (マスクが使う ``lambda_max * depth_fraction`` と同じ
          統計量に揃えている)。``Pseudo2DSectionBuilder`` が全 CMP に同一の
          h を要求する制約は変えていない。

          ``target_depth`` を渡した場合は、その深さがモデル最深部になる
          (代表ピックの選択は Vs 初期分布の決定にのみ効く)。
        """
        K = len(picks_list)
        if init_model is not None:
            init_model = attach_vp_rule(init_model, vp_rule)
            return [
                init_model.copy_with_vs(init_model.vs.copy()) for _ in range(K)
            ]

        # lambda_max の中央値に最も近い CMP を層厚テンプレートの代表とする
        # (最大値だと 1 本の低周波ノイズ点が全 CMP の深度グリッドを壊す)。
        def _lambda_max(pc: PickedDispersionCurve) -> float:
            f = np.asarray(pc.f, dtype=float)
            c = np.asarray(pc.c, dtype=float)
            ok = np.isfinite(f) & np.isfinite(c) & (f > 0.0)
            return float(np.max(c[ok] / f[ok])) if np.any(ok) else 0.0

        lam = np.array([_lambda_max(pc) for pc in picks_list], dtype=float)
        rep_idx = int(np.argmin(np.abs(lam - float(np.median(lam)))))

        template = build_default_init_model(
            picks_list[rep_idx],
            n_layers=n_layers,
            vp_vs_ratio=vp_vs_ratio,
            rho=rho,
            target_depth=target_depth,
        )
        if init_vs_rule == "third_wavelength":
            models = suppress_lateral_outliers(
                [apply_third_wavelength_vs(template, pc) for pc in picks_list]
            )
            if boundaries:
                models = [split_at_boundaries(m, boundaries) for m in models]
            return [attach_vp_rule(m, vp_rule) for m in models]
        if boundaries:
            template = split_at_boundaries(template, boundaries)
        template = attach_vp_rule(template, vp_rule)
        return [template.copy_with_vs(template.vs.copy()) for _ in range(K)]

    def _run_inversion(
        self,
        *,
        cmp_x_list: List[float],
        picks_list: List[PickedDispersionCurve],
        init_models: List[LayeredEarthModel],
        is_single: bool,
        forward: Union[str, RayleighForwardSolver],
        misfit: Union[str, DispersionMisfit],
        engine: Union[str, InversionEngine, type],
        max_iter: int,
        rms_tol: float,
        lambda0: float,
        sensitivitycutoff: Optional[float],
        depth_fraction: float,
        depth_range: Optional[np.ndarray] = None,
        confidence_normalization: str = "per_cmp",
        cell_bottom: Optional[float] = None,
        progress: Optional[ProgressCallback] = None,
    ) -> Union[Pseudo2DVsSection, RayleighInversionResult]:
        """独立 1D 逆解析を実行する (単一 CMP は結果 1 つ、複数 CMP は断面)。

        ``progress`` は CMP ごとに ``("inversion", i+1, K)`` を通知する。

        depth_fraction / depth_range を Pseudo2DSectionBuilder.build に直接渡すため、
        independent モードでは rayleigh_vs_inversion_1d を per-CMP ループした後に
        builder を直接呼び出す (rayleigh_vs_inversion_profile は depth_fraction /
        depth_range を受けないため迂回する。既存 _profile/_1d のシグネチャは不変)。
        """
        # engine ごとに意味のある option だけを転送する。
        # (全 engine が **opts を受けるため転送しても例外にはならないが、
        #  grid_search に lambda0 を渡すような無意味な設定を残さない)
        _all_opts = dict(max_iter=max_iter, rms_tol=rms_tol, lambda0=lambda0)
        if isinstance(engine, str):
            allowed = _ENGINE_OPT_KEYS.get(engine, tuple(_all_opts))
            engine_opts = {k: v for k, v in _all_opts.items() if k in allowed}
        else:
            engine_opts = dict(_all_opts)

        fixed_top = forward if isinstance(forward, FixedTopLayerSolver) else None

        if is_single:
            single = self.rayleigh_vs_inversion_1d(
                target=cmp_x_list[0],
                picked=picks_list[0],
                init_model=init_models[0],
                forward=forward,
                misfit=misfit,
                engine=engine,
                **engine_opts,
            )
            return single if fixed_top is None else fixed_top.to_full_result(single)

        results: List[RayleighInversionResult] = []
        for _i, (x, pick, init_m) in enumerate(zip(cmp_x_list, picks_list, init_models)):
            r = self.rayleigh_vs_inversion_1d(
                target=x,
                picked=pick,
                init_model=init_m,
                forward=forward,
                misfit=misfit,
                engine=engine,
                **engine_opts,
            )
            results.append(r if fixed_top is None else fixed_top.to_full_result(r))
            notify(progress, "inversion", _i + 1, len(cmp_x_list))

        section = Pseudo2DSectionBuilder.build(
            cmpx=np.asarray(cmp_x_list, dtype=float),
            results=results,
            sensitivitycutoff=sensitivitycutoff,
            picked_curves=picks_list,
            depth_fraction=depth_fraction,
            depth_range=depth_range,
            confidence_normalization=confidence_normalization,
            cell_bottom=cell_bottom,
        )
        if fixed_top is not None:
            section.vsgrid[section.depthz < fixed_top.thickness] = np.nan  # 入力した値を、推定結果のように見せない
        return section

    def _run_with_plot(
        self,
        section: Pseudo2DVsSection,
        *,
        show: bool,
        save_name: Optional[str],
    ) -> None:
        """vs_section の描画を PlotProcesser 経由で実行する (遅延 import で循環回避)。"""
        from src.processor.plot_processor import PlotProcesser

        plotter = PlotProcesser(backend="mpl")
        plotter.vs_section(
            section=section,
            show=show,
            save_name=save_name,
        )

    def _run_with_dispersion_fit_plot(
        self,
        *,
        cmp_x_list: List[float],
        qc_results: List[DispersionPickQCResult],
        res_maps: List[np.ndarray],
        f_meshes: List[np.ndarray],
        c_meshes: List[np.ndarray],
        inv_result: Union[
            Pseudo2DVsSection, RayleighInversionResult, LCIProfileResult
        ],
        show: bool,
        dispersion_fit_dir: Optional[str],
    ) -> None:
        """各 CMP の分散フィット画像 (ピック重畳) を描画する。

        観測ピックは最適化の成功・失敗に関わらず常に埋め込まれ (backend が
        qc_result.picked から描画)、理論曲線は当該 CMP が収束 (converged) した
        場合にのみ重畳される。dispersion_fit_dir 指定時は disp_cmp_<x>m.png として
        保存し、未指定なら show=True による画面表示のみとなる。

        inv_result の型に応じて per-CMP 結果を cmpx で解決する:
          - RayleighInversionResult : 単一 CMP (cmp_x_list[0] に対応)
          - Pseudo2DVsSection       : section.percmpresults を cmpx で対応付け
          - LCIProfileResult        : per_cmp_results を cmp_x_list 順で対応付け
        """
        result_by_cmpx: Dict[float, RayleighInversionResult] = {}
        if isinstance(inv_result, RayleighInversionResult):
            if cmp_x_list:
                result_by_cmpx[float(cmp_x_list[0])] = inv_result
        elif isinstance(inv_result, Pseudo2DVsSection):
            result_by_cmpx = {
                float(inv_result.cmpx[i]): inv_result.percmpresults[i]
                for i in range(len(inv_result.cmpx))
            }
        elif isinstance(inv_result, LCIProfileResult):
            n = min(len(cmp_x_list), len(inv_result.per_cmp_results))
            result_by_cmpx = {
                float(cmp_x_list[i]): inv_result.per_cmp_results[i]
                for i in range(n)
            }

        if dispersion_fit_dir:
            os.makedirs(dispersion_fit_dir, exist_ok=True)

        for cmp_x, qc, f_mesh, c_mesh, res in zip(
            cmp_x_list, qc_results, f_meshes, c_meshes, res_maps
        ):
            r = result_by_cmpx.get(float(cmp_x))
            theory_c = None
            theory_f = None
            # 合成結果 (method="wavelength") は predicted_c が観測曲線そのもの
            # なので、理論曲線として重畳すると「完璧に合っている」という誤読を
            # 招く。順解析を経た結果のときだけ重畳する。
            is_synthetic = bool(r.metadata.get("synthetic")) if r is not None else False
            if (
                r is not None
                and not is_synthetic
                and bool(r.converged)
                and qc.picked is not None
            ):
                theory_c = np.asarray(r.predicted_c, dtype=float)
                theory_f = np.asarray(qc.picked.f, dtype=float)

            save_name = (
                os.path.join(dispersion_fit_dir, f"disp_cmp_{cmp_x:.1f}m.png")
                if dispersion_fit_dir
                else None
            )
            self.rayleigh_dispersion_fit_image(
                res=res,
                f_mesh=f_mesh,
                c_mesh=c_mesh,
                qc_result=qc,
                theory_c=theory_c,
                theory_f=theory_f,
                target=f"{cmp_x:.1f} m",
                show=show,
                save_name=save_name,
            )