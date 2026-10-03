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
from src.inversion.rayleigh.forward.toy import ToyForwardSolver
from src.inversion.rayleigh.init_model import build_default_init_model
from src.inversion.rayleigh.misfit.base import DispersionMisfit
from src.inversion.rayleigh.misfit.weighted_l2 import WeightedL2Misfit
from src.inversion.rayleigh.model import (
    LayeredEarthModel,
    PickedDispersionCurve,
    RayleighInversionResult,
)
from src.inversion.rayleigh.model import LCIProfileResult, Pseudo2DVsSection
from src.inversion.rayleigh.picking_qc import (
    DispersionPickQCResult,
    nyquist_band_limits,
    quality_control_dispersion_pick,
)
from src.inversion.rayleigh.section import Pseudo2DSectionBuilder
from src.plotters.manual_pick_plotter import piecewise_linear_extrapolate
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


def _lazy_lci_engine_cls():
    """LCIEngine を遅延 import で返す (scipy.sparse 依存の遅延読込のため)。"""
    from src.inversion.rayleigh.engine.lci import LCIEngine
    return LCIEngine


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
    "lci": _lazy_lci_engine_cls,  # callable (lazy)
    "niching_pso": _lazy_niching_pso_engine_cls,  # callable (lazy)
    "grid_search": _lazy_grid_search_engine_cls,  # callable (lazy)
}

#: engine ごとに転送してよい engine_opts のキー。
#: damped_lsq 以外は lambda0 等の Marquardt 固有オプションを受けないため、
#: 一元化 API 側で機械的に転送すると TypeError になる。
_ENGINE_OPT_KEYS = {
    "damped_lsq": ("max_iter", "rms_tol", "lambda0"),
    "lci": ("max_iter", "rms_tol"),
    "niching_pso": ("max_iter",),
    "grid_search": (),
}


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
        lambda_v: float = 1.0,
        lambda_h: float = 1.0,
        forward: Union[str, RayleighForwardSolver] = "thomson_haskell",
        misfit: Union[str, DispersionMisfit] = "weighted_l2",
        n_layers: int = 10,
        sensitivitycutoff: Optional[float] = None,  # noqa: ARG002 (kept for API parity)
        **engine_opts,
    ) -> LCIProfileResult:
        """全 K CMP の同時逆解析 (Laterally Constrained Inversion)。

        rayleigh_vs_inversion_profile (各 CMP 独立 1D inversion) とは別に、
        本メソッドは LCIEngine を用いて全 CMP を結合した目的関数を解く。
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
        lambda_v : float
            垂直ラフネス正則化重み (>= 0)。
        lambda_h : float
            横方向 (CMP 間) スムージング正則化重み (>= 0)。
            0 に近づけると独立 1D inversion (DampedLSQ pseudo-2D) と同等になる。
        forward, misfit : str or instance
            inversion core への dispatch (engine は "lci" 固定)。
        n_layers : int
            init_models 省略時の初期モデル層数。
        sensitivitycutoff : float or None
            API 互換のためのみ受ける (LCI は section を直接返さない)。
        **engine_opts
            LCIEngine に転送する option (max_iter, rms_tol, use_sparse 等)。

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

        fwd_obj = _resolve_forward(forward)
        mis_obj = _resolve_misfit(misfit)
        _, engine_cls = _resolve_engine_cls("lci")

        eng = engine_cls(
            forward=fwd_obj,
            misfit=mis_obj,
            lambda_v=lambda_v,
            lambda_h=lambda_h,
            **engine_opts,
        )
        result = eng.run_profile(
            cmp_x=cmp_x,
            picks=list(picks),
            init_models=list(init_models),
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
        mode: Literal["independent", "lci"] = "independent",
        method: Literal["haskell", "wavelength"] = "haskell",
        forward: Union[str, RayleighForwardSolver] = "thomson_haskell",
        misfit: Union[str, DispersionMisfit] = "weighted_l2",
        engine: Union[str, InversionEngine, type] = "damped_lsq",
        max_iter: int = 50,
        rms_tol: float = 0.5,
        lambda0: float = 1e-3,
        lambda_v: float = 1.0,
        lambda_h: float = 1.0,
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
        picking_mode: str = "auto",
        cut_nyquist: Optional[bool] = None,
    ) -> Union[
        Pseudo2DVsSection,
        RayleighInversionResult,
        LCIProfileResult,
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
          ``"lci"``
              ``mode="lci"`` で自動選択される横方向拘束同時逆解析。
              本引数で直接指定する必要はない。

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

        分散ピッキングモード:
          - ``picking_mode="auto"``  (既定): 既存の auto-pick (argmax) + QC を
            そのまま使い、GUI は起動しない。既存挙動 bit-for-bit。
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
        picking_mode : str, default "auto"
            ``"auto"`` (既定) は auto-pick + QC のみで GUI を起動しない (既存挙動)。
            ``"manual"`` は各 CMP で対話的分散ピッキング GUI を起動する
            (初期曲線 = auto-pick + QC 結果)。
            未知値は ``ValueError`` を送出する。
        cut_nyquist : bool or None, default None
            分散画像生成時に空間波数帯外の成分をゼロ化するか
            (``dispersion_curve(cut_nyquist=...)`` へ転送)。
            ``None`` (既定) は ``picking_mode`` に応じて解決する:
            ``"auto"`` → ``True`` (従来どおり), ``"manual"`` → ``False``
            (画像は切らず、帯外の無効化は pick 側の NaN マスクに任せる)。
            bool を明示指定した場合はその値が両モードで優先される。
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

        Returns
        -------
        method="wavelength"                         → Pseudo2DVsSection
            (target が単一 float でも K=1 の section を返す。逆解析を
             行わないため RayleighInversionResult に相当するものが無い)
        target が単一 float                         → RayleighInversionResult
        target が複数 + mode="independent"          → Pseudo2DVsSection
        target が複数 + mode="lci"                  → LCIProfileResult
        return_intermediate=True                    → 中間物を含む dict
            (method="wavelength" では init_models は空リスト)
            (cmp_x / picks / qc / init_models に加え、各 CMP の分散エネルギー像
             res_maps / f_meshes / c_meshes を並列リストで含む)
        """
        is_single = isinstance(target, (int, float)) and not isinstance(target, bool)

        if picking_mode not in ("auto", "manual"):
            raise ValueError(
                f"picking_mode must be 'auto' or 'manual'; got {picking_mode!r}"
            )
        if method not in ("haskell", "wavelength"):
            raise ValueError(
                f"method must be 'haskell' or 'wavelength'; got {method!r}"
            )
        if cmp_mode not in ("cmp_cc", "cmp"):
            raise ValueError(
                f"cmp_mode must be 'cmp_cc' or 'cmp'; got {cmp_mode!r}"
            )

        # cut_nyquist=None は picking_mode に応じて解決する。
        # auto は従来どおり True (既存挙動を bit-for-bit 維持)、
        # manual は画像を切らずに帯外を pick 側の NaN マスクへ委ねる。
        cut_nyquist_resolved = (
            (picking_mode != "manual") if cut_nyquist is None else bool(cut_nyquist)
        )

        cmp_targets = self._resolve_targets(
            target, axis=axis, cmp_kwargs=cmp_kwargs, cmp_mode=cmp_mode
        )

        (
            cmp_x_list,
            picks_list,
            qc_results,
            res_maps,
            f_meshes,
            c_meshes,
        ) = self._collect_picks_with_qc(
            cmp_targets,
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

        if len(picks_list) == 0:
            raise RuntimeError(
                "No valid dispersion picks survived QC. "
                "Loosen QC thresholds (qc_*) or widen freq_range/vel_range."
            )

        if method == "wavelength":
            # 逆解析を行わない経路。初期モデルも forward solver も使わない。
            from src.inversion.rayleigh.section_wavelength import (
                WavelengthDepthSectionBuilder,
            )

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
        else:
            init_models = self._build_init_models(
                picks_list,
                init_model=init_model,
                n_layers=n_layers,
                vp_vs_ratio=vp_vs_ratio,
                rho=rho,
                target_depth=target_depth,
            )

            inv_result = self._run_inversion(
                cmp_x_list=cmp_x_list,
                picks_list=picks_list,
                init_models=init_models,
                is_single=is_single,
                mode=mode,
                forward=forward,
                misfit=misfit,
                engine=engine,
                max_iter=max_iter,
                rms_tol=rms_tol,
                lambda0=lambda0,
                lambda_v=lambda_v,
                lambda_h=lambda_h,
                sensitivitycutoff=sensitivitycutoff,
                confidence_normalization=confidence_normalization,
                depth_fraction=depth_fraction,
                depth_range=depth_range,
            )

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
            return {
                "result": inv_result,
                "section": inv_result if isinstance(inv_result, Pseudo2DVsSection) else None,
                "lci_result": inv_result if isinstance(inv_result, LCIProfileResult) else None,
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
            }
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
                self.cmp_cc(**defaults)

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

    def _build_init_models(
        self,
        picks_list: List[PickedDispersionCurve],
        *,
        init_model: Optional[LayeredEarthModel],
        n_layers: int,
        vp_vs_ratio: float,
        rho: float,
        target_depth: Optional[float] = None,
    ) -> List[LayeredEarthModel]:
        """全 CMP 分の独立した初期モデル配列を構築する。

        - init_model 指定あり: そのモデルを各 CMP に独立コピー
        - init_model 未指定 : picks からテンプレートを生成し、vp_vs_ratio / rho を
                                適用したうえで各 CMP に独立コピー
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
        return [template.copy_with_vs(template.vs.copy()) for _ in range(K)]

    def _run_inversion(
        self,
        *,
        cmp_x_list: List[float],
        picks_list: List[PickedDispersionCurve],
        init_models: List[LayeredEarthModel],
        is_single: bool,
        mode: Literal["independent", "lci"],
        forward: Union[str, RayleighForwardSolver],
        misfit: Union[str, DispersionMisfit],
        engine: Union[str, InversionEngine, type],
        max_iter: int,
        rms_tol: float,
        lambda0: float,
        lambda_v: float,
        lambda_h: float,
        sensitivitycutoff: Optional[float],
        depth_fraction: float,
        depth_range: Optional[np.ndarray] = None,
        confidence_normalization: str = "per_cmp",
    ) -> Union[Pseudo2DVsSection, RayleighInversionResult, LCIProfileResult]:
        """mode 分岐で 1D / profile / LCI のいずれかを実行する。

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

        if mode == "lci":
            if engine != "damped_lsq":
                warnings.warn(
                    "engine argument is ignored in mode='lci' (LCIEngine is fixed)",
                    stacklevel=3,
                )
            return self.rayleigh_vs_inversion_lci(
                cmp_x=np.asarray(cmp_x_list, dtype=float),
                picks=picks_list,
                init_models=init_models,
                lambda_v=lambda_v,
                lambda_h=lambda_h,
                forward=forward,
                misfit=misfit,
                max_iter=max_iter,
                rms_tol=rms_tol,
            )

        if mode != "independent":
            raise ValueError(
                f"mode must be 'independent' or 'lci'; got {mode!r}"
            )

        if is_single:
            return self.rayleigh_vs_inversion_1d(
                target=cmp_x_list[0],
                picked=picks_list[0],
                init_model=init_models[0],
                forward=forward,
                misfit=misfit,
                engine=engine,
                **engine_opts,
            )

        results: List[RayleighInversionResult] = []
        for x, pick, init_m in zip(cmp_x_list, picks_list, init_models):
            r = self.rayleigh_vs_inversion_1d(
                target=x,
                picked=pick,
                init_model=init_m,
                forward=forward,
                misfit=misfit,
                engine=engine,
                **engine_opts,
            )
            results.append(r)

        return Pseudo2DSectionBuilder.build(
            cmpx=np.asarray(cmp_x_list, dtype=float),
            results=results,
            sensitivitycutoff=sensitivitycutoff,
            picked_curves=picks_list,
            depth_fraction=depth_fraction,
            depth_range=depth_range,
            confidence_normalization=confidence_normalization,
        )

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