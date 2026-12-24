"""DispersionSeries: 分散イメージとピックを 1 target ずつ送って見るための列
(prompt23a タスク1, ``UImodify_v5.pdf`` p.5-6)。

``GatherSeries`` (``app/gather_frames.py``, prompt18) と同じ役回りを、
gather 波形ではなく **分散エネルギー像 + ピック曲線** に対して果たす型。
p.5 は「CMP-cc target を送りながら分散イメージとピックを見せ、
クリックで編集モードに入る」という画面で、ここが供給するのはその 1 枚分の
材料だけである —— GUI は知らない (``app/`` は PySide6 を import しない)。

* :func:`build_dispersion_series` は ``adapters`` の結果を **duck typing**
  で読む (``app/gather_frames.py::build_gather_series`` と同じ流儀。
  依存方向 ``ui → app → core → adapters`` の一方向を守るため ``app/``
  から ``adapters/`` を import しない)。読めなければ ``None`` を返し、
  それが「この解析はピッキング編集非対応」という判定そのものになる。
* :class:`DispersionSeries` は ``image_at`` を **1 枚ずつ遅延生成**する。
  81 target 分の ``SectionFrame`` を先に作ると、ポップアップを開くだけで
  全 target 分の画像が並ぶ。

配色 (``seismic``) やピックの黄色破線・Nyquist 帯の水色破線は **描画層**
(``ui/``) が持つ。出典は ``src/plotters/rayleigh_manual_pick_plotter.py``
の ``_DEFAULT_CMAP`` 他 ``_DEFAULT_*`` 定数 —— 既存 matplotlib GUI と
同じ見た目にするための canonical owner であり、ここでは画像データと
ラベルだけを用意し、色は ``ImageFrameView(cmap="seismic")`` 側に委ねる。
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable, Sequence

import numpy as np

from src.seisbricks.app.gather_frames import format_target
from src.seisbricks.app.section_frame import SectionFrame

TARGET_LABEL = "CMP-cc target"
"""v5 p.5 のウィンドウタイトル ``CMP-cc target = 1.1875 m`` の前半。

``adapters/group_ops.py::RayleighInversionOp.gather_label`` が CMP-CC
ポップアップ (prompt22) に返す綴りと同じ。CMP 重合の ``CMP target`` と
同じタイトルにしてはいけない (中身は CMP-CC の pseudo gather 由来)。
"""

CACHE_SIZE = 4
"""``image_at`` が保持する直近フレーム数 (``gather_frames.CACHE_SIZE`` と同じ
考え方 —— 前後に 1 つずつ送って戻る操作が再構築なしで済む最小限)。"""

_PROFILE_FN_MISSING = (
    "profile_fn が注入されていません。"
    "adapters/dispersion_preview.py::make_profile_fn の戻り値を渡してください。"
)


class _ManualPick:
    """:meth:`DispersionSeries.set_pick` が差し込む ``(f, c)`` のただの器。

    ``picks_at`` が読むのは ``.f`` / ``.c`` の 2 属性だけなので、
    ``adapters`` 側の ``PickedDispersionCurve`` (``src/inversion/``) は
    要らない —— ここで import すると ``app/`` が ``src/inversion/`` を
    知ってしまう (モジュール冒頭の注意書きのとおり禁止)。
    """

    __slots__ = ("f", "c")

    def __init__(self, f: Any, c: Any) -> None:
        self.f = np.asarray(f, dtype=float).ravel()
        self.c = np.asarray(c, dtype=float).ravel()


class DispersionSeries:
    """``index`` で引ける分散イメージ / ピック / Nyquist 帯の列。

    ``GatherSeries`` と同じく「位置は値、表示は index」の二重表現をここに置く:
    :meth:`index_of_nearest` が距離 [m] を index に落とし、
    :meth:`title_for` / :meth:`label_for` が index を p.5-6 の表示文字列にする。
    """

    def __init__(
        self,
        *,
        targets: np.ndarray,
        res_maps: Sequence[Any],
        f_meshes: Sequence[Any],
        c_meshes: Sequence[Any],
        picks: Sequence[Any],
        qc: Sequence[Any] | None = None,
        profile_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
        | None = None,
        name: str = "",
        label: str = TARGET_LABEL,
        cache_size: int = CACHE_SIZE,
        picking_diagnosis: Any = None,
        rms_summary: Any = None,
        theory_curves: Sequence[Any] | None = None,
    ) -> None:
        self.targets = np.asarray(targets, dtype=float)
        self.name = name
        self.label = label
        self._res_maps = res_maps
        self._f_meshes = f_meshes
        self._c_meshes = c_meshes
        self._picks = list(picks)
        self._qc = qc
        self._profile_fn = profile_fn
        self._picking_diagnosis = picking_diagnosis
        self._rms_summary = rms_summary
        self._theory = list(theory_curves) if theory_curves is not None else None
        self._cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[int, SectionFrame] = OrderedDict()

    # -- 列としての性質 (GatherSeries と同じ流儀) -------------------------
    @property
    def count(self) -> int:
        return int(self.targets.size)

    @property
    def vmin(self) -> float:
        return float(self.targets[0])

    @property
    def vmax(self) -> float:
        return float(self.targets[-1])

    def clamp(self, index: int) -> int:
        return max(0, min(int(index), self.count - 1))

    def value_at(self, index: int) -> float:
        return float(self.targets[self.clamp(index)])

    def index_of_nearest(self, value: float) -> int:
        """``value`` [m] に**最も近い** target の index。

        ``targets`` は昇順なので二分探索の左右を比べるだけ。CMP 間隔が
        不均一でも効く (``GatherSeries.index_of_nearest`` と同じ実装)。
        """
        if self.count == 0:
            return 0
        position = int(np.searchsorted(self.targets, float(value)))
        if position <= 0:
            return 0
        if position >= self.count:
            return self.count - 1
        left, right = self.targets[position - 1], self.targets[position]
        return position - 1 if (value - left) <= (right - value) else position

    # -- 表示文字列 (v5 p.5-6) ---------------------------------------------
    def title_for(self, index: int) -> str:
        """``CMP-cc target = 1.1875 m`` (p.5 のウィンドウタイトル)。"""
        return f"{self.label} = {format_target(self.value_at(index))} m"

    def label_for(self, index: int) -> str:
        """``分散曲線 取得位置 (40/81)`` —— **1 始まり**の ``{index}/{total}``。"""
        return f"分散曲線 取得位置 ({self.clamp(index) + 1}/{self.count})"

    # -- 分散イメージ ------------------------------------------------------
    def image_at(self, index: int) -> SectionFrame:
        """``index`` 番目の target の分散エネルギー像。**直近数枚だけ**キャッシュする。"""
        index = self.clamp(index)
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached
        frame = self._build_image(index)
        self._cache[index] = frame
        self._cache.move_to_end(index)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return frame

    @property
    def cached_indices(self) -> list[int]:
        """いま持っている画像の index (テスト用: 全 target 分を先に
        作っていないことを、キャッシュの中身で言えるようにする)。"""
        return list(self._cache)

    def _build_image(self, index: int) -> SectionFrame:
        f = np.asarray(self._f_meshes[index], dtype=float).ravel()
        c = np.asarray(self._c_meshes[index], dtype=float).ravel()
        res = np.asarray(self._res_maps[index], dtype=float)
        values = _orient_image(res, n_f=f.size, n_c=c.size)
        if values is None:
            raise ValueError(
                "分散イメージの形がグリッドと合いません "
                f"(res_map{res.shape} に対し f_mesh=({f.size},), c_mesh=({c.size},))"
            )
        return SectionFrame(
            x=f,
            y=c,
            values=values,
            title=self.title_for(index),
            x_label="周波数 [Hz]",
            y_label="位相速度 [m/s]",
            value_label="振幅",
            # 位相速度は上向きに増える量なので y[0] は下 (深度断面と逆)。
            y_down=False,
        )

    # -- ピックと帯 --------------------------------------------------------
    def picks_at(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """``index`` 番目のピック曲線 ``(f, c)``。**f 昇順**に整えて返す。"""
        pick = self._picks[self.clamp(index)]
        f = np.asarray(pick.f, dtype=float).ravel()
        c = np.asarray(pick.c, dtype=float).ravel()
        order = np.argsort(f, kind="stable")
        return f[order], c[order]

    def set_pick(self, target: float, f: Any, c: Any) -> None:
        """手動ピックをこの列にその場で重ねる (最も近い target に吸着)。

        ``変更を適用`` (``group_controller.apply_dispersion_picks``) は
        override を書くだけで ``Run`` はしない (v9 p.4) ので、直近 Run
        の結果から組んだこの列はまだ手編集を知らない。ここで重ねておか
        ないと、ポップアップを ◁/▷ で離れて戻る・閉じて開き直すと
        編集前のピックに戻って見える —— override 自体は正しく残って
        いても、次の ``Run`` まで**表示だけ**が古いままになる。
        """
        index = self.index_of_nearest(float(target))
        self._picks[index] = _ManualPick(f, c)

    def band_at(self, index: int) -> tuple[np.ndarray, np.ndarray] | None:
        """``index`` 番目の Nyquist 帯 ``(c_min, c_max)`` [m/s]。

        ``qc`` が無い / 帯が計算されていない (``dx`` や ``N`` が取れな
        かった) ときは ``None`` —— 呼び手は帯を描かない
        (``rayleigh_manual_pick_plotter.py`` の ``c_min_valid=None``
        と同じ扱い)。
        """
        if self._qc is None:
            return None
        qc = self._qc[self.clamp(index)]
        c_min = getattr(qc, "c_min_valid", None)
        c_max = getattr(qc, "c_max_valid", None)
        if c_min is None or c_max is None:
            return None
        return (
            np.asarray(c_min, dtype=float).ravel(),
            np.asarray(c_max, dtype=float).ravel(),
        )

    def high_c_points_at(self, index: int) -> tuple[np.ndarray, np.ndarray] | None:
        """``index`` 番目の CMP の「高速度側の該当点」``(f, c)``。無ければ ``None``。

        ``qc[index].metadata["high_c_hits"]`` を読む。走査は分散像から決まる
        ので、:meth:`set_pick` の手動ピックでは変わらない。
        """
        if self._qc is None:
            return None
        metadata = getattr(self._qc[self.clamp(index)], "metadata", None)
        hits = metadata.get("high_c_hits") if isinstance(metadata, dict) else None
        if not isinstance(hits, dict) or "f" not in hits or "c" not in hits:
            return None
        return (
            np.asarray(hits["f"], dtype=float).ravel(),
            np.asarray(hits["c"], dtype=float).ravel(),
        )

    def theory_at(self, index: int) -> tuple[np.ndarray, np.ndarray, bool] | None:
        """``index`` 番目の CMP の理論分散曲線 ``(f, c, converged)``。**f 昇順**。

        逆解析モデル (Thomson–Haskell 法) から計算した曲線で、逆解析を
        していない結果 (``method="wavelength"``) や読めない CMP では ``None``。
        :meth:`set_pick` の手動ピックでは変わらない —— 次の ``Run`` までは
        直近の逆解析のモデルの曲線である (断面と同じ)。
        """
        if self._theory is None:
            return None
        curve = self._theory[self.clamp(index)]
        if not isinstance(curve, dict) or "f" not in curve or "c" not in curve:
            return None
        f = np.asarray(curve["f"], dtype=float).ravel()
        c = np.asarray(curve["c"], dtype=float).ravel()
        if f.size == 0 or f.shape != c.shape:
            return None
        order = np.argsort(f, kind="stable")
        return f[order], c[order], bool(curve.get("converged", False))

    def diagnosis_text(self) -> str:
        """ピッキングの診断情報の ``message_ja``。無ければ空文字。"""
        diagnosis = self._picking_diagnosis
        if not isinstance(diagnosis, dict):
            return ""
        return str(diagnosis.get("message_ja") or "")

    def rms_at(self, index: int) -> float | None:
        """``index`` 番目の CMP に最も近い CMP の残差 RMS [m/s]。無ければ ``None``。"""
        summary = self._rms_summary
        if not isinstance(summary, dict):
            return None
        cmp_x = summary.get("cmp_x")
        rms = summary.get("rms")
        if cmp_x is None or rms is None:
            return None
        cmp_x = np.asarray(cmp_x, dtype=float).ravel()
        rms = np.asarray(rms, dtype=float).ravel()
        if cmp_x.size == 0 or cmp_x.shape != rms.shape:
            return None
        nearest = int(np.argmin(np.abs(cmp_x - self.value_at(index))))
        return float(rms[nearest])

    # -- 1D プロファイル ---------------------------------------------------
    @property
    def has_profile_fn(self) -> bool:
        """1D プレビューを引けるか (``profile_fn`` が注入されているか)。

        描画層 (prompt23b の ``DispersionPickingWindow``) が、右上の
        プレビューを**出すか出さないか**を決めるために読む —— 注入が無い
        まま :meth:`profile_from` を呼ぶと例外になるので、先に聞ける口を
        用意しておく。
        """
        return self._profile_fn is not None

    def profile_from(self, f: Any, c: Any) -> tuple[np.ndarray, np.ndarray]:
        """編集中の ``(f, c)`` を ``(z, vs)`` へ写像する。

        **注入された関数を呼ぶだけ** —— ``app/`` は ``src/inversion/`` を
        import しないので、``wavelength_depth_profile`` への橋渡しは
        ``adapters/dispersion_preview.py::make_profile_fn`` が作る。
        """
        if self._profile_fn is None:
            raise RuntimeError(_PROFILE_FN_MISSING)
        return self._profile_fn(
            np.asarray(f, dtype=float).ravel(), np.asarray(c, dtype=float).ravel()
        )


def _grids_agree(res_map: Any, f_mesh: Any, c_mesh: Any) -> bool:
    """``res_map`` の形が ``(n_f, n_c)`` か ``(n_c, n_f)`` のどちらかか。

    :func:`build_dispersion_series` が **1 枚も作らずに** 呼ぶ前検査。
    形が合わないことは :meth:`DispersionSeries.image_at` まで行かないと
    分からない —— そこで初めて例外が出ると、窓を開いた瞬間に落ちる。
    「読めなければ ``None``」という約束のほうに寄せるため、代表 1 組の
    **形だけ**をここで見る (値には触らないので画像は作られず、
    ``cached_indices`` は空のまま)。
    """
    try:
        shape = tuple(np.shape(res_map))
        n_f = int(np.size(f_mesh))
        n_c = int(np.size(c_mesh))
    except (TypeError, ValueError):
        return False
    return len(shape) == 2 and shape in {(n_f, n_c), (n_c, n_f)}


def _orient_image(
    values: np.ndarray, *, n_f: int, n_c: int
) -> np.ndarray | None:
    """``res_map`` を常に ``(n_c, n_f)`` = ``(Z, K)`` に正規化する。

    実測: mixin が返す ``res`` は ``(n_f, n_c)``
    (``src/mixins/group/dispersion.py::_initialize_meshgrid``) で、
    既存の ``_dispersion_image_impl`` は ``input.T`` を ``imshow`` している
    (``src/plotting/backends/matplotlib_backend.py``)。
    ``SectionFrame.values`` は ``(Z, K)`` = ``(n_c, n_f)`` を期待するため、
    転置を**ここで 1 度だけ**吸収する (``section_frame._orient`` と同じ
    考え方)。正方格子は契約どおり ``(n_f, n_c)`` と読む。
    """
    if values.ndim != 2:
        return None
    if values.shape == (n_f, n_c):
        return np.ascontiguousarray(values.T)
    if values.shape == (n_c, n_f):
        return values
    return None


_CONTRACT = ("cmp_x", "picks", "res_maps", "f_meshes", "c_meshes", "method", "depth_factor")
"""``build_dispersion_series`` が duck typing で読む 7 属性。

``adapters/group_ops.py::RayleighRunResult`` の同名属性に対応する。
1 つでも欠ければ ``None`` = 「その解析はピッキング編集非対応」。
``qc`` は契約に**入れない** —— Nyquist 帯は描ければ描く、程度のもので、
帯が無くても編集自体はできる (``band_at`` が ``None`` を返すだけ)。
"""


def build_dispersion_series(
    result: Any,
    *,
    name: str = "",
    label: str = TARGET_LABEL,
    profile_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    | None = None,
) -> DispersionSeries | None:
    """解析結果を :class:`DispersionSeries` にする。**duck typing のみ**。

    ``cmp_x`` / ``picks`` / ``res_maps`` / ``f_meshes`` / ``c_meshes`` /
    ``method`` / ``depth_factor`` を読む。1 つでも欠けていれば ``None``
    —— 呼び手はそれを「この解析結果はピッキング編集に対応していない」
    と読む (``build_gather_series`` と同じ約束)。

    ``targets`` (= ``cmp_x``) は**昇順**に整え、並列配列 (``picks`` 他)
    も同じ順に並べ替える。並列配列の長さが ``cmp_x`` と揃わない場合も
    ``None`` (回収側 ``collect_rayleigh_result`` が既に切り詰めている
    はずなので、ここで揃わないのは契約違反 = 非対応とみなす)。

    ``res_maps`` の**形**が ``f_meshes`` / ``c_meshes`` の格子と合わない
    場合も ``None`` —— 代表 1 組だけを :func:`_grids_agree` で見る。
    形の食い違いは ``image_at`` まで行かないと分からないので、そこで
    初めて例外にすると「窓を開いた瞬間に落ちる」ことになる。
    """
    values = {attr: getattr(result, attr, None) for attr in _CONTRACT}
    if any(value is None for value in values.values()):
        return None
    try:
        targets = np.asarray(values["cmp_x"], dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if targets.size == 0:
        return None

    picks = list(values["picks"])
    res_maps = list(values["res_maps"])
    f_meshes = list(values["f_meshes"])
    c_meshes = list(values["c_meshes"])
    if not (
        len(picks) == len(res_maps) == len(f_meshes) == len(c_meshes) == targets.size
    ):
        return None

    # 分散イメージの形が格子と合わないものは、開いてから落ちるより
    # ここで「非対応」に落とす (代表 1 組の形だけを見る)。
    if not _grids_agree(res_maps[0], f_meshes[0], c_meshes[0]):
        return None

    qc_raw = getattr(result, "qc", None)
    qc = list(qc_raw) if qc_raw is not None else None
    if qc is not None and len(qc) != targets.size:
        qc = None

    # 理論曲線も ``qc`` と同じく契約の外: 揃わなければ描かないだけ。
    theory_raw = getattr(result, "theory_curves", None)
    theory = list(theory_raw) if theory_raw is not None else None
    if theory is not None and len(theory) != targets.size:
        theory = None

    # 昇順の保証: mixin は昇順で返すが (``RayleighRunResult`` 契約)、
    # duck typing の相手に並び順を要求しない。並列配列も同じ順にする。
    order = np.argsort(targets, kind="stable")
    if not np.array_equal(order, np.arange(targets.size)):
        targets = targets[order]
        picks = [picks[i] for i in order]
        res_maps = [res_maps[i] for i in order]
        f_meshes = [f_meshes[i] for i in order]
        c_meshes = [c_meshes[i] for i in order]
        qc = [qc[i] for i in order] if qc is not None else None
        theory = [theory[i] for i in order] if theory is not None else None

    return DispersionSeries(
        targets=targets,
        res_maps=res_maps,
        f_meshes=f_meshes,
        c_meshes=c_meshes,
        picks=picks,
        qc=qc,
        profile_fn=profile_fn,
        name=name,
        label=label,
        picking_diagnosis=getattr(result, "picking_diagnosis", None),
        rms_summary=getattr(result, "rms_summary", None),
        theory_curves=theory,
    )
