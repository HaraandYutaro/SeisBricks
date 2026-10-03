"""GatherSeries: 中間生成データを 1 枚ずつ送って見るためのフレーム列
(prompt18 タスク2, ``UImodify_v4.pdf`` p.1-2)。

グループ解析の中には、``output`` に並べて見せるには**数が多すぎる**中間
生成データを持つものがある —— CMP 重合はその第 1 号で、81 本の target
それぞれに offset-time の gather がぶら下がる。v4 p.1-2 はそれを
「ポップアップ + スクロールバーで 1 枚ずつ送る」という形にした。

この層が引き受けるのはその**フレーム列**だけで、GUI は知らない
(``app/`` は PySide6 を import しない)。

* :func:`build_gather_series` は ``adapters`` の結果を **duck typing** で
  読む。依存方向 ``ui → app → core → adapters`` の一方向を守るため
  ``app/`` から ``adapters/`` を import しないのが理由で、
  ``app/waveform_frame.py::build_waveform_frame`` が ``SingleProcesser``
  相手に既にやっている流儀に従う。読めなければ ``None`` を返し、
  それが「この解析結果はプレビュー非対応」という判定そのものになる。
* :class:`GatherSeries` は **1 枚ずつ遅延生成**する。81 枚を先に作ると、
  ポップアップを開くだけで全 target 分の ``WaveformFrame`` が並ぶ。

「位置は値、表示は index」という v4 p.2 の二重表現もここに置く:
:meth:`GatherSeries.index_of_nearest` が距離 [m] を index に落とし、
:meth:`GatherSeries.label_for` が index を ``CMP target (40/81)``
(**1 始まり**) にする。
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Mapping

import numpy as np

from src.seisbricks.app.waveform_frame import WaveformFrame, _resolve_spacing_array

TARGET_DIGITS = 4
"""``cmp_gathering`` の ``round_targets`` 既定値。表示もこれに合わせる。"""

DEFAULT_LABEL = "CMP target"
"""``UImodify_v4.pdf`` p.2 のウィンドウタイトル ``CMP target = 1.1875``。

図中のスクロールバー上のラベルだけ ``Cmp target (40/81)`` と綴りが違うが、
**本文の表記に統一する** (prompt18 確認事項(4)、ユーザ確認済み)。
"""

CACHE_SIZE = 4
"""``frame_at`` が保持する直近フレーム数。前後に 1 つずつ送って戻る操作が
再構築なしで済む最小限。"""


def format_target(value: float) -> str:
    """``1.1875`` / ``-0.25`` / ``18.75`` —— 最大 4 桁、末尾の 0 は落とす。"""
    text = f"{float(value):.{TARGET_DIGITS}f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0", "-") else text


class GatherSeries:
    """``index`` で引ける :class:`WaveformFrame` の列。

    CMP 専用ではない —— :func:`build_gather_series` が読む 7 属性さえ揃えば
    NMO 補正の中間結果でも同じ窓に乗る (prompt18 今後への含み)。窓の側に
    「CMP なら」という分岐を作らないために、表示文字列 (:meth:`title_for` /
    :meth:`label_for`) と軸の単位もここが持つ。
    """

    def __init__(
        self,
        *,
        targets: np.ndarray,
        cmp: Mapping[Any, Any],
        offsets: Mapping[Any, Any],
        fs: float,
        interval: float,
        axis: str = "",
        analysis: str = "",
        name: str = "",
        unit_label: str = "m",
        label: str = DEFAULT_LABEL,
        cache_size: int = CACHE_SIZE,
        y_label: str | None = None,
    ) -> None:
        self.targets = np.asarray(targets, dtype=float)
        self.fs = float(fs)
        self.interval = float(interval)
        self.axis = axis
        self.analysis = analysis
        self.name = name
        self.unit_label = unit_label
        self.label = label
        self.y_label = y_label
        self._cmp = cmp
        self._offsets = offsets
        self._cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[int, WaveformFrame] = OrderedDict()

    # -- 列としての性質 --------------------------------------------------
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

        ``targets`` は昇順なので二分探索の左右を比べるだけ。間隔が不均一
        でも効く —— v4 p.2 のスクロールバーの横軸は index ではなく距離
        なので、等間隔を仮定した割り算では答えがずれる。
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

    # -- 表示文字列 ------------------------------------------------------
    def title_for(self, index: int) -> str:
        """``CMP target = 1.1875`` (v4 p.2 のウィンドウタイトル)。"""
        return f"{self.label} = {format_target(self.value_at(index))}"

    def label_for(self, index: int) -> str:
        """``CMP target (40/81)`` —— **1 始まり**の ``{index}/{total}``。"""
        return f"{self.label} ({self.clamp(index) + 1}/{self.count})"

    # -- フレーム --------------------------------------------------------
    def frame_at(self, index: int) -> WaveformFrame:
        """``index`` 番目の target の gather。**直近数枚だけ**キャッシュする。"""
        index = self.clamp(index)
        cached = self._cache.get(index)
        if cached is not None:
            self._cache.move_to_end(index)
            return cached
        frame = self._build_frame(index)
        self._cache[index] = frame
        self._cache.move_to_end(index)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return frame

    @property
    def cached_indices(self) -> list[int]:
        """いま持っているフレームの index (テスト用: 全 target を先に
        作っていないことを、キャッシュの中身で言えるようにする)。"""
        return list(self._cache)

    def _build_frame(self, index: int) -> WaveformFrame:
        values = np.asarray(self._lookup(self._cmp, index))
        n_traces, n_samples = values.shape
        offsets = self._lookup(self._offsets, index)
        return WaveformFrame(
            values=values,
            t_sec=np.arange(n_samples, dtype=float) / self.fs,
            # ハーフオフセットが本数と合わないときは等間隔に落とす
            # (``build_waveform_frame`` と同じ規則を使い回す)。
            spacing_array=_resolve_spacing_array(offsets, n_traces, self.interval),
            interval=self.interval,
            source_x=None,
            horizontal="offset",
            title=self.title_for(index),
            name=self.name,
            axis=self.axis,
            analysis=self.analysis,
            y_label_override=self.y_label,
        )

    def _lookup(self, mapping: Mapping[Any, Any], index: int) -> Any:
        """``targets[index]`` を鍵に dict を引く。

        mixin 側の鍵は ``np.float64`` (``merge_close_targets`` の
        ``np.unique``)。``float`` と等価に hash されるので普通は素通りする
        が、鍵の型が変わっても落ちないように両方試す。
        """
        key = self.targets[index]
        try:
            return mapping[key]
        except KeyError:
            return mapping[float(key)]


def build_gather_series(
    result: Any, *, name: str = "", label: str = DEFAULT_LABEL
) -> GatherSeries | None:
    """解析結果を :class:`GatherSeries` にする。**duck typing のみ**。

    ``adapters/group_ops.py::CmpGatherResult`` の 7 属性
    (``targets`` / ``cmp`` / ``offsets`` / ``fs`` / ``interval`` / ``axis`` /
    ``analysis_name``) を読む。1 つでも欠けていれば ``None`` —— 呼び手は
    それを「この解析結果はプレビューに対応していない」と読む。

    ``targets`` は**昇順・一意**に整え、``cmp`` / ``offsets`` の両方に
    2 次元の実体がある target だけを残す。全滅したら ``None``。
    """
    targets = getattr(result, "targets", None)
    cmp = getattr(result, "cmp", None)
    offsets = getattr(result, "offsets", None)
    fs = getattr(result, "fs", None)
    interval = getattr(result, "interval", None)
    axis = getattr(result, "axis", None)
    analysis = getattr(result, "analysis_name", None)
    y_label = getattr(result, "y_label", None)
    if targets is None or axis is None or analysis is None:
        return None
    if not isinstance(cmp, Mapping) or not isinstance(offsets, Mapping):
        return None
    try:
        targets = np.unique(np.asarray(targets, dtype=float).ravel())
        fs = float(fs)
        interval = float(interval)
    except (TypeError, ValueError):
        return None
    if targets.size == 0 or not np.isfinite(fs) or fs <= 0.0:
        return None

    usable = [target for target in targets if _has_gather(cmp, offsets, target)]
    if not usable:
        return None
    return GatherSeries(
        targets=np.asarray(usable, dtype=float),
        cmp=cmp,
        offsets=offsets,
        fs=fs,
        interval=interval,
        axis=str(axis),
        analysis=str(analysis),
        name=name,
        label=label,
        y_label=y_label,
    )


def _has_gather(
    cmp: Mapping[Any, Any], offsets: Mapping[Any, Any], target: Any
) -> bool:
    for mapping in (cmp, offsets):
        if target not in mapping and float(target) not in mapping:
            return False
    values = cmp[target] if target in cmp else cmp[float(target)]
    array = np.asarray(values)
    return array.ndim == 2 and array.size > 0
