"""SectionFrame: x-y-値の 2 次元格子を 1 枚描くための入力
(prompt21 タスク1, ``UImodify_v5.pdf`` p.2)。

「二次元 Vs 解析が終了次第、二次元断面のプレビューを output 欄に表示する」
—— その **プレビューに映すもの** だけをここが持つ。Qt は知らない
(``app/`` は PySide6 を import しない) し、``adapters/`` も知らない
(依存方向 ``ui → app → core → adapters`` の一方向を守るため、
:func:`build_section_frame` は結果を **duck typing** で読む。
``app/gather_frames.py::build_gather_series`` と同じ流儀)。

**断面専用の型ではない。** :class:`SectionFrame` は「x-y-値の 2 次元格子」
であって、Pseudo-2D Vs 断面はその第 1 号にすぎない。prompt23 の分散イメージ
(横軸 周波数、縦軸 位相速度、値 エネルギー)も同じ型に乗る —— 違うのは
ラベルと ``y_down`` と配色だけで、そのすべてがフィールドとして外から来る。
だから「断面」という言葉をこの型の**内部**に持ち込まないこと。

読む属性は 2 段 (確認事項(4)):

1. ``result.section`` —— prompt20 の ``RayleighRunResult`` が生えたときの口。
   無ければ ``result`` 自身を見る。
2. そのオブジェクトの ``cmpx`` / ``depthz`` / ``vsgrid``
   —— ``Pseudo2DVsSection`` の契約 (``src/inversion/rayleigh/model.py:175``)。

読めなければ ``None`` = プレビュー非対応。Love 波逆解析や走時トモグラフィが
同じ断面を返すようになった日に、**何も足さずに**プレビューが出る。
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

_MISSING = object()
"""``getattr`` の既定値。``section`` が**無い**ことと、在って ``None``
であることを区別するために要る (前者は結果自身を断面として読む)。"""

_DEFAULT_X_LABEL = "CMP 位置 [m]"
_DEFAULT_Y_LABEL = "深度 [m]"
_DEFAULT_VALUE_LABEL = "Vs [m/s]"

PERCENTILE_CLIP = (2.0, 98.0)
"""``vmin`` / ``vmax`` を取るパーセンタイル。

生の ``min`` / ``max`` ではなく 2–98% なのは、逆解析の断面が端の 1 セルだけ
桁違いの Vs を持つことがあり、そこに色域を全部持っていかれると残り全部が
のっぺりした 1 色になるため。外れ値は色域の端にクリップされて**消えない**。
"""


@dataclass(frozen=True)
class SectionFrame:
    """1 枚の 2 次元格子。``values[i, j]`` が ``(y[i], x[j])`` の値。"""

    x: np.ndarray
    """(K,) 横軸の格子点。Vs 断面では CMP 位置 [m]。"""

    y: np.ndarray
    """(Z,) 縦軸の格子点。Vs 断面では深度 [m] で、``y_down`` と共に読む。"""

    values: np.ndarray
    """(Z, K) 値。``NaN`` は欠測で、**描かない** (透明)。"""

    title: str = ""
    x_label: str = _DEFAULT_X_LABEL
    y_label: str = _DEFAULT_Y_LABEL
    value_label: str = _DEFAULT_VALUE_LABEL

    y_down: bool = True
    """``y[0]`` を**上**に描くか。深度断面は真 (浅い側が上)。

    分散イメージのように y が上向きに増える量では偽になり、``y[0]`` が
    下に来る。``_vs_section_impl`` の ``ax.invert_yaxis()`` に当たる。
    """

    vmin: float | None = None
    vmax: float | None = None

    y_edges: np.ndarray | None = None
    """(Z+1,) 行の境目。Vs 断面では層の境目の深さ [m]。

    ``y`` は行の**中心**なので、行の高さが揃っていないと境目は中心から正確には
    決まらない。``None`` なら隣り合う中心の中点を境目とみなす。
    """

    @property
    def shape(self) -> tuple[int, int]:
        """``(Z, K)``。"""
        return (int(self.y.size), int(self.x.size))

    @property
    def levels(self) -> tuple[float, float]:
        """描画に使う色域。``vmin`` / ``vmax`` が無ければ有限値の範囲。"""
        low = self.vmin
        high = self.vmax
        if low is None or high is None:
            finite = self.values[np.isfinite(self.values)]
            if finite.size == 0:
                return (0.0, 1.0)
            low = float(finite.min()) if low is None else low
            high = float(finite.max()) if high is None else high
        if not (high > low):
            high = low + 1.0
        return (float(low), float(high))


UNEVEN_TOLERANCE = 0.01
"""セルの幅のばらつきが平均のこの割合以下なら、等間隔とみなす (丸め誤差の分)。"""

REGULAR_CELLS = (1200, 2400)
"""不等間隔の軸を割り当て直すときのセル数の下限と上限。"""


def _axis_edges(axis: np.ndarray, edges: np.ndarray | None) -> np.ndarray | None:
    """昇順の軸のセルの境目 (n+1,)。割り当て直せない軸なら ``None``。

    ``edges`` が ``axis`` と食い違うとき (数が合わない、中心を挟んでいない) は
    使わず、隣り合う中心の中点を境目とみなす。
    """
    if axis.size < 2 or not np.all(np.isfinite(axis)):
        return None
    step = np.diff(axis)
    if not np.all(step > 0.0):
        return None
    if edges is not None:
        edges = np.asarray(edges, dtype=float).ravel()
        if (
            edges.size == axis.size + 1
            and np.all(np.diff(edges) > 0.0)
            and np.all((edges[:-1] <= axis) & (axis <= edges[1:]))
        ):
            return edges
    return np.concatenate(
        [
            [axis[0] - step[0] / 2.0],
            (axis[:-1] + axis[1:]) / 2.0,
            [axis[-1] + step[-1] / 2.0],
        ]
    )


def _regular_axis(
    axis: np.ndarray, edges: np.ndarray | None, cells: int | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(等間隔の中心, 元のセルの番号)``。もともと等間隔なら ``None``。"""
    edges = _axis_edges(np.asarray(axis, dtype=float), edges)
    if edges is None:
        return None
    width = np.diff(edges)
    if np.ptp(width) <= UNEVEN_TOLERANCE * width.mean():
        return None
    low, high = float(edges[0]), float(edges[-1])
    if cells is None:
        # いちばん薄いセルにも 3 行は当てる (上限まで)
        cells = int(np.clip(np.ceil(3.0 * (high - low) / width.min()), *REGULAR_CELLS))
    centers = low + (np.arange(cells) + 0.5) * (high - low) / cells
    index = np.searchsorted(edges, centers, side="right") - 1
    return centers, np.clip(index, 0, width.size - 1)


def regular_grid(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    y_edges: np.ndarray | None = None,
    cells: tuple[int | None, int | None] = (None, None),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """画像として描ける等間隔の格子 ``(x, y, values)`` にする。

    画像は全部の行を同じ高さ、全部の列を同じ幅で描く。層の厚さが深さで違う
    Vs 断面や、CMP が途中で抜けた断面をそのまま渡すと、値が違う深さ・違う位置に
    出てしまう。**絵にする側は必ずここを通すこと** (拡大窓・サムネイル・画像保存)。

    不等間隔の軸だけを細かい等間隔のセルに割り当て直す。値は補間しないので、
    層ごとの一様な色も欠測 (``NaN``) もそのまま残る。等間隔の軸 (と昇順でない軸)
    には触らず、両方ともそうなら渡された配列をそのまま返す。

    :param cells: 割り当て直すときのセル数 ``(横, 縦)``。``None`` なら自動。
    """
    new_x = _regular_axis(x, None, cells[0])
    new_y = _regular_axis(y, y_edges, cells[1])
    if new_y is not None:
        y, rows = new_y
        values = np.asarray(values)[rows]
    if new_x is not None:
        x, columns = new_x
        values = np.asarray(values)[:, columns]
    return x, y, values


def build_section_frame(result: Any, *, name: str = "") -> SectionFrame | None:
    """解析結果を :class:`SectionFrame` にする。**duck typing のみ**。

    ``None`` は「この解析結果はプレビュー非対応」であり、呼び手はそれを
    そのまま「プレビュー枠を作らない」と読む (prompt21 確認事項(1):
    結果が無い解析には枠自体を作らない)。

    読む属性は必須 3 つ (``cmpx``/``depthz``/``vsgrid``) + 任意 4 つ
    (``x_label``/``y_label``/``value_label``/``y_down``/``zero_as_missing``)。
    任意属性が無ければ v9 以前と同じ絵になる (plan30 §12 G4)。

    ``metadata["depth_edges"]`` (層の境目の深さ) があれば ``y_edges`` に渡す。
    """
    section = getattr(result, "section", _MISSING)
    if section is _MISSING:
        section = result  # 1 段目が無い: 結果そのものが断面かもしれない
    if section is None:
        # 1 段目が**在って** ``None``: ``RayleighRunResult`` の契約で
        # 「断面は出ていない」(単一 target / LCI)。結果そのものを読み直しに
        # 行くのは間違いで、そこには断面が無いことが分かっている。
        return None

    x = getattr(section, "cmpx", None)
    y = getattr(section, "depthz", None)
    values = getattr(section, "vsgrid", None)
    if x is None or y is None or values is None:
        return None

    try:
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if x.size == 0 or y.size == 0 or values.ndim != 2:
        return None

    values = _orient(values, n_y=y.size, n_x=x.size)
    if values is None:
        return None

    # ``_vs_section_impl`` と同じ前処理: Vs=0 は「層が無い」ことの符牒で、
    # 値ではない。同じ絵に見せる以上、同じところを欠測にする。
    # ``zero_as_missing`` が無ければ現行どおり真 (v9 以前と同じ絵になる)。
    if bool(getattr(section, "zero_as_missing", True)):
        values = np.where(values == 0.0, np.nan, values)

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None  # 全 NaN の断面は「絵にならない」= プレビュー非対応
    low, high = (float(v) for v in np.percentile(finite, PERCENTILE_CLIP))

    metadata = getattr(section, "metadata", None)
    edges = metadata.get("depth_edges") if isinstance(metadata, dict) else None

    return SectionFrame(
        x=x,
        y=y,
        values=values,
        title=name,
        x_label=str(getattr(section, "x_label", _DEFAULT_X_LABEL)),
        y_label=str(getattr(section, "y_label", _DEFAULT_Y_LABEL)),
        value_label=str(getattr(section, "value_label", _DEFAULT_VALUE_LABEL)),
        y_down=bool(getattr(section, "y_down", True)),
        vmin=low,
        vmax=high,
        y_edges=None if edges is None else np.asarray(edges, dtype=float).ravel(),
    )


def _orient(values: np.ndarray, *, n_y: int, n_x: int) -> np.ndarray | None:
    """``values`` を常に ``(Z, K)`` に正規化する (タスク1)。

    ``Pseudo2DVsSection.__post_init__`` は ``(Z, K)`` を強制しているので実物は
    必ずそちらだが、この関数が読むのは duck typing の相手であって
    ``Pseudo2DVsSection`` とは限らない —— 転置を**ここで 1 度だけ**吸収して
    おかないと、下流の描画・キャッシュ・軸ラベルの全部が向きを気にする羽目に
    なる。``Z == K`` の正方格子は契約どおり ``(Z, K)`` と読む。
    """
    if values.shape == (n_y, n_x):
        return values
    if values.shape == (n_x, n_y):
        return np.ascontiguousarray(values.T)
    return None


def write_section_csv(frame: SectionFrame, path: str) -> None:
    """:class:`SectionFrame` をグリッド CSV に書く (v9 の ``データの保存``)。

    縦軸=``y`` (深度)・横軸=``x`` (CMP 位置) のグリッドで、見出し行/列に
    それぞれの座標を並べる。``values`` の欠測 (``NaN``) はそのまま空セルに
    する —— ``build_section_frame`` の欠測規約をここで新しく判定はしない。
    """
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["depth(m)", *(f"{x:.6g}" for x in frame.x)])
        for y_value, row in zip(frame.y, frame.values):
            writer.writerow(
                [f"{y_value:.6g}"]
                + ["" if not np.isfinite(v) else f"{v:.6g}" for v in row]
            )


def content_key(frame: SectionFrame) -> str:
    """中身から引く安定キー (``ThumbnailCache`` 用)。

    ``app/output_preview.py::frame_content_key`` と同じ流儀で、同じ理由:
    ``build_section_frame`` は Run のたびに新しいオブジェクトを作るので、
    ``id()`` で引くと**必ず**外れる。逆に中身が 1 セルでも動けば当たっては
    ならない。ハッシュに入れるのは :func:`render_image` が実際に読むもの
    —— 3 つの配列と、行の境目と、色域と、軸の向きと、字面 —— で全部である。
    """
    digest = hashlib.blake2b(digest_size=16)
    arrays = [frame.values, frame.x, frame.y]
    if frame.y_edges is not None:
        arrays.append(frame.y_edges)
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("utf-8"))
        digest.update(str(contiguous.dtype).encode("utf-8"))
        digest.update(contiguous.tobytes())
    digest.update(
        repr(
            (
                frame.title,
                frame.x_label,
                frame.y_label,
                frame.value_label,
                frame.y_down,
                frame.vmin,
                frame.vmax,
            )
        ).encode("utf-8")
    )
    return digest.hexdigest()
