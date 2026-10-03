"""LineFrame: 1 本の折れ線 (x-y) を描くための入力。

解析ブロック直下のプレビュー枠 (``AnalysisPreviewItem``) は、もともと
:class:`~src.seisbricks.app.section_frame.SectionFrame` (2 次元格子)
しか映せなかった。``group.backscatter_distribution`` の結果は
「距離ごとの振幅比」という 1 次元の量なので、その席に載せるための型を
ここに置く。

``section_frame.py`` と同じく Qt も ``adapters/`` も import しない
(依存方向 ``ui → app → core → adapters``)。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LineFrame:
    """``y[i]`` が ``x[i]`` の値。``x`` は昇順に並べ替え済み、NaN は除去済み。"""

    x: np.ndarray
    y: np.ndarray
    title: str = ""
    x_label: str = ""
    y_label: str = ""

    @property
    def x_range(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[-1])

    @property
    def y_range(self) -> tuple[float, float]:
        return float(np.min(self.y)), float(np.max(self.y))


def build_line_frame(
    x: object,
    y: object,
    *,
    title: str = "",
    x_label: str = "",
    y_label: str = "",
) -> LineFrame | None:
    """``x`` / ``y`` から :class:`LineFrame` を作る。描ける点が無ければ ``None``。"""
    try:
        xs = np.asarray(x, dtype=float).ravel()
        ys = np.asarray(y, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if xs.size == 0 or xs.size != ys.size:
        return None
    finite = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[finite], ys[finite]
    if xs.size == 0:
        return None
    order = np.argsort(xs, kind="stable")
    return LineFrame(
        x=xs[order], y=ys[order], title=title, x_label=x_label, y_label=y_label
    )
