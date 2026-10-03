"""どの軸を持っているか —— 軸の語彙 (UImodify_v6.pdf p.1 修正案 1).

``adapters/shot_data.py`` (npz を開く側) と ``app/axis_resolution.py``
(その答えで描く軸を決める側) の**両方**が同じ判定を要る。判定が 2 つに
割れると「チップは出ているのに押すと描けない軸」ができるので、実体は
依存方向 (``ui → app → core → adapters``) の一番下に 1 つだけ置き、
``app/axis_resolution.py`` がそれを再輸出する —— ``adapters/`` は
``app/`` を import しない (このツリーの既存の規律)。

numpy 以外は何も import しない葉モジュールである。
"""

from __future__ import annotations

from typing import Any

import numpy as np

AXIS_ORDER: tuple[str, ...] = ("x", "y", "z", "ax1", "ax2")
"""チップを**並べる**順 (v6 p.2 左欄「上から (x,y,z,ax1,ax2) の優先順位で表示」)。

``ax1`` / ``ax2`` は今のところどの npz にも無い —— ``SingleProcesser``
の ``_input_axis`` が設定するのは ``x`` / ``y`` / ``z`` だけで、
``sample_data/npz/**`` 94 本の実測でも 2 次元なのは ``y`` のみ。それでも
表に入れてあるのは、``_singleprocessor`` (single_processor.py:174) が既に
``["x","y","z","ax1","ax2"]`` を回しているからで、npz にその 2 本が生えた
日に**このモジュールも呼び出し側も 1 行も直らない**。
"""

PREVIEW_PRIORITY: tuple[str, ...] = ("z", "y", "x", "ax1", "ax2")
"""プレビューが**選ぶ**順 (v6 p.1「次点以降の優先順位: z>y>x>ax1>ax2」)。

並べる順 (:data:`AXIS_ORDER`) と**逆向き**なのは PDF がそう書いている
からで、誤記ではない —— 表示は「そのデータの持ち物の一覧」、選択は
「一番見たい軸」であって、同じ順である必要がない。2 つを隣に置いてある
のは、片方だけ見て「揃っていない」と直されないためである。
"""


def valid_axes_of(data: Any) -> tuple[str, ...]:
    """``data`` が実際に描ける軸を :data:`AXIS_ORDER` の順で返す。

    「有効」の条件は 3 つ (v6 仕様確認事項(1)):

    * ``getattr(data, name)`` が ``np.ndarray`` であること
    * ``ndim == 2`` であること —— 波形は ``(n_traces, n_samples)``
    * ``size > 0`` であること

    ``ndim == 2`` を入れる理由は「``distance`` のような 1 次元配列を軸と
    誤認しないため」ではない (名前で絞っているので誤認は起きない)。
    **チップが出ているのに押すと描けない軸を作らないため**である:
    ``sample_data/npz/realdata/*.npz`` の 29 本は ``x`` と ``z`` を
    「``None`` を包んだ 0 次元 object 配列」として持っており、
    ``isinstance(..., np.ndarray)`` と ``size > 0`` (size は 1) の両方を
    通り抜ける。判定は ``app/waveform_frame.py`` の
    ``build_waveform_frame`` が受け入れる条件 (``ndim != 2`` は
    ``ValueError``) と**同じ**にしてある。
    """
    found: list[str] = []
    for name in AXIS_ORDER:
        values = getattr(data, name, None)
        if not isinstance(values, np.ndarray):
            continue
        if values.ndim != 2 or values.size == 0:
            continue
        found.append(name)
    return tuple(found)
