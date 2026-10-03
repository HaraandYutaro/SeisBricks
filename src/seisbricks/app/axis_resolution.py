"""どの 1 本を描くか (UImodify_v6.pdf p.1 修正案 1).

p.1 は列ヘッダに 2 つのことを求めている —— 上段に名前だけ、下段に
「そのデータが実際に持っている軸」のチップ。そして output のプレビューは
決め打ちの ``y`` をやめ、「一番見たい 1 本」を選ぶ。

ここに置くのは**純関数だけ**である。Qt を import しないので
``QApplication`` 無しでテストでき、``core.model.grid`` も import しない
ので (duck typing) テストが 4 行のダミーで済む。

軸の語彙そのもの (:data:`AXIS_ORDER` / :data:`PREVIEW_PRIORITY` /
:func:`valid_axes_of`) の実体は ``core/model/axes.py`` にある。npz を開く
``adapters/shot_data.py`` も同じ判定を要るが、``adapters/`` は ``app/``
を import しない (依存方向 ``ui → app → core → adapters``) ため、
両方から見える一番下の層に置いて**ここが再輸出している**。判定が 2 つに
割れると「チップは出ているのに押すと描けない軸」ができる。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from src.seisbricks.core.model.axes import (
    AXIS_ORDER,
    PREVIEW_PRIORITY,
    valid_axes_of,
)

__all__ = [
    "AXIS_ORDER",
    "PREVIEW_PRIORITY",
    "valid_axes_of",
    "USED_AXIS_DATA_PRIORITY",
    "analysis_axis_for",
    "block_axis_for",
    "resolve_preview_axis",
    "resolve_used_axis",
]

USED_AXIS_DATA_PRIORITY: tuple[str, ...] = ("z", "y", "x")
"""解析ブロックが 1 つも無いとき、データから取り出す軸の優先順 (z > y > x)。"""


def block_axis_for(grid: Any, lane_id: Any) -> str | None:
    """そのレーンを覆うブロックのうち、**一番下**の ``params["axis"]``。

    p.1 の「最優先: 最下段(row 番号最大)に設置されている波形処理ブロックで
    指定している引数[対象軸]」。op の種類では分岐しない —— 「波形処理
    ブロック」の実体は ``ui/palette/op_hints.py`` が ``axis`` に
    ``"対象軸"`` を当てている op の集合であり、それは結局
    「``params`` に ``axis`` を持つブロック」と同じ集合だからである。

    **「最下段」は ``Row.index`` が最大の行**であって、``grid.rows`` の
    リスト末尾ではない。実測: ``MoveBlock`` は行き先の行が無いとき
    ``rows.append(Row(index=...))`` するので、リスト順は index 順から
    ずれうる (``[0, 1, 2, 3, 99, -5]`` が実際に作れる)。一方で表示
    (``grid_stack_view`` の ``sorted(grid.rows, key=index)``) も実行順
    (``Grid.chains()``) も index の昇順なので、画面の最下段 =
    index 最大 = チェーンの最後に効いた op、の 3 つが一致する。

    ``core.model.grid.Grid`` を import せず duck typing で読む
    (``rows`` / ``index`` / ``blocks`` / ``span`` / ``params`` だけ)。
    ``Group tools`` の stage は見ない —— p.1 が言っているのは
    **その列の波形処理チェーン**である。
    """
    rows = list(getattr(grid, "rows", ()) or ())
    # index を持たないダミーでも壊れないよう、リスト位置を代替キーに
    # しつつ、同じ index のときは元のリスト順を保つ。
    ordered = sorted(
        enumerate(rows),
        key=lambda pair: (getattr(pair[1], "index", pair[0]), pair[0]),
    )
    for _position, row in reversed(ordered):
        for block in getattr(row, "blocks", ()) or ():
            span = getattr(block, "span", ()) or ()
            if lane_id not in span:
                continue
            axis = (getattr(block, "params", None) or {}).get("axis")
            if isinstance(axis, str) and axis:
                return axis
    return None


def resolve_preview_axis(
    valid: Sequence[str] | Iterable[str],
    *,
    requested: str | None = None,
    block_axis: str | None = None,
) -> str | None:
    """表示する 1 本を決める。有効な軸が 1 つも無ければ ``None`` (= ⚠)。

    優先順位は ``requested`` → ``block_axis`` → :data:`PREVIEW_PRIORITY`。
    どの段でも「``valid`` に無い軸は**無視して次へ落ちる**」——
    ``axis="z"`` と書かれたブロックが ``z`` を持たない列にも掛かって
    いるのは普通のことなので (ブロックは複数レーンにまたがる)、
    そこで諦めると列ごとに ⚠ が並んでしまう。

    ``requested`` (= prompt25 の軸ボタンでユーザが選んだ軸) を
    ``block_axis`` より**上**に置いてあるのは意図的である。p.1 は
    「ブロックの対象軸が最優先」と書いているが、それは**ユーザがまだ
    何も選んでいないとき**の話で、軸ボタンを押した直後にブロックの値へ
    引き戻される窓は使えない。``requested is None`` のとき (= 既定、
    ``AxisSpec.axis`` の初期値) は p.1 の字面どおりブロックの対象軸が
    最優先になる。
    """
    available = tuple(valid)
    for candidate in (requested, block_axis):
        if candidate is not None and candidate in available:
            return candidate
    for candidate in PREVIEW_PRIORITY:
        if candidate in available:
            return candidate
    return None


def analysis_axis_for(groups: Iterable[Any]) -> str | None:
    """ブロック UI 全体の解析ブロックから **used axis** を 1 つ選ぶ。

    グループ列を「列」、``GroupLane.analyses`` の並び位置を「行」とみなし、
    ``params["axis"]`` を持つ解析ブロックが在る**最も下の行**を採る。その行に
    複数の列があって軸が食い違うときは**一番左の列** (``order`` 最小) の軸。
    ``axis`` を持たない解析ブロック (Kirchhoff 等) は数えない。
    1 つも無ければ ``None`` —— 呼び手はデータの軸に落とす
    (:func:`resolve_used_axis`)。

    ``groups`` は ``Document.all_groups()`` (入れ子のグループも含む)。
    ``block_axis_for`` と同じく duck typing で読む
    (``order`` / ``analyses`` / ``params`` だけ)。
    """
    best: tuple[tuple[int, int, int], str] | None = None
    for position, group in enumerate(groups or ()):
        order = getattr(group, "order", position)
        for level, block in enumerate(getattr(group, "analyses", ()) or ()):
            axis = (getattr(block, "params", None) or {}).get("axis")
            if not (isinstance(axis, str) and axis):
                continue
            key = (-level, order, position)
            if best is None or key < best[0]:
                best = (key, axis)
    return best[1] if best is not None else None


def resolve_used_axis(
    analysis_axis: str | None,
    data_axes: Sequence[str] | Iterable[str] = (),
    *,
    allowed: Sequence[str] | Iterable[str] | None = None,
) -> str | None:
    """配置するブロックの ``axis`` 既定値 (used axis) を決める。

    1. ``analysis_axis`` (:func:`analysis_axis_for`) —— ただし ``allowed``
       (そのブロックが選べる軸) に在り、データの軸が分かっていればその中にも
       在るときだけ。
    2. データが持つ軸を :data:`USED_AXIS_DATA_PRIORITY` (z > y > x) の順で。
    3. どちらも無ければ ``allowed`` の中を同じ順で。それも無ければ ``None``。
    """
    data = tuple(data_axes)
    permitted = tuple(allowed) if allowed is not None else None

    def ok(axis: str | None) -> bool:
        return bool(axis) and (permitted is None or axis in permitted)

    if ok(analysis_axis) and (not data or analysis_axis in data):
        return analysis_axis
    for pool in (data, permitted or ()):
        for axis in USED_AXIS_DATA_PRIORITY:
            if axis in pool and ok(axis):
                return axis
    return None
