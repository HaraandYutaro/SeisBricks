"""PickEdit: 分散曲線ピッキング編集の純粋な状態機械
(prompt23a タスク2, ``UImodify_v5.pdf`` p.6)。

``ui/grid_view/gestures.py`` と同じ流儀: **QApplication 無しでテストできる**
ことが設計そのもので、ここが受け取るのはデータ座標 (周波数 [Hz] と
位相速度 [m/s]) だけで、Qt のイベントも画像も知らない。クリック位置の
データ座標への変換 (``scene_to_data``) は View 側の仕事である。

状態は内部に ``(f, c)`` の 2 本だけを持ち、常に **f 昇順・重複なし**
(同じ f は後勝ち) に正規化して保つ。操作は全部で 5 つ:

* ``add_or_move`` — グリッドに吸着して点を足す。**同じ f グリッド点に
  既存点があれば追加せず、その点の c を移動する** (p.6 の
  「左クリック: 追加 / 移動(グリッドに吸着)」)。
* ``delete_nearest`` — 右クリック。**f 方向で最近傍**の点を消す。
* ``clear`` — 全点を消す (「クリア」ボタン)。
* ``undo`` — 1 手戻す (Ctrl+Z)。
* ``reset`` — 初期状態に戻す (「破棄」ボタン)。

``can_apply`` (2 点以上) は既存 matplotlib 側の ``go`` ボタンの有効化条件
(``n_points >= 2``) に揃えたもので、``reset`` / ``clear`` も含めた全操作が
undo 履歴に乗る —— 「破棄」も取り消せるほうが、誤操作で編集を失わない。
"""

from __future__ import annotations

from typing import Any

import numpy as np

HISTORY_LIMIT = 100
"""undo 履歴の上限。81 target を連続で編集しても溢れない程度の上限として
設ける (無制限に積むと、開きっぱなしの窓が編集のたびに配列を溜め込む)。"""

MIN_APPLY_POINTS = 2
"""「変更を適用」を有効にする最少点数。既存 matplotlib GUI の ``go`` の
条件 (``n_points >= 2``) に揃える。"""


def _nearest_index(grid: np.ndarray, value: float) -> int:
    """昇順 ``grid`` 上で ``value`` に最も近い要素の index。

    ``GatherSeries.index_of_nearest`` と同じ二分探索の左右比較。
    等間隔を仮定した割り算では、刻みが不均一なグリッドで答えがずれる。
    """
    position = int(np.searchsorted(grid, value))
    if position <= 0:
        return 0
    if position >= grid.size:
        return int(grid.size) - 1
    left, right = grid[position - 1], grid[position]
    return position - 1 if (value - left) <= (right - value) else position


class PickEdit:
    """1 枚の分散イメージ上のピック編集状態。

    ``f_grid`` / ``c_grid`` は分散イメージの周波数・位相速度グリッドで、
    クリック位置はすべてこのグリッドに**吸着**する (p.6)。
    ``f`` / ``c`` は初期ピック (自動ピックの結果)。空でもよい ——
    その場合はユーザーがゼロから引く (既存 GUI と同じ)。
    """

    def __init__(
        self,
        f_grid: Any,
        c_grid: Any,
        f: Any,
        c: Any,
        *,
        history_limit: int = HISTORY_LIMIT,
    ) -> None:
        self._f_grid = np.asarray(f_grid, dtype=float).ravel()
        self._c_grid = np.asarray(c_grid, dtype=float).ravel()
        if self._f_grid.size == 0 or self._c_grid.size == 0:
            raise ValueError("f_grid / c_grid は空にできません")
        f0, c0 = self._normalize(
            np.asarray(f, dtype=float).ravel(), np.asarray(c, dtype=float).ravel()
        )
        # 初期状態は参照を持ち回らない —— reset() が戻る先を後続の編集が
        # 書き換えないよう、ここで固める。
        self._initial = (f0.copy(), c0.copy())
        self._f = f0.copy()
        self._c = c0.copy()
        self._history_limit = max(1, int(history_limit))
        self._history: list[tuple[np.ndarray, np.ndarray]] = []

    # -- 正規化 ------------------------------------------------------------
    @staticmethod
    def _normalize(f: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """f 昇順・重複なしに整える。同じ f は**後勝ち**。"""
        if f.shape != c.shape:
            raise ValueError(
                f"f / c の長さが一致しません ({f.shape} vs {c.shape})"
            )
        order = np.argsort(f, kind="stable")
        f, c = f[order], c[order]
        if f.size == 0:
            return f, c
        # 同じ f が並んだとき後のものを残す = 各 run の最後だけ True
        keep = np.ones(f.size, dtype=bool)
        keep[:-1] = f[:-1] != f[1:]
        return f[keep], c[keep]

    def _snap(self, f_value: float, c_value: float) -> tuple[float, float]:
        """クリック位置を最も近いグリッド点へ吸着する。"""
        f_snapped = float(self._f_grid[_nearest_index(self._f_grid, f_value)])
        c_snapped = float(self._c_grid[_nearest_index(self._c_grid, c_value)])
        return f_snapped, c_snapped

    # -- 操作 --------------------------------------------------------------
    def add_or_move(self, f_value: float, c_value: float) -> None:
        """左クリック: グリッドに吸着して点を追加 / 同じ f の点の c を移動。"""
        f_new, c_new = self._snap(float(f_value), float(c_value))
        matches = np.nonzero(self._f == f_new)[0]
        if matches.size:
            index = int(matches[0])
            if self._c[index] == c_new:
                return  # 変化なし —— 履歴を汚さない
            self._push_history()
            self._c[index] = c_new
            return
        self._push_history()
        self._f, self._c = self._normalize(
            np.append(self._f, f_new), np.append(self._c, c_new)
        )

    def delete_nearest(self, f_value: float, c_value: float | None = None) -> None:
        """右クリック: **f 方向で最近傍**の点を消す。

        ``c_value`` はクリック位置の記録のためだけに受け取り、最近傍の
        判定には使わない —— 判定軸は f のみ (タスク2 仕様)。
        """
        if self._f.size == 0:
            return
        index = int(np.argmin(np.abs(self._f - float(f_value))))
        self._push_history()
        self._f = np.delete(self._f, index)
        self._c = np.delete(self._c, index)

    def clear(self) -> None:
        """「クリア」ボタン: 全点を消す。``undo`` で戻せる。"""
        if self._f.size == 0:
            return
        self._push_history()
        self._f = np.empty(0, dtype=float)
        self._c = np.empty(0, dtype=float)

    def undo(self) -> None:
        """1 手戻す。履歴が無ければ何もしない。"""
        if not self._history:
            return
        self._f, self._c = self._history.pop()

    def reset(self) -> None:
        """「破棄」ボタン: 初期状態 (コンストラクタの ``f`` / ``c``) に戻す。

        こちらも ``undo`` で戻せる —— 「破棄」のつもりが誤操作だった
        ときに編集を失わないため。
        """
        if not self.dirty:
            return
        self._push_history()
        self._f = self._initial[0].copy()
        self._c = self._initial[1].copy()

    def _push_history(self) -> None:
        self._history.append((self._f.copy(), self._c.copy()))
        while len(self._history) > self._history_limit:
            self._history.pop(0)

    @property
    def history_depth(self) -> int:
        """積んである undo 履歴の件数 (テスト用)。"""
        return len(self._history)

    # -- 状態 --------------------------------------------------------------
    @property
    def points(self) -> tuple[np.ndarray, np.ndarray]:
        """現在の ``(f, c)``。**f 昇順・重複なし**。内部配列のコピー。"""
        return self._f.copy(), self._c.copy()

    @property
    def can_apply(self) -> bool:
        """「変更を適用」を押せるか (2 点以上)。"""
        return int(self._f.size) >= MIN_APPLY_POINTS

    @property
    def dirty(self) -> bool:
        """初期状態から変化があるか。"""
        f0, c0 = self._initial
        return not (
            self._f.shape == f0.shape
            and np.array_equal(self._f, f0)
            and np.array_equal(self._c, c0)
        )
