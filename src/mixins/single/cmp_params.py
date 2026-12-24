import numpy as np

# ``_is_unset`` の定義は取得パラメータの正規化層へ移した
# (``src/io/params.py``)。``src.io`` から ``src.mixins.single`` を import すると
# ``src/mixins/single/__init__.py`` 経由で ``filter`` / ``fft2d`` が走り
# ``matplotlib`` を引き込んでしまうため、依存の向きを逆にしてある。
# ここからの import は従来どおり動く (定義は 1 つだけ)。
from src.io.params import _is_unset, resolve_source  # noqa: F401  (_is_unset は後方互換の再 export)


class CmpParams:
    def _has_line_source(self) -> bool:
        """測線に沿った座標系での震源位置 ``self.source`` が利用可能か。"""
        return not _is_unset(getattr(self, "source", None))

    def _resolve_hitpoint(self):
        """震源位置を「測線に沿った座標系」で解決する。

        ``self.distance`` は測線に沿った弧長座標なので、本来これと対になるのは
        同じ弧長座標で表された ``self.source``。``self.source_x`` は水平 x 座標で
        あり、起伏のある測線では両者は一致しない（平坦かつ 0 点を共有する測線で
        のみ一致する）。

        この意味論の原典は ``src/io/params.py`` (``00_vocabulary.md`` §1-§3) へ
        移設済みである。新しい規約はここで発明せず、あちらに足すこと。

        ``source`` は必須 (``00_vocabulary.md`` §1.1)。``source_x`` しか持たないのは
        ローダを通らない手組みのオブジェクトで、その場合は ``source_x`` を弧長として
        代用し、その旨を 1 インスタンスにつき 1 回だけ通知する。
        """
        source = getattr(self, "source", None)
        # 代用の規則 (source が無ければ source_x を弧長として読む) は
        # ``src/io/params.resolve_source`` が持つ (00_vocabulary.md §3)。
        # 両方無ければここで MissingParameterError になる。
        resolved = resolve_source(self)
        if _is_unset(source):
            if not getattr(self, "_hitpoint_fallback_notified", False):
                print(
                    f"[{getattr(self, 'name', '?')}] self.source が未設定のため、"
                    f"self.source_x (={resolved}) を self.source の代用として "
                    "CMP 座標を計算します。起伏のある測線では、測線に沿った距離と"
                    "水平距離の差だけ CMP 位置がずれます。"
                )
                self._hitpoint_fallback_notified = True
        return resolved

    def get_all_CMP(self, round=4):
        hitpoint = self._resolve_hitpoint()
        interval = self.interval
        sensorNum = self.Num_sensor
        distance = self.distance
        cmp = np.zeros(sensorNum)
        for i in range(sensorNum):
            cmp[i] = np.round((distance[i] + hitpoint) / 2, round)
        return cmp

    def get_all_CMPdist(self):
        hitpoint = self._resolve_hitpoint()
        interval = self.interval
        sensorNum = self.Num_sensor
        distance = self.distance
        dist = np.zeros(sensorNum)
        for i in range(sensorNum):
            dist[i] = (distance[i] - hitpoint) / 2
        return dist

    def get_all_CMPheight(self, dist):
        height = np.zeros(len(dist))
        if not hasattr(self, "z_distance"):
            return height
        distance_max, distance_min = np.max(dist), np.min(dist)
        ind_dmax, ind_dmin = np.argmax(dist), np.argmin(dist)
        for i, d in enumerate(dist):
            if d <= distance_min:
                height[i] = self.z_distance[ind_dmin]
            elif d >= distance_max:
                height[i] = self.z_distance[ind_dmax]
            else:
                plus_mask = dist > d
                minus_mask = dist < d
                plus_index = np.where(plus_mask)[0][np.argmin(dist[plus_mask])]
                minus_index = np.where(minus_mask)[0][np.argmax(dist[minus_mask])]
                height[i] = (
                    self.z_distance[plus_index] + self.z_distance[minus_index]
                ) / 2

        return height
