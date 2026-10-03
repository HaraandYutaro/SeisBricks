import numpy as np


def _is_unset(value):
    """``None`` と npz 由来の ``array(None, dtype=object)`` を未設定と判定する。

    ``TraceEditor.save`` は ``None`` も保存対象に含めるため、npz から復元すると
    0 次元 object 配列になり素の ``is None`` 判定を通り抜ける。
    ``TraceEditor.sort_by_distance`` の ``has_valid_values`` と同じ考え方。
    """
    if value is None:
        return True
    return (
        isinstance(value, np.ndarray)
        and value.shape == ()
        and value.dtype == object
        and value.item() is None
    )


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

        ``source`` は任意キーで既存データの多くは ``source_x`` しか持たないため、
        未設定時は ``source_x`` を代用し、その旨を 1 インスタンスにつき 1 回だけ
        通知する。
        """
        source = getattr(self, "source", None)
        if _is_unset(source):
            if not getattr(self, "_hitpoint_fallback_notified", False):
                print(
                    f"[{getattr(self, 'name', '?')}] self.source が未設定のため、"
                    f"self.source_x (={self.source_x}) を self.source の代用として "
                    "CMP 座標を計算します。起伏のある測線では、測線に沿った距離と"
                    "水平距離の差だけ CMP 位置がずれます。"
                )
                self._hitpoint_fallback_notified = True
            return self.source_x
        return source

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
