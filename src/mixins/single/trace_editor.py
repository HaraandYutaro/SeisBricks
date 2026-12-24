"""
トレースエディター

"""

import os
import sys
import tempfile
import warnings

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as splinalg
from scipy import signal
from scipy.fft import next_fast_len

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.io.params import is_provided, resolve_source
from src.utils import utils


AXES = ("x", "y", "z")


def _has_valid_axis(x) -> bool:
    """
    軸配列が「実体を持つ」かどうかを判定する。

    x が None           → False
    x が 0 次元で None   → False
    それ以外            → True
    """
    if x is None:
        return False

    if isinstance(x, np.ndarray):  # ndarray かどうかを念のため確認
        # 0-D 配列 (shape == ()) で要素が None
        if x.shape == () and x.dtype == object and x.item() is None:
            return False
        # それ以外（N_ch × N_timesteps など）
        return True

    return True


class TraceEditor:
    def _pickup(self, axis, ch_form, ch_to):
        """
        axis:('x','y','z')
        ch_from:int -> 取り出すstart ch
        ch_to:int -> end ch

        :return: _ax, _analysis, distance, Num_sensor, sensor1
        _ax: array(int32) axis data
        _analysis: str analysis message
        distance: array(float32) x placements array of each sensors [m]
        Num_sensor: int32, number of sensors
        sensor1: float32, 切り出した範囲の先頭 ch の弧長座標 [m]

        ``sensor1`` は ``min(distance)`` ではなく **先頭要素**である。
        ``_pickup`` は範囲切り出しであり、順序は呼び出し側が保証する。
        """
        _ax, _analysis = self.getax_analysis(axis)
        chs = np.arange(ch_form, ch_to + 1)  # chsは1-indexed
        idx = np.asarray(chs, dtype=int) - 1  # ← ここが“for を無くす”ポイント
        distance = self.distance[idx]  # 高度インデックスでそのまま抽出
        new_ax = axis[idx]  # axis == _ax と同じ扱い
        Num_sensor = len(chs)
        sensor1 = self.distance[chs[0]]
        _analysis += f"_pickup(ch{ch_form}-{ch_to})"
        return _ax, _analysis, distance, Num_sensor, sensor1

    def _present_axes(self):
        """
        実体のある軸名 ('x', 'y', 'z' のうち定義済みのもの) を返す
        """
        return [a for a in AXES if _has_valid_axis(getattr(self, a, None))]

    def remove(self, *args, **kwargs):
        """
        指定チャンネルを **全軸 (x, y, z) から** 除去する。

        呼び出し形式::

            sp.remove([0, 4])                 # 推奨
            sp.remove(remove_chs=[0, 4])      # 推奨
            sp.remove("y", remove_chs=[0, 4]) # 旧形式(axis は無視される)
            sp.remove("y", [0, 4])            # 旧形式(axis は無視される)

        :param remove_chs: list of int, 0-indexed channel numbers to remove,
                           ex:[12,78]-> 13ch, 79chが消える
                           空リスト([]) や None の場合は何も除去せずそのまま通過する
        :param axis: 非推奨。旧シグネチャ ``remove(axis, remove_chs)`` との互換の
                     ためだけに受け取り、値は無視される。

        distance / x_distance / z_distance といった形状メタは 1 回の呼び出しにつき
        1 回だけ削除される(軸ごとに呼ぶと二重に削られる旧挙動のバグ修正)。
        """
        # --- 引数解決 (旧シグネチャ remove(axis, remove_chs) との互換) ---
        remove_chs = kwargs.pop("remove_chs", None)
        axis = kwargs.pop("axis", None)
        if kwargs:
            raise TypeError(f"remove() got unexpected keyword arguments {list(kwargs)}")
        pos = list(args)
        if pos and isinstance(pos[0], str):  # 旧形式: 第1引数が axis
            axis = pos.pop(0)
        if pos:
            if remove_chs is not None:
                raise TypeError("remove() got multiple values for argument 'remove_chs'")
            remove_chs = pos.pop(0)
        if pos:
            raise TypeError(
                f"remove() takes at most 2 positional arguments but {len(args)} were given"
            )
        if axis is not None:
            warnings.warn(
                "remove() の axis 引数は非推奨で無視されます(全軸から除去します)。",
                DeprecationWarning,
                stacklevel=2,
            )

        # 除去対象が空なら何もせずに返す(エラーにしない)
        if remove_chs is None or len(remove_chs) == 0:
            return

        target_axes = self._present_axes()
        if not target_axes:
            raise ValueError(
                "x, y, z のいずれも定義されていないため remove() を適用できません。"
            )

        # チャンネル数の基準は distance、無ければ先頭の存在軸
        if _has_valid_axis(getattr(self, "distance", None)):
            n_ch = len(self.distance)
        else:
            n_ch = getattr(self, target_axes[0]).shape[0]
        ax_lengths = {a: getattr(self, a).shape[0] for a in target_axes}
        if any(length != n_ch for length in ax_lengths.values()):
            warnings.warn(
                f"軸ごとのチャンネル数が一致していません: {ax_lengths} (基準 {n_ch})。"
                "同じインデックスで全軸から除去します。",
                UserWarning,
                stacklevel=2,
            )

        # remove_chsに-1以下が入っている場合、0からにする
        if any(ch < 0 for ch in remove_chs):
            remove_chs = [ch if ch >= 0 else 0 for ch in remove_chs]
        # remove_chsの値がチャンネル数を超えている場合、warningを出して収まるように修正する
        if max(remove_chs) >= n_ch:
            print(
                f"Warning: remove_chs contains channel numbers that exceed the number of channels. Adjusting remove_chs to fit the valid range."
            )
            remove_chs = [ch for ch in remove_chs if ch < n_ch]
            if not remove_chs:
                print("No valid channels to remove after adjustment. Exiting remove function.")
                return
        # 重複を削除してソートする
        remove_chs = list(set(remove_chs))
        remove_chs.sort()

        chs = np.asarray(remove_chs, dtype=int)

        # --- 波形: 存在する全軸に適用 ---
        for a in target_axes:
            _ax, _analysis = self.getax_analysis(a)
            self.putax_analysis(a, np.delete(_ax, chs, axis=0), _analysis + f"_rm({remove_chs})")

        # --- 形状メタ: 呼び出しにつき 1 回だけ ---
        if _has_valid_axis(getattr(self, "distance", None)):
            self.distance = np.delete(self.distance, chs, axis=0)
        if _has_valid_axis(getattr(self, "x_distance", None)):
            self.x_distance = np.delete(self.x_distance, chs, axis=0)
        if _has_valid_axis(getattr(self, "z_distance", None)):
            self.z_distance = np.delete(self.z_distance, chs, axis=0)
        if _has_valid_axis(getattr(self, "distance", None)):
            self.Num_sensor = len(self.distance)
            # ch を抜いたら第 1 センサーも変わる。放っておくと sensor1 が
            # 陳腐化する (バグ B4)。全 ch 除去で distance が空になったときは
            # 第 1 センサーが存在しないので、そのまま触らない。
            if np.size(self.distance):
                self.sensor1 = float(np.min(self.distance))
        else:
            self.Num_sensor = getattr(self, target_axes[0]).shape[0]

    def mute_near_offset(self, offset=1.0):
        """
        震源近傍オフセットのチャンネルを **全軸 (x, y, z) から** 除去する。

        ``abs(self.distance[i] - self.source) < offset`` を満たす i 番目の ch を
        集めて :meth:`remove` に渡すだけの薄いラッパである。``remove()`` が軸を
        選ばない (全軸一括除去) ため、本メソッドにも ``axis`` 引数は無い。

        --parameters--
        offset: float -> 震源からのしきい値[m]。既定 1.0。
                         境界は狭義不等号なので、ちょうど offset の ch は残る。

        除去対象が 0 本のときは何もせずに返す (``remove()`` の空リスト通過と
        同じ寛容な挙動)。self.distance / self.source が無い場合は ValueError。
        """
        if not _has_valid_axis(getattr(self, "distance", None)):
            raise ValueError(
                "self.distance が未定義のため mute_near_offset() を適用できません。"
            )
        if not (is_provided(self, "source") or is_provided(self, "source_x")):
            raise ValueError(
                "self.source も self.source_x も未定義のため "
                "mute_near_offset() を適用できません。"
            )
        source = resolve_source(self)

        distance = np.asarray(self.distance, dtype=float).reshape(-1)
        remove_chs = np.flatnonzero(
            np.abs(distance - float(source)) < float(offset)
        ).tolist()

        if not remove_chs:
            return
        if len(remove_chs) == distance.shape[0]:
            warnings.warn(
                f"offset={offset} は全 {distance.shape[0]} ch を近震源と判定します。"
                "残るチャンネルが 0 本になります。",
                UserWarning,
                stacklevel=2,
            )

        # 履歴は remove() が全軸に付ける "_rm([...])" に任せる
        # (軸ごとに別ラベルを足すと軸間で analysis_* がずれるため)。
        self.remove(remove_chs)

    def sort_distance(self):
        """
        距離の昇順に並び替える
        self.distanceを基準にx, y, zを並び替える
        """

        sorted_indices = np.argsort(self.distance)
        if hasattr(self, "x") and _has_valid_axis(self.x):
            self.x = self.x[sorted_indices]
            self.analysis_x += "_sorted"
        if hasattr(self, "y") and _has_valid_axis(self.y):
            self.y = self.y[sorted_indices]
            self.analysis_y += "_sorted"
        if hasattr(self, "z") and _has_valid_axis(self.z):
            self.z = self.z[sorted_indices]
            self.analysis_z += "_sorted"
        if hasattr(self, "x_distance") and self.x_distance is not None:
            self.x_distance = self.x_distance[sorted_indices]
        if hasattr(self, "z_distance") and self.z_distance is not None:
            self.z_distance = self.z_distance[sorted_indices]
        self.distance = self.distance[sorted_indices]
        # 並べ替えで第 1 センサーが変わる。放っておくと sensor1 が陳腐化する
        # (バグ B4)。
        if np.size(self.distance):
            self.sensor1 = float(np.min(self.distance))

    def save(self, dir, savename, *, strict: bool = False):
        """
        npzファイルとして保存

        :param dir: 保存先ディレクトリ
        :param savename: 保存ファイル名(拡張子なし)
        :param strict: True なら npz 化できない属性に出会った時点で ValueError を
            送出する (旧挙動)。デフォルト False では、そうした属性を警告付きで
            スキップして保存を完了する。

        Notes
        -----
        **npz 化できない属性の扱い**
            解析系 mixin は解析結果を ``self`` に格納する。このうち dict や
            dataclass インスタンス (例: ``tt_grid`` / ``tt_pick_result`` /
            ``tt_initial_diagnostics`` / ``tt_elevation_correction`` /
            ``tt_time_lag_info`` / ``fwi_result``) は npz の素直な表現を持たない。

            以前はこれらに出会うと ``ValueError`` を送出していたため、
            ``traveltime_tomography()`` や ``fwi()`` を実行したあとの
            ``save()`` が必ず失敗していた。実害が大きく、かつ

            - これらは *再計算可能な解析成果物* であって元データではない
            - dataclass を pickle して npz に入れると、``load_npz`` が
              ``allow_pickle=True`` で **全キーを読む** ため、クラス定義を
              リネーム/移動しただけで **その npz 全体が読めなくなる**

            ことから、既定ではスキップして波形と取得パラメータの保存を
            優先する。スキップした属性名は 1 回の警告にまとめて報告する。
            旧来どおり失敗させたい場合は ``strict=True`` を指定する。
        """
        # 属性を辞書として収集
        # npz として保存できる型のみを対象とする。None / bool / 数値スカラー
        # (fs, Num_sensor, source, metadata_source, metadata_is_fallback 等) も
        # 含める。np.savez_compressed は内部で np.asanyarray を呼ぶため、これらは
        # 0次元配列として保存され、allow_pickle=True で読み戻せる。
        saveable = (
            np.ndarray,
            np.generic,
            list,
            tuple,
            str,
            bytes,
            int,
            float,
            bool,
            type(None),
        )
        data_dict = {}
        skipped: list = []
        for key, value in self.__dict__.items():
            # 描画プロッタなどアンダースコア始まりの実行時オブジェクト
            # (例: _plotter) は保存対象外
            if key.startswith("_"):
                continue
            if isinstance(value, saveable):
                data_dict[key] = value
            elif strict:
                raise ValueError(
                    f"Unsupported data type for attribute '{key}': {type(value).__name__}"
                )
            else:
                skipped.append(f"{key} ({type(value).__name__})")

        if skipped:
            warnings.warn(
                "npz として保存できない属性をスキップしました: "
                + ", ".join(skipped)
                + "。これらは解析結果であり再計算可能なため、波形・取得パラメータの "
                "保存は正常に完了します。失敗させたい場合は save(..., strict=True) "
                "を使用してください。",
                UserWarning,
                stacklevel=2,
            )

        # ディレクトリが存在しない場合は作成
        if not os.path.exists(dir):
            os.makedirs(dir)

        # 辞書を.npzファイルとして保存
        filepath = os.path.join(dir, savename + ".npz")
        # np.savez_compressed は対象ファイルを直接 truncate して書き始めるため、
        # 書き込み中に中断されると「zip 構造は正常だが中身が切れた」ファイルが残り、
        # 元データを失う (読み込み時に zlib.error となる)。同一ディレクトリの一時
        # ファイルに書き切ってから os.replace で原子的に差し替える。
        fd, tmppath = tempfile.mkstemp(suffix=".npz", dir=dir)
        os.close(fd)
        try:
            np.savez_compressed(tmppath, **data_dict)
            os.replace(tmppath, filepath)
        except BaseException:
            if os.path.exists(tmppath):
                os.remove(tmppath)
            raise

    def getax_analysis(self, axis):
        """
        :param axis:'x', 'y', 'z'
        :return: _ax, _analysis

        if self.x, self.y, self.z is defined
                return self.x, self.analysis_x
        if not defined, and ax1, ax2 is defined -> prototype
                return self.ax1 (if axis == z), self.analysis_ax2 (if axis == x,y)
        if not defined, and ax1, ax2 is not defined
                return self.data, ''
        if not defined, and ax1 is defined, ax2 is not defined
                raise ValueError
        """

        if hasattr(self, axis):
            _ax = getattr(self, axis)
        elif hasattr(self, "ax1") or hasattr(self, "ax2"):
            _ax = self.ax1 if axis == "z" else self.ax2
        elif hasattr(self, "data"):
            print("dataを返します")
            _ax = self.data
        else:
            raise ValueError("x,y,z,ax1,ax2,dataのいずれも定義されていません。")

        if hasattr(self, "analysis_" + axis):
            _analysis = getattr(self, "analysis_" + axis)
        elif hasattr(self, "analysis_ax1") or hasattr(self, "analysis_ax2"):
            _analysis = self.analysis_ax1 if axis == "z" else self.analysis_ax2
        elif hasattr(self, "data"):
            _analysis = ""
        else:
            raise ValueError(
                "x,y,z,ax1,ax2,dataのいずれも定義されていません(このエラーAnalysisの部分で確認されました。)"
            )

        return _ax, _analysis

    def putax_analysis(self, axis, _ax, _analysis, add: str = ""):
        """
        axis: 'x', 'y', 'z'
        _ax: array(int32) axis data
        _analysis: str analysis message
        add: str, 追加のメッセージ
        """

        if axis == "x":  # z方向のデータなら_axはax1, analysis_ax1に追加
            self.x = _ax
            self.analysis_x = _analysis + add
        elif axis == "y":
            self.y = _ax
            self.analysis_y = _analysis + add
        elif axis == "z":
            self.z = _ax
            self.analysis_z = _analysis + add
        else:
            ValueError("axisにはx,y,zのいずれかを入れてください。(格納時)")

    def trace_amp_regularize(self, axis, amp=2**24):
        """
        振幅を正規化する
        :param axis: 'x', 'y', 'z'
        :param amp: int, 振幅の最大値 default 2**24
        :return: None
        """
        _ax, _analysis = self.getax_analysis(axis)
        scale = amp / np.max(np.abs(_ax), axis=1, keepdims=True)  # shape: (num_ch, 1)
        regularized_ax = (scale * _ax).astype(_ax.dtype)  # 振幅を正規化
        self.putax_analysis(axis, regularized_ax, _analysis, add="_amp_reg")

    def timepick(self, axis, t_from, t_to):
        _ax, _analysis = self.getax_analysis(axis)
        fs = self.fs
        _ax = np.delete(_ax, range(int(t_to * fs), _ax.shape[1]), 1)
        _ax = np.delete(_ax, range(int(t_from * fs)), 1)
        t_from = np.round(t_from, 3)
        _analysis += f"_picktime({t_from}"
        self.putax_analysis(axis, _ax, _analysis)

    ##deconvolution##
    def get_source_ch(self):
        """
        起振点に一番近いチャンネルインデックスをリスト型で返す
        :return: source_ch

        ~~例~~
        側線方向の座標 x: 0---1---2---3---4---5---6---7---8---9---10--11--12--13--14--15--16--17--18--19--20--21--[m]
        センサーの位置 R:     o   o   o   o   o   o   o   o   o   o   o   o   o   o   o   o   o   o
        起振震源の位置 S:                         ☆

        source = 6.0 [m] #起振点の測線沿い位置
        distance = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0] #各センサーの位置を示したアレイ
        -> source_ch = [5] (=np.min(np.abs(distance - source)))

        ***TODO:リスト型からarray型に変換して返す様にしたい(20241027)
                -> get_source_ch() を使っているところを今後修正したい
        """
        nearest_index = np.argmin(
            np.abs(np.array(self.distance) - resolve_source(self))
        )
        return nearest_index

    def _wavelet(self, axis, n, window, show, ch=99):
        _ax, _analysis = self.getax_analysis(axis)
        fs = self.fs
        t_to = _ax.shape[1] / fs

        ###基本波形の抽出##############################
        if ch == 99:
            # chの指定が無ければ、起振店近傍のchを特定
            source_ch = self.get_source_ch()
            source = np.array(_ax[source_ch])
        else:
            source = np.array(_ax[ch - 1])

        # 予め起振データの範囲を指定
        wavelett_to = 30.0
        if wavelett_to > t_to:
            wavelett_to = t_to

        # 最大振幅値を取得
        Maxamp, Maxind = (
            np.max(np.abs(source[: int(fs * wavelett_to)])),
            np.abs(source[: int(fs * wavelett_to)]).argmax(),
        )
        # 閾値の設定
        boundary = Maxamp / n
        # 閾値を超えた範囲(waveletになる候補エリア)のインデックスを取得
        indlist = np.where(abs(source) > boundary)
        ind_min, ind_max = np.min(indlist), np.max(indlist)
        # 閾値範囲と最大値をとる個所から、ウェーブレットの方側をどれくらいとるか決める
        w_side = min(Maxind - ind_min, ind_max - Maxind)
        # ウェーブレットの決定(真ん中を最大値に設定している)
        wavelet = source[Maxind - w_side : Maxind + w_side + 1]
        # 奇数でとっているが。。。念のためwaveletは奇数にする
        if len(wavelet) % 2 == 0:
            print("wavelet size is not odd!! I modify...")
            wavelet = np.delete(wavelet, -1)
        # 最大値が1なるように正規化
        wavelet = np.float64(wavelet / np.max(np.abs(wavelet)))
        if source[Maxind] < 0:
            wavelet *= -1
        # 窓関数処理　あった方がFFTをかけたときに安定する
        if window == "hanning":
            wavelet = np.hanning(len(wavelet)) * wavelet
        elif window == "blackman":
            wavelet = np.blackman(len(wavelet)) * wavelet
        elif window == "hamming":
            wavelet = np.hamming(len(wavelet)) * wavelet
        else:
            pass
        return wavelet

    def window(self, wavelet: np.array, key: str) -> np.array:
        """
        window関数
        wavelet: np.array, waveletのデータ
        key: str, 'hanning', 'blackman', 'hamming'
        return: np.array, window関数を適用したwaveletデータ
        """
        if key == "hanning":
            return np.hanning(len(wavelet)) * wavelet
        elif key == "blackman":
            return np.blackman(len(wavelet)) * wavelet
        elif key == "hamming":
            return np.hamming(len(wavelet)) * wavelet
        else:
            raise ValueError(
                f"Unknown window type: {key}. Use 'hanning', 'blackman', or 'hamming'."
            )

    def deconvolution_fft(
        self,
        axis,
        n=20,
        show=False,
        window="hanning",
        key="conj",
        ramda=1e-8,
        ch=99,
        wavelet=None,
        regularize=False,
    ):
        """
        fftを用いたデコンボリューション処理
        引数
        axis
        wavelet:None

        """
        wavelet_window = 0
        if wavelet is None:
            wavelet = self._wavelet(axis, n, window, show, ch)
            wavelet_window = 1

        wavelet = self.window(wavelet, window) if not wavelet_window else wavelet

        if wavelet.shape[0] == 1:  # wavelet shape = (1,M)
            wavelet = wavelet[0]

        if show == True:
            plt.plot(wavelet)
            plt.title("wavelet")
            plt.show()

        if regularize:
            wavelet = np.float64(wavelet)
            wavelet /= np.max(np.abs(wavelet))

        ax_deconv_ar, _analysis = self._freqdeconv(axis, wavelet, key, ramda, window)
        self.putax_analysis(axis, ax_deconv_ar, _analysis)

    def _freqdeconv(self, axis, wavelet, key="conj", ramda=1e-8, window="hanning"):
        _ax, _analysis = self.getax_analysis(axis)
        w2 = np.asarray(wavelet)
        if w2.ndim == 2 and w2.shape[0] == 1:  # wavelet shape = (1,M)
            w1 = w2[0].flatten()
        else:
            w1 = w2.flatten()
        L = w1.shape[0]
        assert L % 2 == 1, f"wavelet length must be odd, got {L}"
        side = (L - 1) // 2
        N = _ax.shape[1]
        assert N > L, f"trace length {N} must exceed wavelet length {L}"
        w_respond = np.zeros(N)
        w_respond[0] = w1[side]
        w_respond[1 : side + 1] = w1[side + 1 :]
        w_respond[N - side :] = w1[:side]

        ## deconvolution in freq domain
        hF = np.fft.fft(w_respond)

        for i in range(len(_ax)):
            nF = np.fft.fft(_ax[i])
            if key == "conj":
                fnF = np.conj(hF) * nF / (np.conj(hF) * hF + ramda)
                ifft_sig = np.fft.ifft(fnF)
                ninv = np.real(ifft_sig)
            elif key == "scipy":
                # use scipy signal deconvolve in time domain
                ninv_full, _ = signal.deconvolve(
                    np.asarray(_ax[i], dtype=float), w1.astype(float)
                )
                ninv = np.zeros(N)
                take = min(N, ninv_full.shape[0] - side)
                if take > 0:
                    ninv[:take] = np.real(ninv_full[side : side + take])
            else:
                fnF = nF / (hF + ramda)  # ramdaは０で割り算するのを防ぐ微小な浮動点少数
                ifft_sig = np.fft.ifft(fnF)
                ninv = np.real(ifft_sig)

            if i == 0:  # 初回のみ initialize
                ax_deconv_ar = np.zeros((self.Num_sensor, ninv.shape[0]))

            ax_deconv_ar[i] = ninv
        _analysis += f"_deconv({key})"
        return ax_deconv_ar, _analysis

    def closs_corr(
        self, axis, wavelet=None, show=False, save=False, dir=None, savename=None
    ):
        """
        波形の相互相関を実施する
        axis: 'x', 'y', 'z'
        ---parameter---
        axis: 'x', 'y', 'z'
        wavelet: np.array -> 相互相関で基準となる波形(ウェーブレット)
        show: bool -> グラフを表示するかどうか
        save: bool -> 保存するかどうか
                dir -> 保存先のディレクトリ
                savename -> 保存するファイル名

        **基準ウェーブレットを基に相互相関
        res[ch,j] = Σ(k=0 -> k=N) ax[ch,:] * flip(wavelet, k)  (ch = 0, 1, ..., M-1)
        """

        def pad_wavelet(wavelet, M):
            """
            ウェーブレットをaxの形状に合わせてパディングする
            """
            wavelet = np.atleast_1d(wavelet).flatten()
            pad_width = M - wavelet.size

            if pad_width > 0:
                wavelet = np.pad(wavelet, (0, pad_width), mode="constant")
            else:
                wavelet = wavelet[:M]  # waveletがMより長い場合は切り詰める
            return wavelet

        def flip_conj(wavelet):
            """
            フリップして畳み込む
            ウェーブレットをフリップして共役をとる

            # wavelet = np.flip(wavelet)
            # wavelet = np.conj(wavelet)

            # res = np.zeros_like(_ax)  # 結果を保存する配列
            # for i in range(len(_ax)):
            # 	temp = np.convolve(_ax[i], wavelet, mode='full')
            # 	# 結果を保存
            # 	if i == 0:
            # 		res = np.zeros((len(_ax), len(temp)))
            # 	res[i] = temp
            """
            # waveletをフリップして共役をとる
            wavelet = np.conj(np.flip(wavelet))

            # 配列のサイズを定義
            num_signals, signal_len = _ax.shape
            wavelet_len = len(wavelet)

            # 畳み込み後のサイズを計算
            conv_len = signal_len + wavelet_len - 1
            fast_len = next_fast_len(conv_len)

            # waveletのFFT
            wavelet_fft = np.fft.fft(wavelet, fast_len)

            # _axのFFT
            _ax_fft = np.fft.fft(_ax, fast_len, axis=1)

            # Broadcastingで一気に掛け算し、IFFTで戻す
            res_fft = _ax_fft * wavelet_fft  # 自動的にbroadcasting
            res = np.real(np.fft.ifft(res_fft, axis=1))[:, :conv_len]

            return res

        # _ax, _analysisを取得
        _ax, _analysis = self.getax_analysis(axis)

        # waveletの指定が無い場合、デフォルトのウェーブレットを生成
        wavelet = (
            self._wavelet(axis, 20, "hanning", False) if wavelet is None else wavelet
        )

        # ax, waveletを平均0にする
        """
		for i in range(len(_ax)):
			temp = _ax[i] - np.mean(_ax[i])
			_ax[i] = temp
		"""
        _ax = _ax - np.mean(_ax, axis=1, keepdims=True)
        wavelet = wavelet - np.mean(wavelet)

        # waveletをaxの形状に合わせる
        wavelet = pad_wavelet(wavelet, _ax.shape[1])

        # waveletをフリップして共役をとる
        res = flip_conj(wavelet)

        # 結果の格納
        _analysis += "_closscorr"
        self.putax_analysis(axis, res, _analysis)

        if show:
            plt.figure(figsize=(10, 5))
            plt.imshow(res, aspect="auto", cmap="jet")
            plt.colorbar()
            plt.title("Cross Correlation")
            plt.show()
        if save == True and dir != None:
            if not os.path.exists(dir):
                os.makedirs(dir)
            if savename is None:
                savename = dir + " Cross_Correlation" + ".png"
            else:
                savename = dir + savename.replace(".", "") + ".png"
            plt.savefig(savename)
            plt.close()
        elif save == True:
            ValueError("dirが指定されていません")
        else:
            pass

    def gain_geomet(self, axis, velocity, n=2, threshold_t=0.2):
        """
        幾何的な増幅(距離のn乗に比例した増幅)を行う
        後の時刻のデータは雑音も増幅されるため、一定時刻threshold_tで指定した時間で指数関数的増幅を打ち切る。
        axis: 'x', 'y', 'z'
        velocity: float -> 伝播速度
        n: int -> 距離のn乗に比例した増幅 default:2
        threshold_t: float -> 何秒までのデータを指数関数的に増幅するか.設定時刻[s]以降のデータは増幅率は一定 default:0.2
        """
        _ax, _analysis = self.getax_analysis(axis)
        fs = self.fs
        thoreshold = np.int32(threshold_t * fs)
        N, M = _ax.shape
        for it in range(M):
            if it < thoreshold:
                _ax[:, it] = (_ax[:, it] * (velocity * it / fs) ** n).astype(_ax.dtype)
            else:
                _ax[:, it] = (_ax[:, it] * (velocity * threshold_t) ** n).astype(
                    _ax.dtype
                )
        _analysis += "_Gain_geometlic(n=" + str(n) + ")"
        self.putax_analysis(axis, _ax, _analysis)

    def gain_comp_old(self, axis, criteria, maxgain, ch="each", show=False):
        """
		コンプレッサー増幅
		parameters-------------------
		criteria: float -> 最大振幅/criteria にて一番大きい増幅(maxgain倍)となるように増幅関数を作成する
		maxgain: float  -> 最大増幅倍率: 最大振幅は (maxamp / criteria)の振幅の maxgain倍されるので, maxgain > criteriaだと振幅の最大値が変わる
		ch: 'each' or 'all': defualt'each' -> maxampの取り方: each->各ch毎に最大値を設定する, all->データ全体の最大値を基準とし、全ch同様の増幅を行う
		show: bool -> 増幅の

		~~the image of compressor~~
		|   _............. max_gain
		|  / \
	gain| / : \
		|/  :  \ (max amp)
		|_______________ original amp
		o   maxamp/criteria -> the point which is gained the most

		"""
        if ch != "each" and ch != "all":
            raise ValueError("chにはeachかallを入れてください")

        _ax, _analysis = self.getax_analysis(axis)
        if maxgain > criteria:
            print("Maxamp is changed")
        threshold = np.max(np.abs(_ax)) / criteria
        log_c = np.abs(np.log(criteria))
        max_amp = np.max(np.abs(_ax))

        for i in range(_ax.shape[0]):
            if ch == "each":
                threshold = np.max(np.abs(_ax[i])) / criteria
            for it in range(_ax.shape[1]):
                gain = -np.abs((np.log(np.abs(_ax[i, it] + 1e-2) / threshold))) + log_c
                _ax[i, it] *= gain

        # eps = 1e-2                     # 0 除算・ log(0) 回避用の微小量
        # abs_ax = np.abs(_ax)           # |_ax| だけを先にまとめて計算
        # if ch == 'each':
        # 	# 行ごとに最大値を求めてしきい値を作る（shape = (Nrow, 1) なので列方向にブロードキャストされる）
        # 	threshold = np.max(abs_ax, axis=1, keepdims=True) / criteria

        # # ch != 'each' のときは threshold を外で与えておく（スカラー or (Nrow,1)/(1,Ncol)/ (Nrow,Ncol) いずれでも可）

        # gain = -np.abs(np.log((abs_ax + eps) / threshold)) + log_c  # shape = _ax と同じ
        # _ax *= gain                                                 # インプレースで更新

        if show:
            # show amp-gain curve
            amp_range = np.linspace(0.1, max_amp, 1000)
            gain_curve = -np.abs(np.log(amp_range / threshold)) + log_c
            plt.figure(figsize=(8, 6))
            plt.plot(amp_range, gain_curve, label="Gain Curve", color="blue")
            plt.axhline(y=maxgain, color="red", linestyle="--", label="Max Gain")
            plt.axvline(x=threshold, color="green", linestyle="--", label="Threshold")
            plt.axvline(
                x=max_amp, color="black", linestyle="--", label="Maximum Amplitude"
            )
            plt.title("Compressor Gain Curve")
            plt.xscale("log")
            plt.yscale("log")
            plt.xlabel("Amplitude")
            plt.ylabel("Gain")
            plt.legend()
            plt.grid()
            plt.show()

        _analysis += (
            "_gaincomp(criteria=" + str(criteria) + ", maxgain=" + str(maxgain) + ")"
        )
        self.putax_analysis(axis, _ax, _analysis)

    def gain_comp(self, axis, criteria, maxgain, ch="each", show=False):
        """
		コンプレッサー増幅
		parameters-------------------
		criteria: float -> 最大振幅/criteria にて一番大きい増幅(maxgain倍)となるように増幅関数を作成する
		maxgain: float  -> 最大増幅倍率: 最大振幅は (maxamp / criteria)の振幅の maxgain倍されるので, maxgain > criteriaだと振幅の最大値が変わる
		ch: 'each' or 'all': defualt'each' -> maxampの取り方: each->各ch毎に最大値を設定する, all->データ全体の最大値を基準とし、全ch同様の増幅を行う
		show: bool -> 増幅の

		~~the image of compressor~~
		|   _............. max_gain
		|  / \
	gain| / : \
		|/  :  \ (max amp)
		|_______________ original amp
		o   maxamp/criteria -> the point which is gained the most
		山形コンプレッサ
		------------------------------------
		|x| = max_amp/criteria  で  gain = maxgain
		|x| ≥ max_amp           で  gain → 0
		|x| ≤ max_amp/criteria² で  gain → 0
		"""

        if ch not in ("each", "all"):
            raise ValueError("ch には 'each' か 'all' を指定してください")

        _ax, _analysis = self.getax_analysis(axis)

        eps = 1e-12  # log(0) 回避用
        abs_ax = np.abs(_ax) + eps  # shape = (_ax.shape)

        # ---------------- 最大振幅としきい値 ----------------
        if ch == "each":
            max_amp = abs_ax.max(axis=1, keepdims=True)  # shape = (Nrow,1)
        else:  # "all"
            max_amp = abs_ax.max()  # スカラー

        threshold = max_amp / criteria  # |x| がここで最大ゲイン
        log_c = np.abs(np.log(criteria))  # 正のスカラー

        # ---------------- ゲイン計算 ----------------
        ratio = abs_ax / threshold  # |x| を基準化
        gain = np.log(maxgain) * np.maximum(1 - np.abs(np.log(ratio)) / log_c, 0.0)
        #        ↑  peak=maxgain  ↓  負になった分は 0 で切り捨て
        gain = np.exp(
            gain
        )  # gain = maxgain * (1 - |log(|x| / threshold)| / log(criteria)) の形に変換

        # ---------------- 適用 ----------------
        _ax = (gain * _ax).astype(_ax.dtype)  # インプレースで更新

        _analysis += f"_gaincomp(criteria={criteria}, maxgain={maxgain}, ch={ch})"
        self.putax_analysis(axis, _ax, _analysis)

        # （任意）プロットして様子を確認
        if show:
            import matplotlib.pyplot as plt

            r = np.logspace(-np.log10(criteria), np.log10(criteria), 400)
            g = maxgain * np.maximum(1 - np.abs(np.log(r)) / log_c, 0.0)
            plt.plot(r, g)
            plt.axhline(y=maxgain, color="red", linestyle="--", label="Max Gain")
            plt.legend()
            plt.yscale("log")
            plt.xscale("log")
            plt.xlabel("|x| / threshold")
            plt.ylabel("gain")
            plt.title("Compressor gain curve")
            plt.grid(True)
            plt.show()

    def gain_AGC(self, axis, batchsize=100, clip=10):
        """
        automatic gain control by vector calculation
        --parameters--
        axis: 'x', 'y', 'z'
        batchsize: int -> 何サンプル毎に最大振幅を計算するか
        clip: int -> 最大振幅の何倍まで増幅するか
        """
        # 引数の axis からデータを取得
        _ax, _analysis = self.getax_analysis(axis)
        N, M = _ax.shape

        # バッチ単位の最大振幅をまとめて計算
        maxamp = np.max(np.abs(_ax))  # データ全体の最大振幅
        batch_max = self._batch_max(_ax, batchsize)

        # gain 行列を作成
        gain_full = self._gain_AGC_batch(M, N, maxamp, batch_max, batchsize, clip)

        # _ax -> _ax * gain_full
        utils.multiple(_ax, gain_full)  # gainを適用

        # 格納
        _analysis += "_AGC_mat(batch=" + str(batchsize) + ", clip=" + str(clip) + ")"
        self.putax_analysis(axis, _ax, _analysis)

    def _gain_AGC_batch(self, M, N, maxamp, batch_max, batchsize, clip):
        """
        gain 行列を作成する
        同じ値をバッチ幅だけくりかえす
        --return--
        np.array -> gain 行列 shape=(N, M)
        """
        gain_batch = maxamp / (batch_max + 1e-3 * maxamp)  # shape=(N,B)
        gain_batch = np.clip(gain_batch, 1.0, clip)  # [1, clip]

        # ブロードキャストで (N,B,1) → (N,B,batchsize) に広げてから戻す
        gain_full = np.repeat(gain_batch[:, :, None], batchsize, axis=2).reshape(N, -1)[
            :, :M
        ]  # shape=(N,M)
        return gain_full

    def _batch_max(self, ax: np.array, batchsize: int) -> np.array:
        """
        バッチ毎に最大振幅を計算する
        --parameters--
        ax: np.array -> 振幅データ
        batchsize: int -> 何サンプル毎に最大振幅を計算するか
        --return--
        np.array -> バッチ毎の最大振幅を格納した配列 shape=(N, ax.shape[1] // batchsize # バッチ数)
        """
        N, M = ax.shape
        # ---------- バッチ単位の最大振幅をまとめて計算 ----------
        pad_len = (-M) % batchsize  # batchsize の倍数にする 0〜batchsize-1
        if pad_len:
            _abs_ax = np.pad(np.abs(ax), ((0, 0), (0, pad_len)), "constant")
        else:
            _abs_ax = np.abs(ax)

        B = _abs_ax.shape[1] // batchsize  # バッチ数
        # (N, B, batchsize) へ reshape → 轴2 で最大値
        batch_max = _abs_ax.reshape(N, B, batchsize).max(axis=2)  # shape=(N,B)
        return batch_max

    def gain_AGC_norm(
        self,
        axis,
        freq: list[float] = [1, 200],
        fc_mode: str = "half_band",
        restore_amp: str = "global",
        eps: float = 1e-10,
    ):
        """
        AGC 正規化 (Mecking et al., 2021, GEOPHYSICS 86(3), 式(8)-(9))

        論文の目的関数 式(8) は残差を AGC(v_obs) で割ることで、初動に比べて
        振幅の小さい後続反射波の重みを引き上げる。ここではその AGC を
        トレース編集操作として適用する:

            u_norm[i, j] = u[i, j] / AGC(u)[i, j]
            AGC(u)[i, j] = sqrt( Σ_{k=j-N}^{j+N} u[i, k]^2 )   … 式(9)
            N = 1 / (fc * dt) = fs / fc  [サンプル]
            fc = 0.5 * (fmax - fmin)

        i は ch(受信機 offset), j は時間ステップ。式(9) の総和範囲は原論文では
        "k = i-N .. i+N" と書かれているが、総和変数 k が時間添字である以上、
        中心は評価中の時間サンプル自身でなければならない(原論文の添字誤り)。
        したがって 2N+1 サンプルのスライディング窓による二乗和平方根となる。
        窓の半幅が fc の 1 周期分に相当する。

        --parameters--
        axis: 'x', 'y', 'z'
        freq: list[float] -> [fmin, fmax] [Hz]。論文では「そのstageで使用した
              周波数」であり、直前に掛けた bandpass と同じ帯域を渡すのが正しい
        fc_mode: 'half_band' -> fc = 0.5*(fmax-fmin) (論文 式(9) の記述通り。既定)
                 'mean'      -> fc = 0.5*(fmax+fmin) (文字通りの平均周波数)
        restore_amp: 除算後の振幅スケールの戻し方
                 'global' -> 全体を1つのスカラーで元の最大振幅に戻す(既定)
                 'each'   -> ch毎に元の最大振幅に戻す
                 'none'   -> 式(9)のまま(振幅は O(1/sqrt(2N+1)) の無次元量)
        eps: float -> ゼロ除算回避用。包絡の最大値に対する相対値として効く

        --note--
        正規化後の値は 1 未満になり得るため、出力 dtype は float32 に変わる
        (int32 のまま丸めると情報が失われるため意図的)。
        """
        if fc_mode not in ("half_band", "mean"):
            raise ValueError("fc_mode には 'half_band' か 'mean' を指定してください")
        if restore_amp not in ("global", "each", "none"):
            raise ValueError(
                "restore_amp には 'global', 'each', 'none' のいずれかを指定してください"
            )

        _ax, _analysis = self.getax_analysis(axis)
        M = _ax.shape[1]  # トレース長 [サンプル]

        # ---------------- 周波数の検証と fc / N の決定 ----------------
        # N は論文の記法に合わせて「窓の半幅」であり、ch数ではないことに注意
        freq = self._check_freq_for_AGC(freq)
        fmin, fmax = float(freq[0]), float(freq[1])
        fc = 0.5 * (fmax - fmin) if fc_mode == "half_band" else 0.5 * (fmax + fmin)
        if fc <= 0:
            raise ValueError(f"fc が 0 以下になりました (fc={fc})。freq を見直してください")

        N = int(self.fs / fc)  # 窓の半幅 [サンプル]
        if N < 1:
            print(
                f"Warning: window half width N={N} (< 1) のため N=1 に修正します。"
                f"(fc={fc:.2f} Hz が fs={self.fs} に対して高すぎます)"
            )
            N = 1
        if N >= M:
            print(
                f"Warning: window half width N={N} がトレース長 M={M} 以上です。"
                f"N={M - 1} に修正します(窓が全長を覆うため実質トレース正規化になります)。"
            )
            N = M - 1

        # ---------------- 式(9) の AGC 包絡 ----------------
        env = self._agc_envelope(_ax, N)  # shape=(N_ch, M)
        env_max = env.max()
        if env_max <= 0.0:
            print("Warning: データが全てゼロのため AGC 正規化をスキップします。")
            return

        # ---------------- 正規化 ----------------
        out = np.asarray(_ax, dtype=np.float64) / (env + eps * env_max)

        # ---------------- 振幅スケールの復元 ----------------
        if restore_amp == "global":
            # スカラー1個倍なので波形形状も ch 間の相対振幅も変わらない
            dst_amp = np.max(np.abs(out))
            if dst_amp > 0:
                out = out * (np.max(np.abs(_ax)) / dst_amp)
        elif restore_amp == "each":
            src_amp = np.max(np.abs(_ax), axis=1, keepdims=True)
            dst_amp = np.max(np.abs(out), axis=1, keepdims=True)
            scale = np.ones_like(dst_amp)
            np.divide(src_amp, dst_amp, out=scale, where=dst_amp > 0)  # 死にchは1倍
            out = out * scale

        out = out.astype(np.float32)

        _analysis += (
            f"_AGCnorm(f=[{fmin:g},{fmax:g}], fc={fc:.2f}, N={N}, amp={restore_amp})"
        )
        self.putax_analysis(axis, out, _analysis)

    def _check_freq_for_AGC(self, freq):
        """
        gain_AGC_norm 用の freq=[fmin, fmax] の検証
        fmax がナイキスト周波数を超える場合はクリップする
        """
        if freq is None or len(freq) < 2:
            raise ValueError("freq には [fmin, fmax] の2要素を指定してください")

        fmin, fmax = float(freq[0]), float(freq[1])
        if fmin < 0:
            raise ValueError(f"fmin は非負にしてください (fmin={fmin})")
        if fmax <= fmin:
            raise ValueError(f"fmax > fmin にしてください (freq=[{fmin}, {fmax}])")

        nyquist = self.fs / 2.0
        if fmax > nyquist:
            fmax = int(nyquist * 100) / 100
            print(
                "fmax is over Nyquist frequency. fmax is set to Nyquist frequency:"
                + str(fmax)
            )
            # クリップの結果 fmin >= fmax になる場合(fmin がナイキスト以上)は
            # fc が 0 以下になるため、ここで分かりやすく弾く
            if fmin >= fmax:
                raise ValueError(
                    f"fmin={fmin} がナイキスト周波数 {nyquist} 以上のため帯域が作れません。"
                    "freq を見直してください"
                )
        return [fmin, fmax]

    def _agc_envelope(self, ax: np.ndarray, N: int) -> np.ndarray:
        """
        式(9) の AGC 包絡: 2N+1 サンプルのスライディング窓による二乗和平方根

        累積和の差分で計算するため for ループ不要 (O(N_ch * M))。
        窓端はインデックスをクリップする = 窓外をゼロ埋めした扱いになる。
        --parameters--
        ax: np.array -> 振幅データ shape=(N_ch, M)
        N: int -> 窓の半幅 [サンプル]
        --return--
        np.array(float64) -> AGC 包絡 shape=(N_ch, M)
        """
        N_ch, M = ax.shape

        # float64 で累積 (float32 のままだと長いトレースで桁落ちする)
        p = np.asarray(ax, dtype=np.float64) ** 2
        csum = np.empty((N_ch, M + 1), dtype=np.float64)
        csum[:, 0] = 0.0
        np.cumsum(p, axis=1, out=csum[:, 1:])

        j = np.arange(M)
        lo = np.clip(j - N, 0, M)  # 窓の左端(含む)
        hi = np.clip(j + N + 1, 0, M)  # 窓の右端(含まない)
        win_sq = csum[:, hi] - csum[:, lo]  # Σ_{k=j-N}^{j+N} u[i,k]^2

        return np.sqrt(np.maximum(win_sq, 0.0))  # 丸め誤差による微小負値を防ぐ

    def mute_initial(self, axis, velocity, offset=0, taper_sample=None):
        """
        理論上の伝播時刻前のデータを0にする
        フィルター処理後のデータに対し、非因果的な部分に使用する

        --parameters--
        axis: 'x', 'y', 'z'
        velocity: float -> 伝播速度[m/s]
        offset: int -> 伝播時刻のオフセット(データの先頭から何サンプル分ずらすか) default:0
        taper_sample: int or None -> テーパー幅[サンプル]。伝播時刻に向けて exp(-200*(k/幅)^2) で立ち上げる
            None: 幅を伝播サンプル数 step に比例させる
            int : 幅を指定サンプル数に固定する
        """
        _ax, _analysis = self.getax_analysis(axis)

        for i in range(self.distance.shape[0]):
            d = self.source - (self.distance[i])  # 距離
            step = (
                self.fs * np.abs(d) / velocity + offset
            )  # 伝播時間[s]をサンプル数に変換
            step = min(step.astype(np.int32), _ax.shape[1])
            width = step if taper_sample is None else int(taper_sample)
            gain = np.exp(np.arange(step, 0, -1) ** 2 / (max(width, 1) ** 2) * -200)
            _ax[i, :step] = _ax[i, :step] * gain

        # データの格納
        _analysis += "_mute_initial"
        self.putax_analysis(axis, _ax, _analysis)

    def mute_subsequent(self, axis, velocity, offset=0, taper_sample=None):
        """
        理論上の伝播時刻後のデータを0にする
        P波反射法などにおいてフィルター処理後のデータに対し、後続するレイリー波やグラウンドロールといった解析に悪影響を及ぼすノイズを除去するために、後続波の振幅を０にする

        --parameters--
        axis: 'x', 'y', 'z'
        velocity: float -> 伝播速度[m/s]
        offset: int -> 伝播時刻のオフセット(データの先頭から何サンプル分ずらすか) default:0
        taper_sample: int or None -> テーパー幅[サンプル]。伝播時刻から exp(-200*(k/幅)^2) で減衰させる
            None: 幅を伝播サンプル数 step に比例させる
            int : 幅を指定サンプル数に固定する
        """
        _ax, _analysis = self.getax_analysis(axis)
        n = _ax.shape[1]

        for i in range(self.distance.shape[0]):
            d = self.source - (self.distance[i])  # 距離
            step = (
                self.fs * np.abs(d) / velocity + offset
            )  # 伝播時間[s]をサンプル数に変換
            step = min(int(step), n)
            if step >= n:
                continue  # 後続区間なし
            width = step if taper_sample is None else int(taper_sample)
            k = np.arange(n - step)
            gain = np.exp(k**2 / (max(width, 1) ** 2) * -200)
            _ax[i, step:] = _ax[i, step:] * gain

        # データの格納
        _analysis += "_mute_subsequent"
        self.putax_analysis(axis, _ax, _analysis)

    def envelope(self, axis):  # 包絡線処理
        """
        ヒルベルト変換を用いた包絡線処理と瞬時周波数の計算
        self.env_x, self.insfreq_x, に保存される
        ---parameters---
        axis: 'x' or 'y' or 'z'

        """
        _ax, _analysis = self.getax_analysis(axis)
        env_ax = np.zeros_like(_ax)
        insfreq_ax = np.zeros_like(_ax)
        for i in range(_ax.shape[0]):
            hilb_i = signal.hilbert(_ax[i])
            env_i = np.abs(hilb_i)
            instantaneous_phase = np.unwrap(np.angle(hilb_i))
            instantaneous_frequency = (
                np.diff(instantaneous_phase) / (2.0 * np.pi) * self.fs
            )
            instantaneous_frequency = np.pad(instantaneous_frequency, (0, 1), "edge")
            env_ax[i] = env_i
            insfreq_ax[i] = instantaneous_frequency

        if axis == "x":
            self.env_x = env_ax
            self.insfreq_x = insfreq_ax
        elif axis == "y":
            self.env_y = env_ax
            self.insfreq_y = insfreq_ax
        elif axis == "z":
            self.env_z = env_ax
            self.insfreq_z = insfreq_ax
        else:
            ValueError("x,y,zのどれかのaxisを選んで")

    def integral(self, axis, highpass=0.1, method="fourier"):
        """
        離散積分して、ずれをハイパスで調整
        ---parameters---
        axis: 'x' or 'y' or 'z'
        highpass: ハイパスフィルタのカットオフ周波数
        method: 'sum' or 'fourier' (default is fourier)
        """
        _ax, _analysis = self.getax_analysis(axis)  # (24, 16384)
        res = np.zeros_like(_ax)
        if method == "sum":
            for i in range(_ax.shape[0]):
                for j in range(_ax.shape[1]):
                    if j == 0:
                        res[i, j] = 0
                    else:
                        res[i, j] = res[i, j - 1] + _ax[i, j] * (1 / self.fs)  # 積分
            _analysis += "integrate(sum)"
            self.highpass(
                axis, fpass=highpass * 10, fstop=highpass
            )  # 積分した値をハイパスで調整
        elif method == "fourier":
            F_ax = np.fft.fft(_ax, axis=1)
            N = _ax.shape[1]
            freqs = np.fft.fftfreq(N, d=1 / self.fs)
            F_ax_integrated = F_ax / (1j * 2 * np.pi * freqs + 1e-24)
            F_ax_integrated[:, 0] = 0  # ω=0のところは0にする
            res = np.fft.ifft(F_ax_integrated, axis=1).real
            # 結果を対応する軸に保存
            _analysis += "integrate(fft)"
        else:
            ValueError("set method [sum] or [fourier] ")
        self.putax_analysis(axis, res, _analysis)

    def differential(self, axis, method="fourier"):
        """
        離散データを微分して、微分値を保存
        ---parameters---
        axis: 'x' or 'y' or 'z'
        method: 'diff' or 'fourier' (default is fourier)
        """
        _ax, _analysis = self.getax_analysis(axis)  # (24, 16384)
        res = np.zeros_like(_ax)
        if method == "diff":
            for i in range(_ax.shape[0]):
                for j in range(_ax.shape[1]):
                    if j == 0:
                        res[i, j] = _ax[j, j] * self.fs
                    else:
                        res[i, j] = (_ax[i, j] - _ax[i, j - 1]) * self.fs
            _analysis += "differential(diff)"
        elif method == "fourier":
            F_ax = np.fft.fft(_ax, axis=1)
            N = _ax.shape[1]
            freqs = np.fft.fftfreq(N, d=1 / self.fs)
            F_ax_integrated = F_ax * (1j * 2 * np.pi * freqs)
            res = np.fft.ifft(F_ax_integrated, axis=1).real
            _analysis += "differential(fft)"
        else:
            ValueError("set method [diff] or [fourier] ")

        self.putax_analysis(axis, res, _analysis)

    def wiener_deconv(
        self,
        axis,
        show=False,
        a=[1, 0.5],
        b=[1],
        Nit=100,
        lam=0.01,
        batch=True,
        batchsize=100,
    ):
        """
        ・wiener deconvolutionを実施する
                axis: 'x' or 'y' or 'z'
                show: True or False
                a, b: Wiener filterの係数
                Nit: 最適化の反復回数
                lam: 正則化パラメータ
                batch: True or False
                        True: バッチ処理を行う
                batchsize: バッチサイズ
        """
        if batch == True:
            self._wiener_deconv_batch(axis, batchsize, show, a, b, Nit, lam)
        else:
            self._wiener_deconv(axis, show, a, b, Nit, lam)

    def _wiener_deconv_1d(self, y, a, b, Nit, lam, show, label=""):
        """
        1次元信号yに対するwiener deconvolutionの反復解を返す

        A, B, Wはいずれも帯行列なので、密行列化せず疎ソルバで解く。
        密行列にするとN=16384程度でもN**2の確保に失敗する。
        ---parameters---
        y: 1次元のfloat配列
        a, b: Wiener filterの係数
        Nit: 最適化の反復回数
        lam: 正則化パラメータ
        show: True or False, 反復ごとのコストを表示するか
        label: str, showの表示に付ける接頭辞
        ---return---
        x: yと同じ長さの1次元配列
        """
        y = np.asarray(y, dtype=np.float64)
        N = len(y)
        Nb = len(b)
        Na = len(a)

        B = sp.diags(b, offsets=range(0, -Nb, -1), shape=(N, N), format="csc")
        A = sp.diags(a, offsets=range(0, -Na, -1), shape=(N, N), format="csc")
        H = lambda x: splinalg.spsolve(A, B @ x)
        AAT = (A @ A.T).tocsc()
        x = y
        g = B.T @ splinalg.spsolve(A.T.tocsc(), y)
        cost = np.zeros(Nit)

        for k in range(Nit):
            W_data = 1 / np.maximum(np.abs(x), lam)
            if W_data.ndim != 1:
                raise ValueError("W_data is not a 1-dimensional array.")
            W = sp.diags(W_data, offsets=0, shape=(N, N), format="csc")
            F = (AAT + B @ W @ B.T).tocsc()
            x = W @ (g - B.T @ splinalg.spsolve(F, B @ W @ g))
            cost[k] = 0.5 * np.sum(np.abs(y - H(x)) ** 2) + lam * np.sum(np.abs(x))

            if show:
                print(f"{label}Iteration {k + 1}/{Nit}, Cost: {cost[k]}")
        return x

    def _wiener_deconv_batch(self, axis, batch_size, show, a, b, Nit, lam):
        _ax, _analysis = self.getax_analysis(axis)
        # 反復解法の出力は必ずfloat64になるので、int32入力でも扱えるよう昇格させる
        _ax = np.asarray(_ax, dtype=np.float64)
        res = np.zeros_like(_ax)

        num_batches = _ax.shape[0] // batch_size
        if _ax.shape[0] % batch_size != 0:
            num_batches += 1

        for batch in range(num_batches):
            start_idx = batch * batch_size
            end_idx = min((batch + 1) * batch_size, _ax.shape[0])

            # バッチ内のトレースを1本の信号として連結して解く
            block = _ax[start_idx:end_idx, :]
            x = self._wiener_deconv_1d(
                block.flatten(),
                a,
                b,
                Nit,
                lam,
                show,
                label=f"Batch {batch + 1}/{num_batches}, ",
            )
            res[start_idx:end_idx, :] = x.reshape(block.shape)
        _analysis += "_wienerdeconv_batch"
        self.putax_analysis(axis, res, _analysis)

    def _wiener_deconv(self, axis, show, a, b, Nit, lam):
        _ax, _analysis = self.getax_analysis(axis)
        _ax = np.asarray(_ax, dtype=np.float64)
        x = self._wiener_deconv_1d(_ax.flatten(), a, b, Nit, lam, show)
        res = x.reshape(_ax.shape)
        _analysis += "_wienerdeconv"
        self.putax_analysis(axis, res, _analysis)

    def deconvolution_pred(self, axis, wavelet=None, n=128, alpha=8):
        """
        predictable deconvolution

        Parameters
                axis: str, 'x', 'y', 'z'
                n: int, number of operators, default 128
                alpha: int, prediction order, default 8

        Return
                None, but store the result in the analysis axis

        Reference: Deconvolution filter in seismic data processing
                           Sekiyu Gakkai, 31, (6), pp439-447, 1988
        """
        from scipy.linalg import solve_toeplitz
        from scipy.signal import lfilter

        def autocorr(x, order):
            n = len(x)
            return np.correlate(x, x, mode="full")[n - 1 : n + order] / n

        def predictive_decon(x, n, alpha):
            """
            Predictive deconvolution (Levinson–Durbin + Toeplitz solver)
            n     : オペレータ長 (サンプル)
            alpha : 予測距離 α   (サンプル)
            """
            if alpha <= 0:
                raise ValueError("alpha must be ≥ 1")

            # 自己相関 r(0)…r(n+alpha) を求める
            r_full = autocorr(x, n + alpha)

            # Toeplitz 行列 R の 1 列目 / 1 行目（長さ n）
            first_col = r_full[:n]
            first_row = first_col  # 対称 Toeplitz

            # 右辺ベクトル r(α)…r(α+n-1)（長さ n）
            rhs = r_full[alpha : alpha + n]

            # 予測係数 b′ を求める
            bp = solve_toeplitz((first_col, first_row), rhs)

            # フィルタ f = [1, 0×α, -b′]
            f = np.concatenate(([1.0], np.zeros(alpha), -bp))
            y = lfilter(f, [1.0], x)
            return y.astype(np.float32), f

        def levinson_durbin(r):
            """
            SciPy の Toeplitz ソルバで AR 係数 a[1:] を直接求める。
            r[0]…r[n] : 自己相関列
            """
            c = r[:-1]
            a_tail = solve_toeplitz((c, c), -r[1:])  # R a_tail = -r(1…n)
            return np.concatenate(([1.0], a_tail.astype(r.dtype)))

        # データの取得
        _ax, _analysis = self.getax_analysis(axis)
        N, M = _ax.shape

        # 基準ウェーブレットの設定
        wavelet = (
            _ax[self.get_source_ch()].astype(np.float32)
            if wavelet is None
            else wavelet.astype(np.float32)
        )
        wavelet -= np.mean(wavelet)  # 平均を引く
        # 窓関数処理
        wavelet = wavelet * np.hanning(len(wavelet))

        # 基準ウェーブレットからフィルタを作成する
        _, f = predictive_decon(wavelet, n=n, alpha=alpha)

        # フィルタの作用
        ret = np.zeros((N, M), dtype=np.float32)
        for i in range(N):
            tr = (_ax[i] - np.mean(_ax[i])).astype(np.float32)  # 平均を引く
            # predictive_deconvolution
            y = lfilter(f, [1.0], tr)
            y.astype(np.float32)
            ret[i] = y

        # データの格納
        _analysis += f"_deconv_pred(n={n}, alpha={alpha})"
        self.putax_analysis(axis, ret, _analysis)

    def wavelet_transform(
        self,
        axis,
        freq=[5, 100],
        mother="morlet",
        omega0=6.0,
        voices_per_octave=12,
        ch=0,
        show=True,
        save_name: str | None = None,
        **kw,
    ):
        """
        連続ウェーブレット変換 (CWT, Morlet) による時間-周波数解析。

        計算は Torrence & Compo (1998) の FFT 畳み込み方式で行う。
        係数は入力トレースと形状が異なるため ``putax_analysis`` へは
        格納せず、戻り値で返す。端部は cone of influence の影響を
        受けるため、端付近の係数の解釈には注意すること。
        NaN を含むトレースでは係数全体が NaN になり得る。

        Parameters
        ----------
        axis : str
            解析軸 ('x', 'y', 'z')。
        freq : list of float
            周波数帯 [fmin, fmax] [Hz]。fmax は Nyquist 未満へ
            クリップされる (警告あり)。
        mother : str
            母ウェーブレット。現在は 'morlet' のみ対応。
        omega0 : float
            Morlet の無次元周波数。許容条件のため既定は 6。
        voices_per_octave : int
            1オクターブあたりのスケール数。
        ch : int
            表示対象トレース (0始まり)。係数は全 ch 分を返す。
        show : bool
            True でスカログラムを表示する (fk と同じ既定)。
        save_name : str | None
            保存先パス。None / '' のとき保存しない。

        Returns
        -------
        coef : np.ndarray, complex128, shape (N_ch, N_scales, N)
        freqs : np.ndarray, shape (N_scales,), 周波数 [Hz] (降順)
        times : np.ndarray, shape (N,), 時刻 [s]
        analysis : str, 解析履歴文字列
        """
        coef, freqs, times, analysis = self._wavelet_transform_core(
            axis,
            freq=freq,
            mother=mother,
            omega0=omega0,
            voices_per_octave=voices_per_octave,
        )
        if show or save_name:
            self._wavelet_transform_image(
                coef,
                freqs,
                times,
                analysis,
                ch=ch,
                show=show,
                save_name=save_name,
                **kw,
            )
        return coef, freqs, times, analysis

    def _wavelet_transform_core(
        self,
        axis,
        freq=[5, 100],
        mother="morlet",
        omega0=6.0,
        voices_per_octave=12,
    ):
        """
        wavelet_transform() の純粋計算部 (描画なし)。

        Returns
        -------
        coef     : np.ndarray, CWT 係数 (チャンネル x 周波数 x 時刻), 複素数
        freqs    : np.ndarray, 周波数 [Hz] (降順)
        times    : np.ndarray, 時刻 [s]
        analysis : str, 解析履歴文字列
        """
        if mother != "morlet":
            raise ValueError(
                f"mother は 'morlet' のみ対応しています (got {mother!r})。"
            )
        if omega0 <= 0:
            raise ValueError("omega0 は正の値にしてください。")
        if voices_per_octave <= 0:
            raise ValueError("voices_per_octave は正の値にしてください。")
        freq = np.asarray(freq, dtype=float)
        if freq.shape != (2,) or freq[0] <= 0 or freq[1] <= freq[0]:
            raise ValueError(
                "freq は [fmin, fmax] (0 < fmin < fmax) で指定してください。"
            )

        _ax, _analysis = self.getax_analysis(axis)
        _ax = np.asarray(_ax, dtype=float)
        if _ax.ndim == 1:
            _ax = _ax[None, :]
        n_ch, n = _ax.shape
        fs = float(self.fs)
        nyquist = fs / 2
        fmin, fmax = float(freq[0]), float(freq[1])
        if fmin >= nyquist:
            raise ValueError(
                f"freq の下限 {fmin} Hz が Nyquist {nyquist} Hz 以上です。"
            )
        if fmax >= nyquist:
            warnings.warn(
                f"freq の上限 {fmax} Hz を Nyquist {nyquist} Hz 未満へクリップします。"
            )
            fmax = np.nextafter(nyquist, 0.0)

        # 周波数系列 (対数等間隔、降順)。TC1998 の s_j = s0 * 2^(j*dj) と等価。
        n_steps = int(np.floor(np.log2(fmax / fmin) * voices_per_octave))
        freqs = fmax * 2.0 ** (-np.arange(n_steps + 1) / voices_per_octave)
        freqs = freqs[freqs >= fmin]
        if freqs.size == 0:
            raise ValueError("指定した周波数帯にスケールが生成されません。")

        # スケール [s] への換算
        # (TC1998 Table 1: lambda = 4*pi*s/(omega0+sqrt(2+omega0^2)))
        dt = 1.0 / fs
        scales = (omega0 + np.sqrt(2.0 + omega0**2)) / (4.0 * np.pi * freqs)

        n_pad = next_fast_len(n)
        omega = 2.0 * np.pi * np.fft.fftfreq(n_pad, d=dt)  # 角周波数 [rad/s]
        positive = omega > 0

        coef = np.zeros((n_ch, freqs.size, n), dtype=np.complex128)
        for i in range(n_ch):
            x = _ax[i] - np.mean(_ax[i])
            x_ft = np.fft.fft(x, n=n_pad)
            for j, s in enumerate(scales):
                # TC1998 式(4)(6): 単位エネルギー正規化した Morlet の Fourier 変換。
                # psi_hat は正周波数で実数となるため複素共役は結果に影響しない。
                psi_hat = (
                    np.sqrt(2.0 * np.pi * s / dt)
                    * np.pi ** (-0.25)
                    * np.exp(-((s * omega - omega0) ** 2) / 2.0)
                    * positive
                )
                coef[i, j] = np.fft.ifft(x_ft * psi_hat)[:n]

        times = np.arange(n) / fs
        _analysis += (
            f"_wavelet_transform({mother}, {fmin:g}-{fmax:g}Hz, w0={omega0:g})"
        )
        return coef, freqs, times, _analysis

    def _wavelet_transform_image(
        self, coef, freqs, times, analysis, ch=0, show=True, save_name=None, **kw
    ):
        """スカログラムの描画・保存 (ch 番目トレースの |coef|)。"""
        if not 0 <= ch < coef.shape[0]:
            raise ValueError(f"ch は 0..{coef.shape[0] - 1} で指定してください。")
        fig, ax = plt.subplots(figsize=kw.pop("figsize", (10, 5)))
        mesh = ax.pcolormesh(
            times, freqs, np.abs(coef[ch]), shading="auto", **kw
        )
        ax.set_xlabel("time [s]")
        ax.set_ylabel("frequency [Hz]")
        ax.set_title(analysis)
        fig.colorbar(mesh, ax=ax, label="|coef|")
        fig.tight_layout()
        if save_name:
            fig.savefig(save_name)
        if show:
            plt.show()
        plt.close(fig)
