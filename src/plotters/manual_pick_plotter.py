"""ManualPickPlotter — 手動初動ピッキング GUI のディスパッチ層。

走時トモグラフィの ``picking_mode="manual"`` で手動 pick 引数が一切与えられ
なかった場合に起動する、対話的初動ピッキング GUI の stable presentation
defaults (軸ラベル / マーカー線種・色 / imshow 設定 / 幾何 inset の配色) の
canonical owner として位置付ける。GUI 本体 (figure / canvas / widget /
event handling) は backend 側 (``_manual_pick_impl``) に委譲する。

他の plotter (TraveltimeTomoPlotter 等) と同じく wrapper → plotter → backend
の 3 層分離に従う。GUI 実装詳細はここには持ち込まない。

例外として、少数の手動 pick 点から全 ch の初動走時線を作る補間・外挿の
純ロジック (:func:`piecewise_linear_extrapolate`) は本モジュールが所有する。
backend 非依存で matplotlib を必要としないため、ここに置くことで headless に
単体テストできる (backend module は import 時に ``matplotlib.use("qtagg")``
を行うため、純ロジックの検証に使いたくない)。
"""

import numpy as np

from src.plotting.backend_base import PlotterBase

_DEFAULT_TIME_YLABEL = "Time [s]"
_DEFAULT_CH_XLABEL = "channel"
# imshow 表示への移行に伴い未使用。後方互換のため引数としては受け続ける。
_DEFAULT_AMP_XLABEL = "Amplitude"
# 補間済み初動走時線の線種・色 (旧 axhline マーカーの線種・色を引き継ぐ)
_DEFAULT_MARKER_LINESTYLE = "-"
_DEFAULT_MARKER_COLOR = "red"
_DEFAULT_PICK_LINE_WIDTH = 1.2
# 手動 pick 点 (アンカー) のマーカー
_DEFAULT_ANCHOR_MARKER = "+"
_DEFAULT_ANCHOR_COLOR = "lime"
_DEFAULT_ANCHOR_SIZE = 70
# 波形画像 (x=ch, y=time step) の imshow 設定
_DEFAULT_IMSHOW_CMAP = "gray"
_DEFAULT_INTERPOLATION = "nearest"
# 右上の測線断面 inset。白背景に描くため、imshow 上へ重ねる
# matplotlib_backend の _TOPO_* 定数 (white / cyan / yellow) とは別配色にする。
_DEFAULT_GEOM_LINE_COLOR = "k"
_DEFAULT_GEOM_RECEIVER_COLOR = "tab:blue"
_DEFAULT_GEOM_RECEIVER_SIZE = 14
_DEFAULT_GEOM_SOURCE_COLOR = "red"
_DEFAULT_GEOM_SOURCE_SIZE = 70
_DEFAULT_GEOM_TITLE = "geometry"
_DEFAULT_GEOM_XLABEL = "x [m]"
_DEFAULT_GEOM_YLABEL = "z [m]"


def piecewise_linear_extrapolate(
    xk: np.ndarray, yk: np.ndarray, xq: np.ndarray
) -> np.ndarray:
    """折れ線 (xk, yk) を xq 上で評価する。内側は区分線形、外側は端の傾きで外挿。

    手動 pick 点から全 ch の初動走時線を作る補間器であり、同じロジックを
    右上 inset の測線断面 (受振器列の外側も線形補完する) にも使う。

    - **内側** (``xk[0] <= xq <= xk[-1]``): 隣接する 2 点を結ぶ直線上の値
      (pick 点が 3 点以上なら piecewise linear になる)。
    - **外側**: ``xq < xk[0]`` では最初の 2 点、``xq > xk[-1]`` では最後の
      2 点の傾きをそのまま延長した線形外挿。

    ``xk`` は昇順である必要はない (内部でソートする)。``xk`` に重複値がある
    場合は、その ``yk`` の平均値を持つ 1 点へまとめる (0 除算の回避)。

    Parameters
    ----------
    xk, yk : array-like, shape=(n,)
        既知点。``n >= 2`` かつ一意な ``xk`` が 2 個以上必要。
    xq : array-like
        評価点。

    Returns
    -------
    yq : ndarray, float
        ``xq`` と同 shape の評価結果。

    Raises
    ------
    ValueError
        一意な ``xk`` が 2 点未満の場合 (直線を一意に決められない)。

    Examples
    --------
    ch1 で t=1, ch13 で t=13 の 2 点から、内側 (ch2..ch12) は傾き 1 の直線上に
    補間され、外側 (ch15) も同じ傾きで外挿される。

    >>> piecewise_linear_extrapolate([1, 13], [1, 13], [2, 3, 15])
    array([ 2.,  3., 15.])
    """
    xk = np.asarray(xk, dtype=float).ravel()
    yk = np.asarray(yk, dtype=float).ravel()
    if xk.shape != yk.shape:
        raise ValueError(f"xk と yk の長さが不一致 ({xk.shape} vs {yk.shape})")

    # 重複 x は y の平均へ集約 (端の傾き計算で 0 除算にならないようにする)
    xu, inv = np.unique(xk, return_inverse=True)
    counts = np.bincount(inv)
    yu = np.bincount(inv, weights=yk) / counts
    if xu.size < 2:
        raise ValueError(
            f"線形補間には一意な x が 2 点以上必要です (got {xu.size})"
        )

    xq_arr = np.asarray(xq, dtype=float)
    yq = np.interp(xq_arr, xu, yu)  # 内側は piecewise linear (外側はクランプ)

    # 端の傾きで外挿し、np.interp のクランプを上書きする
    slope_lo = (yu[1] - yu[0]) / (xu[1] - xu[0])
    lo = xq_arr < xu[0]
    yq[lo] = yu[0] + slope_lo * (xq_arr[lo] - xu[0])

    slope_hi = (yu[-1] - yu[-2]) / (xu[-1] - xu[-2])
    hi = xq_arr > xu[-1]
    yq[hi] = yu[-1] + slope_hi * (xq_arr[hi] - xu[-1])

    return yq


class ManualPickPlotter:
    def __init__(self, backend: PlotterBase) -> None:
        self._backend = backend

    def pick(
        self,
        traces: np.ndarray,
        t_sec: np.ndarray,
        *,
        distance=None,
        x_distance=None,
        z_distance=None,
        source_x=None,
        data_index=None,
        n_data=None,
        time_ylabel: str = _DEFAULT_TIME_YLABEL,
        ch_xlabel: str = _DEFAULT_CH_XLABEL,
        amp_xlabel: str = _DEFAULT_AMP_XLABEL,
        marker_linestyle: str = _DEFAULT_MARKER_LINESTYLE,
        marker_color: str = _DEFAULT_MARKER_COLOR,
        **kw,
    ) -> np.ndarray:
        """
        手動初動ピッキング GUI を起動し、各 trace の初動時刻 [s] を返す。

        GUI は波形を「x=ch 方向、y=time step 方向」の 2D 画像 (imshow) として
        表示し、その上のクリックで少数の pick 点 (アンカー) を置く。全 ch の
        初動走時線はアンカー間の区分線形補間と端部の線形外挿
        (:func:`piecewise_linear_extrapolate`) で自動生成されるため、
        **全 ch を手で pick する必要はない**。

        Parameters
        ----------
        traces : ndarray, shape=(n_traces, n_samples)
            ピッキング対象の波形 (trace 順は呼び出し側の index と一致)。
            表示時に backend 側で ch ごとに振幅正規化される (呼び出し側の
            配列は変更しない)。
        t_sec : ndarray, shape=(n_samples,)
            時間軸 [s]。
        distance : array-like, optional
            各 trace のラベル表示用 (記録される pick index には影響しない)。
        x_distance, z_distance : array-like, optional
            右上 inset (測線断面) に描く受振器座標。未指定時は ``distance`` と
            z=0 で代替する。
        source_x : float, optional
            右上 inset に描く震源の水平位置。z は受振器列の補間線上の値を使う。
        data_index, n_data : int, optional
            図タイトルに出す「現在のデータ No / 全体のデータ数」。

        Other Parameters
        ----------------
        time_ylabel : str
            時間軸 (y) のラベル。
        ch_xlabel : str
            ch 軸 (x) のラベル。
        amp_xlabel : str
            **未使用**。imshow 表示への移行で振幅軸が無くなったため、後方
            互換のためだけに受け付ける。
        marker_linestyle, marker_color : str
            補間済み初動走時線の線種・色。

        Returns
        -------
        pick_times : ndarray, shape=(n_traces,), float [s]
            補間・外挿済みの全 ch 分の初動時刻。
        """
        return self._backend._manual_pick_impl(
            traces=traces,
            t_sec=t_sec,
            distance=distance,
            x_distance=x_distance,
            z_distance=z_distance,
            source_x=source_x,
            data_index=data_index,
            n_data=n_data,
            time_ylabel=time_ylabel,
            ch_xlabel=ch_xlabel,
            amp_xlabel=amp_xlabel,
            marker_linestyle=marker_linestyle,
            marker_color=marker_color,
            pick_line_width=kw.pop("pick_line_width", _DEFAULT_PICK_LINE_WIDTH),
            anchor_marker=kw.pop("anchor_marker", _DEFAULT_ANCHOR_MARKER),
            anchor_color=kw.pop("anchor_color", _DEFAULT_ANCHOR_COLOR),
            anchor_size=kw.pop("anchor_size", _DEFAULT_ANCHOR_SIZE),
            cmap=kw.pop("cmap", _DEFAULT_IMSHOW_CMAP),
            interpolation=kw.pop("interpolation", _DEFAULT_INTERPOLATION),
            geom_line_color=kw.pop("geom_line_color", _DEFAULT_GEOM_LINE_COLOR),
            geom_receiver_color=kw.pop(
                "geom_receiver_color", _DEFAULT_GEOM_RECEIVER_COLOR
            ),
            geom_receiver_size=kw.pop(
                "geom_receiver_size", _DEFAULT_GEOM_RECEIVER_SIZE
            ),
            geom_source_color=kw.pop("geom_source_color", _DEFAULT_GEOM_SOURCE_COLOR),
            geom_source_size=kw.pop("geom_source_size", _DEFAULT_GEOM_SOURCE_SIZE),
            geom_title=kw.pop("geom_title", _DEFAULT_GEOM_TITLE),
            geom_xlabel=kw.pop("geom_xlabel", _DEFAULT_GEOM_XLABEL),
            geom_ylabel=kw.pop("geom_ylabel", _DEFAULT_GEOM_YLABEL),
            **kw,
        )
