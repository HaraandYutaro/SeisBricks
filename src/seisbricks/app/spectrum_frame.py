"""build_spectrum_frame: スペクトルの :class:`SectionFrame`
(prompt27 タスク2, ``UImodify_v7.pdf`` p.2/p.3)。

``_spectra_core`` (周波数スペクトル) と ``_fk_core`` (fk スペクトル) の返りを
:class:`~src.seisbricks.app.section_frame.SectionFrame` に詰め替えるだけの
層である。**Qt を import しない**し、``SingleProcesser`` も import しない
(依存方向 ``ui → app → core → adapters``) —— 相手は
``getattr(data, "_spectra_core", None)`` の **duck typing** で触る。
``app/gather_frames.py`` / ``app/section_frame.py`` と同じ流儀である。

なぜ ``spectra()`` / ``fk()`` を呼ばないか (確認事項(2))
--------------------------------------------------------
``spectra()`` と ``fk()`` は描画側 (``spectra_image`` / ``fk_image``, ``src/
plotting/`` 経由の matplotlib) を巻き込む。pyqtgraph の窓に要るのは
**数値だけ**なので、純粋計算部の ``_spectra_core`` / ``_fk_core`` をそのまま
呼ぶ。``src/mixins/single/{spectra,fft2d}.py`` は 1 行も変えていない。

``None`` は「このデータでは計算できない」
----------------------------------------
合成データ (``SyntheticShot``) には ``_spectra_core`` も ``_fk_core`` も無い。
そのとき ``None`` を返し、**窓が中央に理由を出す** (確認事項(2):
「黙って空のプロットにしない」)。ここで例外にしないのは、押せること自体は
正しい —— 断るのは表示側の仕事だからである。

``y_down=False`` (確認事項(3))
------------------------------
周波数は**上向きに増える**量として描く。``SectionFrame`` の docstring いわく
「分散イメージのように y が上向きに増える量では偽」。よって :attr:`values` の
行 0 は**最も低い周波数**に揃えてある —— ``_fk_core`` は高い周波数から並べて
返す (``freq_indices[::-1]``) ので、ここで 1 度だけ向きを直す。

.. note::
   ``p.2`` のモック (matplotlib の ``spectra_image``) は
   ``extent=(…, freq[1], freq[0])`` で周波数が**下向き**に増える絵になって
   いる。prompt27 確認事項(3) が「両方とも ``y_down=False``」と決めたので
   そちらに従う —— fk (``p.3``) と上下が逆になるほうが害が大きい。
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from src.seisbricks.app.section_frame import PERCENTILE_CLIP, SectionFrame
from src.seisbricks.app.view_state import DisplayFormat

__all__ = [
    "SPECTRUM_LABELS",
    "build_spectrum_frame",
    "can_build_spectrum_frame",
]

SPECTRUM_LABELS: Mapping[str, Mapping[str, str]] = {
    # p.2/p.3 左の注記そのまま。「(frame 由来)」の波形はここに居ない
    # (``build_waveform_frame`` の持ち物)。
    "spectrum": {
        "x_label": "チャンネル",
        "y_label": "周波数(Hz)",
        "value_label": "振幅",
    },
    "fk": {
        "x_label": "波数(1/m)",
        "y_label": "周波数(Hz)",
        "value_label": "振幅",
    },
}
"""表示形式 → 既定の軸ラベル (p.2/p.3 の表)。

**ユーザがフォームで上書きできる**のは ``PlotSettings`` の仕事であって
ここではない (prompt26 と同じ分担)。ここに入るのは「空欄のときに戻る先」
だけである。
"""

_CORE_METHOD: Mapping[str, str] = {"spectrum": "_spectra_core", "fk": "_fk_core"}


def can_build_spectrum_frame(data: Any, *, kind: DisplayFormat) -> bool:
    """``data`` でこの表示形式が計算できるか (**呼ばずに**判る分だけ)。

    ボタンを押す前の可否ではなく、押されたあとに「断る理由を出すか」を
    決めるための問い合わせ。``kind == "waveform"`` は常に真 (波形は
    どのデータでも描ける)。
    """
    if kind == "waveform":
        return True
    method = _CORE_METHOD.get(str(kind))
    return method is not None and callable(getattr(data, method, None))


def build_spectrum_frame(
    data: Any,
    *,
    axis: str,
    kind: DisplayFormat,
    freq: tuple[float, float] | None = None,
) -> SectionFrame | None:
    """``_spectra_core`` / ``_fk_core`` の返りを :class:`SectionFrame` にする。

    :param data: チェーンの出力 (``SingleProcesser`` 相当)。**型では見ない**。
    :param axis: 表示中の軸 (``"x"`` / ``"y"`` / ``"z"`` / …)。
    :param kind: ``"spectrum"`` (周波数スペクトル) か ``"fk"`` (fk スペクトル)。
        ``"waveform"`` はここへ来ない (``build_waveform_frame`` の持ち物)。
    :param freq: 周波数の範囲 ``(fmin, fmax)``。``None`` なら ``[0, fs/2]``
        —— **描画パレットの Y 軸が空欄 = 自動**ということ (確認事項(4))。
    :returns: ``None`` は「このデータでは計算できない」(``_spectra_core`` /
        ``_fk_core`` を持たない)。呼び手はそれを窓の中央の理由文にする。
    """
    if kind not in _CORE_METHOD:
        return None
    if not can_build_spectrum_frame(data, kind=kind):
        return None
    span = _freq_span(data, freq)
    try:
        if kind == "spectrum":
            x, y, values = _spectrum_grid(data, axis=axis, freq=span)
        else:
            x, y, values = _fk_grid(data, axis=axis, freq=span)
    except (AttributeError, IndexError, TypeError, ValueError):
        # 計算そのものが立たない (軸が空、サンプルが足りない…)。例外を
        # 上へ投げるより ``None`` = 「このデータでは計算できません」に
        # 畳むほうが、窓の側の分岐が 1 本で済む。
        return None
    if x.size == 0 or y.size == 0 or values.size == 0:
        return None

    labels = SPECTRUM_LABELS[str(kind)]
    low, high = _levels(values)
    return SectionFrame(
        x=x,
        y=y,
        values=values,
        title=_title(data, kind=kind, axis=axis),
        x_label=labels["x_label"],
        y_label=labels["y_label"],
        value_label=labels["value_label"],
        # 周波数は上向きに増える (確認事項(3))。
        y_down=False,
        vmin=low,
        vmax=high,
    )


# -- 表示形式ごとの詰め替え ------------------------------------------------
def _spectrum_grid(
    data: Any, *, axis: str, freq: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """周波数スペクトル (p.2)。x = チャンネル、y = 周波数、値 = 振幅。

    ``_spectra_core`` は ``res`` を ``(N_freq, N_sensor)`` で返す —— これは
    ``SectionFrame`` の ``(Z, K) = (y, x)`` とそのまま同じ向きである
    (実測: 24 センサー / 8191 周波数 → ``(8191, 24)``)。
    """
    res, freq_axis, _f, _analysis = data._spectra_core(axis, list(freq), False, 0)
    values = np.asarray(res, dtype=float)
    y = np.asarray(freq_axis, dtype=float).ravel()
    # チャンネル番号は 1 始まり (``_spectra_image_impl`` の
    # ``extent=(1, data.shape[1] + 1, …)`` に揃える)。
    x = np.arange(1.0, values.shape[1] + 1.0)
    return x, y, values


def _fk_grid(
    data: Any, *, axis: str, freq: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fk スペクトル (p.3)。x = 波数、y = 周波数、値 = 振幅。

    ``_fk_core`` の返りは 2 点だけ手当てが要る (実測):

    1. ``res`` は **複素数**である (``np.fft.fft2`` のまま)。``fk_image`` も
       ``np.abs(res)`` してから描いているので、同じところで振幅にする;
    2. 行は**高い周波数から**並んでいる (``freq_indices[::-1]``)。
       ``y_down=False`` の ``SectionFrame`` は行 0 が y の**下端**なので、
       ここで 1 度だけひっくり返す。
    """
    res, kxmin, kxmax, fmin, fmax, _analysis = data._fk_core(axis, list(freq))
    values = np.abs(np.asarray(res))[::-1]  # 低い周波数を行 0 へ
    n_freq, n_kx = values.shape
    x = _fk_wavenumbers(data, n_kx=n_kx, kxmin=float(kxmin), kxmax=float(kxmax))
    y = _fk_frequencies(
        data, axis=axis, n_freq=n_freq, fmin=float(fmin), fmax=float(fmax)
    )
    return x, y, values.astype(float)


def _fk_wavenumbers(
    data: Any, *, n_kx: int, kxmin: float, kxmax: float
) -> np.ndarray:
    """fk の横軸 (波数 [1/m])。

    ``_fk_core`` が返すのは**表示用の下限・上限** (``±1/interval/2``) だけで、
    格子点そのものは返ってこない。格子は ``fftshift(fftfreq(n, interval))``
    なので、``interval`` さえ読めれば 1 行で復元できる —— 等間隔に切り直すと
    半セルぶん (Nyquist の片側が入らない) ずれる。
    """
    interval = float(getattr(data, "interval", 0.0) or 0.0)
    if interval > 0.0:
        kx = np.fft.fftshift(np.fft.fftfreq(n_kx, d=interval))
        if kx.size == n_kx:
            return kx
    return np.linspace(kxmin, kxmax, n_kx)


def _fk_frequencies(
    data: Any, *, axis: str, n_freq: int, fmin: float, fmax: float
) -> np.ndarray:
    """fk の縦軸 (周波数 [Hz]、**昇順**)。

    ``_fk_core`` は ``fmin`` / ``fmax`` (要求値のクリップ) しか返さないが、
    実際に切り出された格子点は ``fftshift(fftfreq(n_t, 1/fs))`` のうち
    ``[fmin, fmax]`` に入るぶんである。``fmax`` が格子点に載っているとは
    限らない (実測: ``[0, 200]`` の要求に対し上端は 198.4 Hz) ので、
    ``linspace(fmin, fmax, n)`` で切り直すと目盛が最大 1 セル分ずれる。

    ``fs`` とサンプル数が読めるときだけ復元し、読めなければ等間隔に落とす
    —— **絵が出ないよりは 1 セルずれるほうがましだ**という判断である。
    """
    fs = float(getattr(data, "fs", 0.0) or 0.0)
    n_t = _sample_count(data, axis=axis)
    if fs > 0.0 and n_t:
        grid = np.fft.fftshift(np.fft.fftfreq(n_t, d=1.0 / fs))
        selected = grid[(grid >= fmin) & (grid <= fmax)]
        if selected.size == n_freq:
            return selected
    return np.linspace(fmin, fmax, n_freq)


def _sample_count(data: Any, *, axis: str) -> int:
    """``axis`` の 1 トレースあたりのサンプル数 (読めなければ 0)。

    ``_fk_core`` 自身が ``getax_analysis(axis)`` を呼んでいるので、
    ``_fk_core`` を持つ相手はこれも持っている —— 新しい要求を足してはいない。
    """
    getax = getattr(data, "getax_analysis", None)
    if not callable(getax):
        return 0
    try:
        traces = np.asarray(getax(axis)[0])
    except (AttributeError, IndexError, TypeError, ValueError):
        return 0
    return int(traces.shape[1]) if traces.ndim == 2 else 0


# -- 補助 -----------------------------------------------------------------
def _freq_span(data: Any, freq: tuple[float, float] | None) -> tuple[float, float]:
    """周波数の範囲。``None`` (= フォームの Y 軸が空欄) なら ``[0, fs/2]``。

    ``fs`` が読めないデータでも ``_spectra_core`` 側が自分で ``fs/2`` に
    クリップするので、上限は素直に ``inf`` を渡さず大きめの既定に落とす
    のではなく **``fs/2``** を渡す (``_fk_core`` も ``min(freq[1], fs/2)``)。
    """
    if freq is not None:
        low, high = sorted((float(freq[0]), float(freq[1])))
        return (max(low, 0.0), high)
    fs = float(getattr(data, "fs", 0.0) or 0.0)
    return (0.0, fs / 2.0)


def _levels(values: np.ndarray) -> tuple[float | None, float | None]:
    """色域 = 有限値の 2–98%。``build_section_frame`` と同じ理由・同じ定数。

    振幅は 1 チャンネル (震源直近) だけが桁違いに大きいことがあり、生の
    ``max`` に色域を持っていかれると残り全部が 1 色になる (p.2 のモックの
    左端がまさにそれ)。外れ値は色域の端にクリップされて消えない。
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return (None, None)
    low, high = (float(v) for v in np.percentile(finite, PERCENTILE_CLIP))
    return (low, high)


def _title(data: Any, *, kind: DisplayFormat, axis: str) -> str:
    """``SectionFrame.title``。窓の見出しの**自動**側になる。

    ``PlotSettings.title`` が入っていればそちらが勝つ (prompt26 確認事項(2):
    「題が 2 つ出ない」)。字面は波形の見出し (``{name} axis:[Z]``) に
    表示形式を足しただけにしてある。
    """
    from src.seisbricks.app.view_state import DISPLAY_FORMAT_NAMES

    name = str(getattr(data, "name", "") or "")
    return f"{name} axis:[{str(axis).upper()}] {DISPLAY_FORMAT_NAMES[kind]}".strip()
