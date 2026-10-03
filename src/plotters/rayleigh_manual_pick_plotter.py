"""RayleighManualPickPlotter — Rayleigh 波分散曲線手動ピッキング GUI の dispatch 層。

走時トモグラフィの ``ManualPickPlotter`` (波形初動ピック) とは責務が異なり、
(freq, phase-velocity) 平面上で既存 auto-pick + QC 済みの分散曲線を調整する
GUI の stable presentation defaults (cmap / picked color / linestyle / marker 等)
の canonical owner として位置付ける。GUI 本体 (figure / canvas / widget /
event handling) は backend 側 (``_dispersion_manual_pick_impl``) に委譲する。

他の plotter と同じく wrapper → plotter → backend の 3 層分離に従う。
GUI 実装詳細はここには持ち込まない。
"""

from typing import Optional, Tuple

import numpy as np

from src.plotting.backend_base import PlotterBase

_DEFAULT_CMAP = "seismic"
_DEFAULT_PICK_COLOR = "yellow"
_DEFAULT_PICK_LINESTYLE = "--"
_DEFAULT_PICK_LINE_WIDTH = 1.3
_DEFAULT_PICK_MARKER = "o"
_DEFAULT_PICK_SIZE = 30
_DEFAULT_PICK_EDGECOLOR = "black"
# Nyquist 帯 (空間波数有効域) の境界線と帯外シェード。
# dispersion_image backend が引く nyquist / largest 線と同じ配色に揃える。
_DEFAULT_BAND_COLOR = "cyan"
_DEFAULT_BAND_LINESTYLE = "--"
_DEFAULT_BAND_LINE_WIDTH = 1.0
_DEFAULT_BAND_SHADE_COLOR = "black"
_DEFAULT_BAND_SHADE_ALPHA = 0.35
# 補間 / 補外プレビュー (アンカー間を結ぶ実線)
_DEFAULT_PREVIEW_COLOR = "orange"
_DEFAULT_PREVIEW_LINESTYLE = "-"
_DEFAULT_PREVIEW_LINE_WIDTH = 1.6


class RayleighManualPickPlotter:
    def __init__(self, backend: PlotterBase) -> None:
        self._backend = backend

    def pick(
        self,
        res: np.ndarray,
        f_mesh: np.ndarray,
        c_mesh: np.ndarray,
        initial_f: np.ndarray,
        initial_c: np.ndarray,
        *,
        data_index: Optional[int] = None,
        n_data: Optional[int] = None,
        tgt: Optional[float] = None,
        min_valid_points: int = 8,
        c_min_valid: Optional[np.ndarray] = None,
        c_max_valid: Optional[np.ndarray] = None,
        **kw,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """手動分散曲線ピッキング GUI を起動し、編集後の (f, c) を返す。

        Parameters
        ----------
        res : ndarray, 2D
            分散エネルギー像 (dispersion image)。
        f_mesh : ndarray, 1D
            周波数グリッド [Hz]。
        c_mesh : ndarray, 1D
            位相速度グリッド [m/s]。
        initial_f, initial_c : ndarray, 1D
            初期分散曲線 (auto-pick + QC 済み)。 GUI の開始点。
        data_index, n_data : int, optional
            図タイトルに出す「現在のデータ No / 全体のデータ数」。
            例: ``Dispersion picking [3/15]``。
        tgt : float, optional
            図タイトルに出す当該 CMP のターゲット位置 [m]。
            ``None`` (既定) では表示しない。
        min_valid_points : int
            ``go`` 有効化そのものには使わない (``n_points >= 2`` で有効化)。
            未満の点数では status 行に warning を表示する基準。
        c_min_valid, c_max_valid : ndarray or None
            ``f_mesh`` 整列の Nyquist 帯 (空間波数有効域) の位相速度下限・上限
            [m/s]。物理データであり presentation default ではないため
            ``_DEFAULT_*`` として所有せず、そのまま backend へ転送する
            (``dispersion_image`` の ``nyquist_k`` / ``d_maxdiff`` 除外 precedent)。
            ``None`` の場合、帯に関する描画は行われない。

        Returns
        -------
        (f, c) : tuple of ndarray
            編集後の分散曲線 (sort + dedup + f>0/c>0 guard 済み)。
            ``Cancel`` 押下時は ``ValueError`` を送出する。
        """
        return self._backend._dispersion_manual_pick_impl(
            res,
            f_mesh,
            c_mesh,
            initial_f,
            initial_c,
            data_index=data_index,
            n_data=n_data,
            tgt=tgt,
            min_valid_points=min_valid_points,
            c_min_valid=c_min_valid,
            c_max_valid=c_max_valid,
            band_color=kw.pop("band_color", _DEFAULT_BAND_COLOR),
            band_linestyle=kw.pop("band_linestyle", _DEFAULT_BAND_LINESTYLE),
            band_line_width=kw.pop("band_line_width", _DEFAULT_BAND_LINE_WIDTH),
            band_shade_color=kw.pop(
                "band_shade_color", _DEFAULT_BAND_SHADE_COLOR
            ),
            band_shade_alpha=kw.pop(
                "band_shade_alpha", _DEFAULT_BAND_SHADE_ALPHA
            ),
            preview_color=kw.pop("preview_color", _DEFAULT_PREVIEW_COLOR),
            preview_linestyle=kw.pop(
                "preview_linestyle", _DEFAULT_PREVIEW_LINESTYLE
            ),
            preview_line_width=kw.pop(
                "preview_line_width", _DEFAULT_PREVIEW_LINE_WIDTH
            ),
            cmap=kw.pop("cmap", _DEFAULT_CMAP),
            pick_color=kw.pop("pick_color", _DEFAULT_PICK_COLOR),
            pick_linestyle=kw.pop("pick_linestyle", _DEFAULT_PICK_LINESTYLE),
            pick_line_width=kw.pop(
                "pick_line_width", _DEFAULT_PICK_LINE_WIDTH
            ),
            pick_marker=kw.pop("pick_marker", _DEFAULT_PICK_MARKER),
            pick_size=kw.pop("pick_size", _DEFAULT_PICK_SIZE),
            pick_edgecolor=kw.pop(
                "pick_edgecolor", _DEFAULT_PICK_EDGECOLOR
            ),
            **kw,
        )