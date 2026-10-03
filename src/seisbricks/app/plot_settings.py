"""PlotSettings: 描画パレットの「タイトル / X 軸 / Y 軸」(prompt26, v6 p.3)。

**Qt を import しない**。``app/`` は PySide6 を知らない層であり
(architecture_layers.svg)、ここに置く狙いはもう 1 つある —— p.3 のフォームは
「空欄 = 自動」「``log`` は 0 以下と両立しない」「補助間隔は主軸間隔とセット」
といった**判断**の塊であり、その判断を ``QDialog`` の中に書くと
``QApplication`` 無しでは 1 行も測れなくなる。パース (:func:`parse_optional_float`)
も検証 (:func:`validate`) も換算 (:func:`view_range`) もここに置き、
``ui/output/plot_settings_dialog.py`` は**これを呼ぶだけ**にしてある。

``AxisSpec`` との関係 (prompt26 確認事項(6))
-------------------------------------------
``AxisSpec.t_min`` / ``t_max`` は**データの切り出し**である ——
``build_waveform_frame(..., t=axis.t_range)`` が実際にサンプルを捨てる
(``app/waveform_frame.py``)。p.3 の 左端/右端/上端/下端 は**表示のレンジ**
であって切り出しではないので、同じ枠に入れるわけにいかない。よって
``AxisSpec.plot: PlotSettings`` を**別に**持たせ、``t_*`` の意味は変えない。

``lo`` / ``hi`` は「表示の左・上」「表示の右・下」であって、値の大小ではない
(p.3 左の図)。時間軸は下向き (``wiggle_view.py`` の ``invertY(True)``) なので
**上端 < 下端**になる。大小を正すのは :func:`view_range` の仕事である。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Literal, Mapping

__all__ = [
    "AXIS_NAMES",
    "COLORBAR_NAME",
    "AxisSettings",
    "PlotSettings",
    "SCALES",
    "Scale",
    "format_optional_float",
    "parse_optional_float",
    "sanitized",
    "validate",
    "view_range",
]

Scale = Literal["linear", "log"]

SCALES: tuple[Scale, ...] = ("linear", "log")

AXIS_NAMES: Mapping[str, str] = {"x": "X 軸", "y": "Y 軸"}
"""検証の理由文の頭に付ける軸の呼び名 (日本語, p.3 の字面)。"""

COLORBAR_NAME = "カラーバー"
"""同じくカラーバーの呼び名 (v7 p.2/p.3 の字面)。"""

_BOUND_NAMES: Mapping[str, tuple[str, str]] = {
    # p.3 左の図: X は左右、Y は上下。「上端」は表示の上であって最小値では
    # ない (時間軸は下向き)。
    "x": ("左端", "右端"),
    "y": ("上端", "下端"),
}

_BLANK = " \t　"
"""空欄とみなす文字。``　`` は全角空白 —— 日本語 IME で数値を打つと
混ざるので、「全角空白だけ = 空欄」を明示的に許す。"""


@dataclass(frozen=True)
class AxisSettings:
    """片方の軸の書式 (p.3 右の ◆ 5 行 + 軸ラベル)。

    どのフィールドも「空 / ``None`` = 自動」である。``QDoubleSpinBox`` を
    使わないのはこの一点のため (確認事項(1)) —— 「指定しない」が言えないと、
    新しいデータを開くたびに古い数値の枠に閉じ込められる。
    """

    label: str = ""
    """軸ラベル。空 = フレーム由来の自動ラベル (``WaveformFrame.x_label``)。"""

    lo: float | None = None
    """X: 左端 / Y: 上端 (**表示の**左・上)。"""

    hi: float | None = None
    """X: 右端 / Y: 下端 (**表示の**右・下)。"""

    major: float | None = None
    """主軸間隔 —— 数字が振られる目盛の**間隔** (p.3 左の紫の丸)。位置ではない。"""

    minor: float | None = None
    """補助間隔。``major`` が無いと意味を持てない (確認事項(4))。"""

    scale: Scale = "linear"

    @property
    def is_default(self) -> bool:
        return self == AxisSettings()

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "lo": self.lo,
            "hi": self.hi,
            "major": self.major,
            "minor": self.minor,
            "scale": self.scale,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> "AxisSettings":
        """未知のキーは無視し、欠けたキーは既定 (= 自動) にする。

        旧いプロジェクトファイルには ``plot`` キーそのものが無い ——
        そのときも ``{}`` を渡せば「全部自動」で開ける (確認事項(6))。
        """
        payload = payload or {}
        scale = str(payload.get("scale", "linear"))
        return cls(
            label=str(payload.get("label", "") or ""),
            lo=_optional_float(payload.get("lo")),
            hi=_optional_float(payload.get("hi")),
            major=_optional_float(payload.get("major")),
            minor=_optional_float(payload.get("minor")),
            scale=scale if scale in SCALES else "linear",
        )


@dataclass(frozen=True)
class PlotSettings:
    """1 枚のプロットの描画設定 (p.3 のフォームまるごと)。"""

    title: str = ""
    """プロットの**上**の見出し。空 = 自動 (``{name} axis:[X]``)。

    ``plot_item.setTitle`` の行き先では**ない** —— 題が 2 つ出るため
    (確認事項(2))。``WaveformFrame.title`` も書き換えない。
    """

    cmap: str = ""
    """カラーマップ (v7 p.2/p.3)。空 = 自動 (backend 由来の既定)。

    **波形表示では読まれない** —— ``WiggleView`` にカラーマップは無い
    (prompt27 確認事項(4))。スペクトル表示の ``ImageFrameView`` にだけ効く。
    """

    interpolation: str = ""
    """補完 (v7 p.2/p.3)。空 = 自動。

    pyqtgraph の ``ImageFrameView`` は**最近傍固定**なので、いまはどれを
    選んでも絵は変わらない (確認事項(6): その旨をフォームの注記に出す)。
    matplotlib へ切り替えたときのために欄と往復だけは持っておく。
    """

    colorbar_label: str = ""
    """カラーバーのラベル。空 = 自動 (``SectionFrame.value_label`` =「振幅」)。"""

    colorbar_vmin: float | None = None
    colorbar_vmax: float | None = None
    """色域の下端・上端 (p.2/p.3 の ``◆ 最小値`` / ``◆ 最大値``)。

    ``None`` = 自動 —— :func:`~src.seisbricks.app.spectrum_frame.
    build_spectrum_frame` が入れる 2–98% クリップに戻る。軸の
    ``lo`` / ``hi`` と違って**こちらは値の大小そのもの**である
    (色域に上下は無い)。
    """

    x: AxisSettings = AxisSettings()
    y: AxisSettings = AxisSettings()

    @property
    def is_default(self) -> bool:
        """全部自動か。窓が「まだ何も触られていない」を判断する材料。"""
        return self == PlotSettings()

    def axis(self, key: str) -> AxisSettings:
        return self.x if key == "x" else self.y

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "cmap": self.cmap,
            "interpolation": self.interpolation,
            "colorbar_label": self.colorbar_label,
            "colorbar_vmin": self.colorbar_vmin,
            "colorbar_vmax": self.colorbar_vmax,
            "x": self.x.to_dict(),
            "y": self.y.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any] | None) -> "PlotSettings":
        """**キーが無い旧形式は全部「自動」で開ける** (prompt26 確認事項(6)
        と同じ手)。v7 で足した 5 つも同じで、prompt26 までに保存された
        プロジェクトは 1 つも欠けずに読める。"""
        payload = payload or {}
        return cls(
            title=str(payload.get("title", "") or ""),
            cmap=str(payload.get("cmap", "") or ""),
            interpolation=str(payload.get("interpolation", "") or ""),
            colorbar_label=str(payload.get("colorbar_label", "") or ""),
            colorbar_vmin=_optional_float(payload.get("colorbar_vmin")),
            colorbar_vmax=_optional_float(payload.get("colorbar_vmax")),
            x=AxisSettings.from_dict(payload.get("x")),
            y=AxisSettings.from_dict(payload.get("y")),
        )


# -- パース (ダイアログはこれを呼ぶだけ) ---------------------------------
def parse_optional_float(text: str | None) -> float | None:
    """フォームの 1 欄を ``float`` か ``None`` にする。**空欄 = 自動**。

    :raises ValueError: 数にならない文字列。理由は日本語で返す ——
        そのままフォーム下の赤字に出せるようにするため。
    """
    if text is None:
        return None
    stripped = str(text).strip(_BLANK).strip()
    if not stripped:
        return None
    # 全角数字/記号は IME 経由でそのまま入ることがある。QDoubleValidator は
    # 弾くが、``set_settings`` 経由や将来の呼び手のために正規化しておく。
    normalized = stripped.translate(_ZENKAKU)
    try:
        return float(normalized)
    except ValueError:
        raise ValueError(f"数値として読めません: {text!r}") from None


_ZENKAKU = str.maketrans("０１２３４５６７８９．－＋", "0123456789.-+")


def format_optional_float(value: float | None) -> str:
    """``None`` を**空欄**に戻す (:func:`parse_optional_float` の逆)。"""
    if value is None:
        return ""
    text = f"{float(value):g}"
    return text


# -- 換算 -----------------------------------------------------------------
def view_range(axis: AxisSettings) -> tuple[float, float] | None:
    """``setRange`` に渡す ``(min, max)``。``log`` なら ``log10`` 済み。

    * 片方だけ指定は ``None`` (= 自動)。半端なレンジは作らない
    * ``lo`` と ``hi`` の大小は問わない —— 「上端 < 下端」でも
      ``sorted`` して返す (p.3 左, 読み取り 1)
    * ``log`` のとき ``ViewBox`` のレンジは ``log10`` 値で解釈される
      (確認事項(3) の実測: ``setRange(log10(0.1), log10(100))`` →
      ``viewRange == [-1.0, 2.0]``)。ユーザにはデータの単位で入力させ、
      換算はここで 1 回だけ行う
    * ``log`` に 0 以下が混ざっていたら ``None`` —— :func:`validate` が
      先に断るので通常は届かないが、届いても ``nan`` のレンジは作らない
    """
    if axis.lo is None or axis.hi is None:
        return None
    low, high = sorted((float(axis.lo), float(axis.hi)))
    if axis.scale == "log":
        if low <= 0.0 or high <= 0.0:
            return None
        return (math.log10(low), math.log10(high))
    return (low, high)


# -- 検証 -----------------------------------------------------------------
def validate(
    settings: PlotSettings,
    *,
    data_min_x: float | None = None,
    data_min_y: float | None = None,
    log_unsupported: Mapping[str, str] | None = None,
) -> list[str]:
    """適用を止めるべき理由を日本語で列挙する (空リスト = 適用してよい)。

    :param data_min_x: 今そのプロットに描かれているデータの X 最小値。
        ``log`` は 0 以下と両立しないので、**範囲だけでなくデータ**も見る
        (確認事項(3): 「黙って空のプロットにしない」)。
    :param log_unsupported: ``log`` を掛けられない軸 → その理由。
        ``WiggleView`` は塗りを生の ``QGraphicsPathItem`` で描いており、
        ``PlotItem.setLogMode`` が**その 1 つだけ変換しない**ため
        (実測: 曲線 y∈[-1.0,-0.30] に対し塗り y∈[0.10,0.50] と
        まるごとずれる)。「フォームから選択肢を消す」のではなく
        「押せるが断る」ための入口である。
    """
    reasons: list[str] = []
    refusals = dict(log_unsupported or {})
    data_min = {"x": data_min_x, "y": data_min_y}
    for key in ("x", "y"):
        axis = settings.axis(key)
        name = AXIS_NAMES[key]
        lo_name, hi_name = _BOUND_NAMES[key]

        if axis.lo is not None and axis.hi is not None and axis.lo == axis.hi:
            reasons.append(f"{name}: {lo_name}と{hi_name}が同じ値です ({axis.lo:g})。")

        for label, value in ((("主軸間隔"), axis.major), (("補助間隔"), axis.minor)):
            if value is not None and value <= 0.0:
                reasons.append(f"{name}: {label}には正の値を入れてください ({value:g})。")

        if axis.minor is not None and axis.major is None:
            reasons.append(f"{name}: 補助間隔は主軸間隔と一緒に指定してください。")

        if axis.scale != "log":
            continue
        reasons.extend(
            f"{name}: {reason}"
            for reason in _log_refusals(
                key, axis, data_min=data_min[key], log_unsupported=refusals
            )
        )
    reasons.extend(_colorbar_refusals(settings))
    return reasons


def _colorbar_refusals(settings: PlotSettings) -> list[str]:
    """カラーバーの色域を断る理由 (v7 p.2/p.3 の ``◆ 最大値`` / ``◆ 最小値``)。

    見るのは**大小が潰れていないか**の 1 点だけである。``vmax < vmin`` は
    断らない —— 軸の ``lo`` / ``hi`` と同じく :func:`sorted` して読めば
    絵になるからで、「逆に入れた」ことを咎める理由が無い。等しいときだけは
    正規化 (``(v - vmin) / (vmax - vmin)``) が 0 除算になるので断る。

    **カラーマップと補完は検証しない** —— ``QComboBox`` が有効な名前しか
    選ばせないので、腐った文字列はここへ届かない (タスク3)。
    """
    low, high = settings.colorbar_vmin, settings.colorbar_vmax
    if low is None or high is None or low != high:
        return []
    return [f"{COLORBAR_NAME}: 最大値と最小値が同じ値です ({low:g})。"]


def _log_refusals(
    key: str,
    axis: AxisSettings,
    *,
    data_min: float | None,
    log_unsupported: Mapping[str, str],
) -> list[str]:
    """``log`` を断る理由 (軸名は付けない)。``validate`` と :func:`sanitized`
    が同じ判断を 2 度書かないための 1 か所。"""
    refusal = log_unsupported.get(key)
    if refusal is not None:
        return [refusal]
    lo_name, hi_name = _BOUND_NAMES[key]
    reasons: list[str] = []
    bad = [
        f"{bound_name} = {value:g}"
        for bound_name, value in ((lo_name, axis.lo), (hi_name, axis.hi))
        if value is not None and value <= 0.0
    ]
    if bad:
        reasons.append(f"log スケールに 0 以下は使えません ({', '.join(bad)})。")
    if data_min is not None and data_min <= 0.0:
        reasons.append(
            f"データが 0 以下の値 ({data_min:g}) を含むので log スケールに"
            "できません。"
        )
    return reasons


def sanitized(
    settings: PlotSettings,
    *,
    data_min_x: float | None = None,
    data_min_y: float | None = None,
    log_unsupported: Mapping[str, str] | None = None,
) -> PlotSettings:
    """:func:`validate` が ``log`` を断る軸だけ ``linear`` に落とした写し。

    フォームは断る側なのでここを通らないが、**保存済みプロジェクト**は
    別である —— 別のビューで通った ``log`` が、塗りで描く ``WiggleView``
    に戻ってくることがある。そのとき黙って壊れた絵を出すよりは、線形で
    出しておくほうが害が少ない (元の設定はダイアログに残るので、開けば
    理由が読める)。
    """
    refusals = dict(log_unsupported or {})
    data_min = {"x": data_min_x, "y": data_min_y}
    changed: dict[str, AxisSettings] = {}
    for key in ("x", "y"):
        axis = settings.axis(key)
        if axis.scale != "log":
            continue
        if _log_refusals(key, axis, data_min=data_min[key], log_unsupported=refusals):
            changed[key] = replace(axis, scale="linear")
    return replace(settings, **changed) if changed else settings


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
