"""側方不均質の診断（高速度の argmax の走査と型の判定）、S6、真値との Vs 誤差。

責務:
  - CMP ごとの分散像で、P-C の稜線から外れた高速度の argmax を数える（走査）
  - CMP 列全体で、孤立した該当を除いて型（none / localized / full_line ...）を決める
  - 型ごとの推奨（ピッキング方式と λh/λv）を返す
  - 散乱体あり・なしの分散像の差から、散乱起因かを判定する（S6）
  - 真値がある場合の Vs 誤差
  - 利用者が基盤 Vs を入れないときの、判定用の基盤 Vs の概算（``estimate_basement_vs``）

設計方針:
  - 判定則は ``adopted_rule()`` に定数ごと置く（G-1 で採用した R3n）。他の場所に定数を書かない。
  - 基盤 Vs はこのモジュールの判定関数の中に書き込まず、引数で受ける。規則が基盤 Vs を要し、
    未指定（None）のときは、走査は空の ``CmpHits``、判定は ``cls="unknown"`` を返す（例外にしない）。
  - P-C は ``picking_ridge`` のものを使う。分散像の向きは ``res[i, j]``（i＝周波数、j＝位相速度）。
  - numpy だけで実装し、新規依存を追加しない。

出典: 研究側 ``find_highc_cmp.py``（走査）、``compare_scatter.py``（S6）。

基盤 Vs の概算は判定のしきい値に使うためのもので、基盤 Vs の推定値ではない。主要波の位相速度と
その深さから、深度のべき乗則 ``Vs = a z^b`` の比 ``(z_max / z_dom)^b`` で解析の最大深度まで外挿する。
層のある地盤では基盤に届かず大きく低めに出る。出典: 高橋・池田・辻岡・福和 (2004) 名古屋市域浅部地盤の
N 値と S 波速度の関係、第 39 回地盤工学研究発表会、DOI 10.11512/jiban.JGS39.0.1903.0、式(3) の形。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np

from src.inversion.rayleigh.picking_qc import nyquist_band_limits
from src.inversion.rayleigh.picking_ridge import (
    RidgeBranch, energetic_band, track_fundamental,
)

CLASS_NONE = "none"
CLASS_LOCALIZED = "localized"
CLASS_FULL_LINE = "full_line"
CLASS_INSUFFICIENT = "insufficient"
CLASS_UNKNOWN = "unknown"

LABELS_JA: dict[str, str] = {
    CLASS_NONE: "側方不均質は弱い（M1/M2 型）",
    CLASS_LOCALIZED: "側方構造あり（M4/M5 型）",
    CLASS_FULL_LINE: "表層が導波路（M3 型）：基本モード前提の 1D 逆解析は適用外",
    CLASS_INSUFFICIENT: "CMP が少なく判定できない",
    CLASS_UNKNOWN: "基盤 Vs を概算できず判定を省略",
}

#: 型ごとの横方向の平滑化の強さ λh/λv（insufficient は推奨なし）。
LAMBDA_H_RATIO_BY_CLASS: dict[str, float] = {
    CLASS_NONE: 0.1, CLASS_LOCALIZED: 1.0, CLASS_FULL_LINE: 10.0, CLASS_UNKNOWN: 1.0,
}
#: 型を決めるのに要る CMP の最小本数。
MIN_CMP_FOR_CLASSIFICATION: int = 5
#: 同じ連なりと見なす CMP 間隔の上限（全 CMP の x 間隔の中央値に対する倍率）。
_RUN_GAP_FACTOR: float = 1.5

#: 型ごとの推奨ピッキング（D-9）。
_PICKING_BY_CLASS: dict[str, str] = {
    CLASS_NONE: "ridge", CLASS_LOCALIZED: "ridge_cmp", CLASS_FULL_LINE: "ridge_cmp",
    CLASS_INSUFFICIENT: "ridge", CLASS_UNKNOWN: "ridge_cmp",
}


@dataclass(frozen=True)
class HighVelocityRule:
    """高速度の argmax を数える規則。``params`` は規則の定数。"""

    rule_id: str
    params: Mapping[str, float]
    requires_basement_vs: bool


def adopted_rule() -> HighVelocityRule:
    """G-1 で採用した規則 R3n と定数の唯一の置き場。

    R3n: 有効域内の argmax が「基盤 Vs 以上」かつ「P-C の稜線がある周波数で、稜線の c から
    稜線の半値全幅より離れている」周波数を該当とする。CMP は該当周波数が ``m_f`` 個以上で該当、
    該当 CMP が ``m_c`` 本未満の連なりは孤立として捨てる。``n_hit / n_cmp >= f_full`` で full_line。
    """
    return HighVelocityRule(
        rule_id="R3n",
        params={"m_f": 1, "m_c": 3, "f_full": 0.4},
        requires_basement_vs=True,
    )


@dataclass
class CmpHits:
    """1 つの CMP の走査結果。``f``・``c`` は該当した周波数と、その周波数の argmax の速度。"""

    cmp_x: float
    f: np.ndarray
    c: np.ndarray
    n_band: int                    # エネルギー帯の周波数点数


def _empty_hits(cmp_x: float, n_band: int = 0) -> CmpHits:
    return CmpHits(cmp_x=float(cmp_x), f=np.empty(0), c=np.empty(0), n_band=int(n_band))


def _half_width(sl: np.ndarray, c: np.ndarray, j: int) -> float:
    """極大 j から左右へ、極大値の半分を超えている範囲の幅（picking_qc の Step E と同じ）。"""
    peak_val = float(sl[j])
    if peak_val <= 0:
        return float(c[-1] - c[0])
    half = peak_val / 2.0
    r = j
    while r < len(c) - 1 and sl[r + 1] > half:
        r += 1
    lft = j
    while lft > 0 and sl[lft - 1] > half:
        lft -= 1
    return float(c[r] - c[lft])


def scan_high_velocity_argmax(
    res: np.ndarray, f_mesh: np.ndarray, c_mesh: np.ndarray, amp: np.ndarray, *,
    cmp_x: float, dx: float, n_receivers: int,
    rule: Optional[HighVelocityRule] = None,
    basement_vs: Optional[float] = None,
    ridge: Optional[RidgeBranch] = None,
    energy_ratio: float = 0.05,
) -> CmpHits:
    """1 つの CMP の分散像で、規則に該当する周波数を数える。

    エネルギー帯 ``[i0, i1)`` の内側だけで、全 c の argmax ``arg(f)`` を取り、Nyquist 有効域の内側
    にあるものを対象にする。R3n では、さらに ``arg >= basement_vs``、P-C の稜線がある周波数、
    ``|arg - c_PC| > w(f)`` を満たすものが該当（``w`` は ``res[i, :]`` 全体での稜線の半値全幅）。

    Parameters
    ----------
    res : (f_mesh.size, c_mesh.size)。違えば ``ValueError``。
    amp : 周波数ごとの振幅スペクトル（エネルギー帯の判定と P-C の起点に使う）。
    ridge : P-C の分枝（``track_fundamental`` が返したもの。``meta["f_index"]`` は
        エネルギー帯の内側の index）。None なら関数の中で作る。
    basement_vs : 規則が要るときの基盤 Vs [m/s]。None なら空の ``CmpHits``。
    """
    rule = adopted_rule() if rule is None else rule
    res = np.asarray(res, dtype=float)
    f_mesh = np.asarray(f_mesh, dtype=float)
    c_mesh = np.asarray(c_mesh, dtype=float)
    amp = np.asarray(amp, dtype=float)
    if res.ndim != 2 or res.shape != (f_mesh.size, c_mesh.size):
        raise ValueError(
            f"res.shape must be (len(f_mesh), len(c_mesh)) = "
            f"({f_mesh.size}, {c_mesh.size}), got {res.shape}")
    if amp.shape != (f_mesh.size,):
        raise ValueError(f"amp.shape must be ({f_mesh.size},), got {amp.shape}")
    if rule.requires_basement_vs and basement_vs is None:
        return _empty_hits(cmp_x)

    i0, i1 = energetic_band(amp, energy_ratio)
    fb = f_mesh[i0:i1]
    n_band = int(fb.size)
    if n_band == 0:
        return _empty_hits(cmp_x)
    rb = res[i0:i1]
    arg = c_mesh[np.argmax(rb, axis=1)]
    cmin, cmax = nyquist_band_limits(fb, dx, n_receivers)
    inb = (arg >= cmin) & (arg <= cmax)

    if rule.rule_id != "R3n":
        raise ValueError(f"未対応の規則です: {rule.rule_id}")
    if ridge is None:
        ridge = track_fundamental(
            rb, fb, c_mesh, dx=dx, n_receivers=n_receivers,
            c_max_limit=float(c_mesh[-1]),
            start_index=int(np.argmax(amp[i0:i1])))
    hit = np.zeros(n_band, dtype=bool)
    if ridge.n:
        fi = np.asarray(ridge.meta.get("f_index", np.searchsorted(fb, ridge.f)), dtype=int)
        ci = np.searchsorted(c_mesh, ridge.c)
        for ii, jj, c_pc in zip(fi, ci, ridge.c):
            if not (inb[ii] and arg[ii] >= basement_vs):
                continue
            w = _half_width(rb[ii], c_mesh, int(jj))
            hit[ii] = abs(arg[ii] - c_pc) > w
    return CmpHits(cmp_x=float(cmp_x), f=fb[hit].copy(), c=arg[hit].copy(), n_band=n_band)


@dataclass
class LateralDiagnosis:
    """側方不均質の判定結果（``picking_diagnosis`` の材料）。"""

    cls: str
    label_ja: str
    n_cmp: int
    n_hit_cmp: int
    hit_fraction: float
    hit_cmp_x: list[float]
    rule_id: str
    rule_params: dict
    basement_vs: Optional[float]

    def recommended_picking(self) -> str:
        """型に対応する推奨ピッキング。``"ridge"``（P-C）か ``"ridge_cmp"``（P-C＋P-E）。"""
        return _PICKING_BY_CLASS[self.cls]

    def recommended_lambda_h_ratio(self) -> Optional[float]:
        """型に対応する λh/λv。insufficient は推奨なし（None）。"""
        return LAMBDA_H_RATIO_BY_CLASS.get(self.cls)

    @property
    def inversion_applicable(self) -> bool:
        """基本モード前提の 1D 逆解析が適用できるか。full_line で False。"""
        return self.cls != CLASS_FULL_LINE


def _runs(xs_hit: np.ndarray, spacing: float) -> list[list[float]]:
    """x の昇順に並べ、間隔が ``_RUN_GAP_FACTOR * spacing`` 以下なら同じ連なりにする。"""
    if xs_hit.size == 0:
        return []
    xs_hit = np.sort(xs_hit)
    groups = [[float(xs_hit[0])]]
    for a, b in zip(xs_hit[:-1], xs_hit[1:]):
        if b - a <= _RUN_GAP_FACTOR * spacing:
            groups[-1].append(float(b))
        else:
            groups.append([float(b)])
    return groups


def classify_lateral_heterogeneity(
    hits: Sequence[CmpHits], *,
    rule: Optional[HighVelocityRule] = None,
    basement_vs: Optional[float] = None,
    min_cmp: int = MIN_CMP_FOR_CLASSIFICATION,
) -> LateralDiagnosis:
    """全 CMP の走査結果から、孤立を除いて型を決める。

    ``hits`` は CMP ごとの ``CmpHits`` のリスト（全 CMP 分）。規則が基盤 Vs を要し ``basement_vs``
    が None なら ``unknown``。CMP が ``min_cmp`` 本未満なら ``insufficient``。
    該当 CMP（該当周波数が ``m_f`` 個以上）を連なりにまとめ、``m_c`` 本未満の連なりを捨てる。
    残りが 0 本なら ``none``、``n_hit / n_cmp >= f_full`` なら ``full_line``、それ以外は ``localized``。
    """
    rule = adopted_rule() if rule is None else rule
    p = rule.params
    xs = np.array([h.cmp_x for h in hits], dtype=float)
    n_cmp = int(xs.size)

    def result(cls: str, hit_x: list[float]) -> LateralDiagnosis:
        return LateralDiagnosis(
            cls=cls, label_ja=LABELS_JA[cls], n_cmp=n_cmp, n_hit_cmp=len(hit_x),
            hit_fraction=len(hit_x) / max(n_cmp, 1), hit_cmp_x=hit_x,
            rule_id=rule.rule_id, rule_params=dict(p),
            basement_vs=None if basement_vs is None else float(basement_vs))

    if rule.requires_basement_vs and basement_vs is None:
        return result(CLASS_UNKNOWN, [])
    if n_cmp < min_cmp:
        return result(CLASS_INSUFFICIENT, [])
    spacing = float(np.median(np.diff(np.sort(xs)))) if n_cmp > 1 else 0.0
    cand = np.array([h.cmp_x for h in hits if h.f.size >= p["m_f"]], dtype=float)
    kept = [g for g in _runs(cand, spacing) if len(g) >= p["m_c"]]
    hit_x = [x for g in kept for x in g]
    if not hit_x:
        return result(CLASS_NONE, hit_x)
    if len(hit_x) / n_cmp >= p["f_full"]:
        return result(CLASS_FULL_LINE, hit_x)
    return result(CLASS_LOCALIZED, hit_x)


def s6_scatter_excess(
    res_with: np.ndarray, res_without: np.ndarray, f_mesh: np.ndarray, c_mesh: np.ndarray,
    cmp_x: Sequence[float], *, dx: float, n_receivers: int, scatterer_x: float,
    near_m: float = 5.0, far_m: float = 15.0, ratio_threshold: float = 1.5,
) -> dict:
    """S6：散乱体あり・なしの分散像の差から、超過エネルギーが散乱体の近傍に局在するかを見る。

    各像を周波数スライスの最大で正規化して差を取り、``nyquist_band_limits`` の帯の内側で CMP
    ごとの最大超過を求める。散乱体から ``near_m`` 以内の平均と ``far_m`` 以遠の平均の比が
    ``ratio_threshold`` を超えたら ``scatter_attributed=True``（散乱起因と断定できる）。
    ``n_receivers`` は CMP ごとのトレース数の中央値を渡す。

    Parameters
    ----------
    res_with, res_without : (K, f_mesh.size, c_mesh.size)。形・CMP 位置が合わなければ ``ValueError``。
    """
    res_with = np.asarray(res_with, dtype=float)
    res_without = np.asarray(res_without, dtype=float)
    f_mesh = np.asarray(f_mesh, dtype=float)
    c_mesh = np.asarray(c_mesh, dtype=float)
    cmp_x = np.asarray(cmp_x, dtype=float)
    if res_with.shape != res_without.shape:
        raise ValueError(f"像の形が違います: {res_with.shape} vs {res_without.shape}")
    if res_with.shape != (cmp_x.size, f_mesh.size, c_mesh.size):
        raise ValueError(
            f"res の形は (len(cmp_x), len(f_mesh), len(c_mesh)) = "
            f"({cmp_x.size}, {f_mesh.size}, {c_mesh.size}) が必要です: {res_with.shape}")

    def norm(r: np.ndarray) -> np.ndarray:
        return r / np.maximum(np.nanmax(r, axis=2, keepdims=True), 1e-30)

    diff = norm(res_with) - norm(res_without)
    cmin, cmax = nyquist_band_limits(f_mesh, dx, n_receivers)
    band = (c_mesh[None, :] >= cmin[:, None]) & (c_mesh[None, :] <= cmax[:, None])
    rows = []
    for k, x in enumerate(cmp_x):
        dk = np.where(band, diff[k], np.nan)
        if not np.any(np.isfinite(dk)):
            continue
        i, j = np.unravel_index(int(np.nanargmax(dk)), dk.shape)
        rows.append({
            "cmp_x_m": float(x), "dist_from_scatterer_m": abs(float(x) - scatterer_x),
            "max_excess": float(dk[i, j]), "at_f_hz": float(f_mesh[i]),
            "at_c_mps": float(c_mesh[j]), "mean_abs_diff": float(np.nanmean(np.abs(dk)))})
    out: dict = {
        "scatterer_x_m": float(scatterer_x), "n_cmp": len(rows),
        "max_excess_overall": None, "max_excess_at": None,
        "mean_excess_near": None, "mean_excess_far": None,
        "near_far_ratio": None, "scatter_attributed": None, "verdict": None,
        "per_cmp": rows,
    }
    if not rows:
        return out
    ex = np.array([r["max_excess"] for r in rows])
    dist = np.array([r["dist_from_scatterer_m"] for r in rows])
    near, far = dist <= near_m, dist >= far_m
    out["max_excess_overall"] = float(ex.max())
    out["max_excess_at"] = rows[int(np.argmax(ex))]
    out["mean_excess_near"] = float(ex[near].mean()) if near.any() else None
    out["mean_excess_far"] = float(ex[far].mean()) if far.any() else None
    if near.any() and far.any():
        ratio = out["mean_excess_near"] / max(out["mean_excess_far"], 1e-9)
        out["near_far_ratio"] = float(ratio)
        out["scatter_attributed"] = bool(ratio > ratio_threshold)
        out["verdict"] = (
            "散乱体の近傍に局在する超過エネルギーがある -> 散乱起因と断定できる"
            if ratio > ratio_threshold else
            "超過エネルギーが散乱体の近傍に局在しない -> 散乱起因とは言えない")
    return out


def vs_error_against_truth(
    vsgrid: np.ndarray, true_vsgrid: np.ndarray, *, mask: Optional[np.ndarray] = None,
) -> dict:
    """真値との Vs 誤差。``mask`` が真のセルだけを数え、真値が 0 以下・NaN のセルは除く。

    Returns
    -------
    ``{"mae", "mean_rel_err", "bias", "n_cells"}``。数えるセルが無ければ誤差は NaN。
    ``bias`` は ``mean(vs - true)``、``mean_rel_err`` は ``mean(|vs - true| / true)``。
    """
    v = np.asarray(vsgrid, dtype=float)
    t = np.asarray(true_vsgrid, dtype=float)
    if v.shape != t.shape:
        raise ValueError(f"格子の形が違います: {v.shape} vs {t.shape}")
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(v) & np.isfinite(t) & (t > 0)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != v.shape:
            raise ValueError(f"mask の形が違います: {m.shape} vs {v.shape}")
        ok &= m
    n = int(ok.sum())
    if n == 0:
        return {"mae": float("nan"), "mean_rel_err": float("nan"),
                "bias": float("nan"), "n_cells": 0}
    d = v[ok] - t[ok]
    return {"mae": float(np.mean(np.abs(d))),
            "mean_rel_err": float(np.mean(np.abs(d) / t[ok])),
            "bias": float(np.mean(d)), "n_cells": n}


#: 基盤 Vs の概算の指数 b（高橋ほか 2004 名古屋の Vs = a z^b の b の範囲 0.144〜0.245 の中ほど）。
BASEMENT_VS_EXPONENT: float = 0.2
#: 深さ z と波長 λ の比 ``z = 0.4 λ``（λ/2.5 則）。
BASEMENT_VS_DEPTH_RATIO: float = 0.4
#: 位相速度から Vs への換算 ``Vs = c / 0.92``。
BASEMENT_VS_PHASE_TO_VS: float = 0.92


@dataclass
class BasementVsEstimate:
    """基盤 Vs の概算とその内訳（``picking_diagnosis`` の ``basement_vs_estimate``）。"""

    value: Optional[float]                 # 測線の概算値 [m/s]（CMP ごとの値の中央値）。使える CMP が無ければ None
    n_used: int
    per_cmp_x: list[float]                 # 使った CMP の x だけ
    per_cmp_value: list[float]
    v_dom: list[float]
    f_dom: list[float]
    z_dom: list[float]
    z_max: list[float]
    params: dict

    def to_dict(self) -> dict:
        """JSON にできる dict。"""
        return {
            "value": self.value, "n_used": self.n_used,
            "per_cmp_x": list(self.per_cmp_x), "per_cmp_value": list(self.per_cmp_value),
            "v_dom": list(self.v_dom), "f_dom": list(self.f_dom),
            "z_dom": list(self.z_dom), "z_max": list(self.z_max),
            "params": dict(self.params),
        }


def estimate_basement_vs(
    res_list: Sequence[np.ndarray], f_mesh: np.ndarray, c_mesh: np.ndarray,
    amp_list: Sequence[Optional[np.ndarray]], ridges: Sequence[Optional[RidgeBranch]], *,
    cmp_x: Sequence[float],
    exponent: float = BASEMENT_VS_EXPONENT,
    depth_ratio: float = BASEMENT_VS_DEPTH_RATIO,
    phase_to_vs: float = BASEMENT_VS_PHASE_TO_VS,
    energy_ratio: float = 0.05,
) -> BasementVsEstimate:
    """判定用の基盤 Vs を、分散像から概算する（判定のしきい値用。基盤 Vs の推定値ではない）。

    CMP ごとに、エネルギー帯の中で ``amp`` が最大の周波数 ``f_dom`` と、その行全体の argmax
    ``v_dom`` を求め、``z_dom = depth_ratio v_dom / f_dom``（主要波が見ている深さ）、
    ``z_max = depth_ratio max(ridge.c / ridge.f)``（解析の最大深度）から
    ``β = (v_dom / phase_to_vs) (z_max / z_dom)^exponent`` とする。測線の値は β の中央値。
    ``z_max / z_dom`` は 1 で切り詰めない。層のある地盤では基盤に届かず、大きく低めに出る。

    ``amp`` が None、分枝が None か空、``f_dom``・``v_dom``・``z_max`` が 0 以下の CMP は
    警告なしで飛ばす（数は ``n_used``）。使える CMP が無ければ ``value=None``。

    Parameters
    ----------
    res_list : CMP ごとの ``(f_mesh.size, c_mesh.size)`` の配列。
    amp_list : CMP ごとの ``(f_mesh.size,)`` の配列か None。
    ridges : CMP ごとの P-C の分枝か None（``f`` は Hz の絶対値）。
    cmp_x : CMP の x [m]。
    """
    f_mesh = np.asarray(f_mesh, dtype=float)
    c_mesh = np.asarray(c_mesh, dtype=float)
    n = len(res_list)
    if not (len(amp_list) == len(ridges) == len(cmp_x) == n):
        raise ValueError("res_list・amp_list・ridges・cmp_x の長さが違います")
    if exponent < 0 or depth_ratio <= 0 or phase_to_vs <= 0:
        raise ValueError("exponent >= 0、depth_ratio > 0、phase_to_vs > 0 が必要です")
    shape = (f_mesh.size, c_mesh.size)
    out = BasementVsEstimate(
        value=None, n_used=0, per_cmp_x=[], per_cmp_value=[], v_dom=[], f_dom=[],
        z_dom=[], z_max=[],
        params={"method": "power_law_depth", "exponent": float(exponent),
                "depth_ratio": float(depth_ratio), "phase_to_vs": float(phase_to_vs),
                "energy_ratio": float(energy_ratio)})
    for k in range(n):
        res = np.asarray(res_list[k], dtype=float)
        if res.shape != shape:
            raise ValueError(f"res の形は {shape} が必要です: {res.shape}")
        amp, ridge = amp_list[k], ridges[k]
        if amp is None or ridge is None or ridge.n == 0:
            continue
        amp = np.asarray(amp, dtype=float)
        if amp.shape != (f_mesh.size,):
            raise ValueError(f"amp の形は ({f_mesh.size},) が必要です: {amp.shape}")
        i0, i1 = energetic_band(amp, energy_ratio)
        i_dom = i0 + int(np.argmax(amp[i0:i1]))
        f_dom = float(f_mesh[i_dom])
        v_dom = float(c_mesh[int(np.argmax(res[i_dom, :]))])
        with np.errstate(divide="ignore", invalid="ignore"):
            lam_max = float(np.nanmax(np.asarray(ridge.c, dtype=float) / np.asarray(ridge.f, dtype=float)))
        z_max = depth_ratio * lam_max
        if not (f_dom > 0 and v_dom > 0 and np.isfinite(z_max) and z_max > 0):
            continue
        z_dom = depth_ratio * v_dom / f_dom
        beta = (v_dom / phase_to_vs) * (z_max / z_dom) ** exponent
        out.per_cmp_x.append(float(cmp_x[k]))
        out.per_cmp_value.append(float(beta))
        out.v_dom.append(v_dom)
        out.f_dom.append(f_dom)
        out.z_dom.append(float(z_dom))
        out.z_max.append(float(z_max))
    out.n_used = len(out.per_cmp_value)
    if out.n_used:
        out.value = float(np.median(out.per_cmp_value))
    return out
