"""取得パラメータの正規語彙・補間規則・レガシー読み替えを一元化する層。

``specs/data_params_mig/00_vocabulary.md`` §1-§3 の実装である。
**新しい規約をここ以外で発明しない。**

この層は Qt 非依存・``matplotlib`` 非依存・``SingleProcesser`` 非依存の
**純粋な関数モジュール**である。``src.io.dataset_loader`` も import しない
(T8 が逆向きに import する)。

意味論の原典
------------
``distance`` は測線に沿った弧長座標なので、本来これと対になるのは同じ弧長座標
で表された ``source``。``source_x`` は水平 x 座標であり、起伏のある測線では
両者は一致しない (平坦かつ 0 点を共有する測線でのみ一致する)。
—— ``src/mixins/single/cmp_params._resolve_hitpoint`` の docstring より移設。

既定値をクラスプロパティにしない理由
------------------------------------
``x_distance`` / ``z_distance`` / ``source_x`` / ``source_z`` は「与えられた
ときだけ ``__dict__`` に入る」ままにし、既定値は本モジュールの 4 つの resolver
だけが返す。property にして既定値を返すと

- ``hasattr(sp, "x_distance")`` で存在判定している **12 箇所**が常に True になる
- ``getattr(..., None) is not None`` / ``_is_unset(...)`` 系の約 30 箇所が
  黙って「有り」分岐へ移る
- ``TraceEditor.save`` が ``self.__dict__`` をそのまま npz に書くため、平坦な
  プレースホルダが npz に焼き付き「起伏が未測定」と「測定して 0」が区別できなく
  なる

という壊れ方をする。詳細は ``00_vocabulary.md`` §3.1。
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

# =====================================================================
#  正規語彙 (00_vocabulary.md §1)
# =====================================================================

#: 必須パラメータ。``normalize_acquisition_params`` は必ずこの 6 つを返す。
REQUIRED_KEYS = ("fs", "source", "distance", "interval", "sensor1", "Num_sensor")

#: 任意パラメータ (起伏のある測線のみ)。**無いときは格納しない。**
#: 参照は本モジュールの resolver 経由で行う。
OPTIONAL_KEYS = ("x_distance", "z_distance", "source_x", "source_z")

#: 読むだけのレガシー名 → 正規名 (00_vocabulary.md §1.3)。書き出しはしない。
LEGACY_KEY_MAP = {
    "sensor1_x": "sensor1",
    "distance_x": "x_distance",
    "distance_z": "z_distance",
}

#: 起伏 (topo) 配列のキー。バケット判定 (§4) に使う。
TOPO_KEYS = ("x_distance", "z_distance", "distance_x", "distance_z")

#: 波形軸のキー。1 本以上必要 (§2 規則 1)。
AXIS_KEYS = ("x", "y", "z")

#: §2 規則 3 の停止文面。**一字一句この通りでなければならない。**
MISSING_GEOMETRY_MESSAGE = (
    "各受信機の位置情報を教えてください。"
    "interval & sensor1、distance のどちらかが必須です。"
)

#: 配列として与えられるべきパラメータ。スカラは「未設定」と見なす。
_ARRAY_NAMES = frozenset({"distance", "x_distance", "z_distance"})


class MissingParameterError(ValueError):
    """必須の取得パラメータが欠けている。"""


class InconsistentGeometryError(ValueError):
    """取得パラメータ同士が幾何的に矛盾している (例: 弧長の増分 < 標高差)。"""


def _is_unset(value: Any) -> bool:
    """``None`` と npz 由来の ``array(None, dtype=object)`` を未設定と判定する。

    ``TraceEditor.save`` は ``None`` も保存対象に含めるため、npz から復元すると
    0 次元 object 配列になり素の ``is None`` 判定を通り抜ける。
    ``TraceEditor.sort_by_distance`` の ``has_valid_values`` と同じ考え方。

    Notes
    -----
    この判定は元々 ``src/mixins/single/cmp_params`` にあったが、``src.io``
    から ``src.mixins.single`` を import すると
    ``src/mixins/single/__init__.py`` 経由で ``filter`` / ``fft2d`` が走り
    ``matplotlib`` を引き込んでしまう。本モジュールの「matplotlib 非依存」を
    守るため定義をこちらへ移し、``cmp_params`` は本モジュールから再 export
    している (複製はしていない)。
    """
    if value is None:
        return True
    return (
        isinstance(value, np.ndarray)
        and value.shape == ()
        and value.dtype == object
        and value.item() is None
    )


# =====================================================================
#  内部ヘルパ
# =====================================================================


def _present(raw, key: str) -> bool:
    """``raw`` が ``key`` を「値として」持っているか。"""
    if key not in raw:
        return False
    return not _is_unset(raw[key])


def _array_present(raw, key: str) -> bool:
    """``raw[key]`` が 1 次元以上の実体を持つ配列か。"""
    if not _present(raw, key):
        return False
    return np.asarray(raw[key]).ndim >= 1


def _legacy_of(canonical: str) -> tuple[str, ...]:
    return tuple(
        legacy for legacy, name in LEGACY_KEY_MAP.items() if name == canonical
    )


def _as_float(value: Any) -> float:
    """0 次元配列・1 要素配列・素のスカラを float にそろえる。"""
    return float(np.asarray(value, dtype=float).ravel()[0])


def _as_int(value: Any) -> int:
    return int(np.asarray(value).ravel()[0])


def _axis_n(raw) -> int | None:
    """存在する波形軸の ch 数 (§2 規則 1 / 規則 4 の ``y.shape[0]``)。"""
    for key in AXIS_KEYS:
        if not _present(raw, key):
            continue
        arr = np.asarray(raw[key])
        if arr.ndim >= 1:
            return int(arr.shape[0])
    return None


def has_topography(raw) -> bool:
    """起伏 (topo) 配列を持つか。``00_vocabulary.md`` §4 のバケット判定。"""
    return any(_array_present(raw, key) for key in TOPO_KEYS)


# =====================================================================
#  正規化 (00_vocabulary.md §2)
# =====================================================================


def normalize_acquisition_params(raw, *, n_traces: int | None = None) -> dict:
    """生の入力 (npz の dict / datasheet 由来の dict) を正規語彙へそろえる。

    ``00_vocabulary.md`` §2 の規則 1-5 を順に適用する。

    Parameters
    ----------
    raw : Mapping
        ``"key" in raw`` と ``raw["key"]`` が使えるもの。``numpy.lib.npyio.NpzFile``
        をそのまま渡せる。
    n_traces : int, optional
        波形軸が ``raw`` に入っていないときの ch 数。これを渡したときだけ
        規則 1 (軸が 1 本以上必要) の検査を省略する。波形と一緒に読む経路
        (npz / sg2) では渡さないこと。

    Returns
    -------
    dict
        ``REQUIRED_KEYS`` を必ず含み、``OPTIONAL_KEYS`` は **入力にあったものだけ**
        含む dict。**``None`` を値として格納しない**ので、欠けているキーは
        そもそも dict に入らない (``00_vocabulary.md`` §2 規則 5 /
        ``single_processor_base`` の既存制約)。

    Raises
    ------
    MissingParameterError
        波形軸・``fs``・震源位置・受振器位置のいずれかが欠けている場合。

    Notes
    -----
    **値は可能な限り入力のオブジェクトをそのまま素通しする。** ``fs`` が
    ``array(49999, dtype=int32)`` なら int32 のまま返す。正規化で dtype が
    変わると ``TraceEditor.save`` が書き戻す npz の dtype も変わってしまい、
    移行とは無関係な差分が出るため。

    ``source`` が無いときは ``source_x`` の値を ``source`` として採り
    (§4 のバケット A / B)、その ``source_x`` は **出力に含めない**
    (弧長の値であり水平座標ではないため。:func:`optional_params` を参照)。
    ``source`` と ``source_x`` が両方ある入力 (バケット C) では両方を素通しする。
    ``source_z`` は入力にあれば素通しする。**resolver が導出した値は決して
    格納しない**ので、``save()`` 往復で派生値が npz に焼き付くことはない。
    """
    # --- 規則 1: 波形軸 ---------------------------------------------
    # ``n_traces`` が来ているときは呼び出し元が既に軸を読んでいる。npz の
    # ``y`` をもう一度展開しないよう、そのまま信用する。
    if n_traces is not None:
        axis_n: int | None = int(n_traces)
    else:
        axis_n = _axis_n(raw)
        if axis_n is None:
            raise MissingParameterError(
                "波形がありません。x / y / z のうち少なくとも 1 本が必須です。"
            )

    # --- 規則 2: fs と source ---------------------------------------
    if not _present(raw, "fs"):
        raise MissingParameterError(
            "fs (サンプリング周波数 [Hz]) がありません。必須パラメータです。"
        )

    if _present(raw, "source"):
        source = raw["source"]
    elif _present(raw, "source_x"):
        # §1.3 の読み替え。測線沿い弧長座標として採る (§4 バケット A / B)。
        source = raw["source_x"]
    else:
        raise MissingParameterError(
            "震源位置がありません。source (測線に沿った弧長座標 [m]) が必須です。"
        )

    # --- 規則 3: 受振器位置 ------------------------------------------
    has_distance = _array_present(raw, "distance")
    has_interval = _present(raw, "interval")
    sensor1_key = next(
        (
            key
            for key in ("sensor1",) + _legacy_of("sensor1")
            if _present(raw, key)
        ),
        None,
    )

    if has_distance:
        # distance があれば常にそれを正とする。interval / sensor1 が一緒に
        # 与えられていれば **上書きしない**。
        distance = raw["distance"]
        darr = np.asarray(distance, dtype=float).ravel()
        if has_interval:
            interval = raw["interval"]
        elif darr.size > 1:
            interval = float(np.median(np.diff(darr)))
        else:
            # 1 ch 記録では公称間隔が定義できない。弾くほどのことではない。
            interval = 0.0
        sensor1 = raw[sensor1_key] if sensor1_key else float(np.min(darr))
    elif has_interval and sensor1_key:
        interval = raw["interval"]
        sensor1 = raw[sensor1_key]
        n = _as_int(raw["Num_sensor"]) if _present(raw, "Num_sensor") else axis_n
        distance = _as_float(sensor1) + _as_float(interval) * np.arange(
            int(n), dtype=float
        )
        darr = distance
    else:
        raise MissingParameterError(MISSING_GEOMETRY_MESSAGE)

    # --- 規則 4: Num_sensor ------------------------------------------
    n_out = int(darr.size)
    num_sensor: Any = n_out
    if _present(raw, "Num_sensor"):
        try:
            if _as_int(raw["Num_sensor"]) == n_out:
                # 一致しているなら dtype を保つため元のオブジェクトを使う。
                num_sensor = raw["Num_sensor"]
        except (TypeError, ValueError, IndexError):
            pass

    out: dict[str, Any] = {
        "fs": raw["fs"],
        "source": source,
        "distance": distance,
        "interval": interval,
        "sensor1": sensor1,
        "Num_sensor": num_sensor,
    }

    # --- 規則 5: 任意パラメータ --------------------------------------
    out.update(optional_params(raw))
    return out


def optional_params(raw) -> dict:
    """任意パラメータ (§1.2) のうち **入力にあったものだけ**を正規名で返す。

    ``00_vocabulary.md`` §2 規則 5。**導出はしない**(既定値は resolver だけが
    返す) し、``None`` も格納しない。``distance_x`` / ``distance_z`` の
    レガシー名もここで読み替える (バグ B2)。

    :func:`normalize_acquisition_params` の規則 5 の実装そのものであり、
    任意パラメータだけが要る呼び出し元 (``_input_optional_parameters``) が
    必須パラメータの検査を二度走らせないために分けてある。

    ``source`` が無い入力の ``source_x`` は **返さない**。それは旧語彙の
    「測線沿い (弧長) の震源位置」であり、§1.3 の読み替えで既に ``source``
    として採られている。水平座標の ``source_x`` として素通しすると
    :func:`resolve_source_x` が弧長の値をそのまま水平の値として返し、
    ``distance -> x_distance`` 曲線による概算が働かない
    (sakuratani の移行前データで最大 0.56 m のずれ)。
    """
    out: dict[str, Any] = {}
    for key in ("x_distance", "z_distance"):
        if _array_present(raw, key):
            out[key] = raw[key]
            continue
        for legacy in _legacy_of(key):
            if _array_present(raw, legacy):
                out[key] = raw[legacy]
                break
    if _present(raw, "source") and _present(raw, "source_x"):
        out["source_x"] = raw["source_x"]
    if _present(raw, "source_z"):
        out["source_z"] = raw["source_z"]
    return out


# =====================================================================
#  補間 (00_vocabulary.md §3.2)
# =====================================================================


def interp_extrap(v, xp, fp) -> float:
    """``xp`` を昇順化して線形補間。範囲外は端区間の勾配で線形外挿する。

    **素の ``np.interp`` を使ってはならない。** 範囲外をクランプするため、
    受振器列の外に置いた震源 (offset shot) が第 1 センサー上に吸着する。
    実データ 8 件が該当する (``00_vocabulary.md`` §6)。

    ``distance`` が昇順である保証は無い (那須の実データ ``nasu202601`` の 24 件
    は非単調) ので、必ず ``argsort`` してから適用する。

    ``xp`` に重複値があるときは ``np.interp`` の挙動に任せる。ただし端区間が
    重複して勾配が定義できないときだけは端の値を返す (クランプと同じ)。

    Raises
    ------
    MissingParameterError
        ``xp`` が空、または ``xp`` と ``fp`` の長さが違う場合。
    """
    return float(interp_extrap_array(_as_float(v), xp, fp))


def interp_extrap_array(v, xp, fp) -> np.ndarray:
    """:func:`interp_extrap` の配列版。``v`` の形をそのまま保って返す。

    ``surface_z`` のように ``x_range`` 上の nx 点を一度に求める用途のために
    ある (``00_vocabulary.md`` §9 K7-a)。規則はスカラ版と**同一**であり、
    スカラ版はこの関数へ委譲するだけなので、両者がずれることはない。
    """
    xa = np.asarray(xp, dtype=float).ravel()
    fa = np.asarray(fp, dtype=float).ravel()
    if xa.size != fa.size:
        raise MissingParameterError(
            f"xp と fp の長さが違います: {xa.size} != {fa.size}"
        )
    if xa.size == 0:
        raise MissingParameterError(
            "補間に使える点が 1 つもありません (xp が空)。"
        )

    va = np.asarray(v, dtype=float)
    if xa.size == 1:
        # 1 点では外挿の勾配が定義できない。
        return np.full(va.shape, float(fa[0]), dtype=float)

    order = np.argsort(xa)
    xa, fa = xa[order], fa[order]

    flat = np.atleast_1d(va).ravel()
    # まず ``np.interp`` (= 範囲外はクランプ) で埋め、範囲外だけ上書きする。
    # 端区間の勾配が 0 のときはクランプ値がそのまま答えになる。
    out = np.asarray(np.interp(flat, xa, fa), dtype=float).copy()

    below = flat < xa[0]
    if below.any():
        dx = xa[1] - xa[0]
        if dx != 0:
            out[below] = fa[0] + (fa[1] - fa[0]) / dx * (flat[below] - xa[0])

    above = flat > xa[-1]
    if above.any():
        dx = xa[-1] - xa[-2]
        if dx != 0:
            out[above] = fa[-1] + (fa[-1] - fa[-2]) / dx * (flat[above] - xa[-1])

    return out.reshape(va.shape)


# =====================================================================
#  resolver (00_vocabulary.md §3)
# =====================================================================


def _distance_of(sp) -> np.ndarray:
    d = getattr(sp, "distance", None)
    if _is_unset(d) or np.asarray(d).ndim < 1:
        raise MissingParameterError(
            "distance が未設定のため取得パラメータを解決できません。"
        )
    return np.asarray(d, dtype=float).ravel()


def derive_x_distance_from_arc(distance, z_distance) -> np.ndarray:
    """弧長 ``distance`` と標高 ``z_distance`` から水平座標を概算する。

    ``distance`` の昇順に隣り合う受振器間で ``dx = sqrt(ds**2 - dz**2)`` を
    積み上げる (受振器間の地表を直線とみなす)。原点は **弧長が最小の受振器で
    水平座標 = 弧長** とする。戻り値は入力と同じ ch 順。

    標高が一定なら ``distance`` のコピーをそのまま返す (平坦測線で丸め誤差を
    出さないため)。

    Raises
    ------
    InconsistentGeometryError
        ある受振器間で弧長の増分が標高差より小さい (``ds < |dz|``) とき。
        水平距離が虚数になるので、``distance`` / ``z_distance`` の取り違えや
        入力ミスを疑い、ユーザに確認させる。
    """
    s = np.asarray(distance, dtype=float).ravel()
    z = np.asarray(z_distance, dtype=float).ravel()
    if s.size != z.size:
        raise InconsistentGeometryError(
            f"distance ({s.size} 点) と z_distance ({z.size} 点) の長さが違います。"
        )
    if s.size < 2:
        return s.copy()
    order = np.argsort(s, kind="stable")
    ds = np.diff(s[order])
    dz = np.diff(z[order])
    if not np.any(dz):
        return s.copy()

    h2 = ds**2 - dz**2
    # ds == |dz| (鉛直な区間) の丸め誤差だけは 0 とみなす。
    tol = 1e-9 * np.maximum(ds**2, dz**2)
    bad = np.flatnonzero(h2 < -tol)
    if bad.size:
        lines = []
        for k in bad[:5]:
            i, j = int(order[k]), int(order[k + 1])
            lines.append(
                f"  ch{i} -> ch{j}: 弧長の増分 ds = {ds[k]:.4g} m < "
                f"標高差 |dz| = {abs(dz[k]):.4g} m"
            )
        more = f"\n  ... ほか {bad.size - 5} 区間" if bad.size > 5 else ""
        raise InconsistentGeometryError(
            "distance (弧長) と z_distance (標高) から水平座標 x_distance を"
            "求められません。次の受振器間で弧長の増分が標高差より小さく、"
            "水平距離 sqrt(ds^2 - dz^2) が虚数になります:\n"
            + "\n".join(lines)
            + more
            + "\ndistance と z_distance の値 (単位・取り違え・入力ミス) を"
            "確認するか、x_distance を明示的に与えてください。"
        )

    dx = np.sqrt(np.maximum(h2, 0.0))
    x_sorted = s[order[0]] + np.concatenate(([0.0], np.cumsum(dx)))
    x = np.empty_like(s)
    x[order] = x_sorted
    return x


def resolve_x_distance(sp) -> np.ndarray:
    """水平投影座標 [m]。

    無ければ、``z_distance`` があるときは :func:`derive_x_distance_from_arc`
    で弧長と標高差から概算し、それも無ければ ``distance`` をそのまま使う
    (平坦測線)。
    """
    x = getattr(sp, "x_distance", None)
    if not _is_unset(x) and np.asarray(x).ndim >= 1:
        return np.asarray(x, dtype=float).ravel()
    distance = _distance_of(sp)
    z = getattr(sp, "z_distance", None)
    if not _is_unset(z) and np.asarray(z).ndim >= 1:
        z = np.asarray(z, dtype=float).ravel()
        if z.size == distance.size:
            return derive_x_distance_from_arc(distance, z)
    return distance


def resolve_z_distance(sp) -> np.ndarray:
    """絶対標高 [m]・上が正。無ければ ``zeros_like(distance)`` (平坦面)。"""
    z = getattr(sp, "z_distance", None)
    if not _is_unset(z) and np.asarray(z).ndim >= 1:
        return np.asarray(z, dtype=float).ravel()
    return np.zeros_like(_distance_of(sp))


def resolve_source(sp) -> float:
    """測線沿い (弧長) 震源位置 [m]。``distance`` と同じ座標系。

    ``source`` は正規語彙の **必須パラメータ** (``00_vocabulary.md`` §1.1) なので、
    ローダ (``normalize_acquisition_params``) を通ったオブジェクトでは常に在る。
    この関数が要るのは **ローダを通らない手組みのオブジェクト** である ——
    テストの fixture、``worker_paid`` の ``_ShotRecord``、``adapters`` の合成
    ショットなどは ``source_x`` だけを持つことがあり、その場合は §1.3 の
    読み替え (``source_x`` を弧長として読む = §4 のバケット A / B) を当てる。

    ``cmp_params._resolve_hitpoint`` / ``cmp_cc._cc_resolve_source`` /
    ``backscatteranalysis._resolve_offset`` が各々で書いていた同じ代用規則を、
    §3 の方針どおり **ここ 1 箇所**に寄せたもの。
    """
    source = getattr(sp, "source", None)
    if not _is_unset(source):
        return _as_float(source)
    x = getattr(sp, "source_x", None)
    if _is_unset(x):
        raise MissingParameterError(
            "source も source_x も未設定のため震源の測線沿い位置を解決できません。"
        )
    return _as_float(x)


def resolve_source_x(sp) -> float:
    """水平震源位置 [m]。

    無ければ ``distance -> x_distance`` 曲線上で ``source`` を補間して求める
    (範囲外は端勾配で外挿。``00_vocabulary.md`` §3.2)。
    """
    x = getattr(sp, "source_x", None)
    if not _is_unset(x):
        return _as_float(x)
    source = getattr(sp, "source", None)
    if _is_unset(source):
        raise MissingParameterError(
            "source も source_x も未設定のため震源の水平位置を解決できません。"
        )
    return interp_extrap(source, _distance_of(sp), resolve_x_distance(sp))


def resolve_source_z(sp) -> float:
    """震源標高 [m]。

    無ければ ``x_distance -> z_distance`` 曲線上で ``source_x`` を補間して
    求める (範囲外は端勾配で外挿)。
    """
    z = getattr(sp, "source_z", None)
    if not _is_unset(z):
        return _as_float(z)
    return interp_extrap(
        resolve_source_x(sp), resolve_x_distance(sp), resolve_z_distance(sp)
    )


class LineGeometry(NamedTuple):
    """:func:`resolve_line_geometry` の戻り値。受振器と震源は必ず同じ座標系。"""

    horizontal: bool
    """``True`` なら ``receiver_x`` / ``source_x`` は水平座標、``False`` なら弧長。"""
    receiver_x: np.ndarray
    receiver_z: np.ndarray
    source_x: float
    source_z: float


def resolve_line_geometry(sp) -> LineGeometry:
    """格子に載せる受振器と震源の座標を **1 つの座標系で** そろえて返す。

    座標系の規則 (2026-10-18 ユーザ決定。``00_vocabulary.md`` §3):

    - ``x_distance`` か ``z_distance`` が与えられていれば **水平系**。
      受振器は :func:`resolve_x_distance` (``x_distance`` が無ければ弧長と
      標高差から概算)、震源は :func:`resolve_source_x`
      (``distance -> 水平`` 曲線上で ``source`` を補間)。
    - どちらも無ければ **弧長系** (平坦測線)。受振器は ``distance``、
      震源は :func:`resolve_source`。平坦なら水平と弧長は一致する。

    以前は各所が「``x_distance`` があれば水平」とだけ判定していたため、
    ``x_distance`` が無く ``z_distance`` がある測線で、受振器 (概算した水平) と
    震源 (弧長) の座標系が混ざっていた (B10-b)。

    ``z_distance`` が ``distance`` と長さの違う壊れた入力では
    :func:`resolve_x_distance` が弧長を返すので、そのときは弧長系とする。
    """
    distance = _distance_of(sp)
    has_x = is_provided(sp, "x_distance")
    has_z = (
        is_provided(sp, "z_distance")
        and np.asarray(sp.z_distance).ravel().size == distance.size
    )
    receiver_z = resolve_z_distance(sp)
    source = resolve_source(sp)
    if has_x or has_z:
        receiver_x = resolve_x_distance(sp)
        # 水平の source_x を素直に使えるのは source (弧長) と一緒に与えられた
        # ときだけ。source_x しか持たない手組みのオブジェクトでは、それは
        # §1.3 の旧語彙 = 弧長なので、弧長 -> 水平の曲線で写す
        # (optional_params と同じ規則)。
        if is_provided(sp, "source") and is_provided(sp, "source_x"):
            source_x = _as_float(sp.source_x)
        else:
            source_x = interp_extrap(source, distance, receiver_x)
        horizontal = True
    else:
        receiver_x = distance
        source_x = source
        horizontal = False
    if is_provided(sp, "source_z"):
        source_z = _as_float(sp.source_z)
    else:
        source_z = interp_extrap(source_x, receiver_x, receiver_z)
    return LineGeometry(horizontal, receiver_x, receiver_z, source_x, source_z)


def is_provided(sp, name: str) -> bool:
    """``name`` が「実際に与えられている」か。存在判定の単一の口。

    ``hasattr`` と :func:`_is_unset` の両方を見る。``distance`` /
    ``x_distance`` / ``z_distance`` については resolver と同じく 1 次元以上
    であることも要求する (スカラは未設定扱い)。

    呼び出し元が ``hasattr`` / ``getattr(..., None)`` / ``_is_unset`` の
    3 流派に分かれている現状 (``00_vocabulary.md`` §3.1) を、将来この 1 本へ
    寄せられるようにするための入り口である。
    """
    if not hasattr(sp, name):
        return False
    value = getattr(sp, name)
    if _is_unset(value):
        return False
    if name in _ARRAY_NAMES:
        return np.asarray(value).ndim >= 1
    return True


__all__ = [
    "LEGACY_KEY_MAP",
    "MISSING_GEOMETRY_MESSAGE",
    "OPTIONAL_KEYS",
    "REQUIRED_KEYS",
    "TOPO_KEYS",
    "InconsistentGeometryError",
    "LineGeometry",
    "MissingParameterError",
    "derive_x_distance_from_arc",
    "has_topography",
    "interp_extrap",
    "interp_extrap_array",
    "is_provided",
    "normalize_acquisition_params",
    "optional_params",
    "resolve_line_geometry",
    "resolve_source",
    "resolve_source_x",
    "resolve_source_z",
    "resolve_x_distance",
    "resolve_z_distance",
]
