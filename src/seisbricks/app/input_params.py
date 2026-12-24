""".npz を列に追加する**前**の必須パラメータ検査 (T9, Qt 非依存)。

``specs/data_params_mig/00_vocabulary.md`` §2 の必須パラメータ規則を UI の
入口に効かせる。欠けているデータは列に載せる前に拒否する (ユーザ決定 Q8:
**第 1 段は拒否のみ**。入力フォームは作らない)。

``datasheet_preflight`` と**同じ 3 つの契約**に従う:

- **Qt 非依存** —— 判定はダイアログの外で行う
- **例外を投げない** —— :func:`check` は必ず :class:`InputParamReport` を返す
- **波形を読まない** (plan50 §4.6 D5) —— ``SingleProcesser`` も ``SEG2Reader``
  も構築せず、``np.load`` の ``NpzFile.files`` (= キー名の一覧) だけを見る。
  ``np.load`` は遅延読込なので、キー名を得ても ``y`` の ``(24, 16384)`` は
  読まれない。sg2 / .DAT は ``datasheet_preflight`` の担当である。

> **キー名だけで判定することの限界。** 波形軸の判定は「``x`` / ``y`` / ``z``
> のキーがあるか」で行う。``core/model/axes.py::valid_axes_of`` の
> ``ndim == 2`` 判定 (``sensor_geometry_schema.md`` §7) とは別物であり、
> ``None`` を包んだ 0 次元 object 配列しか持たない npz はここを通る。
> 揃えるには配列を読むことになり D5 を破るので、**ここでは踏み込まない** ——
> 軸が 1 本も描けないことは ``valid_axes`` が ``()`` = ⚠ として画面に出す。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from src.io.params import (
    AXIS_KEYS,
    LEGACY_KEY_MAP,
    MISSING_GEOMETRY_MESSAGE,
    OPTIONAL_KEYS,
)

__all__ = [
    "InputVerdict",
    "InputParamReport",
    "AXIS_LABEL",
    "NOT_APPLICABLE_MESSAGE",
    "MISSING_AXIS_MESSAGE",
    "MISSING_FS_MESSAGE",
    "MISSING_SOURCE_MESSAGE",
    "MISSING_PARAMS_HEADER",
    "check",
]


class InputVerdict(Enum):
    OK = "ok"  # 必須が揃っている
    OK_DERIVED = "ok_derived"  # 必須は揃うが任意を補間する
    MISSING = "missing"  # 必須が欠けている -> 拒否
    UNREADABLE = "unreadable"  # npz として開けない -> 拒否


#: ``missing`` に入れる波形軸の名前。``x`` / ``y`` / ``z`` のどれが欠けている
#: かではなく「1 本も無い」ことを指すので、キー名ではなく日本語の総称を使う。
AXIS_LABEL = "波形軸"

NOT_APPLICABLE_MESSAGE = "チェック対象外です。"

# 以下 3 つは ``src/io/params.py::normalize_acquisition_params`` が同じ条件で
# 送出する ``MissingParameterError`` の文面と**一致**させてある。ローダが
# 落ちる前に UI が同じ言葉で拒否するため。位置情報の文面だけは
# ``00_vocabulary.md`` §2 規則 3 として params.py が定数で公開しているので
# そちらを import する (一字一句の一致が受け入れ条件 A6)。
MISSING_AXIS_MESSAGE = "波形がありません。x / y / z のうち少なくとも 1 本が必須です。"
MISSING_FS_MESSAGE = "fs (サンプリング周波数 [Hz]) がありません。必須パラメータです。"
MISSING_SOURCE_MESSAGE = (
    "震源位置がありません。source (測線に沿った弧長座標 [m]) が必須です。"
)

#: 拒否ダイアログの npz セクションの見出し (R2)。個々の理由は 1 件ずつ
#: ``reason`` が持つので、見出しは「なぜ列に載せないのか」だけを言う。
MISSING_PARAMS_HEADER = "必須の取得パラメータが欠けているため開けません。"


@dataclass(frozen=True)
class InputParamReport:
    """``check`` の答え。``datasheet_preflight`` の 3-tuple と違い、
    ``missing`` / ``derived`` を**列挙して**返す —— 拒否ダイアログは
    「何が足りないのか」を 1 件ずつ出すし、``derived`` は W2 の起票
    (``warning_candidates.md``（未作成の UI 仕様）) がそのまま使う形である。"""

    verdict: InputVerdict
    missing: tuple[str, ...] = ()
    """欠けている必須パラメータ名。**1 つ目で打ち切らず全部入れる**。"""
    derived: tuple[str, ...] = ()
    """npz に無く、resolver が既定値を返すことになる任意パラメータ名
    (``00_vocabulary.md`` §1.2 / §3)。"""
    reason: str = ""
    """人間向けの 1 行。拒否ダイアログの箇条書きにそのまま出る。"""


def _canonical_keys(files) -> frozenset[str]:
    """npz のキー名を正規語彙へ読み替えた集合 (``00_vocabulary.md`` §1.3)。

    レガシー名も**充足と見なす**ので、正規名と読み替え先の両方を入れる
    (``sensor1_x`` しか持たない 1,505 件が拒否されてはならない)。
    """
    keys = set(files)
    for legacy, canonical in LEGACY_KEY_MAP.items():
        if legacy in keys:
            keys.add(canonical)
    # ``source_x`` は §1.3 の読み替え表には無いが、§2 規則 2 /
    # §4 のバケット A / B により「無ければ source_x を source として採る」。
    if "source_x" in keys:
        keys.add("source")
    return frozenset(keys)


def check(path) -> InputParamReport:
    """``.npz`` の必須/任意パラメータの状態を返す。**例外を投げない。**"""
    try:
        p = Path(str(path))
        if p.suffix.lower() != ".npz":
            # sg2 / .DAT は datasheet_preflight の担当。
            return InputParamReport(InputVerdict.OK, reason=NOT_APPLICABLE_MESSAGE)

        try:
            with np.load(p, allow_pickle=True) as z:
                files = tuple(z.files)
        except Exception as exc:  # noqa: BLE001 - 事前チェックは投げない契約
            return InputParamReport(
                InputVerdict.UNREADABLE, reason=f"npz として開けません: {exc}"
            )

        keys = _canonical_keys(files)

        missing: list[str] = []
        reasons: list[str] = []

        # --- §2 規則 1: 波形軸 ------------------------------------------
        if not any(axis in keys for axis in AXIS_KEYS):
            missing.append(AXIS_LABEL)
            reasons.append(MISSING_AXIS_MESSAGE)

        # --- §2 規則 2: fs と source ------------------------------------
        if "fs" not in keys:
            missing.append("fs")
            reasons.append(MISSING_FS_MESSAGE)
        if "source" not in keys:
            missing.append("source")
            reasons.append(MISSING_SOURCE_MESSAGE)

        # --- §2 規則 3: 受振器位置 ---------------------------------------
        if "distance" not in keys and not ("interval" in keys and "sensor1" in keys):
            missing.extend(("distance", "interval", "sensor1"))
            reasons.append(MISSING_GEOMETRY_MESSAGE)

        if missing:
            return InputParamReport(
                InputVerdict.MISSING,
                missing=tuple(missing),
                reason="".join(reasons),
            )

        # --- §2 規則 5 / §1.2: 任意パラメータ -----------------------------
        derived = tuple(key for key in OPTIONAL_KEYS if key not in keys)
        if derived:
            return InputParamReport(
                InputVerdict.OK_DERIVED,
                derived=derived,
                reason="必須は揃っています。"
                f"任意パラメータ {', '.join(derived)} は既定値で解析します。",
            )
        return InputParamReport(InputVerdict.OK, reason="必須パラメータが揃っています。")
    except Exception as exc:  # noqa: BLE001 - 例外を投げない契約の最後の砦
        return InputParamReport(
            InputVerdict.UNREADABLE, reason=f"事前チェックに失敗しました: {exc}"
        )
