"""seg2 / .DAT を列に追加する**前**の事前チェック (plan50 T2, Qt 非依存)。

判定は「パス・JSON サイドカー・datasheet の状態」だけで行い、SEG-2 本体は
**決して読まない** (D5): ``SEG2Reader`` はファイル全体をメモリに読むので、
列追加時にファイルを読まない遅延読込の設計 (plan50 §4.2) を壊してしまう。
ch 数の突き合わせは従来どおり読込時に行われる。
"""

from __future__ import annotations

import json
import os
import re
from enum import Enum
from pathlib import Path

__all__ = [
    "Preflight",
    "SEG2_SUFFIXES",
    "NEED_DATASHEET_MESSAGE",
    "obs_id_from_path",
    "check",
]


class Preflight(Enum):
    OK_JSON = "ok_json"  # そのまま開ける (サイドカーあり・妥当)
    OK_DATASHEET = "ok_datasheet"  # datasheet からサイドカーを作れば開ける
    BROKEN_JSON = "broken_json"  # サイドカーはあるが壊れている
    NEED_DATASHEET = "need_datasheet"  # サイドカーも有効な datasheet も無い


SEG2_SUFFIXES = (".sg2", ".seg2", ".dat")

NEED_DATASHEET_MESSAGE = (
    "位置情報を作成するには datasheet が必要です。"
    "データシートの選択 コマンドから有効なデータシートを選択してください。"
)

_TRAILING_DIGITS = re.compile(r"(\d+)$")

_datasheet_cache: tuple[tuple, object] | None = None
"""``load_datasheet`` の直近 1 件: ``(((path, mtime_ns, size), …), index)``。
複数ファイルを同時に開いても Excel を何度も開かないため。CSV はシートごとに
ファイルが分かれるので、全ファイルの状態を鍵に入れる。"""


def obs_id_from_path(path) -> str | None:
    """ファイル名 stem の末尾連続数字を obs_id とする (D3)。無ければ None。"""
    m = _TRAILING_DIGITS.search(Path(str(path)).stem)
    return m.group(1) if m else None


def _load_datasheet_cached(datasheet_path: str):
    global _datasheet_cache
    from src.converter.datasheet_parser import datasheet_files, load_datasheet

    files = [datasheet_path]
    if str(datasheet_path).lower().endswith(".csv"):
        files = list(datasheet_files(datasheet_path).values())
    stats = [(str(f), os.stat(f)) for f in files]
    key = tuple((name, st.st_mtime_ns, st.st_size) for name, st in stats)
    if _datasheet_cache is not None and _datasheet_cache[0] == key:
        return _datasheet_cache[1]
    index = load_datasheet(datasheet_path)
    _datasheet_cache = (key, index)
    return index


def _check_datasheet(path, datasheet_path) -> tuple[Preflight, str | None, str]:
    obs_id = obs_id_from_path(path)
    if not datasheet_path or not os.path.isfile(datasheet_path):
        return Preflight.NEED_DATASHEET, obs_id, "datasheet が設定されていません。"
    if obs_id is None:
        return (
            Preflight.NEED_DATASHEET,
            None,
            "ファイル名から obs_id を決められません (末尾に数字がありません)。",
        )
    try:
        index = _load_datasheet_cached(str(datasheet_path))
    except Exception as exc:  # noqa: BLE001 - 事前チェックは投げない契約
        return (
            Preflight.NEED_DATASHEET,
            obs_id,
            f"datasheet を読めません: {exc}",
        )
    if obs_id not in index.meta_records:
        return (
            Preflight.NEED_DATASHEET,
            obs_id,
            f"datasheet に obs_id {obs_id} がありません。",
        )
    # 行の中身も読込時と同じ規則で調べる。ここで通すと、load_dataset が警告だけ
    # 出して仮の位置 (震源 0 m・間隔 1 m) で開いてしまう。
    from src.converter.datasheet_parser import get_record

    try:
        get_record(index, obs_id)
    except Exception as exc:  # noqa: BLE001 - 事前チェックは投げない契約
        detail = str(exc).replace(f" of datasheet '{index.path}'", "")
        return (
            Preflight.NEED_DATASHEET,
            obs_id,
            f"datasheet の No {obs_id} の行に不備があります: {detail}",
        )
    return (
        Preflight.OK_DATASHEET,
        obs_id,
        f"datasheet (obs_id {obs_id}) からサイドカーを作成します。",
    )


def check(path, *, datasheet_path=None) -> tuple[Preflight, str | None, str]:
    """``(判定, obs_id, 人間向けの理由)`` を返す。例外を投げない。"""
    try:
        p = Path(str(path))
        suffix = p.suffix.lower()
        if suffix == ".npz" or suffix not in SEG2_SUFFIXES:
            return Preflight.OK_JSON, None, "チェック対象外です。"
        if not p.exists():
            return Preflight.NEED_DATASHEET, None, "ファイルが存在しません。"

        from src.converter.json_sidecar import (
            get_sidecar_json_path,
            load_json_sidecar,
        )

        json_path = get_sidecar_json_path(p)
        if json_path.exists():
            try:
                load_json_sidecar(json_path)
            except FileNotFoundError:
                pass  # 競合で消えた: サイドカー無しとして続行
            except (ValueError, json.JSONDecodeError, OSError) as exc:
                return (
                    Preflight.BROKEN_JSON,
                    obs_id_from_path(p),
                    f"サイドカー JSON が壊れています: {exc}",
                )
            else:
                return Preflight.OK_JSON, None, "サイドカー JSON があります。"
        return _check_datasheet(p, datasheet_path)
    except Exception as exc:  # noqa: BLE001
        return Preflight.NEED_DATASHEET, None, f"事前チェックに失敗しました: {exc}"
