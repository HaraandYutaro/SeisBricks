"""永続化されるアプリ設定(現状は datasheet path 1 本のみ)(plan50 §4.6 D4)。

``QSettings`` はモジュール import 時ではなく :func:`default_settings` の中で
import する。GUI を起動しないテスト収集時にまで Qt のプラットフォーム層を
触らせないため。
"""

from __future__ import annotations

from typing import Any

DATASHEET_PATH_KEY = "datasheet_path"
GUIDE_HIDDEN_KEY = "guide_hidden"

LEGACY_ORG_APP = ("seismo_studio", "seismo_studio")
"""SeisBricks へ改名する前の保存名。初回に 1 度だけ値を引き継ぐ (旧設定は消さない)。"""


def default_settings() -> Any:
    from PySide6.QtCore import QSettings

    settings = QSettings("SeisBricks", "SeisBricks")
    migrate_legacy_settings(settings, QSettings(*LEGACY_ORG_APP))
    return settings


def migrate_legacy_settings(settings: Any, legacy: Any) -> None:
    """``settings`` が空のときだけ ``legacy`` の全 key を写す。

    新しい名前で既に何か保存されていれば旧設定は見ない。旧版を並行して
    使っても、新しい側を上書きしないため。
    """
    if settings.allKeys() or not legacy.allKeys():
        return
    for key in legacy.allKeys():
        settings.setValue(key, legacy.value(key))


def load_datasheet_path(settings: Any) -> str | None:
    if hasattr(settings, "value"):
        path = settings.value(DATASHEET_PATH_KEY)
    else:
        path = settings.get(DATASHEET_PATH_KEY)
    return path or None


def save_datasheet_path(settings: Any, path: str | None) -> None:
    value = path or ""
    if hasattr(settings, "setValue"):
        settings.setValue(DATASHEET_PATH_KEY, value)
    else:
        settings[DATASHEET_PATH_KEY] = value


def load_guide_hidden(settings: Any) -> bool:
    if hasattr(settings, "value"):
        raw = settings.value(GUIDE_HIDDEN_KEY)
    else:
        raw = settings.get(GUIDE_HIDDEN_KEY)
    return str(raw).lower() in ("1", "true")  # QSettings は文字列で返すことがある


def save_guide_hidden(settings: Any, hidden: bool) -> None:
    value = "1" if hidden else "0"
    if hasattr(settings, "setValue"):
        settings.setValue(GUIDE_HIDDEN_KEY, value)
    else:
        settings[GUIDE_HIDDEN_KEY] = value
