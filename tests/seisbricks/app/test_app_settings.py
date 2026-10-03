"""SeisBricks への改名前の設定 (``seismo_studio``) を引き継ぐ migration。

実際の ``default_settings()`` は利用者の設定 (registry / ~/.config) に触れる
ので、ここでは tmp の ini file 2 つで ``migrate_legacy_settings`` だけを試す。
"""

from __future__ import annotations

from PySide6.QtCore import QSettings

from src.seisbricks.app import app_settings


def _ini(path) -> QSettings:
    return QSettings(str(path), QSettings.Format.IniFormat)


def test_legacy_values_are_copied_into_empty_new_settings(tmp_path):
    legacy = _ini(tmp_path / "legacy.ini")
    legacy.setValue(app_settings.DATASHEET_PATH_KEY, "/data/sheet.xlsx")
    settings = _ini(tmp_path / "new.ini")

    app_settings.migrate_legacy_settings(settings, legacy)

    assert app_settings.load_datasheet_path(settings) == "/data/sheet.xlsx"
    assert app_settings.load_datasheet_path(legacy) == "/data/sheet.xlsx"


def test_existing_new_settings_are_never_overwritten(tmp_path):
    legacy = _ini(tmp_path / "legacy.ini")
    legacy.setValue(app_settings.DATASHEET_PATH_KEY, "/old.xlsx")
    settings = _ini(tmp_path / "new.ini")
    settings.setValue(app_settings.DATASHEET_PATH_KEY, "/new.xlsx")

    app_settings.migrate_legacy_settings(settings, legacy)

    assert app_settings.load_datasheet_path(settings) == "/new.xlsx"


def test_nothing_happens_without_legacy_settings(tmp_path):
    settings = _ini(tmp_path / "new.ini")

    app_settings.migrate_legacy_settings(settings, _ini(tmp_path / "legacy.ini"))

    assert settings.allKeys() == []
