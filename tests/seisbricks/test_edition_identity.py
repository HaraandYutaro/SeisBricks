"""seam S-4: edition の識別 (docs/distribution/paid_edition_design.md §10, §11)。

edition は ``src/seisbricks/edition.py`` だけが決め、``app_info`` はそれを
表示と記録に流す。**保存名は edition によらない** (QSettings と
``QCoreApplication`` は両 edition で ``SeisBricks/SeisBricks``、Q-A / L-A)。

この file は無料版の tree にも入る。どちらの edition でも成り立つことだけを
書く (有料版の名前は ``test_edition_identity_paid.py`` に置く)。
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.seisbricks import app_info, edition

ROOT = Path(__file__).resolve().parents[2]
EDITION_FILES = [
    path
    for path in (
        ROOT / "src/seisbricks/edition.py",
        ROOT / "src/seisbricks/edition_free.py",  # private の tree にだけある
    )
    if path.is_file()
]


def test_app_info_takes_the_edition_from_edition_py():
    assert app_info.EDITION == edition.EDITION
    assert app_info.EDITION in ("free", "paid")
    assert app_info.DISPLAY_NAME == edition.DISPLAY_NAME
    assert app_info.LOG_FILE_NAME == edition.LOG_FILE_NAME


def test_the_persisted_names_do_not_depend_on_the_edition():
    # 1.0 で凍結した保存名 (§4.6, N-1)。edition を入れてはならない。
    assert (app_info.ORG_NAME, app_info.APP_NAME) == ("SeisBricks", "SeisBricks")


def test_version_label_shows_name_version_and_edition():
    assert app_info.version_label() == (
        f"{app_info.DISPLAY_NAME} {app_info.__version__} ({app_info.EDITION})"
    )


def test_the_log_file_is_named_per_edition():
    from src.seisbricks.ui import diagnostics

    assert diagnostics.LOG_FILE_NAME == app_info.LOG_FILE_NAME
    assert app_info.LOG_FILE_NAME.endswith(".log")


def _constants(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }


@pytest.mark.parametrize("path", EDITION_FILES, ids=lambda p: p.name)
def test_every_edition_file_declares_the_identity(path):
    constants = _constants(path)
    for name in ("EDITION", "DISPLAY_NAME", "LOG_FILE_NAME"):
        assert isinstance(constants.get(name), str) and constants[name], name


class _RecordingSettings:
    opened: list[tuple[str, str]] = []

    def __init__(self, org: str, app: str) -> None:
        type(self).opened.append((org, app))

    def allKeys(self) -> list[str]:  # noqa: N802 - Qt の名前
        return []


def test_default_settings_open_the_shared_names(monkeypatch):
    """利用者の実際の設定には触れずに、開く名前だけを見る。"""
    from PySide6 import QtCore

    from src.seisbricks.app import app_settings

    _RecordingSettings.opened = []
    monkeypatch.setattr(QtCore, "QSettings", _RecordingSettings)

    app_settings.default_settings()

    assert _RecordingSettings.opened == [
        (app_info.ORG_NAME, app_info.APP_NAME),
        app_settings.LEGACY_ORG_APP,
    ]
