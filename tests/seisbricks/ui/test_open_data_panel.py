"""prompt50_1.md タスクT1: open_data_panel の表層改修を固定する。

plan50 §10「T1」の受け入れ基準 1-8。``QFileDialog`` / ``QMessageBox`` は実際
には開かない(ハングするため) —— ``datasheetRequested`` は
``datasheet_button.click()`` で確認し、``choose_datasheet`` はここでは呼ばない。
"""

from __future__ import annotations

from PySide6.QtWidgets import QPushButton

from src.seisbricks.ui.palette.open_data_panel import DATA_FILTER


def test_open_button_text_bold_and_tall(main_window):
    panel = main_window.command_palette.open_data_panel
    assert panel.open_button.text() == "データを開く (open)"
    assert panel.open_button.font().bold() is True
    assert panel.open_button.minimumHeight() >= 32


def test_datasheet_button_below_and_smaller_than_open_button(main_window):
    panel = main_window.command_palette.open_data_panel
    assert panel.datasheet_button.text() == "データシートの選択"
    buttons = panel.findChildren(QPushButton)
    assert buttons.index(panel.datasheet_button) > buttons.index(panel.open_button)
    assert panel.datasheet_button.height() < panel.open_button.height()


def test_data_filter_includes_all_required_extensions():
    for pattern in ("*.npz", "*.sg2", "*.seg2", "*.DAT", "*.dat"):
        assert pattern in DATA_FILTER


def test_set_datasheet_path_none_shows_unset(main_window):
    panel = main_window.command_palette.open_data_panel
    panel.set_datasheet_path(None)
    assert panel.datasheet_label.text() == "データシート: 未設定"
    assert panel.datasheet_label.toolTip() == ""


def test_set_datasheet_path_shows_basename_and_tooltip(main_window):
    panel = main_window.command_palette.open_data_panel
    panel.set_datasheet_path("/a/b/sheet.xlsx")
    assert "sheet.xlsx" in panel.datasheet_label.text()
    assert panel.datasheet_label.toolTip() == "/a/b/sheet.xlsx"


def test_datasheet_button_click_emits_datasheet_requested_once(qtbot):
    # MainWindow 配線済みのパネルを click すると choose_datasheet が実
    # QFileDialog を開いてハングするため、単体のパネルで確認する。
    from src.seisbricks.ui.palette.open_data_panel import OpenInputDataPanel

    panel = OpenInputDataPanel()
    qtbot.addWidget(panel)
    count = []
    panel.datasheetRequested.connect(lambda: count.append(1))
    panel.datasheet_button.click()
    assert count == [1]


def test_main_window_set_datasheet_path_persists_and_updates_panel(registry, cache, qtbot):
    from src.seisbricks.ui.main_window import MainWindow

    settings = {}
    window = MainWindow(registry=registry, cache=cache, debounce_ms=0, settings=settings)
    qtbot.addWidget(window)

    window.set_datasheet_path("/x/y/datasheet.xlsx")

    assert settings["datasheet_path"] == "/x/y/datasheet.xlsx"
    panel = window.command_palette.open_data_panel
    assert "datasheet.xlsx" in panel.datasheet_label.text()


def test_main_window_restores_datasheet_path_from_settings(registry, cache, qtbot):
    from src.seisbricks.ui.main_window import MainWindow

    settings = {"datasheet_path": "/existing/sheet.xlsm"}
    window = MainWindow(registry=registry, cache=cache, debounce_ms=0, settings=settings)
    qtbot.addWidget(window)

    panel = window.command_palette.open_data_panel
    assert "sheet.xlsm" in panel.datasheet_label.text()
    assert panel.datasheet_label.toolTip() == "/existing/sheet.xlsm"
