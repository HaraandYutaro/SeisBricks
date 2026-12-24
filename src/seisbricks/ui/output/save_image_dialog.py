"""画像保存のダイアログ・保存の実行・通知 (plan52 / prompt52_2, T2)。

* ``ask_save_image``: Qt 自前のファイルダイアログ (PNG / SVG の選択) の下に
  「PDF でも出力」のチェックを置く。**チェックは毎回オフ**で、状態はどこにも残さない
  (``QSettings`` も属性も使わない。毎回新しいダイアログを作る)。
* ``run_save``: 対話の保存 1 回分 (確認 → 描画 → 保存 → ステータスバーへ通知)。
* ``save_spec_to``: 非対話の保存 (``save_image(path)`` 系)。通知しない。

テストでは ``ask_save_image`` と ``confirm_pdf_overwrite`` を差し替える (本物のダイアログは
``exec()`` するとハングする)。``run_save`` は同じモジュールの名前を引くので差し替えが効く。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QWidget,
)

from src.seisbricks.app import figure_export
from src.seisbricks.app.figure_export import FigureSpec, SaveOutcome

PDF_CHECKBOX_TEXT = "PDF でも出力"
NAME_FILTERS = ("PNG (*.png)", "SVG (*.svg)")
NO_FIGURE_MESSAGE = "保存する図がありません。"
STATUS_TIMEOUT_MS = 15000


@dataclass(frozen=True)
class SaveImageRequest:
    path: Path
    fmt: Literal["png", "svg"]
    also_pdf: bool


def resolve_request(path: str, name_filter: str, also_pdf: bool) -> SaveImageRequest | None:
    """ダイアログの結果を保存の依頼にする。拡張子が無い・別物なら、選んだフィルタの拡張子を足す。"""
    if not path:
        return None
    suffix = Path(path).suffix.lower()
    if suffix in (".png", ".svg"):
        fmt = suffix[1:]
    else:
        fmt = "svg" if "svg" in name_filter.lower() else "png"
        path = f"{path}.{fmt}"
    return SaveImageRequest(Path(path), fmt, bool(also_pdf))  # type: ignore[arg-type]


def build_dialog(parent: QWidget | None, caption: str) -> tuple[QFileDialog, QCheckBox]:
    dialog = QFileDialog(parent, caption, "", ";;".join(NAME_FILTERS))
    dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
    dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
    dialog.selectNameFilter(NAME_FILTERS[0])
    checkbox = QCheckBox(PDF_CHECKBOX_TEXT, dialog)
    checkbox.setChecked(False)
    grid = dialog.layout()  # 非ネイティブの QFileDialog は QGridLayout
    grid.addWidget(checkbox, grid.rowCount(), 0, 1, grid.columnCount())
    return dialog, checkbox


def ask_save_image(parent: QWidget | None, caption: str) -> SaveImageRequest | None:
    dialog, checkbox = build_dialog(parent, caption)
    if dialog.exec() != QFileDialog.DialogCode.Accepted:
        return None
    files = dialog.selectedFiles()
    if not files:
        return None
    return resolve_request(files[0], dialog.selectedNameFilter(), checkbox.isChecked())


def confirm_pdf_overwrite(parent: QWidget | None, pdf_path: Path) -> bool:
    answer = QMessageBox.question(
        parent,
        "PDF の上書き",
        f"{pdf_path.name} は既に存在します。上書きしますか？",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return answer == QMessageBox.StandardButton.Yes


def notify_status(widget: QWidget | None, text: str) -> None:
    """最初の ``QMainWindow`` のステータスバーに出す。見つからなければログだけ。"""
    node = widget
    while node is not None:
        if isinstance(node, QMainWindow):
            node.statusBar().showMessage(text, STATUS_TIMEOUT_MS)
            return
        node = node.parentWidget()
    logging.getLogger(__name__).info(text)


def save_spec_to(
    spec: FigureSpec | None, path: str, *, svg: bool = False, also_pdf: bool = False
) -> SaveOutcome:
    """非対話の保存。通知しない。``spec`` が無ければ ``ValueError``。"""
    if spec is None:
        raise ValueError(NO_FIGURE_MESSAGE)
    fmt = "svg" if svg or str(path).lower().endswith(".svg") else "png"
    return figure_export.save_figure(spec, path, fmt=fmt, also_pdf=also_pdf)


def run_save(
    parent: QWidget,
    caption: str,
    make_spec: Callable[[], FigureSpec | None],
) -> SaveOutcome | None:
    """保存ボタンの押下処理。取り消し・図が無い・失敗のときは ``None``。"""
    request = ask_save_image(parent, caption)
    if request is None:
        return None
    spec = make_spec()
    if spec is None:
        QMessageBox.information(parent, "画像を保存", NO_FIGURE_MESSAGE)
        return None
    also_pdf = request.also_pdf
    pdf_skipped = False
    if also_pdf and figure_export.pdf_path_for(request.path).exists():
        if not confirm_pdf_overwrite(parent, figure_export.pdf_path_for(request.path)):
            also_pdf = False  # PDF だけ保存しない。主形式は保存する
            pdf_skipped = True
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        outcome = figure_export.save_figure(
            spec, request.path, fmt=request.fmt, also_pdf=also_pdf
        )
    except Exception as error:  # noqa: BLE001 - 握り潰さず利用者に出す
        QMessageBox.warning(parent, "保存に失敗しました", str(error))
        return None
    finally:
        QApplication.restoreOverrideCursor()
    notify_status(parent, figure_export.status_text(outcome, pdf_skipped=pdf_skipped))
    return outcome
