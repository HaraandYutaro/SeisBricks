"""RunLogDock: グループ解析の実行ログを出す画面下部のドック (plan53 §5.5 D-13〜D-16)。

``RunLog`` (``app/run_log.py``) が返す ``LogOp`` を適用するだけの薄い表示部。
下端にだけ置け、浮かせられない。×で閉じても、次の実行の開始で
``MainWindow`` が再び出す (手で開き直す入口は設けない。plan53 §13 Q-1)。
ログは保存しない (プロジェクトにも ``QSettings`` にも書かない)。
"""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QAction, QFontDatabase, QGuiApplication, QTextCursor
from PySide6.QtWidgets import QDockWidget, QMenu, QPlainTextEdit, QWidget

from src.seisbricks.app.run_log import LogOp, RunLog


class RunLogDock(QDockWidget):
    clearRequested = Signal()

    TITLE = "実行ログ"
    INITIAL_HEIGHT = 160
    MIN_HEIGHT = 80

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(self.TITLE, parent)
        self.setObjectName("run_log_dock")
        self.setWindowTitle(self.TITLE)
        self.setAllowedAreas(Qt.DockWidgetArea.BottomDockWidgetArea)
        self.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)

        self.view = QPlainTextEdit(self)
        self.view.setReadOnly(True)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.view.setMaximumBlockCount(RunLog.MAX_LINES)
        self.view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.view.setMinimumHeight(self.MIN_HEIGHT)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._on_context_menu)
        self.setWidget(self.view)

        self.copy_action = QAction("コピー", self)
        self.copy_action.triggered.connect(self.copy_to_clipboard)
        self.clear_action = QAction("クリア", self)
        self.clear_action.triggered.connect(self.clearRequested.emit)

    # ------------------------------------------------------------------ ops

    def apply_ops(self, ops: list[LogOp]) -> None:
        if not ops:
            return
        for op in ops:
            if op.kind == "append":
                self.view.appendPlainText(op.text)
            elif op.kind == "replace_last":
                cursor = QTextCursor(self.view.document().lastBlock())
                cursor.movePosition(
                    QTextCursor.MoveOperation.EndOfBlock,
                    QTextCursor.MoveMode.KeepAnchor,
                )
                cursor.insertText(op.text)
            elif op.kind == "clear":
                self.view.clear()
        bar = self.view.verticalScrollBar()
        bar.setValue(bar.maximum())

    def flush_paint(self) -> None:
        self.view.viewport().repaint()

    # ------------------------------------------------------------ clipboard

    def copied_text(self) -> str:
        """選択があれば選択範囲、無ければ全文。"""
        cursor = self.view.textCursor()
        if cursor.hasSelection():
            # 選択範囲の改行は U+2029 になるので "\n" に直す。
            return cursor.selectedText().replace(" ", "\n")
        return self.view.toPlainText()

    def copy_to_clipboard(self) -> None:
        QGuiApplication.clipboard().setText(self.copied_text())

    # ----------------------------------------------------------------- menu

    def build_context_menu(self) -> QMenu:
        """毎回新しく作る。空のログでは 2 項目とも無効。"""
        menu = QMenu(self.view)
        has_text = bool(self.view.toPlainText())
        self.copy_action.setEnabled(has_text)
        self.clear_action.setEnabled(has_text)
        menu.addAction(self.copy_action)
        menu.addAction(self.clear_action)
        return menu

    def _on_context_menu(self, pos: QPoint) -> None:
        self.build_context_menu().exec(self.view.mapToGlobal(pos))
