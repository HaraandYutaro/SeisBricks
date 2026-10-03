"""GUI start-up sequence (distribution_design_report.md §4.3, WP-01 / WP-03).

**The order is the specification** — each step depends on the previous:

1. Pin the Qt binding (``QT_API`` / ``PYQTGRAPH_QT_LIB``) before anything
   imports Qt or pyqtgraph (prompt3.md "Qt バインディングに関する重要事項").
2. ``--version``: answer without starting Qt at all.
3. Application identity (``app_info``) on ``QCoreApplication`` — it decides
   where ``QStandardPaths`` (and so the log file) lives.
4. Diagnostics (log file, exception hooks, Qt message handler) *before*
   ``QApplication`` exists, so Qt's plugin-loading messages are captured.
5. ``QApplication``, the Japanese UI font, the main window.

``python -m src.seisbricks`` and the frozen launcher
(``packaging/launch_studio.py``) both end up in :func:`run` (P1: one code
path for source and frozen runs). Setting ``MPLCONFIGDIR`` / ``NUMBA_CACHE_DIR``
belongs to the paths work (PR-5); the frozen launcher sets them for now.
"""

from __future__ import annotations

import logging
import os
import sys

QT_BINDING_ENV = {
    "QT_API": "pyside6",
    # The importable module name: pyqtgraph does __import__() on this value.
    "PYQTGRAPH_QT_LIB": "PySide6",
}

logger = logging.getLogger(__name__)


def pin_qt_binding() -> None:
    """``setdefault``: an explicit environment choice still wins."""
    for key, value in QT_BINDING_ENV.items():
        os.environ.setdefault(key, value)


def run(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    pin_qt_binding()

    from src.seisbricks import app_info

    if "--version" in argv[1:]:
        if sys.stdout is not None:
            print(app_info.version_label(), flush=True)
        return 0

    from PySide6.QtCore import QCoreApplication

    QCoreApplication.setOrganizationName(app_info.ORG_NAME)
    QCoreApplication.setApplicationName(app_info.APP_NAME)
    QCoreApplication.setApplicationVersion(app_info.__version__)

    from src.seisbricks.ui import diagnostics

    try:
        diagnostics.install()
    except OSError as error:
        # Never refuse to start because of logging; say so where we can.
        if sys.stderr is not None:
            print(f"[log] ログファイルを作れませんでした: {error}", file=sys.stderr)

    from PySide6.QtWidgets import QApplication

    from src.seisbricks.core.engine.scheduler import ThreadPoolRunner
    from src.seisbricks.ui import fonts
    from src.seisbricks.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication(argv)

    # 日本語 (漢字/かな) が豆腐にならないよう既定フォントを差し替える。Qt の
    # 既定 "Sans Serif" は Linux では DejaVu Sans に解決され、CJK グリフを
    # 1 文字も持たない。採用したフォント名は常に 1 行出す (入手できなかった
    # ときは実際に描画に使われるフォント名を出す)。windowed build には
    # stdout が無いので、ログにも残す。
    font_line = fonts.describe(fonts.apply_japanese_font(app), app)
    logger.info("%s", font_line)
    if sys.stdout is not None:
        print(font_line)

    start_dir = os.path.join(os.getcwd(), "sample_data", "npz")
    # prompt5.md 目的: 実行基盤を同期から非同期へ格上げ。cost_hint="light" の
    # 再計算は QThreadPool の 1 ワーカースレッドで走り、GUI スレッドを
    # ブロックしない (テストの既定は引き続き同期実行 — conftest のフィク
    # スチャは runner を明示しない限り SynchronousRunner のまま)。
    window = MainWindow(
        start_dir=start_dir if os.path.isdir(start_dir) else "",
        runner=ThreadPoolRunner(),
    )
    diagnostics.set_notifier(
        lambda message: window.statusBar().showMessage(message, 15000)
    )
    window.show()
    code = app.exec()
    logger.info("exit code %s", code)
    return code
