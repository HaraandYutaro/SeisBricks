"""VS Code Run entry point: ``python -m src.seisbricks``.

Import root is the repository root (``[tool.uv] package = false`` +
``pythonpath = ["."]``), so this is ``src.seisbricks``, **not**
``seisbricks`` (prompt3.md 受け入れ条件).

The start-up sequence itself — Qt binding pin first, then application
identity, logging and exception hooks, then ``QApplication`` and the main
window — lives in :mod:`src.seisbricks.ui.bootstrap`, where the frozen
launcher (``packaging/launch_studio.py``) reaches it too
(distribution_design_report.md §4.3). The binding is also pinned here at
module level, so nothing imported along the way can let ``qtpy`` /
``pyqtgraph`` autodetect another binding first.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")
# pyqtgraph does ``__import__(os.getenv("PYQTGRAPH_QT_LIB"))``: the value must
# be the importable module name ``"PySide6"`` (``QT_API`` is qtpy's and is
# read lower-cased).
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")


def main(argv: list[str] | None = None) -> int:
    from src.seisbricks.ui.bootstrap import run

    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
