"""PySide6 view layer for SeisBricks.

Qt binding pinning happens here as well as in ``src/seisbricks/__main__``
(prompt3.md "Qt バインディングに関する重要事項"). ``__main__`` is the
documented entry point, but any other importer — a pytest run, a REPL, a
future ``ui`` import from a script — must not be allowed to let ``qtpy`` or
``pyqtgraph`` autodetect the *other* binding: this repository also has PyQt6
installed, and loading PyQt6 and PySide6 into one process is not supported.
``setdefault`` means an explicit environment choice still wins.
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_API", "pyside6")
# NOTE: prompt3.md writes ``PYQTGRAPH_QT_LIB="pyside6"``, but pyqtgraph
# does ``__import__(os.getenv("PYQTGRAPH_QT_LIB"))``
# (pyqtgraph/Qt/__init__.py) and raises ModuleNotFoundError on the
# lowercase spelling — the value must be the importable module name,
# ``"PySide6"``. ``QT_API`` stays lowercase: that one is qtpy's, and qtpy
# lower-cases what it reads. Pinning matters because pyqtgraph's
# autodetect order is [PyQt6, PySide6, ...] and PyQt6 is installed here.
os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")
