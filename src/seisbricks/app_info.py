"""Application identity: the single source of the product name and version
(distribution_design_report.md §4.6, WP-01).

Qt-free and cheap to import, so the worker, the bootstrap and tests can all
use it. User-visible strings take the name from here instead of spelling
``"SeisBricks"`` out again (§12.1 rule 13).

``__version__`` comes from ``pyproject.toml`` (the one version source,
§6.2). A frozen build has no ``pyproject.toml``; the build writes
``seisbricks_build_info.json`` into the bundle (``packaging/build_info.py``)
and it is read from there instead.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

from src.seisbricks import edition as _edition

APP_NAME = "SeisBricks"
ORG_NAME = "SeisBricks"
"""Organisation / application names for ``QCoreApplication`` (and so for
``QStandardPaths``). Persisted-name contract: frozen at 1.0 (§4.6, N-1);
``app_settings`` uses the same pair for ``QSettings``. **Shared by both
editions** (paid_edition_design.md §4, §5) — never put the edition in here."""

EDITION = _edition.EDITION
"""``"free"`` / ``"paid"``. Fixed by the source tree (``edition.py``), i.e.
at extraction time, before any build (paid_edition_design.md §10)."""
DISPLAY_NAME = _edition.DISPLAY_NAME
"""What the user sees (window title, ``--version``, log header). Not persisted."""
LOG_FILE_NAME = _edition.LOG_FILE_NAME

BUILD_INFO_NAME = "seisbricks_build_info.json"
UNKNOWN_VERSION = "0+unknown"

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _bundle_root() -> Path | None:
    """Where a freeze tool put the bundled data files, or ``None`` from source."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # PyInstaller
    compiled = globals().get("__compiled__")
    if compiled is not None:
        return Path(compiled.containing_dir)  # Nuitka
    return None


def _read_version() -> str:
    bundle = _bundle_root()
    try:
        if bundle is not None:
            info = json.loads((bundle / BUILD_INFO_NAME).read_text(encoding="utf-8"))
            return str(info["version"])
        with open(_REPO_ROOT / "pyproject.toml", "rb") as handle:
            return str(tomllib.load(handle)["project"]["version"])
    except (OSError, KeyError, ValueError):
        return UNKNOWN_VERSION


__version__ = _read_version()


def version_label() -> str:
    """``"SeisBricks Pro 0.1.0 (paid)"`` — the ``--version`` line from source."""
    return f"{DISPLAY_NAME} {__version__} ({EDITION})"
