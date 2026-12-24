"""Log file, crash capture and the top-level exception boundary (WP-03, R-07).

A windowed (frozen) build has no console: anything that only reaches stdout
or stderr is lost on a user's machine. :func:`install` routes it all into a
rotating log file instead:

* Python ``logging`` (root logger, INFO and above) and ``warnings``;
  WARNING and above are also echoed to stderr when there is one (a source
  checkout run from a terminal), so the user sees them without the file
* unhandled exceptions — ``sys.excepthook`` for the GUI thread (including
  exceptions raised inside Qt slots) and ``threading.excepthook`` for worker
  threads. The app keeps running; a notifier (the main window's status bar)
  tells the user where the traceback went.
* Qt's own messages (``qInstallMessageHandler``)
* hard crashes (``faulthandler``) into a separate file, since a segfault
  cannot go through ``logging``

The log header records the version, platform and relevant environment, so a
user's log is enough to start a bug report (design report §11.1).

The log directory is ``QStandardPaths.AppLocalDataLocation/logs`` (per user,
never the install dir, P4), or ``$SEISBRICKS_LOG_DIR`` when set.
"""

from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import platform
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable

from src.seisbricks import app_info

LOG_DIR_ENV = "SEISBRICKS_LOG_DIR"
LOG_FILE_NAME = app_info.LOG_FILE_NAME
"""Per edition (paid_edition_design.md §5, L-A); the directory is shared."""
FAULT_FILE_NAME = "faulthandler.log"
_MAX_BYTES = 2 * 1024 * 1024
_LOGGED_ENV = (
    "QT_API",
    "PYQTGRAPH_QT_LIB",
    "QT_QPA_PLATFORM",
    "QT_SCALE_FACTOR",
    "MPLCONFIGDIR",
    "NUMBA_CACHE_DIR",
)
_BACKUP_COUNT = 5

logger = logging.getLogger("seisbricks")

_state: dict[str, Any] = {}
"""What :func:`install` replaced, so :func:`uninstall` can put it back."""


def default_log_dir() -> Path:
    override = os.environ.get(LOG_DIR_ENV)
    if override:
        return Path(override)
    from PySide6.QtCore import QStandardPaths

    location = QStandardPaths.StandardLocation.AppLocalDataLocation
    base = QStandardPaths.writableLocation(location)
    return Path(base) / "logs"


def log_path() -> Path | None:
    """The active log file, or ``None`` before :func:`install`."""
    return _state.get("path")


def set_notifier(notifier: Callable[[str], None] | None) -> None:
    """``notifier(message)`` is called after an unhandled exception was logged."""
    _state["notifier"] = notifier


def install(log_dir: Path | None = None, *, enable_faulthandler: bool = True) -> Path:
    """Start file logging and the exception hooks. Idempotent; returns the log path.

    Call after the ``QCoreApplication`` organisation/application names are set
    (they decide the default directory) and before ``QApplication`` is
    created, so Qt's plugin-loading messages are captured too.
    """
    if "path" in _state:
        return _state["path"]
    path = _open_log_dir(Path(log_dir) if log_dir is not None else default_log_dir())

    handler = logging.handlers.RotatingFileHandler(
        path, maxBytes=_MAX_BYTES, backupCount=_BACKUP_COUNT, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
    )
    handler.setLevel(logging.INFO)
    root = logging.getLogger()
    _state.update(path=path, handler=handler, root_level=root.level)
    root.addHandler(handler)
    if sys.stderr is not None:  # a windowed frozen build has no stderr
        echo = logging.StreamHandler(sys.stderr)
        echo.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        echo.setLevel(logging.WARNING)
        root.addHandler(echo)
        _state["stderr_handler"] = echo
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    logging.captureWarnings(True)

    _state["excepthook"] = sys.excepthook
    sys.excepthook = _excepthook
    _state["threading_excepthook"] = threading.excepthook
    threading.excepthook = _threading_excepthook

    if enable_faulthandler:
        fault_path = path.with_name(FAULT_FILE_NAME)
        fault_file = open(fault_path, "a", encoding="utf-8")  # noqa: SIM115
        faulthandler.enable(fault_file)
        _state["fault_file"] = fault_file

    from PySide6.QtCore import qInstallMessageHandler

    _state["qt_handler"] = qInstallMessageHandler(_qt_message_handler)
    _state.setdefault("notifier", None)
    _write_header(path)
    return path


def uninstall() -> None:
    """Undo :func:`install` (tests)."""
    if "path" not in _state:
        return
    from PySide6.QtCore import qInstallMessageHandler

    qInstallMessageHandler(_state.get("qt_handler"))
    sys.excepthook = _state["excepthook"]
    threading.excepthook = _state["threading_excepthook"]
    fault_file = _state.get("fault_file")
    if fault_file is not None:
        faulthandler.disable()
        fault_file.close()
    logging.captureWarnings(False)
    root = logging.getLogger()
    root.removeHandler(_state["handler"])
    if "stderr_handler" in _state:
        root.removeHandler(_state["stderr_handler"])
    root.setLevel(_state["root_level"])
    _state["handler"].close()
    _state.clear()


# -- internals --------------------------------------------------------------------
def _open_log_dir(preferred: Path) -> Path:
    """``preferred/seisbricks.log``, falling back to the temp dir if unwritable."""
    fallback = Path(tempfile.gettempdir()) / f"{app_info.APP_NAME}-logs"
    for directory in (preferred, fallback):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / LOG_FILE_NAME
            with open(path, "a", encoding="utf-8"):
                pass
            return path
        except OSError:
            continue
    raise OSError(f"no writable log directory (tried {preferred})")


def _write_header(path: Path) -> None:
    if hasattr(sys, "_MEIPASS"):
        mode = "pyinstaller"
    else:
        mode = "frozen" if getattr(sys, "frozen", False) else "source"
    logger.info(
        "==== %s %s start (%s, edition=%s) ====",
        app_info.DISPLAY_NAME, app_info.__version__, mode, app_info.EDITION,
    )
    logger.info("python %s on %s", platform.python_version(), platform.platform())
    logger.info("executable %s", sys.executable)
    logger.info("log file %s", path)
    for key in _LOGGED_ENV:
        if key in os.environ:
            logger.info("env %s=%s", key, os.environ[key])


def _notify(message: str) -> None:
    notifier = _state.get("notifier")
    if notifier is None:
        return
    try:
        notifier(message)
    except Exception:  # noqa: BLE001 - never let the notifier mask the original error
        logger.debug("notifier failed", exc_info=True)


def _excepthook(exc_type: type[BaseException], exc: BaseException, tb: Any) -> None:
    if not issubclass(exc_type, KeyboardInterrupt):
        logger.critical("unhandled exception", exc_info=(exc_type, exc, tb))
        _notify(
            f"予期しないエラーが発生しました ({exc_type.__name__}: {exc})。"
            f"詳細はログを参照してください: {log_path()}"
        )
    previous = _state.get("excepthook")
    if previous is not None:
        previous(exc_type, exc, tb)


def _threading_excepthook(args: threading.ExceptHookArgs) -> None:
    logger.critical(
        "unhandled exception in thread %s",
        getattr(args.thread, "name", "?"),
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )
    previous = _state.get("threading_excepthook")
    if previous is not None:
        previous(args)


def _qt_message_handler(mode: Any, context: Any, message: str) -> None:
    from PySide6.QtCore import QtMsgType

    level = {
        QtMsgType.QtDebugMsg: logging.DEBUG,
        QtMsgType.QtInfoMsg: logging.INFO,
        QtMsgType.QtWarningMsg: logging.WARNING,
        QtMsgType.QtCriticalMsg: logging.ERROR,
        QtMsgType.QtFatalMsg: logging.CRITICAL,
    }.get(mode, logging.WARNING)
    logging.getLogger("qt").log(level, "%s", message)
    # Keep what Qt would have printed visible in a terminal (source runs).
    if level >= logging.WARNING and sys.stderr is not None:
        try:
            print(message, file=sys.stderr)
        except (OSError, ValueError):
            pass
