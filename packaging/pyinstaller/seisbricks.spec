# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec: SeisBricks onedir (GUI + heavy worker in one COLLECT).

Primary bundle tool per distribution_design_report.md §5.3 (D-02, provisional
until spike S2-S4). Normally run through ``packaging/build.py``; directly:

    python -m PyInstaller --noconfirm --clean \
        --distpath dist/pyinstaller --workpath build/pyinstaller \
        packaging/pyinstaller/seisbricks.spec

Layout (§4.1)::

    SeisBricks/
      SeisBricks(.exe)          GUI, windowed
      seisbricks-worker(.exe)   heavy worker, console (option B, §4.4)
      _internal/                shared runtime: Python, Qt (only what is imported),
                                NumPy/SciPy/numba/llvmlite, mpl-data, pyqtgraph data

Must be built on the target OS (no cross build, P3).
"""

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

SPEC_DIR = Path(SPECPATH).resolve()  # noqa: F821 - provided by PyInstaller
PACKAGING_DIR = SPEC_DIR.parent
REPO_ROOT = PACKAGING_DIR.parent
sys.path.insert(0, str(PACKAGING_DIR))

from build_info import write_build_info  # noqa: E402

# -- build metadata (single version source: pyproject.toml) -------------------
_workpath = Path(globals().get("workpath", REPO_ROOT / "build" / "pyinstaller"))
BUILD_INFO_PATH = Path(os.environ.get("SEISBRICKS_BUILD_INFO") or _workpath / "seisbricks_build_info.json")
if not BUILD_INFO_PATH.is_file():
    write_build_info(BUILD_INFO_PATH, REPO_ROOT)
import json  # noqa: E402

BUILD_INFO = json.loads(BUILD_INFO_PATH.read_text(encoding="utf-8"))
VERSION = BUILD_INFO["version"]

# -- what must never be bundled (§4.1, R-03) ----------------------------------
EXCLUDES = [
    # Qt bindings other than PySide6 (GPL-3.0-only PyQt6; PyInstaller also
    # refuses to collect two bindings).
    "PyQt6", "PyQt5", "PySide2",
    # PySide6-Addons modules the app does not use (all used modules are Essentials).
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtWebSockets", "PySide6.Qt3DCore", "PySide6.Qt3DRender",
    "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQuickWidgets", "PySide6.QtQml",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtMultimedia",
    "PySide6.QtBluetooth", "PySide6.QtSql", "PySide6.QtPdf",
    # Test / notebook tooling.
    "pytest", "_pytest", "hypothesis", "IPython", "ipykernel", "jupyter_client", "dash",
    # Optional helpers with a fallback in src/ (tqdm would write to a missing
    # stderr in the windowed build; obspy is an optional SEG-Y reader).
    "tqdm", "obspy",
    # GUI toolkits we do not use.
    "tkinter", "_tkinter",
]

# Names that only the private tree has to keep out (FWI stack, scratch code):
# listed in edition_excludes.txt, which is not part of the free tree, so the
# free tree never spells them out. Missing file = nothing extra to exclude.
_EDITION_EXCLUDES = SPEC_DIR / "edition_excludes.txt"
if _EDITION_EXCLUDES.is_file():
    EXCLUDES += [
        line.strip() for line in _EDITION_EXCLUDES.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]

HIDDENIMPORTS = [
    # matplotlib.use("qtagg") is a string, invisible to the import scanner.
    "matplotlib.backends.backend_qtagg",
    # numpy 1.x pickles inside users' .npz files name numpy.core.multiarray
    # (sample_data/npz/realdata: 29/94 files). numpy 2 keeps numpy.core only as
    # a compatibility shim that nothing imports statically, so without this the
    # frozen app cannot open those files (found by the smoke's light_op_real).
    *collect_submodules("numpy.core"),
]

# numba's cache locator needs disba's .py files on disk: without them
# NUMBA_CACHE_DIR is ignored and the cache lands in numba's own user dir
# (numba/core/caching.py UserProvidedCacheLocator / UserWideCacheLocator).
MODULE_COLLECTION_MODE = {"disba": "py"}

HOOKSCONFIG = {
    # Only the Qt and Agg matplotlib backends are needed.
    "matplotlib": {"backends": ["QtAgg", "Agg"]},
}

DATAS = [
    (str(BUILD_INFO_PATH), "."),
    # hooks-contrib's pyqtgraph hook collects these too; listed so a hook
    # regression cannot silently drop the colormaps (smoke: pyqtgraph_export).
    *collect_data_files("pyqtgraph", includes=["colors/maps/*", "icons/**/*"]),
]

# -- public documents bundled with the app (clean_and_restructure prompt9) ----
# Free build: only the free user guide and the figures/supplements it uses.
# Private (Pro) build: whatever edition_datas.txt lists (the pro guide and the
# figures/supplements it uses; never the free guide). The edition is told apart
# the same way as for EXCLUDES above: edition_datas.txt exists only in the
# private tree, so the free tree never spells the pro paths out.
_FREE_DOC_PATTERNS = [
    "docs/user-guide-free.md",
    "docs/figures/free/**/*",
    "docs/supplements/free/**/*",
]
_EDITION_DATAS = SPEC_DIR / "edition_datas.txt"


def _doc_datas(patterns):
    """(source, dest dir) pairs for files matching repo-relative glob patterns."""
    out = []
    for pattern in patterns:
        for path in sorted(REPO_ROOT.glob(pattern)):
            if path.is_file() and path.name != ".gitkeep":
                out.append((str(path), str(path.parent.relative_to(REPO_ROOT).as_posix())))
    return out


if _EDITION_DATAS.is_file():
    DOC_DATAS = _doc_datas([
        line.strip() for line in _EDITION_DATAS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ])
else:
    DOC_DATAS = _doc_datas(_FREE_DOC_PATTERNS)
DATAS += DOC_DATAS

PATHEX = [str(PACKAGING_DIR), str(REPO_ROOT)]

# Qt payload the app never loads: no QTranslator is installed (K9) and QML is
# not used. Dropping these keeps the bundle smaller without touching plugins
# that the smoke test exercises.
_DROP_PREFIXES = tuple(
    os.path.normcase(os.path.join("PySide6", *parts))
    for parts in (("Qt", "translations"), ("translations",), ("Qt", "qml"), ("qml",))
)


def _prune(toc):
    return [entry for entry in toc if not os.path.normcase(entry[0]).startswith(_DROP_PREFIXES)]


def _analysis(script):
    return Analysis(  # noqa: F821 - provided by PyInstaller
        [str(PACKAGING_DIR / script)],
        pathex=PATHEX,
        binaries=[],
        datas=DATAS,
        hiddenimports=HIDDENIMPORTS,
        hookspath=[],
        hooksconfig=HOOKSCONFIG,
        runtime_hooks=[],
        excludes=EXCLUDES,
        noarchive=False,
        module_collection_mode=MODULE_COLLECTION_MODE,
        optimize=0,
    )


gui = _analysis("launch_studio.py")
worker = _analysis("launch_worker.py")
for analysis in (gui, worker):
    analysis.binaries = _prune(analysis.binaries)
    analysis.datas = _prune(analysis.datas)


def _top_level_names():
    """Top-level import names that end up in the bundle (for collect_notices.py)."""
    names = set()
    for analysis in (gui, worker):
        names.update(entry[0].split(".", 1)[0] for entry in analysis.pure)
        for entry in (*analysis.binaries, *analysis.datas):
            parts = Path(entry[0]).parts
            if len(parts) > 1:
                names.add(parts[0])
    return sorted(names)


_workpath.mkdir(parents=True, exist_ok=True)
(_workpath / "bundled_modules.json").write_text(
    json.dumps({"tool": "pyinstaller", "top_level": _top_level_names()}, indent=1) + "\n",
    encoding="utf-8",
)


# -- Windows version resource (Explorer "Details" tab) -------------------------
def _version_resource(original_filename, description):
    if sys.platform != "win32":
        return None
    from PyInstaller.utils.win32 import versioninfo as vi

    numbers = [int(part) for part in VERSION.split("+")[0].split(".") if part.isdigit()][:4]
    numbers += [0] * (4 - len(numbers))
    strings = [
        vi.StringStruct("FileDescription", description),
        vi.StringStruct("FileVersion", VERSION),
        vi.StringStruct("InternalName", original_filename.rsplit(".", 1)[0]),
        vi.StringStruct("OriginalFilename", original_filename),
        vi.StringStruct("ProductName", "SeisBricks"),
        vi.StringStruct("ProductVersion", VERSION),
    ]
    return vi.VSVersionInfo(
        ffi=vi.FixedFileInfo(filevers=tuple(numbers), prodvers=tuple(numbers)),
        kids=[
            vi.StringFileInfo([vi.StringTable("040904B0", strings)]),
            vi.VarFileInfo([vi.VarStruct("Translation", [1033, 1200])]),
        ],
    )


# Icon: none yet (audit D14 / WP-01). Put packaging/assets/seisbricks.ico
# (Windows) / .icns (macOS) in place and it is picked up here.
_icon_ext = {"win32": ".ico", "darwin": ".icns"}.get(sys.platform, ".png")
_icon_path = PACKAGING_DIR / "assets" / f"seisbricks{_icon_ext}"
ICON = str(_icon_path) if _icon_path.is_file() else None

gui_exe = EXE(  # noqa: F821
    PYZ(gui.pure),  # noqa: F821
    gui.scripts,
    [],
    exclude_binaries=True,
    name="SeisBricks",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # UPX breaks Qt DLLs and raises AV false positives (R-22)
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON,
    version=_version_resource("SeisBricks.exe", "SeisBricks"),
)

worker_exe = EXE(  # noqa: F821
    PYZ(worker.pure),  # noqa: F821
    worker.scripts,
    [],
    exclude_binaries=True,
    name="seisbricks-worker",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON,
    version=_version_resource("seisbricks-worker.exe", "SeisBricks heavy worker"),
)

coll = COLLECT(  # noqa: F821
    gui_exe,
    gui.binaries,
    gui.datas,
    worker_exe,
    worker.binaries,
    worker.datas,
    strip=False,
    upx=False,
    name="SeisBricks",
)

if sys.platform == "darwin":
    app = BUNDLE(  # noqa: F821
        coll,
        name="SeisBricks.app",
        icon=ICON,
        # Reverse-DNS id is frozen at 1.0 and needs the distribution domain (N-5).
        bundle_identifier=os.environ.get("SEISBRICKS_BUNDLE_ID"),
        version=VERSION,
        info_plist={
            "CFBundleName": "SeisBricks",
            "CFBundleDisplayName": "SeisBricks",
            "CFBundleShortVersionString": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "13.0",
        },
    )
