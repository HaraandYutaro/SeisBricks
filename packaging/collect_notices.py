"""Third-party notices, SBOM and the GPL-only gate for a SeisBricks artifact.

WP-14a / T-38 / DoD-10 (distribution_audit/03, 04). Run with the *build*
interpreter (its installed distributions are what got bundled)::

    python packaging/collect_notices.py \
        --modules build/pyinstaller/bundled_modules.json \
        --out dist/pyinstaller/SeisBricks --sbom dist/sbom.cdx.json --check

* ``--modules``: top-level import names in the bundle (written by the
  PyInstaller spec). Without it every installed distribution except the
  build tooling is treated as bundled (over-inclusion is the safe side for
  notices, but the GPL gate may then flag a dev-only package).
* Writes ``THIRD_PARTY_NOTICES.txt`` (+ ``licenses/``) into ``--out``.
* ``--check`` exits 1 when a bundled distribution is GPL-only (no non-GPL
  alternative in its license expression), e.g. PyQt6 (R-03).
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import re
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

BUILD_ONLY = {
    "pyinstaller", "pyinstaller-hooks-contrib", "altgraph", "pefile", "macholib",
    "pywin32-ctypes", "nuitka", "ordered-set", "zstandard", "patchelf", "pip",
    "setuptools", "wheel", "pytest", "pytest-qt", "hypothesis", "pluggy", "iniconfig",
    "sortedcontainers", "attrs", "exceptiongroup", "cyclonedx-bom",
}

LICENSE_FILE = re.compile(r"(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", re.IGNORECASE)
GPL_FAMILY = re.compile(r"^(A?GPL)(-|v|\b)", re.IGNORECASE)

QT_NOTICE = """\
Qt / Qt for Python (PySide6, shiboken6)
---------------------------------------
This application uses the Qt libraries and Qt for Python under the terms of
the GNU Lesser General Public License version 3 (LGPL-3.0-only); the full
texts of the LGPL-3.0 and the GPL-3.0 it refers to are in licenses/.

* Qt is dynamically linked. The Qt shared libraries are separate files in
  this application's folder and can be replaced by the user with a modified,
  interface-compatible build of the same Qt version.
* Source code of Qt and Qt for Python is available from The Qt Company:
  https://download.qt.io/official_releases/ and
  https://code.qt.io/cgit/pyside/pyside-setup.git/ (tag v{version}).
* Qt is a trademark of The Qt Company Ltd.
"""

CET_NOTICE = """\
pyqtgraph CET colour maps
-------------------------
The CET colour map data shipped with pyqtgraph is by Peter Kovesi,
"Good Colour Maps: How to Design Them", arXiv:1509.03700, licensed under
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
"""


# -- distribution discovery ----------------------------------------------------
def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def bundled_distributions(top_level: list[str] | None) -> list[md.Distribution]:
    installed = {_canonical(d.metadata["Name"]): d for d in md.distributions()}
    if top_level is None:
        chosen = set(installed) - BUILD_ONLY
    else:
        providers = md.packages_distributions()
        chosen = set()
        for name in top_level:
            for dist_name in providers.get(name, []):
                chosen.add(_canonical(dist_name))
        chosen -= BUILD_ONLY
    return [installed[name] for name in sorted(chosen) if name in installed]


# -- license metadata -----------------------------------------------------------
def license_summary(dist: md.Distribution) -> dict[str, Any]:
    meta = dist.metadata
    expression = (meta.get("License-Expression") or "").strip()
    raw = (meta.get("License") or "").strip()
    classifiers = [
        c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")
    ]
    # A long "License" field is the full text, not an identifier.
    short_raw = raw if raw and "\n" not in raw and len(raw) <= 80 else ""
    return {"expression": expression, "license": short_raw, "classifiers": classifiers}


def is_gpl_only(summary: dict[str, Any]) -> bool:
    """True if every alternative is GPL/AGPL (LGPL does not count as GPL-only)."""
    expression = summary["expression"] or summary["license"]
    if expression:
        alternatives = [alt.strip(" ()") for alt in re.split(r"\s+OR\s+", expression)]
        return all(GPL_FAMILY.match(alt) for alt in alternatives)
    classifiers = summary["classifiers"]
    return bool(classifiers) and all(
        "General Public License" in c and "Lesser" not in c and "Library" not in c for c in classifiers
    )


def license_files(dist: md.Distribution) -> list[tuple[str, str]]:
    found = []
    for entry in dist.files or []:
        if ".dist-info" not in str(entry) or not LICENSE_FILE.search(entry.name):
            continue
        try:
            data = Path(entry.locate()).read_bytes()
        except OSError:
            continue
        found.append((str(entry), data.decode("utf-8", errors="replace")))
    return found


def python_license() -> str | None:
    base = Path(sys.base_prefix)
    for candidate in (base / "LICENSE.txt", base / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "LICENSE.txt"):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace")
    return None


# -- outputs ---------------------------------------------------------------------
def write_notices(dists: list[md.Distribution], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    licenses_dir = out_dir / "licenses"
    licenses_dir.mkdir(exist_ok=True)
    for name in ("LGPL-3.0.txt", "GPL-3.0.txt"):
        shutil.copyfile(HERE / "licenses" / name, licenses_dir / name)

    pyside = next((d for d in dists if _canonical(d.metadata["Name"]).startswith("pyside6")), None)
    parts = [
        "SeisBricks - third-party software notices",
        "==========================================",
        "",
        "This file lists the third-party components bundled with this build and",
        "reproduces their license texts. Generated by packaging/collect_notices.py.",
        "",
        QT_NOTICE.format(version=pyside.version if pyside else "<version>"),
        CET_NOTICE,
    ]
    py_text = python_license()
    parts += [
        f"Python {sys.version.split()[0]} (Python Software Foundation License)",
        "-" * 60,
        py_text.strip() if py_text else "(license text not found in the build interpreter)",
        "",
    ]
    for dist in dists:
        summary = license_summary(dist)
        label = summary["expression"] or summary["license"] or ", ".join(summary["classifiers"]) or "see text"
        parts += [f"{dist.metadata['Name']} {dist.version} ({label})", "-" * 60]
        texts = license_files(dist)
        parts += [f"[{name}]\n{text.strip()}\n" for name, text in texts] or ["(no license file in the distribution metadata)", ""]
    path = out_dir / "THIRD_PARTY_NOTICES.txt"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def write_sbom(dists: list[md.Distribution], path: Path, build_info: dict[str, Any]) -> Path:
    """Minimal CycloneDX 1.5 JSON (components with purl and license)."""
    components = []
    for dist in dists:
        summary = license_summary(dist)
        name = dist.metadata["Name"]
        component: dict[str, Any] = {
            "type": "library",
            "name": name,
            "version": dist.version,
            "purl": f"pkg:pypi/{_canonical(name)}@{dist.version}",
        }
        if summary["expression"]:
            component["licenses"] = [{"expression": summary["expression"]}]
        elif summary["license"] or summary["classifiers"]:
            component["licenses"] = [{"license": {"name": summary["license"] or summary["classifiers"][0]}}]
        components.append(component)
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "version": 1,
        "metadata": {
            "timestamp": build_info.get("built_at"),
            "component": {
                "type": "application",
                "name": "SeisBricks",
                "version": build_info.get("version"),
                "properties": [{"name": "git:commit", "value": str(build_info.get("commit"))}],
            },
        },
        "components": components,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--modules", type=Path, help="bundled_modules.json from the build")
    parser.add_argument("--out", type=Path, required=True, help="artifact directory to write notices into")
    parser.add_argument("--sbom", type=Path, help="write a CycloneDX SBOM here")
    parser.add_argument("--build-info", type=Path, help="seisbricks_build_info.json")
    parser.add_argument("--check", action="store_true", help="fail on GPL-only bundled distributions")
    args = parser.parse_args(argv)

    top_level = json.loads(args.modules.read_text(encoding="utf-8"))["top_level"] if args.modules else None
    dists = bundled_distributions(top_level)
    notices = write_notices(dists, args.out)
    print(f"notices: {notices} ({len(dists)} distributions)")

    build_info = json.loads(args.build_info.read_text(encoding="utf-8")) if args.build_info else {}
    if args.sbom:
        print(f"sbom: {write_sbom(dists, args.sbom, build_info)}")

    offenders = [f"{d.metadata['Name']} {d.version}" for d in dists if is_gpl_only(license_summary(d))]
    if offenders:
        print("GPL-only distributions in the bundle: " + ", ".join(offenders), file=sys.stderr)
    if not (REPO_ROOT / "LICENSE").is_file():
        print("warning: no LICENSE file (Q-L1/Q-R2) - this build is for internal evaluation only", file=sys.stderr)
    return 1 if (args.check and offenders) else 0


if __name__ == "__main__":
    raise SystemExit(main())
