"""Build, check and archive a SeisBricks artifact on the current OS.

Run with the interpreter of the *build* environment (never the dev ``.venv``;
distribution_design_report.md §5.2 K4)::

    python packaging/build.py                    # PyInstaller onedir (primary)
    python packaging/build.py --tool nuitka      # pyside6-deploy / Nuitka (baseline, spike)

Steps: build info -> freeze -> LICENSE + third-party notices + SBOM + GPL-only
gate (T-38) -> packaged smoke test (T-20, T-26..T-30, T-44) -> archive +
SHA256SUMS. Outputs go to ``dist/`` (git-ignored); intermediate files to
``build/``. There is no cross build: run this on each target OS (P3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from build_info import artifact_basename, write_build_info  # noqa: E402

DIST = REPO_ROOT / "dist"
BUILD = REPO_ROOT / "build"
DEFAULT_SMOKE_DATA = REPO_ROOT / "sample_data" / "npz" / "realdata" / "776.npz"
RELEASE_PYTHON = (3, 11)

INTERNAL_ONLY_TEXT = """\
SeisBricks - INTERNAL EVALUATION BUILD

This build was made without a project LICENSE file. It is not cleared for
distribution outside the development team. Third-party notices are in
THIRD_PARTY_NOTICES.txt.
"""


def _run(cmd: list[str], **kwargs) -> None:
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def _payload_dir(artifact: Path) -> Path:
    """Where LICENSE / notices go: next to the executables, or Resources/ in a .app."""
    return artifact / "Contents" / "Resources" if artifact.suffix == ".app" else artifact


def build_pyinstaller(build_info_path: Path) -> tuple[Path, Path | None]:
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        sys.exit("PyInstaller is not installed in this interpreter (use the build environment, see packaging/README.md)")
    workpath = BUILD / "pyinstaller"
    distpath = DIST / "pyinstaller"
    env = dict(os.environ, SEISBRICKS_BUILD_INFO=str(build_info_path))
    _run(
        [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
         "--distpath", distpath, "--workpath", workpath,
         HERE / "pyinstaller" / "seisbricks.spec"],
        cwd=REPO_ROOT, env=env,
    )
    app = distpath / "SeisBricks.app"
    artifact = app if sys.platform == "darwin" and app.is_dir() else distpath / "SeisBricks"
    return artifact, workpath / "bundled_modules.json"


def build_nuitka(build_info_path: Path) -> tuple[Path, Path | None]:
    exe = Path(sys.executable).with_name("pyside6-deploy.exe" if os.name == "nt" else "pyside6-deploy")
    if not exe.is_file():
        sys.exit(f"pyside6-deploy not found next to {sys.executable}")
    try:
        import nuitka  # noqa: F401
    except ImportError:
        sys.exit("Nuitka is not installed in this interpreter; pyside6-deploy would try `pip install` (K3)")
    spec = HERE / "nuitka" / "pysidedeploy.spec"
    original = spec.read_text(encoding="ascii")
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))  # `import src` at compile time (K6)
    try:
        # -f: never block on the interactive venv prompt (CI). CWD must be the
        # spec's directory: input_file / exec_directory are CWD-relative.
        _run([exe, "-c", spec.name, "-f", "--keep-deployment-files"], cwd=spec.parent, env=env)
    finally:
        # pyside6-deploy writes computed values back into the spec (K7):
        # keep that copy for review, restore the tracked file.
        (BUILD / "nuitka").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(spec, BUILD / "nuitka" / "pysidedeploy.resolved.spec")
        spec.write_text(original, encoding="ascii")
    out = DIST / "nuitka"
    candidates = sorted(p for p in out.iterdir() if p.is_dir()) if out.is_dir() else []
    if not candidates:
        sys.exit(f"no standalone output found under {out}")
    return candidates[0], None


def finish(artifact: Path, modules_json: Path | None, build_info_path: Path, basename: str) -> None:
    payload = _payload_dir(artifact)
    license_file = REPO_ROOT / "LICENSE"
    if license_file.is_file():
        shutil.copyfile(license_file, payload / "LICENSE.txt")
    else:
        (payload / "INTERNAL_EVALUATION_ONLY.txt").write_text(INTERNAL_ONLY_TEXT, encoding="utf-8")
    # Apache-2.0 §4(d): a NOTICE shipped with the source must travel with the
    # binaries too (license_review.md §9 Q-A).
    notice_file = REPO_ROOT / "NOTICE"
    if notice_file.is_file():
        shutil.copyfile(notice_file, payload / "NOTICE.txt")
    cmd = [sys.executable, HERE / "collect_notices.py", "--out", payload,
           "--sbom", DIST / f"{basename}.sbom.cdx.json", "--build-info", build_info_path, "--check"]
    if modules_json is not None and modules_json.is_file():
        cmd += ["--modules", modules_json]
    _run(cmd, cwd=REPO_ROOT)


def smoke(artifact: Path, basename: str, data: Path | None, expect: Path | None = None) -> None:
    cmd = [sys.executable, REPO_ROOT / "packaging" / "test" / "run_smoke.py", artifact,
           "--report", DIST / f"{basename}.smoke.json"]
    if data is not None:
        cmd += ["--data", data]
    if expect is not None:
        cmd += ["--expect", expect]
    _run(cmd, cwd=REPO_ROOT)


def archive(artifact: Path, basename: str) -> Path:
    if sys.platform == "win32":
        target = DIST / f"{basename}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(artifact.rglob("*")):
                zf.write(path, Path(basename) / path.relative_to(artifact))
    elif sys.platform == "darwin":
        target = DIST / f"{basename}.zip"
        # ditto keeps symlinks and extended attributes (needed for signed bundles).
        _run(["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", artifact, target])
    else:
        target = DIST / f"{basename}.tar.gz"
        with tarfile.open(target, "w:gz") as tf:
            tf.add(artifact, arcname=basename)
    return target


def write_checksums(files: list[Path]) -> Path:
    sums = DIST / "SHA256SUMS"
    lines = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.name}")
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tool", choices=("pyinstaller", "nuitka"), default="pyinstaller")
    parser.add_argument("--no-smoke", action="store_true")
    parser.add_argument("--no-archive", action="store_true")
    parser.add_argument("--smoke-data", type=Path, default=DEFAULT_SMOKE_DATA if DEFAULT_SMOKE_DATA.is_file() else None,
                        help="npz for the real-data light-op check (default: sample_data/.../776.npz)")
    parser.add_argument("--smoke-expect", type=Path,
                        help="JSON of edition expectations for the smoke (see _smoke.py EXPECT_ENV)")
    args = parser.parse_args(argv)

    if sys.version_info[:2] != RELEASE_PYTHON:
        # uv picks the newest interpreter unless told otherwise (`--python 3.11`).
        print(f"warning: release builds use Python {'.'.join(map(str, RELEASE_PYTHON))} "
              f"(design report §6.1); this is {sys.version.split()[0]}", file=sys.stderr)
    build_info_path = BUILD / args.tool / "seisbricks_build_info.json"
    info = write_build_info(build_info_path, REPO_ROOT)
    basename = artifact_basename(info) + ("" if args.tool == "pyinstaller" else "-nuitka")
    print(json.dumps(info, indent=2), flush=True)
    if info.get("dirty"):
        print("warning: building from a dirty working tree", file=sys.stderr)

    builder = build_pyinstaller if args.tool == "pyinstaller" else build_nuitka
    artifact, modules_json = builder(build_info_path)
    print(f"artifact: {artifact}")
    finish(artifact, modules_json, build_info_path, basename)
    if not args.no_smoke:
        smoke(artifact, basename, args.smoke_data, args.smoke_expect)
    outputs = [DIST / f"{basename}.sbom.cdx.json"]
    if not args.no_archive:
        outputs.insert(0, archive(artifact, basename))
    print(f"checksums: {write_checksums([p for p in outputs if p.is_file()])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
