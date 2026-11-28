"""Build a single-file setup executable from a lightweight GUI stub and compressed app ZIP."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.version import APP_VERSION

DIST_APP_DIR = ROOT / "dist" / "SmartCamStudio"
RELEASE_DIR = ROOT / "release"
TMP_DIR = Path(r"D:\Projects\.tmp")


def build_installer() -> Path:
    if not (DIST_APP_DIR / "SmartCamStudio.exe").exists():
        raise FileNotFoundError(f"Packaged app not found at {DIST_APP_DIR}")

    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Compress dist/SmartCamStudio/* into payload.zip (DEFLATED level 6 for fast & compact archive)
    payload_zip = RELEASE_DIR / "payload.zip"
    print(f"[1/3] Compressing {DIST_APP_DIR} -> {payload_zip} ...")
    files = [p for p in DIST_APP_DIR.rglob("*") if p.is_file()]
    with zipfile.ZipFile(payload_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in files:
            rel = f.relative_to(DIST_APP_DIR)
            zf.write(f, arcname=str(rel))
    print(f"      payload.zip size: {payload_zip.stat().st_size / (1024 * 1024):.1f} MB ({len(files)} files)")

    # 2. Build tiny standalone tkinter Setup Wizard stub .exe (excludes heavy ML/Qt packages!)
    print("[2/3] Compiling lightweight graphical Setup Wizard stub ...")
    env = os.environ.copy()
    env["TMP"] = str(TMP_DIR)
    env["TEMP"] = str(TMP_DIR)
    pyinstaller_exe = ROOT / ".venv" / "Scripts" / "pyinstaller.exe"
    icon_file = ROOT / "presets" / "app.ico"

    cmd = [
        str(pyinstaller_exe),
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name", "installer_stub",
        "--icon", str(icon_file),
        "--add-data", f"{icon_file}:.",
        "--paths", str(ROOT),
        "--workpath", str(ROOT / "build" / "stub_work"),
        "--distpath", str(RELEASE_DIR),
        "--specpath", str(ROOT / "build"),
        "--exclude-module", "PySide6",
        "--exclude-module", "cv2",
        "--exclude-module", "numpy",
        "--exclude-module", "onnxruntime",
        "--exclude-module", "pyvirtualcam",
        str(ROOT / "packaging" / "installer_app.py"),
    ]
    subprocess.run(cmd, check=True, env=env)
    stub_exe = RELEASE_DIR / "installer_stub.exe"

    # 3. Concatenate stub_exe + payload_zip into a single versioned installer
    final_setup = RELEASE_DIR / f"SmartCamStudio_Setup_v{APP_VERSION}.exe"
    print(f"[3/3] Assembling single-file installer -> {final_setup} ...")
    with final_setup.open("wb") as out_f:
        with stub_exe.open("rb") as s_f:
            shutil.copyfileobj(s_f, out_f, length=4 * 1024 * 1024)
        with payload_zip.open("rb") as p_f:
            shutil.copyfileobj(p_f, out_f, length=4 * 1024 * 1024)

    # Clean intermediate files
    stub_exe.unlink(missing_ok=True)
    payload_zip.unlink(missing_ok=True)

    assert zipfile.is_zipfile(final_setup), "Appended ZIP verification failed!"
    size_mb = final_setup.stat().st_size / (1024 * 1024)
    print(f"[DONE] Installer ready: {final_setup} ({size_mb:.1f} MB)")
    return final_setup


if __name__ == "__main__":
    build_installer()
