"""Graphical & Silent Self-Extracting Windows Setup Wizard for SmartCam Studio.

Reads the ZIP payload appended directly to the end of its own .exe binary via
`zipfile.ZipFile(PayloadSource)` so zero payload MBs are unpacked into C: Temp!
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import winreg
import zipfile

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.version import APP_NAME, APP_VERSION
from src.startup import RUN_KEY, RUN_NAME

APP_EXE_NAME = "SmartCamStudio.exe"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\SmartCamStudio"


def _default_install_dir() -> str:
    if Path("D:\\").exists():
        return r"D:\SmartCamStudio"
    local = os.environ.get("LOCALAPPDATA", str(Path.home()))
    return str(Path(local) / "Programs" / "SmartCamStudio")


def _find_payload_zip() -> Path:
    exe_path = Path(sys.executable).resolve()
    if getattr(sys, "frozen", False) and zipfile.is_zipfile(exe_path):
        return exe_path
    sibling = Path(__file__).resolve().parent.parent / "release" / "payload.zip"
    if sibling.exists():
        return sibling
    raise FileNotFoundError("安装包内未找到程序数据包 (payload.zip)。")


def _stop_running_instances() -> None:
    subprocess.run(
        ["taskkill", "/F", "/IM", APP_EXE_NAME],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def _create_shortcut(lnk_path: Path, target_exe: Path, work_dir: Path, icon_path: Path, desc: str) -> None:
    lnk_path.parent.mkdir(parents=True, exist_ok=True)
    ps_cmd = (
        f'$ws = New-Object -ComObject WScript.Shell; '
        f'$s = $ws.CreateShortcut("{lnk_path}"); '
        f'$s.TargetPath = "{target_exe}"; '
        f'$s.WorkingDirectory = "{work_dir}"; '
        f'$s.IconLocation = "{icon_path},0"; '
        f'$s.Description = "{desc}"; '
        f'$s.Save()'
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def _write_uninstaller_and_registry(install_dir: Path, target_exe: Path, icon_path: Path) -> None:
    uninst_bat = install_dir / "Uninstall_SmartCam.bat"
    desk_lnk = Path(os.path.expanduser("~")) / "Desktop" / f"{APP_NAME}.lnk"
    start_dir = Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs" / APP_NAME

    bat_content = f"""@echo off
chcp 65001 >nul
echo 正在关闭并卸载 {APP_NAME}...
taskkill /F /IM "{APP_EXE_NAME}" >nul 2>&1
del /F /Q "{desk_lnk}" >nul 2>&1
rmdir /S /Q "{start_dir}" >nul 2>&1
reg delete "HKCU\\{UNINSTALL_KEY}" /f >nul 2>&1
reg delete "HKCU\\{RUN_KEY}" /v "{RUN_NAME}" /f >nul 2>&1
start "" /b cmd /c "ping 127.0.0.1 -n 2 >nul & rmdir /S /Q \"{install_dir}\""
exit
"""
    uninst_bat.write_text(bat_content, encoding="utf-8")

    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, UNINSTALL_KEY) as key:
            winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, APP_NAME)
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, APP_VERSION)
            winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, "SmartCam Studio")
            winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, str(icon_path if icon_path.exists() else target_exe))
            winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(install_dir))
            winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, f'"{uninst_bat}"')
            winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)
    except Exception:
        pass


def perform_install(
    install_dir: Path,
    make_desktop: bool = True,
    make_startmenu: bool = True,
    register_uninstall: bool = True,
    progress_cb=None,
) -> Path:
    payload = _find_payload_zip()
    _stop_running_instances()

    # Preserve existing user config.json across upgrades
    saved_cfg: bytes | None = None
    cfg_file = install_dir / "config.json"
    if cfg_file.exists():
        try:
            saved_cfg = cfg_file.read_bytes()
        except Exception:
            pass

    install_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(payload, "r") as zf:
        members = zf.infolist()
        total = max(len(members), 1)
        for idx, member in enumerate(members, 1):
            for attempt in range(6):
                try:
                    zf.extract(member, install_dir)
                    break
                except PermissionError:
                    if attempt == 5:
                        raise
                    _stop_running_instances()
                    import time as _t
                    _t.sleep(0.6)
            if progress_cb and (idx % 8 == 0 or idx == total):
                progress_cb(idx, total, member.filename)

    if saved_cfg is not None:
        cfg_file.write_bytes(saved_cfg)

    target_exe = install_dir / APP_EXE_NAME
    icon_candidates = [
        install_dir / "_internal" / "presets" / "app.ico",
        install_dir / "presets" / "app.ico",
        target_exe,
    ]
    icon_path = next((p for p in icon_candidates if p.exists()), target_exe)

    if make_desktop:
        # Resolve Windows real Desktop folder (handles OneDrive / D: redirected desktop)
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
            capture_output=True,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        desk_dir = Path(res.stdout.strip()) if res.stdout.strip() else (Path.home() / "Desktop")
        _create_shortcut(desk_dir / f"{APP_NAME}.lnk", target_exe, install_dir, icon_path, "SmartCam Studio 智能虚拟摄像头")

    if make_startmenu:
        sm_dir = Path(os.environ.get("APPDATA", str(Path.home()))) / r"Microsoft\Windows\Start Menu\Programs" / APP_NAME
        _create_shortcut(sm_dir / f"{APP_NAME}.lnk", target_exe, install_dir, icon_path, "SmartCam Studio 智能虚拟摄像头")

    if register_uninstall:
        _write_uninstaller_and_registry(install_dir, target_exe, icon_path)

    return target_exe


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--silent", action="store_true")
    parser.add_argument("--dir", type=str, default="")
    parser.add_argument("--no-shortcuts", action="store_true")
    parser.add_argument("--launch", action="store_true")
    args, _ = parser.parse_known_args()

    if args.silent:
        try:
            dest = Path(args.dir) if args.dir else Path(_default_install_dir())
            exe = perform_install(
                install_dir=dest,
                make_desktop=not args.no_shortcuts,
                make_startmenu=not args.no_shortcuts,
                register_uninstall=not args.no_shortcuts,
            )
            if args.launch and exe.exists():
                subprocess.Popen([str(exe)], cwd=str(exe.parent))
            return 0
        except Exception as exc:
            try:
                (Path(args.dir or ".") / "install_error.log").write_text(str(exc), encoding="utf-8")
            except Exception:
                pass
            return 1

    from installer_ui import SetupWizardApp

    SetupWizardApp(_default_install_dir(), perform_install).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
