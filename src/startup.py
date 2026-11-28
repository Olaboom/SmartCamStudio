"""Current-user Windows startup entry, independent of media settings."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_NAME = "SmartCamStudio"
STARTUP_FLAG = "--startup"


def _command() -> str:
    exe = Path(sys.executable)
    if getattr(sys, "frozen", False):
        return subprocess.list2cmdline([str(exe), STARTUP_FLAG])
    gui_exe = exe.with_name("pythonw.exe")
    script = Path(__file__).resolve().parents[1] / "main.py"
    return subprocess.list2cmdline([str(gui_exe if gui_exe.is_file() else exe), str(script), STARTUP_FLAG])


def startup_enabled() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            value, _ = winreg.QueryValueEx(key, RUN_NAME)
            return value == _command()
    except FileNotFoundError:
        return False


def set_startup_enabled(enabled: bool) -> None:
    import winreg

    if enabled:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            winreg.SetValueEx(key, RUN_NAME, 0, winreg.REG_SZ, _command())
    else:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
                winreg.DeleteValue(key, RUN_NAME)
        except FileNotFoundError:
            pass
