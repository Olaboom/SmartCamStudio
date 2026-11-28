"""pyvirtualcam output wrapper with built-in self-healing DirectShow Virtual Camera registration.

Automatically detects missing or broken OBS Virtual Camera DLL paths in Windows Registry
(e.g. when OBS is uninstalled or Steam moves its folder, which causes WeChat/Zoom to fail
with 0x8007007E ERROR_MOD_NOT_FOUND) and registers the bundled 32-bit & 64-bit DirectShow
modules under HKCU\\Software\\Classes without requiring UAC elevation.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

from src.config import DRIVERS_DIR

try:
    import pyvirtualcam
except ImportError:
    pyvirtualcam = None

OBS_VCAM_CLSID = "{A3FCE0F5-3493-419F-958A-ABA1250EC20B}"
DSHOW_VIDCAP_CAT = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}"

# Standard 88-byte DirectShow FilterData pin/NV12 descriptor emitted by obs-virtualcam-module
OBS_FILTER_DATA = bytes.fromhex(
    "0200000000002000010000000000000030706933080000000000000001000000"
    "0000000000000000307479330000000038000000480000007669647300001000"
    "800000aa00389b714e56313200001000800000aa00389b71"
)


def _read_hkcr_dll(subkey_prefix: str) -> str:
    if sys.platform != "win32":
        return ""
    import winreg
    view = winreg.KEY_WOW64_32KEY if subkey_prefix else winreg.KEY_WOW64_64KEY
    key_path = f"CLSID\\{OBS_VCAM_CLSID}\\InprocServer32"
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, key_path, 0, winreg.KEY_READ | view) as k:
            val, _ = winreg.QueryValueEx(k, "")
            return str(val or "")
    except OSError:
        return ""


def _registration_matches(dll_file: Path, view: int) -> bool:
    """Check COM activation and camera enumeration entries in the same registry view."""
    import winreg

    if not dll_file.is_file():
        return False
    try:
        clsid_key = f"CLSID\\{OBS_VCAM_CLSID}\\InprocServer32"
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, clsid_key, 0, winreg.KEY_READ | view) as key:
            registered, _ = winreg.QueryValueEx(key, "")
            threading_model, _ = winreg.QueryValueEx(key, "ThreadingModel")
        inst_key = f"CLSID\\{DSHOW_VIDCAP_CAT}\\Instance\\{OBS_VCAM_CLSID}"
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, inst_key, 0, winreg.KEY_READ | view) as key:
            clsid, _ = winreg.QueryValueEx(key, "CLSID")
            name, _ = winreg.QueryValueEx(key, "FriendlyName")
            filter_data, _ = winreg.QueryValueEx(key, "FilterData")
        return (
            Path(registered) == dll_file
            and threading_model == "Both"
            and clsid == OBS_VCAM_CLSID
            and name == "OBS Virtual Camera"
            and filter_data == OBS_FILTER_DATA
        )
    except (OSError, TypeError, ValueError):
        return False


def ensure_virtualcam_driver_registered() -> bool:
    """Repair both COM and device-enumeration registrations without requiring elevation."""
    if sys.platform != "win32":
        return True

    import winreg

    dll64 = DRIVERS_DIR / "obs-virtualcam-module64.dll"
    dll32 = DRIVERS_DIR / "obs-virtualcam-module32.dll"

    cur64 = _read_hkcr_dll("")
    cur32 = _read_hkcr_dll("WOW6432Node\\")
    ok64 = bool(cur64 and _registration_matches(Path(cur64), winreg.KEY_WOW64_64KEY))
    ok32 = bool(cur32 and _registration_matches(Path(cur32), winreg.KEY_WOW64_32KEY))
    if getattr(sys, "frozen", False) and dll64.exists():
        # Installed standalone build always binds to its own permanent _internal/drivers DLLs
        if ok64 and ok32 and Path(cur64) == dll64 and (
            not dll32.exists() or Path(cur32) == dll32
        ):
            return True
    elif ok64 and ok32:
        return True

    if not dll64.exists():
        return ok64 and ok32

    targets = [(winreg.KEY_WOW64_64KEY, dll64)]
    if dll32.exists():
        targets.append((winreg.KEY_WOW64_32KEY, dll32))

    try:
        for view, dll_file in targets:
            access = winreg.KEY_WRITE | view
            clsid_key = f"Software\\Classes\\CLSID\\{OBS_VCAM_CLSID}"
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, clsid_key, 0, access) as k:
                winreg.SetValueEx(k, "", 0, winreg.REG_SZ, "OBS Virtual Camera")
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, f"{clsid_key}\\InprocServer32", 0, access) as k:
                winreg.SetValueEx(k, "", 0, winreg.REG_SZ, str(dll_file))
                winreg.SetValueEx(k, "ThreadingModel", 0, winreg.REG_SZ, "Both")

            inst_key = f"Software\\Classes\\CLSID\\{DSHOW_VIDCAP_CAT}\\Instance\\{OBS_VCAM_CLSID}"
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, inst_key, 0, access) as k:
                winreg.SetValueEx(k, "FriendlyName", 0, winreg.REG_SZ, "OBS Virtual Camera")
                winreg.SetValueEx(k, "CLSID", 0, winreg.REG_SZ, OBS_VCAM_CLSID)
                winreg.SetValueEx(k, "FilterData", 0, winreg.REG_BINARY, OBS_FILTER_DATA)
        return all(_registration_matches(dll_file, view) for view, dll_file in targets) and (
            dll32.exists() or ok32
        )
    except OSError as exc:
        print(f"[VirtualCam] Self-heal registry failed: {exc}")
        return False


class VirtualCamOutput:
    """Manages virtual camera lifecycle, automatic DirectShow DLL healing, and frame streaming."""

    def __init__(self) -> None:
        self._cam: "pyvirtualcam.Camera | None" = None
        self.status_text: str = "虚拟摄像头：未启用"
        self.active: bool = False
        self._shape: tuple[int, int] = (0, 0)
        self._fps: int = 0

    def ensure_open(self, width: int, height: int, fps: int = 30) -> bool:
        if pyvirtualcam is None:
            self.status_text = "虚拟摄像头不可用：未安装 pyvirtualcam"
            self.active = False
            return False

        if self._cam is not None and self._shape == (width, height) and self._fps == fps:
            return True

        self.close()
        if not ensure_virtualcam_driver_registered():
            self.status_text = "虚拟摄像头未就绪：驱动注册失败，请检查安装目录中的 drivers 文件"
            return False

        last_err = ""
        for backend in ("obs", None):
            try:
                kwargs = dict(
                    width=width,
                    height=height,
                    fps=fps,
                    fmt=pyvirtualcam.PixelFormat.BGR,
                )
                if backend is not None:
                    kwargs["backend"] = backend
                self._cam = pyvirtualcam.Camera(**kwargs)
                self._shape = (width, height)
                self._fps = fps
                self.active = True
                self.status_text = f"虚拟摄像头运行中：{self._cam.device} ({width}x{height})"
                return True
            except Exception as exc:
                last_err = str(exc)

        self.active = False
        self.status_text = f"虚拟摄像头未就绪（请确认 OBS Virtual Camera 未被占用）：{last_err[:60]}"
        return False

    def send(self, frame_bgr: np.ndarray, fps: int = 30) -> None:
        h, w = frame_bgr.shape[:2]
        if not self.ensure_open(w, h, fps=fps):
            return
        try:
            if not frame_bgr.flags["C_CONTIGUOUS"]:
                frame_bgr = np.ascontiguousarray(frame_bgr)
            self._cam.send(frame_bgr)
        except Exception as exc:
            self.close()
            self.status_text = f"虚拟摄像头推送中断：{exc}"

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
        self.active = False
        self._shape = (0, 0)
        self._fps = 0
        if "不可用" not in self.status_text and "未就绪" not in self.status_text:
            self.status_text = "虚拟摄像头：已暂停"
