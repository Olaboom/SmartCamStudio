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
    key_path = f"{subkey_prefix}CLSID\\{OBS_VCAM_CLSID}\\InprocServer32"
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, key_path, 0, winreg.KEY_READ) as k:
            val, _ = winreg.QueryValueEx(k, "")
            return str(val or "")
    except OSError:
        return ""


def ensure_virtualcam_driver_registered() -> bool:
    """Verify both 64-bit and 32-bit OBS Virtual Camera DLLs exist; self-heal via HKCU if broken/missing."""
    if sys.platform != "win32":
        return True

    import winreg

    dll64 = DRIVERS_DIR / "obs-virtualcam-module64.dll"
    dll32 = DRIVERS_DIR / "obs-virtualcam-module32.dll"

    cur64 = _read_hkcr_dll("")
    cur32 = _read_hkcr_dll("WOW6432Node\\")
    ok64 = bool(cur64 and Path(cur64).exists())
    ok32 = bool(cur32 and Path(cur32).exists())
    if getattr(sys, "frozen", False) and dll64.exists():
        # Installed standalone build always binds to its own permanent _internal/drivers DLLs
        if cur64 == str(dll64) and (not dll32.exists() or cur32 == str(dll32)):
            return True
    elif ok64 and ok32:
        return True

    if not dll64.exists():
        return ok64

    targets = [(r"Software\Classes", dll64)]
    if dll32.exists():
        targets.append((r"Software\Classes\WOW6432Node", dll32))

    try:
        for base_prefix, dll_file in targets:
            clsid_key = f"{base_prefix}\\CLSID\\{OBS_VCAM_CLSID}"
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, clsid_key) as k:
                winreg.SetValueEx(k, "", 0, winreg.REG_SZ, "OBS Virtual Camera")
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, f"{clsid_key}\\InprocServer32") as k:
                winreg.SetValueEx(k, "", 0, winreg.REG_SZ, str(dll_file))
                winreg.SetValueEx(k, "ThreadingModel", 0, winreg.REG_SZ, "Both")

            inst_key = f"{base_prefix}\\CLSID\\{DSHOW_VIDCAP_CAT}\\Instance\\{OBS_VCAM_CLSID}"
            with winreg.CreateKey(winreg.HKEY_CURRENT_USER, inst_key) as k:
                winreg.SetValueEx(k, "FriendlyName", 0, winreg.REG_SZ, "OBS Virtual Camera")
                winreg.SetValueEx(k, "CLSID", 0, winreg.REG_SZ, OBS_VCAM_CLSID)
                winreg.SetValueEx(k, "FilterData", 0, winreg.REG_BINARY, OBS_FILTER_DATA)
        return True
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

    def ensure_open(self, width: int, height: int, fps: int = 30) -> bool:
        if pyvirtualcam is None:
            self.status_text = "虚拟摄像头不可用：未安装 pyvirtualcam"
            self.active = False
            return False

        if self._cam is not None and self._shape == (width, height):
            return True

        self.close()
        ensure_virtualcam_driver_registered()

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
            self.active = False
            self.status_text = f"虚拟摄像头推送中断：{exc}"
            self.close()

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:
                pass
            self._cam = None
        self.active = False
        self._shape = (0, 0)
        if "不可用" not in self.status_text and "未就绪" not in self.status_text:
            self.status_text = "虚拟摄像头：已暂停"
