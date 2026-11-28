"""UVC camera control via DirectShow IAMCameraControl (Windows only).

Purpose: keep the sensor at its full frame rate in dim rooms.

Many laptop webcams default to "auto-exposure priority" = ON, which lets the
firmware stretch exposure time and silently halve the frame rate (30 -> 15 FPS)
when the room is not brightly lit. Turning that flag OFF keeps auto-exposure
but caps exposure time to one frame interval, so the camera stays at 30 FPS.
If the driver does not expose that flag, we fall back to a manual exposure that
fits within one frame (1/32 s) - the software low-light boost then lifts it.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import HRESULT, POINTER, byref, c_long, c_void_p
from dataclasses import dataclass

if sys.platform == "win32":
    import comtypes
    import comtypes.client
    from comtypes import COMMETHOD, GUID, IUnknown
    from comtypes.persist import IPropertyBag
else:  # pragma: no cover
    comtypes = None

# KSPROPERTY_CAMERACONTROL ids (ksmedia.h)
CAMCTRL_EXPOSURE = 4
CAMCTRL_AUTO_EXPOSURE_PRIORITY = 19
FLAG_AUTO = 0x1
FLAG_MANUAL = 0x2

CLSID_SystemDeviceEnum = "{62BE5D10-60EB-11d0-BD3B-00A0C911CE86}"
CLSID_VideoInputDeviceCategory = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}"


if comtypes is not None:

    class IEnumMoniker(IUnknown):
        _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")

    class IMoniker(IUnknown):
        _iid_ = GUID("{0000000f-0000-0000-C000-000000000046}")

    IEnumMoniker._methods_ = [
        COMMETHOD([], HRESULT, "Next",
                  (["in"], ctypes.c_ulong, "celt"),
                  (["out"], POINTER(POINTER(IMoniker)), "rgelt"),
                  (["out"], POINTER(ctypes.c_ulong), "pceltFetched")),
        COMMETHOD([], HRESULT, "Skip", (["in"], ctypes.c_ulong, "celt")),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "Clone", (["out"], POINTER(POINTER(IEnumMoniker)), "ppenum")),
    ]

    IMoniker._methods_ = [
        # IPersist / IPersistStream (4 + 1) slots we never call
        COMMETHOD([], HRESULT, "GetClassID", (["out"], POINTER(GUID), "pClassID")),
        COMMETHOD([], HRESULT, "IsDirty"),
        COMMETHOD([], HRESULT, "Load", (["in"], c_void_p, "pStm")),
        COMMETHOD([], HRESULT, "Save", (["in"], c_void_p, "pStm"), (["in"], ctypes.c_int, "fClearDirty")),
        COMMETHOD([], HRESULT, "GetSizeMax", (["out"], POINTER(ctypes.c_ulonglong), "pcbSize")),
        COMMETHOD([], HRESULT, "BindToObject",
                  (["in"], c_void_p, "pbc"),
                  (["in"], c_void_p, "pmkToLeft"),
                  (["in"], POINTER(GUID), "riidResult"),
                  (["out"], POINTER(c_void_p), "ppvResult")),
        COMMETHOD([], HRESULT, "BindToStorage",
                  (["in"], c_void_p, "pbc"),
                  (["in"], c_void_p, "pmkToLeft"),
                  (["in"], POINTER(GUID), "riid"),
                  (["out"], POINTER(c_void_p), "ppvObj")),
    ]

    class ICreateDevEnum(IUnknown):
        _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        _methods_ = [
            COMMETHOD([], HRESULT, "CreateClassEnumerator",
                      (["in"], POINTER(GUID), "clsidDeviceClass"),
                      (["out"], POINTER(POINTER(IEnumMoniker)), "ppEnumMoniker"),
                      (["in"], ctypes.c_ulong, "dwFlags")),
        ]

    class IBaseFilter(IUnknown):
        _iid_ = GUID("{56A86895-0AD4-11CE-B03A-0020AF0BA770}")

    class IAMCameraControl(IUnknown):
        _iid_ = GUID("{C6E13370-30AC-11d0-A18C-00A0C9118956}")
        _methods_ = [
            COMMETHOD([], HRESULT, "GetRange",
                      (["in"], c_long, "Property"),
                      (["out"], POINTER(c_long), "pMin"),
                      (["out"], POINTER(c_long), "pMax"),
                      (["out"], POINTER(c_long), "pSteppingDelta"),
                      (["out"], POINTER(c_long), "pDefault"),
                      (["out"], POINTER(c_long), "pCapsFlags")),
            COMMETHOD([], HRESULT, "Set",
                      (["in"], c_long, "Property"),
                      (["in"], c_long, "lValue"),
                      (["in"], c_long, "Flags")),
            COMMETHOD([], HRESULT, "Get",
                      (["in"], c_long, "Property"),
                      (["out"], POINTER(c_long), "lValue"),
                      (["out"], POINTER(c_long), "Flags")),
        ]


@dataclass
class FrameRateFixResult:
    device: str
    applied: bool
    method: str   # "priority_off" | "manual_exposure" | "unsupported" | "error"
    detail: str = ""


def _iter_video_devices():
    """Yield (friendly_name, IAMCameraControl | None) for each DirectShow video input."""
    dev_enum = comtypes.client.CreateObject(GUID(CLSID_SystemDeviceEnum), interface=ICreateDevEnum)
    cat = GUID(CLSID_VideoInputDeviceCategory)
    try:
        enum_mon = dev_enum.CreateClassEnumerator(byref(cat), 0)
    except Exception:
        return
    if not enum_mon:
        return
    while True:
        try:
            moniker, fetched = enum_mon.Next(1)
        except Exception:
            break
        if not fetched or not moniker:
            break
        name = ""
        try:
            pb_ptr = moniker.BindToStorage(None, None, byref(IPropertyBag._iid_))
            bag = ctypes.cast(pb_ptr, POINTER(IPropertyBag))
            name = str(bag.Read("FriendlyName", pErrorLog=None))
        except Exception:
            pass
        ctrl = None
        try:
            flt_ptr = moniker.BindToObject(None, None, byref(IBaseFilter._iid_))
            flt = ctypes.cast(flt_ptr, POINTER(IBaseFilter))
            ctrl = flt.QueryInterface(IAMCameraControl)
        except Exception:
            ctrl = None
        yield name, ctrl


def keep_full_frame_rate(
    device_name: str, target_fps: int = 30, force_manual_shutter: bool = False
) -> FrameRateFixResult:
    """Disable auto-exposure priority (or cap exposure at 1/32s if firmware ignores priority_off)."""
    if comtypes is None:
        return FrameRateFixResult(device_name, False, "unsupported", "not Windows")
    try:
        comtypes.CoInitialize()
    except OSError:
        pass

    try:
        for name, ctrl in _iter_video_devices():
            if not name or (device_name and device_name.lower() not in name.lower()):
                continue
            if ctrl is None:
                return FrameRateFixResult(name, False, "unsupported", "no IAMCameraControl")

            # 1. Preferred: keep auto exposure, but forbid frame-rate reduction.
            if not force_manual_shutter:
                try:
                    ctrl.GetRange(CAMCTRL_AUTO_EXPOSURE_PRIORITY)
                    ctrl.Set(CAMCTRL_AUTO_EXPOSURE_PRIORITY, 0, FLAG_MANUAL)
                    val, _flags = ctrl.Get(CAMCTRL_AUTO_EXPOSURE_PRIORITY)
                    if val == 0:
                        return FrameRateFixResult(name, True, "priority_off")
                except Exception:
                    pass

            # 2. Fallback / Firmware Override: manual exposure that fits inside one 30fps frame (-5 = 1/32s).
            try:
                try:
                    ctrl.Set(CAMCTRL_AUTO_EXPOSURE_PRIORITY, 0, FLAG_MANUAL)
                except Exception:
                    pass
                lo, hi, _step, _dflt, caps = ctrl.GetRange(CAMCTRL_EXPOSURE)
                frame_exp = -5 if target_fps <= 30 else -6
                value = max(lo, min(hi, frame_exp))
                if caps & FLAG_MANUAL:
                    ctrl.Set(CAMCTRL_EXPOSURE, value, FLAG_MANUAL)
                    return FrameRateFixResult(name, True, "manual_exposure", f"exposure={value}")
            except Exception as exc:
                return FrameRateFixResult(name, False, "error", str(exc))
            return FrameRateFixResult(name, False, "unsupported", "driver exposes neither control")
    except Exception as exc:
        return FrameRateFixResult(device_name, False, "error", str(exc))
    return FrameRateFixResult(device_name, False, "unsupported", "device not found in DirectShow")


def restore_auto_exposure(device_name: str) -> bool:
    """Return the camera to driver defaults (auto exposure, priority on)."""
    if comtypes is None:
        return False
    try:
        comtypes.CoInitialize()
    except OSError:
        pass
    try:
        for name, ctrl in _iter_video_devices():
            if ctrl is None or (device_name and device_name.lower() not in name.lower()):
                continue
            try:
                ctrl.Set(CAMCTRL_AUTO_EXPOSURE_PRIORITY, 1, FLAG_MANUAL)
            except Exception:
                pass
            try:
                _lo, _hi, _s, dflt, _c = ctrl.GetRange(CAMCTRL_EXPOSURE)
                ctrl.Set(CAMCTRL_EXPOSURE, dflt, FLAG_AUTO)
            except Exception:
                pass
            return True
    except Exception:
        return False
    return False
