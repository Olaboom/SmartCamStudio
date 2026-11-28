"""Selects the highest-VRAM discrete GPU adapter for ONNX Runtime DirectML on hybrid Optimus laptops."""
from __future__ import annotations

import ctypes
import onnxruntime as ort


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_ulong), ("HighPart", ctypes.c_long)]


class _DXGIAdapterDesc1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint),
        ("DeviceId", ctypes.c_uint),
        ("SubSysId", ctypes.c_uint),
        ("Revision", ctypes.c_uint),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", ctypes.c_uint),
    ]


def _find_best_dml_device() -> tuple[int, str]:
    """Return (dxgi_adapter_index, gpu_description) for the hardware GPU with maximum dedicated VRAM."""
    best_idx = 0
    best_vram = -1
    best_name = "DirectML GPU"
    try:
        dxgi = ctypes.windll.dxgi
        iid = (ctypes.c_ubyte * 16)(
            0x78, 0xAE, 0x0A, 0x77, 0x6F, 0xF2, 0xBA, 0x4D,
            0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87,
        )
        factory = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)) != 0:
            return 0, best_name
        vtbl = ctypes.cast(ctypes.cast(factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(
            vtbl[12]
        )
        idx = 0
        while idx < 16:
            adapter = ctypes.c_void_p()
            if enum_fn(factory, idx, ctypes.byref(adapter)) != 0:
                break
            avtbl = ctypes.cast(
                ctypes.cast(adapter, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p)
            )
            get_desc = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGIAdapterDesc1))(avtbl[10])
            desc = _DXGIAdapterDesc1()
            if get_desc(adapter, ctypes.byref(desc)) == 0 and (desc.Flags & 2) == 0:
                vram = int(desc.DedicatedVideoMemory)
                if vram > best_vram:
                    best_vram = vram
                    best_idx = idx
                    best_name = desc.Description.strip()
            rel_a = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(avtbl[2])
            rel_a(adapter)
            idx += 1
        rel_f = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[2])
        rel_f(factory)
    except Exception:
        pass
    return best_idx, best_name


_CACHED_DML_INFO: tuple[int, str] | None = None


def create_gpu_ort_session(model_path_str: str) -> tuple[ort.InferenceSession, str]:
    """Create an InferenceSession pinned to the discrete GPU (CUDA or highest-VRAM DirectML adapter)."""
    global _CACHED_DML_INFO
    avail = ort.get_available_providers()
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    providers: list[str | tuple[str, dict]] = []
    gpu_label = "CPU"
    if "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
        gpu_label = "RTX GPU (CUDA)"
    if "DmlExecutionProvider" in avail:
        if _CACHED_DML_INFO is None:
            _CACHED_DML_INFO = _find_best_dml_device()
        dev_id, dev_desc = _CACHED_DML_INFO
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if dev_id == 0:
            providers.append("DmlExecutionProvider")
        else:
            providers.append(("DmlExecutionProvider", {"device_id": dev_id}))
        short_desc = dev_desc.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
        gpu_label = f"{short_desc} (DirectML)"
    providers.append("CPUExecutionProvider")

    sess = ort.InferenceSession(model_path_str, sess_options=opts, providers=providers)
    active = sess.get_providers()[0]
    if active == "CPUExecutionProvider":
        gpu_label = "CPU"
    return sess, gpu_label
