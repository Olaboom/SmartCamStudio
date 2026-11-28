"""pyvirtualcam output wrapper for OBS Virtual Camera with non-blocking retry backoff."""
from __future__ import annotations

import time
import numpy as np

try:
    import pyvirtualcam
except ImportError:
    pyvirtualcam = None


class VirtualCamOutput:
    """Manages virtual camera lifecycle with 3s retry cooldown to prevent per-frame COM stalls."""

    RETRY_COOLDOWN_SEC = 3.0

    def __init__(self) -> None:
        self._cam: "pyvirtualcam.Camera | None" = None
        self.status_text: str = "虚拟摄像头：未启用"
        self.active: bool = False
        self._shape: tuple[int, int] = (0, 0)
        self._next_retry_ts: float = 0.0

    def ensure_open(self, width: int, height: int, fps: int = 30) -> bool:
        if pyvirtualcam is None:
            self.status_text = "虚拟摄像头不可用：未安装 pyvirtualcam"
            self.active = False
            return False

        if self._cam is not None and self._shape == (width, height):
            return True

        now = time.perf_counter()
        if now < self._next_retry_ts:
            return False

        self.close()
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
                self._next_retry_ts = 0.0
                self.status_text = f"虚拟摄像头运行中：{self._cam.device} ({width}x{height})"
                return True
            except Exception as exc:
                last_err = str(exc)

        self.active = False
        self._next_retry_ts = now + self.RETRY_COOLDOWN_SEC
        clean_err = last_err.splitlines()[0][:55] if last_err else "未知错误"
        self.status_text = f"虚拟摄像头未就绪（请确认 OBS Virtual Camera 未被其他程序占用）：{clean_err}"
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
            self._next_retry_ts = time.perf_counter() + self.RETRY_COOLDOWN_SEC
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
