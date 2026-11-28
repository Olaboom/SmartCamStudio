"""Native Windows 11 Camera capture via PySide6 QtMultimedia with true zero-GUI-stall NV12 worker decode."""
from __future__ import annotations

import threading
import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import (
    QCamera,
    QCameraDevice,
    QMediaCaptureSession,
    QMediaDevices,
    QVideoFrame,
    QVideoFrameFormat,
    QVideoSink,
)


from src.camera.uvc_control import keep_full_frame_rate, restore_auto_exposure


_VIRTUAL_CAM_KEYWORDS = ("OBS Virtual Camera", "Unity Video Capture", "WebcastMate", "ToDesk Camera")


def list_physical_cameras() -> list[tuple[int, str, QCameraDevice]]:
    """Return physical camera devices via QtMultimedia, excluding virtual loopback cameras."""
    all_devs = QMediaDevices.videoInputs()
    result: list[tuple[int, str, QCameraDevice]] = []
    for idx, dev in enumerate(all_devs):
        name = dev.description()
        if any(k.lower() in name.lower() for k in _VIRTUAL_CAM_KEYWORDS):
            continue
        result.append((idx, name, dev))
    if not result:
        for idx, dev in enumerate(all_devs):
            result.append((idx, dev.description(), dev))
    return result


def _decode_video_frame_to_bgr(vf: QVideoFrame) -> np.ndarray | None:
    """Decode QVideoFrame to contiguous BGR uint8 on the worker thread (~1.2ms direct NV12 vs 26ms GUI toImage)."""
    vfc = QVideoFrame(vf)
    if vfc.map(QVideoFrame.MapMode.ReadOnly):
        try:
            pf = vfc.pixelFormat()
            w, h = vfc.width(), vfc.height()
            if w > 0 and h > 0:
                if pf == QVideoFrameFormat.PixelFormat.Format_NV12 and vfc.planeCount() >= 2:
                    bpl0 = vfc.bytesPerLine(0)
                    bpl1 = vfc.bytesPerLine(1)
                    p0 = np.frombuffer(vfc.bits(0), dtype=np.uint8, count=bpl0 * h).reshape((h, bpl0))[:, :w]
                    p1 = (
                        np.frombuffer(vfc.bits(1), dtype=np.uint8, count=bpl1 * (h // 2))
                        .reshape((h // 2, bpl1))[:, :w]
                        .reshape((h // 2, w // 2, 2))
                    )
                    return cv2.cvtColorTwoPlane(p0, p1, cv2.COLOR_YUV2BGR_NV12)
                if pf in (
                    QVideoFrameFormat.PixelFormat.Format_YUYV,
                    QVideoFrameFormat.PixelFormat.Format_UYVY,
                ) and vfc.planeCount() >= 1:
                    bpl0 = vfc.bytesPerLine(0)
                    raw = (
                        np.frombuffer(vfc.bits(0), dtype=np.uint8, count=bpl0 * h)
                        .reshape((h, bpl0))[:, : w * 2]
                        .reshape((h, w, 2))
                    )
                    code = (
                        cv2.COLOR_YUV2BGR_YUYV
                        if pf == QVideoFrameFormat.PixelFormat.Format_YUYV
                        else cv2.COLOR_YUV2BGR_UYVY
                    )
                    return cv2.cvtColor(raw, code)
                if pf in (
                    QVideoFrameFormat.PixelFormat.Format_BGRA8888,
                    QVideoFrameFormat.PixelFormat.Format_BGRX8888,
                ) and vfc.planeCount() >= 1:
                    bpl0 = vfc.bytesPerLine(0)
                    arr = (
                        np.frombuffer(vfc.bits(0), dtype=np.uint8, count=bpl0 * h)
                        .reshape((h, bpl0))[:, : w * 4]
                        .reshape((h, w, 4))
                    )
                    return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        except Exception:
            pass
        finally:
            vfc.unmap()

    # Universal fallback for RGB32 QImage-backed synthetic frames or compressed camera formats
    qimg = vfc.toImage()
    if qimg.isNull():
        return None
    fmt = qimg.format()
    w, h = qimg.width(), qimg.height()
    if fmt in (
        QImage.Format.Format_RGB32,
        QImage.Format.Format_ARGB32,
        QImage.Format.Format_ARGB32_Premultiplied,
    ):
        bpl = qimg.bytesPerLine()
        arr = np.frombuffer(qimg.constBits(), dtype=np.uint8).reshape((h, bpl))[:, : w * 4].reshape((h, w, 4))
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)

    if fmt != QImage.Format.Format_RGB888:
        qimg = qimg.convertToFormat(QImage.Format.Format_RGB888)
    bpl = qimg.bytesPerLine()
    arr = np.frombuffer(qimg.constBits(), dtype=np.uint8).reshape((h, bpl))[:, : w * 3].reshape((h, w, 3))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


class QtCameraCapture(QObject):
    """Captures live QVideoFrame handles in <0.1ms on Qt thread and decodes NV12->BGR on worker thread."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._latest_vf: QVideoFrame | None = None
        self._latest_bgr: np.ndarray | None = None
        self._converted_seq: int = -1
        self._frame_seq: int = 0

        self._session = QMediaCaptureSession(self)
        self._sink = QVideoSink(self)
        self._sink.videoFrameChanged.connect(self._on_video_frame)
        self._session.setVideoSink(self._sink)
        self._camera: QCamera | None = None
        self._active_dev_id: bytes = b""
        self.device_name: str = "未连接"
        self.sensor_size: tuple[int, int] = (1280, 720)
        self.last_error: str = ""
        self._target_args: tuple[int, int, int] = (0, 1280, 720)
        self.lock_full_fps: bool = True
        self._fps_guard_ticks: int = 0
        self._last_guard_seq: int = 0
        self._last_guard_ts: float = 0.0

        # Auto-recovery timer if camera is temporarily busy or hardware e-shutter (Fn+F10) is toggled
        self._retry_timer = QTimer(self)
        self._retry_timer.setInterval(2500)
        self._retry_timer.timeout.connect(self._on_auto_retry)

        # Hardware FPS watchdog: if UVC firmware still halves FPS to ~15 despite priority_off, cap shutter at -5 (1/32s)
        self._fps_watchdog = QTimer(self)
        self._fps_watchdog.setInterval(2000)
        self._fps_watchdog.timeout.connect(self._check_hardware_fps)

    def _on_auto_retry(self) -> None:
        if self._latest_vf is None and self.last_error:
            idx, tw, th = self._target_args
            self.start_device(idx, tw, th)
        elif self._latest_vf is not None:
            self._retry_timer.stop()

    def start_device(self, device_index: int = 0, target_w: int = 1280, target_h: int = 720) -> bool:
        self._target_args = (device_index, target_w, target_h)
        devs = list_physical_cameras()
        if not devs:
            self.stop(keep_retry=True)
            self.device_name = "未检测到摄像头"
            self.last_error = "系统中未检测到可用物理摄像头"
            return False

        chosen_dev = devs[0][2]
        for idx, _name, dev in devs:
            if idx == device_index:
                chosen_dev = dev
                break

        best_fmt = None
        best_score = -1e9
        for fmt in chosen_dev.videoFormats():
            res = fmt.resolution()
            fw, fh = res.width(), res.height()
            max_fps = fmt.maxFrameRate()
            pf = fmt.pixelFormat()
            res_diff = abs(fw - target_w) + abs(fh - target_h)
            fps_bonus = 2500.0 + min(max_fps, 60.0) * 10.0 if max_fps >= 29.0 else max_fps * 20.0
            pix_bonus = 0.0
            if pf == QVideoFrameFormat.PixelFormat.Format_NV12:
                pix_bonus = 25.0
            elif pf == QVideoFrameFormat.PixelFormat.Format_Jpeg:
                pix_bonus = 15.0
            score = fps_bonus + pix_bonus - res_diff
            if score > best_score:
                best_score = score
                best_fmt = fmt

        # Skip 600ms MediaFoundation hardware teardown if exact same sensor & format is already active!
        if (
            self._camera is not None
            and self._camera.isActive()
            and not self.last_error
            and bytes(chosen_dev.id()) == self._active_dev_id
            and best_fmt is not None
            and self._camera.cameraFormat() == best_fmt
        ):
            return True

        self.stop(keep_retry=True)
        self.device_name = chosen_dev.description()
        self.last_error = ""
        self._active_dev_id = bytes(chosen_dev.id())

        cam = QCamera(chosen_dev, self)
        if best_fmt is not None:
            cam.setCameraFormat(best_fmt)
            r = best_fmt.resolution()
            self.sensor_size = (r.width(), r.height())

        cam.errorOccurred.connect(self._on_cam_error)
        self._session.setCamera(cam)
        self._camera = cam
        cam.start()
        self.apply_fps_lock(self.lock_full_fps)
        QTimer.singleShot(750, lambda: self.apply_fps_lock(self.lock_full_fps))
        self._last_guard_seq = self._frame_seq
        self._last_guard_ts = 0.0
        self._fps_watchdog.start()
        return True

    def apply_fps_lock(self, enabled: bool, force_shutter_cap: bool = False) -> None:
        self.lock_full_fps = bool(enabled)
        if self._camera is None:
            return
        if self.lock_full_fps:
            keep_full_frame_rate(self.device_name, target_fps=30, force_manual_shutter=force_shutter_cap)
        else:
            restore_auto_exposure(self.device_name)

    def _check_hardware_fps(self) -> None:
        import time as _time
        now = _time.perf_counter()
        cur_seq = self._frame_seq
        if self._last_guard_ts > 0.0 and self.lock_full_fps and not self.last_error:
            dt = now - self._last_guard_ts
            df = cur_seq - self._last_guard_seq
            if dt >= 1.5 and 5 <= df:
                hw_fps = df / dt
                # Some laptop UVC firmwares ignore priority_off and still drop to ~15 FPS until shutter <= 1/32s (-5)
                if hw_fps < 21.5:
                    self._fps_guard_ticks += 1
                    if self._fps_guard_ticks >= 1:
                        self.apply_fps_lock(True, force_shutter_cap=True)
                else:
                    self._fps_guard_ticks = 0
        self._last_guard_ts = now
        self._last_guard_seq = cur_seq

    def _on_cam_error(self, _err, err_str: str) -> None:
        if self._camera is None or self.sender() is not self._camera:
            return
        if "MFT" in err_str or "硬件资源" in err_str:
            self.last_error = "摄像头暂未就绪：请确认未被其他软件独占，并检查笔记本侧面电控开关 / Fn+F10 摄像头键（自动重连中...）"
        else:
            self.last_error = err_str
        if not self._retry_timer.isActive():
            self._retry_timer.start()

    def _on_video_frame(self, vf: QVideoFrame) -> None:
        if not vf.isValid():
            return
        # Shallow-copy QVideoFrame handle in <0.08ms on Qt thread (avoids 26ms GUI-stalling vf.toImage()!)
        vf_ref = QVideoFrame(vf)
        if self.last_error:
            self.last_error = ""
        if self._retry_timer.isActive():
            self._retry_timer.stop()
        with self._lock:
            self._latest_vf = vf_ref
            self._frame_seq += 1
        self._frame_event.set()

    def wait_for_frame(self, timeout: float = 0.04) -> bool:
        fired = self._frame_event.wait(timeout)
        if fired:
            self._frame_event.clear()
        return fired

    def read_latest(self) -> tuple[np.ndarray | None, int]:
        with self._lock:
            vf = self._latest_vf
            seq = self._frame_seq
            if vf is None:
                return None, seq
            if seq == self._converted_seq and self._latest_bgr is not None:
                return self._latest_bgr, seq

        bgr = _decode_video_frame_to_bgr(vf)
        if bgr is None:
            return self._latest_bgr, seq

        with self._lock:
            self._latest_bgr = bgr
            self._converted_seq = seq
        return bgr, seq

    def stop(self, keep_retry: bool = False) -> None:
        if not keep_retry:
            self._retry_timer.stop()
            self._fps_watchdog.stop()
        self._frame_event.set()
        if self._camera is not None:
            try:
                self._camera.stop()
            except Exception:
                pass
            self._session.setCamera(None)
            self._camera.deleteLater()
            self._camera = None
            self._active_dev_id = b""
        with self._lock:
            self._latest_vf = None
            self._latest_bgr = None
            self._converted_seq = -1
