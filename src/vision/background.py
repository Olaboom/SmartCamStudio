"""Background replacement composer: blur, custom image, native-FPS looping video, or solid color."""
from __future__ import annotations

from pathlib import Path
import time
import cv2
import numpy as np
from src.config import AppConfig


def _fit_cover(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize and center-crop an image to fill (target_w, target_h) without distortion."""
    ih, iw = img.shape[:2]
    if iw == target_w and ih == target_h:
        return img
    scale = max(target_w / max(iw, 1), target_h / max(ih, 1))
    nw, nh = max(int(round(iw * scale)), target_w), max(int(round(ih * scale)), target_h)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x0 = (nw - target_w) // 2
    y0 = (nh - target_h) // 2
    return resized[y0 : y0 + target_h, x0 : x0 + target_w].copy()


def _hex_to_bgr(hex_str: str) -> tuple[int, int, int]:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        return (59, 41, 30)
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (59, 41, 30)


class BackgroundComposer:
    """Composes matted foreground over the user-selected background mode in ~1.0ms via OpenCV SIMD."""

    def __init__(self) -> None:
        self._cached_img_key: tuple[str, int, int] | None = None
        self._cached_img: np.ndarray | None = None

        self._cached_color_key: tuple[str, int, int] | None = None
        self._cached_color_bg: np.ndarray | None = None

        self._video_path: str = ""
        self._video_cap: cv2.VideoCapture | None = None
        self._video_frame_dt: float = 1.0 / 30.0
        self._next_video_ts: float = 0.0
        self._last_video_bg: np.ndarray | None = None
        self._last_video_hw: tuple[int, int] = (0, 0)

    def _get_image_bg(self, path_str: str, w: int, h: int, raw_frame: np.ndarray) -> np.ndarray:
        key = (path_str, w, h)
        if key == self._cached_img_key and self._cached_img is not None:
            return self._cached_img

        if path_str and Path(path_str).exists():
            raw = np.fromfile(path_str, dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is not None:
                self._cached_img = _fit_cover(img, w, h)
                self._cached_img_key = key
                return self._cached_img
        return self._make_blurred_bg(raw_frame, 45)

    def _get_video_bg(self, path_str: str, w: int, h: int, raw_frame: np.ndarray) -> np.ndarray:
        if not path_str or not Path(path_str).exists():
            return self._make_blurred_bg(raw_frame, 45)

        now = time.perf_counter()
        if path_str != self._video_path or self._video_cap is None:
            self.release()
            cap = cv2.VideoCapture(path_str)
            self._video_cap = cap
            self._video_path = path_str
            vfps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if not (8.0 <= vfps <= 120.0):
                vfps = 30.0
            self._video_frame_dt = 1.0 / vfps
            self._next_video_ts = 0.0
            self._last_video_bg = None

        if (
            self._last_video_bg is not None
            and self._last_video_hw == (h, w)
            and now < self._next_video_ts
        ):
            return self._last_video_bg

        ok, frm = self._video_cap.read()
        if not ok or frm is None:
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frm = self._video_cap.read()

        if ok and frm is not None:
            self._last_video_bg = _fit_cover(frm, w, h)
            self._last_video_hw = (h, w)
            self._next_video_ts = max(now, self._next_video_ts) + self._video_frame_dt
            if self._next_video_ts > now + 0.25:
                self._next_video_ts = now + self._video_frame_dt

        if self._last_video_bg is not None and self._last_video_hw == (h, w):
            return self._last_video_bg
        return self._make_blurred_bg(raw_frame, 45)

    def _get_color_bg(self, hex_str: str, w: int, h: int) -> np.ndarray:
        key = (hex_str, w, h)
        if key == self._cached_color_key and self._cached_color_bg is not None:
            return self._cached_color_bg
        self._cached_color_bg = np.full((h, w, 3), _hex_to_bgr(hex_str), dtype=np.uint8)
        self._cached_color_key = key
        return self._cached_color_bg

    def _make_blurred_bg(self, frame: np.ndarray, strength: int) -> np.ndarray:
        """Ultra-fast 1/6-scale Gaussian cinema bokeh (~0.35ms at 720p)."""
        h, w = frame.shape[:2]
        sw, sh = max(16, w // 6), max(12, h // 6)
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        k = max(3, (strength // 5) | 1)
        blurred_small = cv2.GaussianBlur(small, (k, k), 0)
        return cv2.resize(blurred_small, (w, h), interpolation=cv2.INTER_LINEAR)

    def compose(
        self,
        raw_frame: np.ndarray,
        fgr_bgr: np.ndarray,
        alpha: np.ndarray,
        cfg: AppConfig,
    ) -> np.ndarray:
        h, w = raw_frame.shape[:2]
        mode = cfg.bg_mode

        if mode != "video" and self._video_cap is not None:
            self.release()

        if mode == "none":
            return raw_frame
        if mode == "blur":
            bg = self._make_blurred_bg(raw_frame, cfg.blur_strength)
        elif mode == "image":
            bg = self._get_image_bg(cfg.bg_image_path, w, h, raw_frame)
        elif mode == "video":
            bg = self._get_video_bg(cfg.bg_video_path, w, h, raw_frame)
        elif mode == "color":
            bg = self._get_color_bg(cfg.bg_color_hex, w, h)
        else:
            return raw_frame

        if alpha.dtype != np.float32:
            alpha = alpha.astype(np.float32)
        inv_alpha = cv2.subtract(1.0, alpha)
        return cv2.blendLinear(fgr_bgr, bg, alpha, inv_alpha)

    def release(self) -> None:
        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None
        self._video_path = ""
        self._last_video_bg = None
