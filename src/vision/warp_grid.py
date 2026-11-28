"""ROI-bounded 1/4-resolution displacement grid for fused Beauty + Funny AR warps."""
from __future__ import annotations

import cv2
import numpy as np


class WarpField:
    """Accumulates multiple smooth spatial warps on a 1/4-res grid and executes a single tight-ROI cv2.remap."""

    SCALE = 4

    def __init__(self) -> None:
        self._hw: tuple[int, int] = (0, 0)
        self._gx_1d: np.ndarray = np.empty(0, dtype=np.float32)
        self._gy_1d: np.ndarray = np.empty(0, dtype=np.float32)
        self._base_x: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._base_y: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._dx: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._dy: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._min_gx = 0
        self._min_gy = 0
        self._max_gx = 0
        self._max_gy = 0
        self.has_ops = False

    def begin(self, height: int, width: int) -> None:
        s = self.SCALE
        gh = max(2, (height + s - 1) // s)
        gw = max(2, (width + s - 1) // s)
        if (height, width) != self._hw:
            self._hw = (height, width)
            self._gx_1d = np.arange(gw, dtype=np.float32) * s + (s * 0.5 - 0.5)
            self._gy_1d = np.arange(gh, dtype=np.float32) * s + (s * 0.5 - 0.5)
            self._base_x, self._base_y = np.meshgrid(
                np.arange(width, dtype=np.float32),
                np.arange(height, dtype=np.float32),
            )
            self._dx = np.zeros((gh, gw), dtype=np.float32)
            self._dy = np.zeros((gh, gw), dtype=np.float32)
        else:
            self._dx.fill(0.0)
            self._dy.fill(0.0)

        self._min_gx = gw
        self._min_gy = gh
        self._max_gx = 0
        self._max_gy = 0
        self.has_ops = False

    def _mark_bounds(self, x0: int, y0: int, x1: int, y1: int) -> None:
        if x1 <= x0 or y1 <= y0:
            return
        self._min_gx = min(self._min_gx, x0)
        self._min_gy = min(self._min_gy, y0)
        self._max_gx = max(self._max_gx, x1)
        self._max_gy = max(self._max_gy, y1)
        self.has_ops = True

    def add_radial_scale(self, cx: float, cy: float, radius: float, strength: float) -> None:
        """strength > 0 magnifies outward (Big Eyes / Big Head); strength < 0 pinches inward."""
        if abs(strength) < 1e-3 or radius < 4.0:
            return
        s = self.SCALE
        gh, gw = self._dx.shape
        x0 = max(0, int((cx - radius) // s))
        x1 = min(gw, int((cx + radius) // s) + 2)
        y0 = max(0, int((cy - radius) // s))
        y1 = min(gh, int((cy + radius) // s) + 2)
        if x1 <= x0 or y1 <= y0:
            return

        rx = self._gx_1d[None, x0:x1] - float(cx)
        ry = self._gy_1d[y0:y1, None] - float(cy)
        r2 = rx * rx + ry * ry
        inv_r2 = 1.0 / (radius * radius)
        t = np.clip(1.0 - r2 * inv_r2, 0.0, 1.0)
        fac = -float(strength) * (t * t)
        self._dx[y0:y1, x0:x1] += rx * fac
        self._dy[y0:y1, x0:x1] += ry * fac
        self._mark_bounds(x0, y0, x1, y1)

    def add_local_translate(
        self, sx: float, sy: float, tx: float, ty: float, radius: float, strength: float
    ) -> None:
        """Smooth C1 quartic local liquify warp pushing (sx, sy) toward (tx, ty)."""
        if abs(strength) < 1e-3 or radius < 4.0:
            return
        vx = (float(tx) - float(sx)) * float(strength)
        vy = (float(ty) - float(sy)) * float(strength)
        if abs(vx) < 0.05 and abs(vy) < 0.05:
            return

        s = self.SCALE
        gh, gw = self._dx.shape
        x0 = max(0, int((sx - radius) // s))
        x1 = min(gw, int((sx + radius) // s) + 2)
        y0 = max(0, int((sy - radius) // s))
        y1 = min(gh, int((sy + radius) // s) + 2)
        if x1 <= x0 or y1 <= y0:
            return

        rx = self._gx_1d[None, x0:x1] - float(sx)
        ry = self._gy_1d[y0:y1, None] - float(sy)
        r2 = rx * rx + ry * ry
        t = np.clip(1.0 - r2 / (radius * radius), 0.0, 1.0)
        u2 = t * t
        self._dx[y0:y1, x0:x1] -= vx * u2
        self._dy[y0:y1, x0:x1] -= vy * u2
        self._mark_bounds(x0, y0, x1, y1)

    def add_swirl(self, cx: float, cy: float, radius: float, angle_rad: float) -> None:
        """Smooth vortex twist around (cx, cy)."""
        if abs(angle_rad) < 1e-3 or radius < 6.0:
            return
        s = self.SCALE
        gh, gw = self._dx.shape
        x0 = max(0, int((cx - radius) // s))
        x1 = min(gw, int((cx + radius) // s) + 2)
        y0 = max(0, int((cy - radius) // s))
        y1 = min(gh, int((cy + radius) // s) + 2)
        if x1 <= x0 or y1 <= y0:
            return

        rx = self._gx_1d[None, x0:x1] - float(cx)
        ry = self._gy_1d[y0:y1, None] - float(cy)
        r = np.sqrt(rx * rx + ry * ry)
        t = np.clip(1.0 - r / radius, 0.0, 1.0)
        theta = float(angle_rad) * (t * t)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        # Inverse rotation for remap sampling
        nx = rx * cos_t + ry * sin_t
        ny = -rx * sin_t + ry * cos_t
        self._dx[y0:y1, x0:x1] += nx - rx
        self._dy[y0:y1, x0:x1] += ny - ry
        self._mark_bounds(x0, y0, x1, y1)

    def apply(self, frame: np.ndarray, inplace: bool = False) -> np.ndarray:
        """Execute a single cache-friendly ROI-bounded bilinear cv2.remap over affected pixels only."""
        if not self.has_ops:
            return frame

        h, w = frame.shape[:2]
        s = self.SCALE
        gh, gw = self._dx.shape

        gx0 = max(0, self._min_gx - 1)
        gy0 = max(0, self._min_gy - 1)
        gx1 = min(gw, self._max_gx + 1)
        gy1 = min(gh, self._max_gy + 1)

        bx0 = gx0 * s
        by0 = gy0 * s
        bx1 = min(w, gx1 * s)
        by1 = min(h, gy1 * s)
        rw = bx1 - bx0
        rh = by1 - by0
        if rw < 4 or rh < 4:
            return frame

        dx_sub = self._dx[gy0:gy1, gx0:gx1]
        dy_sub = self._dy[gy0:gy1, gx0:gx1]
        max_shift = int(max(float(np.abs(dx_sub).max()), float(np.abs(dy_sub).max()))) + 3

        sx0 = max(0, bx0 - max_shift)
        sy0 = max(0, by0 - max_shift)
        sx1 = min(w, bx1 + max_shift)
        sy1 = min(h, by1 + max_shift)

        dx_roi = cv2.resize(dx_sub, (rw, rh), interpolation=cv2.INTER_LINEAR)
        dy_roi = cv2.resize(dy_sub, (rw, rh), interpolation=cv2.INTER_LINEAR)

        map_x = cv2.add(self._base_x[by0:by1, bx0:bx1] - float(sx0), dx_roi)
        map_y = cv2.add(self._base_y[by0:by1, bx0:bx1] - float(sy0), dy_roi)

        src_patch = frame[sy0:sy1, sx0:sx1]
        warped_patch = cv2.remap(
            src_patch,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out = frame if inplace else frame.copy()
        out[by0:by1, bx0:bx1] = warped_patch
        return out
