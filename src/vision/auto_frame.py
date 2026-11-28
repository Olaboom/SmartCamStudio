"""Cinema-grade Center-Stage Auto-Framing: 1€ Filter + Soft Deadband + Gimbal Pan-Zoom + Sub-Pixel Crop."""
from __future__ import annotations

import math
from pathlib import Path
import time
import cv2
import numpy as np

from src.config import AppConfig
from src.vision.face_mesh import FaceObservation
from src.vision.one_euro import OneEuroFilter


def _soft_deadband_step(cur_anchor: float, raw_val: float, r_inner: float, r_outer: float) -> float:
    """C1-continuous Hermite deadband: 0 gain inside r_inner, smooth ramp to 1.0 at r_outer."""
    diff = raw_val - cur_anchor
    ad = abs(diff)
    if ad <= r_inner:
        return cur_anchor
    if ad >= r_outer:
        return raw_val
    u = (ad - r_inner) / max(r_outer - r_inner, 1e-5)
    gain = u * u * (3.0 - 2.0 * u)
    return cur_anchor + diff * gain


class AutoFramer:
    """Smoothly zooms and pans with sub-pixel precision to keep the user's head naturally framed."""

    DET_W = 320
    DET_H = 180

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.detector: cv2.FaceDetectorYN | None = None
        if model_path.exists():
            self.detector = cv2.FaceDetectorYN.create(
                str(model_path),
                "",
                (self.DET_W, self.DET_H),
                score_threshold=0.60,
                nms_threshold=0.3,
                top_k=5,
            )
        cv_data = getattr(cv2, "data", None)
        haar_path = (cv_data.haarcascades + "haarcascade_frontalface_default.xml") if cv_data else ""
        self._haar = cv2.CascadeClassifier(haar_path) if (haar_path and Path(haar_path).exists()) else None

        self._frame_idx = 0
        self._last_face_time = 0.0
        self._last_step_time: float | None = None
        self._sim_time: float = 0.0
        self.last_face_box: tuple[int, int, int, int] | None = None
        self._last_obs_bbox: tuple[int, int, int, int] | None = None

        # Normalized smooth camera state: cx, cy in [0, 1], zoom >= 1.0
        self._cur_cx = 0.5
        self._cur_cy = 0.5
        self._cur_zoom = 1.0

        self._anchor_cx = 0.5
        self._anchor_cy = 0.5
        self._anchor_zoom = 1.0

        # 1€ Filters for pan (cx, cy) and zoom
        self._pan_filter = OneEuroFilter(min_cutoff=0.95, beta=1.4, d_cutoff=1.0)
        self._zoom_filter = OneEuroFilter(min_cutoff=0.65, beta=0.8, d_cutoff=1.0)

    def reset(self) -> None:
        self._pan_filter.reset()
        self._zoom_filter.reset()
        self._last_step_time = None
        self._last_obs_bbox = None

    def _detect_primary_face(self, frame: np.ndarray) -> FaceObservation | None:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (self.DET_W, self.DET_H), interpolation=cv2.INTER_AREA)

        if self.detector is not None:
            self.detector.setInputSize((self.DET_W, self.DET_H))
            _, faces = self.detector.detect(small)
            if faces is not None and len(faces) > 0:
                sx, sy = w / self.DET_W, h / self.DET_H
                best = None
                best_score = -1.0
                for f in faces:
                    fx, fy, fw, fh = float(f[0]) * sx, float(f[1]) * sy, float(f[2]) * sx, float(f[3]) * sy
                    area = fw * fh
                    center_pen = 1.0 - 0.25 * abs((fx + fw * 0.5) / w - 0.5)
                    if area * center_pen > best_score:
                        best_score = area * center_pen
                        best = f
                if best is not None:
                    fx, fy = float(best[0]) * sx, float(best[1]) * sy
                    fw, fh = float(best[2]) * sx, float(best[3]) * sy
                    kp = best[4:14].reshape(5, 2).astype(np.float32)
                    kp[:, 0] *= sx
                    kp[:, 1] *= sy
                    eye_mid = 0.5 * (kp[0] + kp[1])
                    eye_vec = kp[1] - kp[0]
                    eye_dist = max(float(np.linalg.norm(eye_vec)), 1.0)
                    nose_off = float(np.dot(kp[2] - eye_mid, eye_vec / eye_dist))
                    yaw = float(np.clip(nose_off / (0.36 * eye_dist), -1.0, 1.0))
                    scale = max(fh, eye_dist * 2.4)
                    return FaceObservation(
                        bbox=(int(fx), int(fy), max(1, int(fw)), max(1, int(fh))),
                        keypoints_5=kp,
                        landmarks=None,
                        head_center=(float(0.65 * eye_mid[0] + 0.35 * kp[2, 0]), float(eye_mid[1] + 0.24 * scale)),
                        head_scale=scale,
                        yaw=yaw,
                        roll_deg=0.0,
                        score=float(best[14]) if len(best) > 14 else 0.85,
                    )

        elif self._haar is not None:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            rects = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24))
            if len(rects) > 0:
                sx, sy = w / self.DET_W, h / self.DET_H
                rx, ry, rw, rh = max(rects, key=lambda r: r[2] * r[3])
                bx, by, bw, bh = int(rx * sx), int(ry * sy), max(1, int(rw * sx)), max(1, int(rh * sy))
                return FaceObservation(
                    bbox=(bx, by, bw, bh),
                    keypoints_5=None,
                    landmarks=None,
                    head_center=(bx + bw * 0.5, by + bh * 0.56),
                    head_scale=float(bh),
                    yaw=0.0,
                    roll_deg=0.0,
                    score=0.75,
                )
        return None

    @staticmethod
    def _compute_gimbal_zoom(
        raw_cx: float, raw_cy: float, head_scale: float, h: int, cfg: AppConfig
    ) -> float:
        """Compute zoom coupling portrait scale AND virtual-gimbal pan headroom when off-center."""
        ratio_zoom = (cfg.target_face_ratio * h) / max(head_scale, 1.0)
        off_x = abs(raw_cx - 0.5)
        off_y = abs(raw_cy - 0.5)
        # Ensure off-center subjects at close laptop distances still get smooth pan headroom to recenter
        pan_zoom_x = 1.0 + 1.45 * max(0.0, off_x - 0.045)
        pan_zoom_y = 1.0 + 1.15 * max(0.0, off_y - 0.055)
        return float(np.clip(max(ratio_zoom, pan_zoom_x, pan_zoom_y), 1.0, cfg.max_zoom))

    def _update_camera_trajectory(
        self, w: int, h: int, cfg: AppConfig, obs: FaceObservation | None, now: float
    ) -> None:
        min_frame_dt = 1.0 / max(int(getattr(cfg, "fps", 30)), 30)
        if self._last_step_time is None:
            dt = min_frame_dt
        else:
            dt = float(np.clip(now - self._last_step_time, min_frame_dt, 0.25))
        self._last_step_time = now
        self._sim_time += dt

        s = float(np.clip(cfg.tracking_smoothness, 0.02, 0.50))
        self._pan_filter.configure(min_cutoff=0.42 + s * 4.2, beta=0.85 + s * 6.5, d_cutoff=1.0)
        self._zoom_filter.configure(min_cutoff=0.45 + s * 3.5, beta=0.85 + s * 5.0, d_cutoff=1.0)

        if cfg.auto_frame_enabled:
            if obs is not None:
                self.last_face_box = obs.bbox
                self._last_obs_bbox = obs.bbox
                self._last_face_time = now
                raw_cx = obs.head_center[0] / max(w, 1)
                raw_cy = obs.head_center[1] / max(h, 1)
                if getattr(cfg, "lead_room_enabled", True):
                    raw_cx = float(np.clip(raw_cx + obs.yaw * 0.042, 0.14, 0.86))
                desired_zoom = self._compute_gimbal_zoom(raw_cx, raw_cy, obs.head_scale, h, cfg)

                # Smooth radial C1 deadband eliminates micro-sway without step-jumps
                d_pos = math.hypot(raw_cx - self._anchor_cx, raw_cy - self._anchor_cy)
                if d_pos > 0.006:
                    u = float(np.clip((d_pos - 0.006) / 0.020, 0.0, 1.0))
                    g = u * u * (3.0 - 2.0 * u)
                    self._anchor_cx += (raw_cx - self._anchor_cx) * g
                    self._anchor_cy += (raw_cy - self._anchor_cy) * g

                self._anchor_zoom = _soft_deadband_step(self._anchor_zoom, desired_zoom, 0.032, 0.095)
            elif self.last_face_box is not None and (now - self._last_face_time <= 2.6):
                # If last_face_box came from normal tracking, hold anchor rock-steady during brief hand/cup occlusion!
                # Only recompute from last_face_box if seeded externally by a caller/test.
                if self.last_face_box != self._last_obs_bbox:
                    fx, fy, fw, fh = self.last_face_box
                    raw_cx = (fx + fw * 0.5) / max(w, 1)
                    raw_cy = (fy + fh * 0.56) / max(h, 1)
                    desired_zoom = self._compute_gimbal_zoom(raw_cx, raw_cy, float(fh), h, cfg)
                    self._anchor_cx = _soft_deadband_step(self._anchor_cx, raw_cx, 0.008, 0.024)
                    self._anchor_cy = _soft_deadband_step(self._anchor_cy, raw_cy, 0.008, 0.024)
                    self._anchor_zoom = _soft_deadband_step(self._anchor_zoom, desired_zoom, 0.032, 0.095)
            else:
                self.last_face_box = None
                self._last_obs_bbox = None
                self._anchor_cx, self._anchor_cy, self._anchor_zoom = 0.5, 0.5, 1.0
        else:
            self.last_face_box = None
            self._last_obs_bbox = None
            self._anchor_cx, self._anchor_cy, self._anchor_zoom = 0.5, 0.5, 1.0

        pan_filt = self._pan_filter.filter(
            np.array([self._anchor_cx, self._anchor_cy], dtype=np.float32), self._sim_time
        )
        zoom_filt = float(self._zoom_filter.filter(self._anchor_zoom, self._sim_time))

        # Cinema fluid-head velocity slew cap
        max_pan_step = (0.45 + s * 2.6) * dt
        dx = float(pan_filt[0]) - self._cur_cx
        dy = float(pan_filt[1]) - self._cur_cy
        step_dist = math.hypot(dx, dy)
        if step_dist > max_pan_step and step_dist > 1e-6:
            scale_step = max_pan_step / step_dist
            dx *= scale_step
            dy *= scale_step
        self._cur_cx += dx
        self._cur_cy += dy

        max_zoom_step = (1.15 + s * 4.0) * dt
        dz = float(np.clip(zoom_filt - self._cur_zoom, -max_zoom_step, max_zoom_step))
        self._cur_zoom = max(1.0, self._cur_zoom + dz)

    def _warp_subpixel(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sub-pixel affine crop+scale eliminating integer pixel staircase jitter."""
        h, w = frame.shape[:2]
        z = float(self._cur_zoom)
        if z <= 1.001:
            m_fwd = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            return frame, m_fwd

        crop_w = w / z
        crop_h = h / z
        x0 = float(np.clip(self._cur_cx * w - crop_w * 0.5, 0.0, max(0.0, w - crop_w)))
        y0 = float(np.clip(self._cur_cy * h - crop_h * 0.5, 0.0, max(0.0, h - crop_h)))

        inv_z = 1.0 / z
        m_inv = np.array([[inv_z, 0.0, x0], [0.0, inv_z, y0]], dtype=np.float32)
        m_fwd = np.array([[z, 0.0, -x0 * z], [0.0, z, -y0 * z]], dtype=np.float32)
        framed = cv2.warpAffine(
            frame,
            m_inv,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return framed, m_fwd

    def process_tracked(
        self, frame: np.ndarray, cfg: AppConfig, obs: FaceObservation | None
    ) -> tuple[np.ndarray, FaceObservation | None]:
        """Primary pipeline entry point consuming unified FaceMeshEngine observation."""
        h, w = frame.shape[:2]
        now = time.perf_counter()
        self._update_camera_trajectory(w, h, cfg, obs, now)
        framed, m_fwd = self._warp_subpixel(frame)
        if obs is None:
            return framed, None
        return framed, obs.transform_affine(m_fwd, self._cur_zoom)

    def process(self, frame: np.ndarray, cfg: AppConfig) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        """Standalone entry point (backward compatible with existing tests & direct callers)."""
        h, w = frame.shape[:2]
        now = time.perf_counter()
        obs: FaceObservation | None = None
        if cfg.auto_frame_enabled:
            self._frame_idx += 1
            if self._frame_idx % 2 == 1 or self.last_face_box is None:
                obs = self._detect_primary_face(frame)

        self._update_camera_trajectory(w, h, cfg, obs, now)
        framed, m_fwd = self._warp_subpixel(frame)

        mapped_box = None
        if self.last_face_box is not None:
            fx, fy, fw, fh = self.last_face_box
            z = float(self._cur_zoom)
            tx = fx * float(m_fwd[0, 0]) + float(m_fwd[0, 2])
            ty = fy * float(m_fwd[1, 1]) + float(m_fwd[1, 2])
            mapped_box = (int(round(tx)), int(round(ty)), max(1, int(round(fw * z))), max(1, int(round(fh * z))))
        return framed, mapped_box
