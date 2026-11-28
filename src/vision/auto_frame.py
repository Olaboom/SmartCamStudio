"""Tripod Settle-and-Lock Auto-Framing Engine.

Instead of continuously chasing every head micro-movement (which makes the webcam
look shaky/floating), this engine behaves like a professional tripod cameraman:
  1. LOCKED: 100% frozen (0.000 px motion) while the user stays within the comfort safe-zone.
  2. SETTLING: When the user moves to a new spot, waits until their head stops moving and
     remains steady for `cfg.settle_delay` seconds (~0.5s) before triggering a reframe.
  3. REFRAMING: Executes a single minimum-jerk S-curve glide to the new framing, then locks solid again.
"""
from __future__ import annotations

import math
from pathlib import Path
import time
import cv2
import numpy as np

from src.config import AppConfig
from src.vision.face_mesh import FaceObservation


def _min_jerk(u: float) -> float:
    """Quintic minimum-jerk S-curve (0 -> 1) with zero velocity & acceleration at both ends."""
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class AutoFramer:
    """Tripod-locked auto-framer that only reframes AFTER the user's head settles."""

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
        self.last_face_box: tuple[int, int, int, int] | None = None
        self._last_obs_bbox: tuple[int, int, int, int] | None = None

        # Current rendered camera pose (frozen during LOCKED & SETTLING)
        self._cur_cx = 0.5
        self._cur_cy = 0.5
        self._cur_zoom = 1.0

        # Committed tripod target pose
        self._anchor_cx = 0.5
        self._anchor_cy = 0.5
        self._anchor_zoom = 1.0

        # S-curve transition state
        self._has_initial_lock = False
        self._reframing = False
        self._trans_elapsed = 0.0
        self._trans_duration = 0.55
        self._start_cx = 0.5
        self._start_cy = 0.5
        self._start_zoom = 1.0

        # Settle-detection candidate state
        self._settling = False
        self._settle_elapsed = 0.0
        self._cand_cx = 0.5
        self._cand_cy = 0.5
        self._cand_zoom = 1.0
        self.state_mode: str = "locked"  # "locked" | "settling" | "reframing"

    def reset(self) -> None:
        self._last_step_time = None
        self._last_obs_bbox = None
        self._has_initial_lock = False
        self._settling = False
        self._settle_elapsed = 0.0
        self._reframing = False
        self.state_mode = "locked"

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
        pan_zoom_x = 1.0 + 1.45 * max(0.0, off_x - 0.045)
        pan_zoom_y = 1.0 + 1.15 * max(0.0, off_y - 0.055)
        return float(np.clip(max(ratio_zoom, pan_zoom_x, pan_zoom_y), 1.0, cfg.max_zoom))

    def _begin_glide(self, tgt_cx: float, tgt_cy: float, tgt_zoom: float, cfg: AppConfig) -> None:
        if (
            abs(tgt_cx - self._anchor_cx) < 1e-4
            and abs(tgt_cy - self._anchor_cy) < 1e-4
            and abs(tgt_zoom - self._anchor_zoom) < 1e-3
        ):
            return
        self._start_cx = self._cur_cx
        self._start_cy = self._cur_cy
        self._start_zoom = self._cur_zoom
        self._anchor_cx = tgt_cx
        self._anchor_cy = tgt_cy
        self._anchor_zoom = tgt_zoom
        s = float(np.clip(getattr(cfg, "tracking_smoothness", 0.16), 0.04, 0.50))
        # Map smoothness [0.04 .. 0.35] -> glide duration [0.85s .. 0.32s]
        self._trans_duration = float(np.clip(0.92 - s * 1.75, 0.28, 0.95))
        self._trans_elapsed = 0.0
        self._reframing = True
        self._settling = False
        self._settle_elapsed = 0.0

    def _observe_target(
        self, raw_cx: float, raw_cy: float, desired_zoom: float, dt: float, cfg: AppConfig
    ) -> None:
        # First acquisition after startup / return: frame immediately without waiting
        if not self._has_initial_lock:
            self._has_initial_lock = True
            self._begin_glide(raw_cx, raw_cy, desired_zoom, cfg)
            return

        dz_x = float(np.clip(getattr(cfg, "deadzone_size", 0.10), 0.03, 0.25))
        dz_y = dz_x * 0.85
        dz_zoom = max(0.20, dz_x * 2.2)

        in_safe_zone = (
            abs(raw_cx - self._anchor_cx) <= dz_x
            and abs(raw_cy - self._anchor_cy) <= dz_y
            and abs(desired_zoom - self._anchor_zoom) <= dz_zoom
        )
        if in_safe_zone:
            # Head is inside comfort safe-zone -> cancel pending reframe & stay rock-solid!
            self._settling = False
            self._settle_elapsed = 0.0
            return

        # Outside safe-zone: wait until head stops moving and settles for `settle_delay` seconds
        settle_req = float(np.clip(getattr(cfg, "settle_delay", 0.50), 0.0, 2.5))
        if not self._settling:
            self._settling = True
            self._settle_elapsed = 0.0
            self._cand_cx = raw_cx
            self._cand_cy = raw_cy
            self._cand_zoom = desired_zoom
        else:
            drift_pos = math.hypot(raw_cx - self._cand_cx, raw_cy - self._cand_cy)
            drift_zoom = abs(desired_zoom - self._cand_zoom)
            if drift_pos > 0.020 or drift_zoom > 0.14:
                # Head is STILL actively moving -> reset stability timer and keep camera still!
                self._cand_cx = raw_cx
                self._cand_cy = raw_cy
                self._cand_zoom = desired_zoom
                self._settle_elapsed = 0.0
            else:
                # Head is steady at the new posture -> accumulate settle time
                self._cand_cx += 0.22 * (raw_cx - self._cand_cx)
                self._cand_cy += 0.22 * (raw_cy - self._cand_cy)
                self._cand_zoom += 0.22 * (desired_zoom - self._cand_zoom)
                self._settle_elapsed += dt

        if self._settle_elapsed >= settle_req:
            self._begin_glide(self._cand_cx, self._cand_cy, self._cand_zoom, cfg)

    def _update_camera_trajectory(
        self, w: int, h: int, cfg: AppConfig, obs: FaceObservation | None, now: float
    ) -> None:
        min_frame_dt = 1.0 / max(int(getattr(cfg, "fps", 30)), 30)
        if self._last_step_time is None:
            dt = min_frame_dt
        else:
            dt = float(np.clip(now - self._last_step_time, min_frame_dt, 0.25))
        self._last_step_time = now

        if cfg.auto_frame_enabled:
            if obs is not None:
                self.last_face_box = obs.bbox
                self._last_obs_bbox = obs.bbox
                self._last_face_time = now
                raw_cx = obs.head_center[0] / max(w, 1)
                raw_cy = obs.head_center[1] / max(h, 1)
                if getattr(cfg, "lead_room_enabled", False):
                    raw_cx = float(np.clip(raw_cx + obs.yaw * 0.042, 0.14, 0.86))
                desired_zoom = self._compute_gimbal_zoom(raw_cx, raw_cy, obs.head_scale, h, cfg)
                self._observe_target(raw_cx, raw_cy, desired_zoom, dt, cfg)
            elif self.last_face_box is not None and (now - self._last_face_time <= 3.0):
                # Hold tripod completely still during brief occlusion; support external test bbox seeding
                if self.last_face_box != self._last_obs_bbox:
                    fx, fy, fw, fh = self.last_face_box
                    raw_cx = (fx + fw * 0.5) / max(w, 1)
                    raw_cy = (fy + fh * 0.56) / max(h, 1)
                    desired_zoom = self._compute_gimbal_zoom(raw_cx, raw_cy, float(fh), h, cfg)
                    self._observe_target(raw_cx, raw_cy, desired_zoom, dt, cfg)
                else:
                    self._settling = False
                    self._settle_elapsed = 0.0
            else:
                # Nobody in frame for >3s -> smoothly return to wide shot once
                self.last_face_box = None
                self._last_obs_bbox = None
                self._has_initial_lock = False
                self._settling = False
                if self._anchor_zoom > 1.001 or abs(self._anchor_cx - 0.5) > 1e-3:
                    self._begin_glide(0.5, 0.5, 1.0, cfg)
        else:
            self.last_face_box = None
            self._last_obs_bbox = None
            self._has_initial_lock = False
            self._settling = False
            if self._anchor_zoom > 1.001 or abs(self._anchor_cx - 0.5) > 1e-3:
                self._begin_glide(0.5, 0.5, 1.0, cfg)

        # Advance active S-curve glide (or remain 100% locked at _anchor)
        if self._reframing:
            self._trans_elapsed += dt
            u = self._trans_elapsed / max(self._trans_duration, 1e-3)
            if u >= 1.0:
                self._cur_cx = self._anchor_cx
                self._cur_cy = self._anchor_cy
                self._cur_zoom = self._anchor_zoom
                self._reframing = False
            else:
                k = _min_jerk(u)
                self._cur_cx = self._start_cx + (self._anchor_cx - self._start_cx) * k
                self._cur_cy = self._start_cy + (self._anchor_cy - self._start_cy) * k
                self._cur_zoom = max(1.0, self._start_zoom + (self._anchor_zoom - self._start_zoom) * k)

        if self._reframing:
            self.state_mode = "reframing"
        elif self._settling:
            self.state_mode = "settling"
        else:
            self.state_mode = "locked"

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
        """Standalone fallback entry point (used by tests/test_pipeline.py)."""
        now = time.perf_counter()
        obs: FaceObservation | None = None
        if cfg.auto_frame_enabled:
            self._frame_idx += 1
            if self._frame_idx % 2 == 1 or self.last_face_box is None:
                obs = self._detect_primary_face(frame)
        framed, mapped_obs = self.process_tracked(frame, cfg, obs)
        if mapped_obs is not None:
            return framed, mapped_obs.bbox

        if self.last_face_box is not None and (now - self._last_face_time <= 3.0) and self._cur_zoom > 1.001:
            h, w = frame.shape[:2]
            z = self._cur_zoom
            crop_w, crop_h = w / z, h / z
            x0 = float(np.clip(self._cur_cx * w - crop_w * 0.5, 0.0, max(0.0, w - crop_w)))
            y0 = float(np.clip(self._cur_cy * h - crop_h * 0.5, 0.0, max(0.0, h - crop_h)))
            fx, fy, fw, fh = self.last_face_box
            return framed, (
                int(round((fx - x0) * z)),
                int(round((fy - y0) * z)),
                int(round(fw * z)),
                int(round(fh * z)),
            )
        return framed, self.last_face_box
