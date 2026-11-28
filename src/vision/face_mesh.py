"""Unified YuNet + MediaPipe 478-Point 3D Face Landmarker ONNX perception engine."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
import cv2
import numpy as np
import onnxruntime as ort

from src.vision.one_euro import OneEuroFilter
from src.vision.ort_helper import create_gpu_ort_session

# Canonical MediaPipe 478-landmark contour indices
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_EYEBROW = [46, 53, 52, 65, 55, 107, 66, 105, 63, 70]
RIGHT_EYEBROW = [276, 283, 282, 295, 285, 336, 296, 334, 293, 300]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
IRIS_LEFT = [468, 469, 470, 471, 472]
IRIS_RIGHT = [473, 474, 475, 476, 477]


@dataclass
class FaceObservation:
    """Structured single-frame perception output for tracking, beauty, and AR warps."""

    bbox: tuple[int, int, int, int]          # (x, y, w, h) in frame pixels
    keypoints_5: np.ndarray | None           # (5, 2) float32 from YuNet if available
    landmarks: np.ndarray | None             # (478, 3) float32 in frame pixels
    head_center: tuple[float, float]         # Rigid cranial anchor (cx_px, cy_px)
    head_scale: float                        # Pose-invariant face height equivalent in px
    yaw: float                               # Horizontal gaze yaw in [-1.0, 1.0]
    roll_deg: float                          # Head roll tilt in degrees
    score: float                             # Confidence in [0, 1]

    def transform_affine(self, m_fwd: np.ndarray, zoom: float) -> "FaceObservation":
        """Map observation into zoomed/cropped frame coordinates in O(1) without re-inference."""
        bx, by, bw, bh = self.bbox
        corners = np.array([[bx, by], [bx + bw, by + bh]], dtype=np.float32)
        tc = corners @ m_fwd[:, :2].T + m_fwd[:, 2]
        nbx = int(round(float(tc[0, 0])))
        nby = int(round(float(tc[0, 1])))
        nbw = max(1, int(round(float(tc[1, 0] - tc[0, 0]))))
        nbh = max(1, int(round(float(tc[1, 1] - tc[0, 1]))))

        n_kp = None
        if self.keypoints_5 is not None:
            n_kp = (self.keypoints_5 @ m_fwd[:, :2].T + m_fwd[:, 2]).astype(np.float32)

        n_lmk = None
        if self.landmarks is not None:
            n_lmk = self.landmarks.copy()
            n_lmk[:, :2] = n_lmk[:, :2] @ m_fwd[:, :2].T + m_fwd[:, 2]
            n_lmk[:, 2] *= zoom

        hc = np.array([self.head_center], dtype=np.float32) @ m_fwd[:, :2].T + m_fwd[:, 2]
        return FaceObservation(
            bbox=(nbx, nby, nbw, nbh),
            keypoints_5=n_kp,
            landmarks=n_lmk,
            head_center=(float(hc[0, 0]), float(hc[0, 1])),
            head_scale=float(self.head_scale * zoom),
            yaw=self.yaw,
            roll_deg=self.roll_deg,
            score=self.score,
        )


class FaceMeshEngine:
    """High-speed GPU 478-point Face Landmarker with continuous ROI lock & multi-person sticky hysteresis."""

    DET_W = 320
    DET_H = 180

    def __init__(self, yunet_path: Path, landmarker_path: Path) -> None:
        self.detector: cv2.FaceDetectorYN | None = None
        if yunet_path.exists():
            self.detector = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (self.DET_W, self.DET_H),
                score_threshold=0.58,
                nms_threshold=0.3,
                top_k=5,
            )

        cv_data = getattr(cv2, "data", None)
        haar_path = (cv_data.haarcascades + "haarcascade_frontalface_default.xml") if cv_data else ""
        self._haar = cv2.CascadeClassifier(haar_path) if (haar_path and Path(haar_path).exists()) else None

        self.mesh_session: ort.InferenceSession | None = None
        self.input_name: str = "input"
        self.input_size: int = 256
        self.num_landmarks: int = 478
        if landmarker_path.exists():
            self._load_mesh_session(landmarker_path)

        # Vectorized 1€ Filter on 478x2 landmarks: rock-steady when still, zero lag when smiling/moving
        self._lmk_filter = OneEuroFilter(min_cutoff=2.6, beta=0.075, d_cutoff=1.0)
        self._prev_landmarks: np.ndarray | None = None
        self._last_target_center: tuple[float, float] | None = None
        self._last_target_ts: float = 0.0
        self._frame_count: int = 0

    def _load_mesh_session(self, path: Path) -> None:
        try:
            self.mesh_session, _ = create_gpu_ort_session(str(path))
            inp = self.mesh_session.get_inputs()[0]
            self.input_name = inp.name
            self.input_size = int(inp.shape[2])
            self.num_landmarks = int(self.mesh_session.get_outputs()[0].shape[1])
        except Exception as exc:
            print(f"[FaceMesh] Failed to load ONNX landmarker: {exc}")
            self.mesh_session = None

    def reset(self) -> None:
        self._lmk_filter.reset()
        self._prev_landmarks = None
        self._last_target_center = None
        self._last_target_ts = 0.0

    def _score_candidate_box(
        self, fx: float, fy: float, fw: float, fh: float, w: int, now: float
    ) -> float:
        area = fw * fh
        fcx = fx + fw * 0.5
        fcy = fy + fh * 0.5
        center_pen = 1.0 - 0.22 * abs(fcx / max(w, 1) - 0.5)
        sticky_bonus = 1.0
        if self._last_target_center is not None and (now - self._last_target_ts) <= 1.8:
            dist = math.hypot(fcx - self._last_target_center[0], fcy - self._last_target_center[1]) / max(w, 1)
            if dist < 0.22:
                # Up to +48% hysteresis lock prevents focus ping-pong when two similar-sized faces appear
                sticky_bonus = 1.48 - 1.4 * dist
        return area * center_pen * sticky_bonus

    def _detect_yunet(
        self, frame: np.ndarray, now: float | None = None
    ) -> tuple[tuple[float, float, float, float], np.ndarray | None, float] | None:
        h, w = frame.shape[:2]
        if w < 16 or h < 16:
            return None
        ts = time.perf_counter() if now is None else now
        small = cv2.resize(frame, (self.DET_W, self.DET_H), interpolation=cv2.INTER_AREA)

        if self.detector is not None:
            self.detector.setInputSize((self.DET_W, self.DET_H))
            _, faces = self.detector.detect(small)
            if faces is not None and len(faces) > 0:
                sx, sy = w / self.DET_W, h / self.DET_H
                best_f = None
                best_score = -1.0
                for f in faces:
                    fx, fy, fw, fh = float(f[0]) * sx, float(f[1]) * sy, float(f[2]) * sx, float(f[3]) * sy
                    sc = self._score_candidate_box(fx, fy, fw, fh, w, ts)
                    if sc > best_score:
                        best_score = sc
                        best_f = f
                if best_f is not None:
                    fx, fy = float(best_f[0]) * sx, float(best_f[1]) * sy
                    fw, fh = float(best_f[2]) * sx, float(best_f[3]) * sy
                    kp = best_f[4:14].reshape(5, 2).astype(np.float32)
                    kp[:, 0] *= sx
                    kp[:, 1] *= sy
                    conf = float(best_f[14]) if len(best_f) > 14 else 0.85
                    return (fx, fy, fw, fh), kp, conf

        elif self._haar is not None:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            rects = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24))
            if len(rects) > 0:
                sx, sy = w / self.DET_W, h / self.DET_H
                best_r = max(
                    rects,
                    key=lambda r: self._score_candidate_box(r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy, w, ts),
                )
                rx, ry, rw, rh = best_r
                return (float(rx * sx), float(ry * sy), float(rw * sx), float(rh * sy)), None, 0.75

        return None

    def _infer_mesh(
        self, frame: np.ndarray, cx: float, cy: float, side: float, angle_deg: float
    ) -> tuple[np.ndarray, float] | None:
        if self.mesh_session is None or side < 16.0:
            return None

        sz = self.input_size
        mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, sz / side)
        mat[0, 2] += sz * 0.5 - cx
        mat[1, 2] += sz * 0.5 - cy

        crop = cv2.warpAffine(frame, mat, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inv_mat = cv2.invertAffineTransform(mat)

        blob = cv2.dnn.blobFromImage(crop, 1.0 / 255.0, (sz, sz), swapRB=True, crop=False)
        raw_lmk, raw_logit = self.mesh_session.run(None, {self.input_name: blob})
        logit = float(np.clip(raw_logit.ravel()[0], -40.0, 40.0))
        score = 1.0 / (1.0 + float(np.exp(-logit)))
        if score < 0.45:
            return None

        pts = raw_lmk[0].astype(np.float32)
        pts[:, :2] = pts[:, :2] @ inv_mat[:, :2].T + inv_mat[:, 2]
        pts[:, 2] *= side / sz
        return pts, score

    def analyze(self, frame: np.ndarray, need_landmarks: bool = True) -> FaceObservation | None:
        """Detect primary face and optionally 478 3D landmarks with continuous MediaPipe LIVE_STREAM ROI lock."""
        h, w = frame.shape[:2]
        if w < 68 or h < 52:
            return None
        now = time.perf_counter()
        self._frame_count += 1

        # Continuous ROI lock when landmarks are active (eliminates 15Hz odd/even YuNet/Mesh crop ping-pong!)
        use_tracked_roi = (
            need_landmarks
            and self.mesh_session is not None
            and self._prev_landmarks is not None
        )

        det_box: tuple[float, float, float, float] | None = None
        kp5: np.ndarray | None = None
        det_conf = 0.0
        pts: np.ndarray | None = None
        mesh_score = 0.0

        tried_roi_center: tuple[float, float, float] | None = None
        if use_tracked_roi:
            prev2d = self._prev_landmarks[:, :2]
            x1, y1 = float(prev2d[:, 0].min()), float(prev2d[:, 1].min())
            x2, y2 = float(prev2d[:, 0].max()), float(prev2d[:, 1].max())
            y1_cranial = y1 - 0.14 * (y2 - y1)
            side = 1.48 * max(x2 - x1, y2 - y1_cranial)
            rcx, rcy = (x1 + x2) * 0.5, (y1_cranial + y2) * 0.5
            tried_roi_center = (rcx, rcy, side)
            dx = float(prev2d[263, 0] - prev2d[33, 0])
            dy = float(prev2d[263, 1] - prev2d[33, 1])
            angle = float(np.degrees(np.arctan2(dy, dx)))
            res = self._infer_mesh(frame, rcx, rcy, side, angle)
            if res is not None and res[1] >= 0.50:
                pts, mesh_score = res
                nx1, ny1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                nx2, ny2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                det_box = (nx1, ny1, nx2 - nx1, ny2 - ny1)
                det_conf = mesh_score

        if det_box is None:
            det = self._detect_yunet(frame, now=now)
            if det is None:
                self._prev_landmarks = None
                return None
            det_box, kp5, det_conf = det

            if need_landmarks and self.mesh_session is not None:
                fx, fy, fw, fh = det_box
                dcx, dcy = fx + fw * 0.5, fy + fh * 0.5
                side = 1.5 * max(fw, fh)
                # Avoid running duplicate ONNX inference on the exact same crop if tracked ROI already evaluated it
                skip_dup = (
                    tried_roi_center is not None
                    and math.hypot(dcx - tried_roi_center[0], dcy - tried_roi_center[1]) < 0.12 * side
                )
                if not skip_dup:
                    angle = 0.0
                    if kp5 is not None:
                        angle = float(
                            np.degrees(np.arctan2(float(kp5[1, 1] - kp5[0, 1]), float(kp5[1, 0] - kp5[0, 0])))
                        )
                    res = self._infer_mesh(frame, dcx, dcy, side, angle)
                    if res is not None:
                        pts, mesh_score = res

        # Smooth 478 landmarks & compute rigid cranial head pose
        if pts is not None:
            if self._prev_landmarks is not None:
                jump = float(np.linalg.norm(pts[1, :2] - self._prev_landmarks[1, :2]))
                if jump > 0.22 * w:
                    self._lmk_filter.reset()
            pts_smooth_2d = self._lmk_filter.filter(pts[:, :2], now)
            pts = pts.copy()
            pts[:, :2] = pts_smooth_2d
            self._prev_landmarks = pts

            # Rigid cranial landmarks (invariant to talking/yawning/laughing!)
            eye_l_img = pts[33, :2]
            eye_r_img = pts[263, :2]
            eye_mid = 0.5 * (eye_l_img + eye_r_img)
            eye_vec = eye_r_img - eye_l_img
            eye_dist = max(float(np.linalg.norm(eye_vec)), 1.0)
            roll_deg = float(np.degrees(np.arctan2(float(eye_vec[1]), float(eye_vec[0]))))

            # Rigid upper-skull height (forehead 10 -> subnasale 2) + inter-ocular scale
            rigid_h = float(np.linalg.norm(pts[2, :2] - pts[10, :2])) * 1.62
            inter_oc_scale = eye_dist * 2.25
            head_scale = max(rigid_h, inter_oc_scale, 24.0)

            # Balanced portrait anchor slightly below eye line for cinema headroom + shoulders
            anchor_x = float(0.65 * eye_mid[0] + 0.35 * pts[1, 0])
            anchor_y = float(eye_mid[1] + 0.22 * head_scale)
            self._last_target_center = (anchor_x, anchor_y)
            self._last_target_ts = now

            # Signed yaw in [-1, 1]
            nose_offset = float(np.dot(pts[1, :2] - eye_mid, eye_vec / eye_dist))
            yaw = float(np.clip(nose_offset / (0.34 * eye_dist), -1.0, 1.0))

            x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
            bbox_int = (int(round(x1)), int(round(y1)), max(1, int(round(x2 - x1))), max(1, int(round(y2 - y1))))
            return FaceObservation(
                bbox=bbox_int,
                keypoints_5=kp5,
                landmarks=pts,
                head_center=(anchor_x, anchor_y),
                head_scale=head_scale,
                yaw=yaw,
                roll_deg=roll_deg,
                score=max(det_conf, mesh_score),
            )

        # Fallback when only YuNet / Haar bbox + 5-pt landmarks available
        self._prev_landmarks = None
        fx, fy, fw, fh = det_box
        yaw = 0.0
        roll_deg = 0.0
        if kp5 is not None:
            eye_mid = 0.5 * (kp5[0] + kp5[1])
            eye_vec = kp5[1] - kp5[0]
            eye_dist = max(float(np.linalg.norm(eye_vec)), 1.0)
            roll_deg = float(np.degrees(np.arctan2(float(eye_vec[1]), float(eye_vec[0]))))
            nose_offset = float(np.dot(kp5[2] - eye_mid, eye_vec / eye_dist))
            yaw = float(np.clip(nose_offset / (0.36 * eye_dist), -1.0, 1.0))
            head_scale = max(fh, eye_dist * 2.45)
            anchor_x = float(0.65 * eye_mid[0] + 0.35 * kp5[2, 0])
            anchor_y = float(eye_mid[1] + 0.24 * head_scale)
        else:
            head_scale = max(fh, 24.0)
            anchor_x = fx + fw * 0.5
            anchor_y = fy + fh * 0.56

        self._last_target_center = (anchor_x, anchor_y)
        self._last_target_ts = now
        return FaceObservation(
            bbox=(int(round(fx)), int(round(fy)), max(1, int(round(fw))), max(1, int(round(fh)))),
            keypoints_5=kp5,
            landmarks=None,
            head_center=(anchor_x, anchor_y),
            head_scale=head_scale,
            yaw=yaw,
            roll_deg=roll_deg,
            score=det_conf,
        )
