"""Interactive Funny / Wacky AR Face Effects & High-Speed Funhouse Optical Filters."""
from __future__ import annotations

import math
import cv2
import numpy as np

from src.config import AppConfig
from src.vision.face_mesh import IRIS_LEFT, IRIS_RIGHT, LEFT_EYE, RIGHT_EYE, FaceObservation
from src.vision.warp_grid import WarpField

FUNNY_SPECS: list[tuple[str, str, tuple[str, str]]] = [
    ("none", "原画正常", ("#232731", "#161920")),
    ("big_head", "大头萌娃", ("#7C2D12", "#B45309")),
    ("alien", "外星大眼", ("#064E3B", "#0D9488")),
    ("clown_nose", "小丑红鼻", ("#7F1D1D", "#DC2626")),
    ("wide_mouth", "裂口大嘴", ("#581C87", "#9333EA")),
    ("pinch_face", "柠檬酸脸", ("#713F12", "#CA8A04")),
    ("swirl", "旋涡扭曲", ("#1E3A8A", "#2563EB")),
    ("wave_mirror", "哈哈魔镜", ("#164E63", "#0891B2")),
    ("toon_pop", "漫画波普", ("#831843", "#DB2777")),
]


class FunnyEffectsEngine:
    """Real-time face-tracked wacky deformations, 3D clown nose prop, separable funhouse mirror & fast comic shader."""

    def __init__(self) -> None:
        self._wave_hw: tuple[int, int] = (0, 0)
        self._x_norm_row: np.ndarray = np.empty((1, 0), dtype=np.float32)
        self._y_norm_col: np.ndarray = np.empty((0, 1), dtype=np.float32)
        self._base_x: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._base_y: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._poster_step: int = -1
        self._poster_lut: np.ndarray = np.zeros((256, 1), dtype=np.uint8)

    def _get_poster_lut(self, step: int) -> np.ndarray:
        if step == self._poster_step:
            return self._poster_lut
        self._poster_step = step
        x = np.arange(256, dtype=np.int32)
        self._poster_lut = np.clip((x // step) * step + step // 2, 0, 255).astype(np.uint8)
        return self._poster_lut

    def populate_warps(
        self,
        warp: WarpField,
        obs: FaceObservation | None,
        cfg: AppConfig,
        frame_shape: tuple[int, int],
    ) -> None:
        """Add face-tracked wacky deformations into the shared WarpField (before RVM matting)."""
        mode = cfg.funny_mode
        if mode in ("none", "wave_mirror", "toon_pop"):
            return

        amt = float(np.clip(cfg.funny_intensity / 100.0, 0.1, 1.0))
        h, w = frame_shape

        if obs is not None and obs.landmarks is not None:
            pts = obs.landmarks[:, :2]
            n_pts = len(pts)
            face_w = max(32.0, float(np.linalg.norm(pts[454] - pts[234])))
            face_h = max(36.0, float(np.linalg.norm(pts[152] - pts[10])))

            if mode == "big_head":
                cx = float(0.55 * pts[168, 0] + 0.45 * pts[1, 0])
                cy = float(0.55 * pts[168, 1] + 0.45 * pts[1, 1])
                rad = max(face_w, face_h) * 1.28
                warp.add_radial_scale(cx, cy, rad, 0.56 * amt)

            elif mode == "alien":
                lc = pts[IRIS_LEFT[0]] if n_pts >= 478 else pts[LEFT_EYE].mean(axis=0)
                rc = pts[IRIS_RIGHT[0]] if n_pts >= 478 else pts[RIGHT_EYE].mean(axis=0)
                eye_rad = face_w * 0.44
                warp.add_radial_scale(float(lc[0]), float(lc[1]), eye_rad, 0.68 * amt)
                warp.add_radial_scale(float(rc[0]), float(rc[1]), eye_rad, 0.68 * amt)
                # Expand alien forehead dome + pinch V-chin sharply
                warp.add_radial_scale(float(pts[10, 0]), float(pts[10, 1]), face_w * 0.68, 0.36 * amt)
                chin_x, chin_y = float(pts[152, 0]), float(pts[152, 1])
                for j_idx in (58, 172, 136):
                    warp.add_local_translate(
                        float(pts[j_idx, 0]), float(pts[j_idx, 1]), chin_x, chin_y, face_w * 0.42, 0.52 * amt
                    )
                for j_idx in (288, 397, 365):
                    warp.add_local_translate(
                        float(pts[j_idx, 0]), float(pts[j_idx, 1]), chin_x, chin_y, face_w * 0.42, 0.52 * amt
                    )

            elif mode == "clown_nose":
                nx, ny = float(pts[4, 0]), float(pts[4, 1])
                warp.add_radial_scale(nx, ny, face_w * 0.42, 0.66 * amt)

            elif mode == "wide_mouth":
                # Roll-invariant anatomical mouth stretch toward upper cheek/ear anchors + plump lips
                ml = pts[61]
                mr = pts[291]
                tgt_l = 0.78 * pts[234] + 0.22 * pts[33]
                tgt_r = 0.78 * pts[454] + 0.22 * pts[263]
                m_center = 0.5 * (pts[13] + pts[14])
                warp.add_local_translate(
                    float(ml[0]), float(ml[1]), float(tgt_l[0]), float(tgt_l[1]), face_w * 0.36, 0.64 * amt
                )
                warp.add_local_translate(
                    float(mr[0]), float(mr[1]), float(tgt_r[0]), float(tgt_r[1]), face_w * 0.36, 0.64 * amt
                )
                warp.add_radial_scale(float(m_center[0]), float(m_center[1]), face_w * 0.34, 0.44 * amt)

            elif mode == "pinch_face":
                cx, cy = float(pts[4, 0]), float(pts[4, 1])
                warp.add_radial_scale(cx, cy, max(face_w, face_h) * 0.76, -0.62 * amt)

            elif mode == "swirl":
                cx, cy = float(pts[4, 0]), float(pts[4, 1])
                warp.add_swirl(cx, cy, max(face_w, face_h) * 0.82, 2.35 * amt)
        else:
            # Fallback to bbox or center of frame when landmarks unavailable
            if obs is not None:
                bx, by, bw, bh = obs.bbox
                cx, cy = bx + bw * 0.5, by + bh * 0.5
                rad = max(bw, bh) * 0.95
            else:
                cx, cy = w * 0.5, h * 0.5
                rad = min(w, h) * 0.42

            if mode in ("big_head", "alien", "clown_nose", "wide_mouth"):
                warp.add_radial_scale(cx, cy, rad, 0.52 * amt)
            elif mode == "pinch_face":
                warp.add_radial_scale(cx, cy, rad, -0.58 * amt)
            elif mode == "swirl":
                warp.add_swirl(cx, cy, rad, 2.2 * amt)

    def apply_ar_props(
        self, frame: np.ndarray, obs: FaceObservation | None, cfg: AppConfig, inplace: bool = False
    ) -> np.ndarray:
        """Render 3D glossy specular clown nose prop before matting (with 5-pt profile fallback)."""
        if cfg.funny_mode != "clown_nose" or obs is None:
            return frame

        amt = float(np.clip(cfg.funny_intensity / 100.0, 0.1, 1.0))
        if obs.landmarks is not None:
            pts = obs.landmarks[:, :2]
            face_w = max(32.0, float(np.linalg.norm(pts[454] - pts[234])))
            nx, ny = float(pts[4, 0]), float(pts[4, 1])
        elif obs.keypoints_5 is not None:
            face_w = max(32.0, float(obs.bbox[2]))
            nx, ny = float(obs.keypoints_5[2, 0]), float(obs.keypoints_5[2, 1])
        else:
            return frame

        rad = max(10, int(round(face_w * (0.12 + 0.08 * amt))))
        h, w = frame.shape[:2]
        x0 = max(0, int(nx - rad * 1.4))
        y0 = max(0, int(ny - rad * 1.4))
        x1 = min(w, int(nx + rad * 1.4) + 1)
        y1 = min(h, int(ny + rad * 1.4) + 1)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return frame

        out = frame if inplace else frame.copy()
        roi = out[y0:y1, x0:x1]
        dx = (np.arange(x0, x1, dtype=np.float32)[None, :] - nx) * (1.0 / rad)
        dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - ny) * (1.0 / rad)
        r2 = dx * dx + dy * dy
        inside = r2 < 1.0
        z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        # Lambertian + Phong specular 3D glossy red sphere shading
        light = np.clip(-0.35 * dx - 0.42 * dy + 0.84 * z, 0.18, 1.0)
        spec = np.power(np.clip(-0.32 * dx - 0.40 * dy + 0.86 * z, 0.0, 1.0), 26.0)

        sphere_r = np.clip(45.0 + 195.0 * light + 180.0 * spec, 0, 255).astype(np.uint8)
        sphere_g = np.clip(8.0 + 22.0 * light + 225.0 * spec, 0, 255).astype(np.uint8)
        sphere_b = np.clip(12.0 + 28.0 * light + 225.0 * spec, 0, 255).astype(np.uint8)
        sphere = np.dstack([sphere_b, sphere_g, sphere_r])

        alpha = (np.clip((1.0 - r2) * 5.0, 0.0, 1.0) * inside * 0.88).astype(np.float32)
        out[y0:y1, x0:x1] = cv2.blendLinear(sphere, roi, alpha, cv2.subtract(1.0, alpha))
        return out

    def apply_post_scene(self, frame: np.ndarray, cfg: AppConfig, t_sec: float) -> np.ndarray:
        """Apply separable funhouse mirror or ultra-fast pop-art comic shader (~2ms)."""
        mode = cfg.funny_mode
        if mode not in ("wave_mirror", "toon_pop"):
            return frame

        amt = float(np.clip(cfg.funny_intensity / 100.0, 0.1, 1.0))
        h, w = frame.shape[:2]

        if mode == "wave_mirror":
            if (h, w) != self._wave_hw:
                self._wave_hw = (h, w)
                self._x_norm_row = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
                self._y_norm_col = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
                self._base_x, self._base_y = np.meshgrid(
                    np.arange(w, dtype=np.float32),
                    np.arange(h, dtype=np.float32),
                )
            amp_x = w * 0.045 * amt
            amp_y = h * 0.048 * amt
            phase = float(t_sec) * 3.2
            # Separable 1D row/col sine vectors eliminate 2D meshgrid sin/cos & 2D resize passes!
            dx_col = (amp_x * np.sin(self._y_norm_col * (2.6 * math.pi) + phase)).astype(np.float32)
            dy_row = (amp_y * np.cos(self._x_norm_row * (2.4 * math.pi) + phase * 0.85)).astype(np.float32)
            mx = self._base_x + dx_col
            my = self._base_y + dy_row
            return cv2.remap(frame, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        if mode == "toon_pop":
            # 1/3-scale bilateral cel-shading + LUT posterization + 1/2-scale ink contour (<2.5ms vs 28ms!)
            cw, ch = max(16, w // 3), max(12, h // 3)
            small = cv2.resize(frame, (cw, ch), interpolation=cv2.INTER_AREA)
            cel_s = cv2.bilateralFilter(small, d=5, sigmaColor=58, sigmaSpace=26)
            step = max(8, int(28 * amt))
            cel_s = cv2.LUT(cel_s, self._get_poster_lut(step))

            ew, eh = max(16, w // 2), max(12, h // 2)
            cel_half = cv2.resize(cel_s, (ew, eh), interpolation=cv2.INTER_LINEAR)
            gray_s = cv2.cvtColor(cv2.resize(frame, (ew, eh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            gray_blur = cv2.medianBlur(gray_s, 3)
            edges_inv = cv2.adaptiveThreshold(
                gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 9, max(3, int(7 - 3 * amt))
            )
            ink_keep = max(0.08, 1.0 - (0.38 + 0.54 * amt))
            darkened = cv2.convertScaleAbs(cel_half, alpha=ink_keep, beta=0)
            cv2.copyTo(darkened, edges_inv, cel_half)
            return cv2.resize(cel_half, (w, h), interpolation=cv2.INTER_LINEAR)

        return frame
