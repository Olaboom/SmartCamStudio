"""Studio AI Portrait Beauty Engine: Skin-Masked Smoothing, Cold-Ivory Whitening, Rosy Tint & 3D Liquify."""
from __future__ import annotations

import cv2
import numpy as np

from src.config import AppConfig
from src.vision.face_mesh import (
    FACE_OVAL,
    IRIS_LEFT,
    IRIS_RIGHT,
    LEFT_EYE,
    LEFT_EYEBROW,
    LIPS_INNER,
    LIPS_OUTER,
    RIGHT_EYE,
    RIGHT_EYEBROW,
    FaceObservation,
)
from src.vision.warp_grid import WarpField

BEAUTY_PRESETS: dict[str, dict[str, int]] = {
    "off": {
        "beauty_smooth": 0,
        "beauty_whiten": 0,
        "beauty_rosy": 0,
        "beauty_slim_face": 0,
        "beauty_big_eyes": 0,
        "beauty_slim_nose": 0,
    },
    "natural": {
        "beauty_smooth": 38,
        "beauty_whiten": 22,
        "beauty_rosy": 18,
        "beauty_slim_face": 25,
        "beauty_big_eyes": 22,
        "beauty_slim_nose": 12,
    },
    "hd_studio": {
        "beauty_smooth": 52,
        "beauty_whiten": 32,
        "beauty_rosy": 26,
        "beauty_slim_face": 38,
        "beauty_big_eyes": 32,
        "beauty_slim_nose": 20,
    },
    "goddess": {
        "beauty_smooth": 68,
        "beauty_whiten": 45,
        "beauty_rosy": 36,
        "beauty_slim_face": 52,
        "beauty_big_eyes": 45,
        "beauty_slim_nose": 30,
    },
}


class BeautyEngine:
    """Real-time 478-landmark portrait skin & facial contour beauty processor (~1.5ms)."""

    def __init__(self) -> None:
        self._whiten_key: int = -1
        self._whiten_lut = np.zeros((256, 1, 3), dtype=np.uint8)

    def _get_whiten_lut(self, whiten: int) -> np.ndarray:
        if whiten == self._whiten_key:
            return self._whiten_lut
        self._whiten_key = whiten
        w_norm = np.clip(whiten / 100.0, 0.0, 1.0)
        x = np.arange(256, dtype=np.float32) / 255.0
        # Soft logarithmic curve: lifts midtones/skin without clipping specular highlights
        beta = 1.0 + 2.4 * w_norm
        lifted = np.log1p(x * (beta - 1.0)) / np.log(beta)
        blended = (x * (1.0 - 0.65 * w_norm) + lifted * (0.65 * w_norm)) * 255.0
        # Cold-ivory subtle tint: slight cool blue & clean pink translucency, minus yellow cast
        b = np.clip(blended + 4.5 * w_norm, 0, 255).astype(np.uint8)
        g = np.clip(blended + 1.2 * w_norm, 0, 255).astype(np.uint8)
        r = np.clip(blended + 3.2 * w_norm, 0, 255).astype(np.uint8)
        self._whiten_lut = np.dstack([b, g, r]).reshape(256, 1, 3)
        return self._whiten_lut

    def apply_skin_and_makeup(
        self,
        frame: np.ndarray,
        obs: FaceObservation | None,
        cfg: AppConfig,
        inplace: bool = False,
    ) -> np.ndarray:
        """Apply localized skin-masked smoothing, whitening, rosy blush/lip tint, and eye sparkle."""
        if not cfg.beauty_enabled or obs is None:
            return frame

        smooth = int(cfg.beauty_smooth)
        whiten = int(cfg.beauty_whiten)
        rosy = int(cfg.beauty_rosy)
        eye_bright = int(cfg.beauty_big_eyes)
        if smooth <= 0 and whiten <= 0 and rosy <= 0 and eye_bright <= 0:
            return frame

        h, w = frame.shape[:2]

        # Bounded ROI fallback when face bbox is detected (e.g. steep profile) without 478 mesh
        if obs.landmarks is None:
            if smooth <= 0 and whiten <= 0:
                return frame
            bx, by, bw, bh = obs.bbox
            pad = max(12, int(max(bw, bh) * 0.14))
            fx0, fy0 = max(0, bx - pad), max(0, by - pad)
            fx1, fy1 = min(w, bx + bw + pad), min(h, by + bh + pad)
            rw, rh = fx1 - fx0, fy1 - fy0
            if rw < 20 or rh < 20:
                return frame
            out = frame if inplace else frame.copy()
            sub = out[fy0:fy1, fx0:fx1]
            small = cv2.resize(sub, (max(8, rw // 2), max(8, rh // 2)), interpolation=cv2.INTER_AREA)
            ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
            mask_s = cv2.inRange(ycrcb, (35, 132, 77), (250, 175, 128)).astype(np.float32) * (1.0 / 255.0)
            mask_s = cv2.GaussianBlur(mask_s, (9, 9), 0)
            proc_s = small
            if smooth > 0:
                bil = cv2.bilateralFilter(small, d=5, sigmaColor=42, sigmaSpace=22)
                proc_s = cv2.addWeighted(small, 1.0 - 0.68 * (smooth / 100.0), bil, 0.68 * (smooth / 100.0), 0)
            if whiten > 0:
                proc_s = cv2.LUT(proc_s, self._get_whiten_lut(whiten))
            proc = cv2.resize(proc_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(mask_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
            out[fy0:fy1, fx0:fx1] = cv2.blendLinear(proc, sub, alpha, cv2.subtract(1.0, alpha))
            return out

        pts = obs.landmarks[:, :2]
        oval_pts = pts[FACE_OVAL].copy()
        # Extend top forehead contour upward slightly so full forehead skin is covered cleanly
        brow_y = float(min(pts[LEFT_EYEBROW, 1].min(), pts[RIGHT_EYEBROW, 1].min()))
        nose_y = float(pts[1, 1])
        forehead_lift = max(6.0, (nose_y - brow_y) * 0.36)
        top_mask = oval_pts[:, 1] < brow_y + 6.0
        oval_pts[top_mask, 1] -= forehead_lift

        pad = int(max(16.0, obs.head_scale * 0.12))
        x0 = max(0, int(oval_pts[:, 0].min()) - pad)
        y0 = max(0, int(oval_pts[:, 1].min()) - pad)
        x1 = min(w, int(oval_pts[:, 0].max()) + pad)
        y1 = min(h, int(oval_pts[:, 1].max()) + pad)
        rw, rh = x1 - x0, y1 - y0
        if rw < 24 or rh < 24:
            return frame

        out = frame if inplace else frame.copy()
        roi = out[y0:y1, x0:x1]
        offset = np.array([x0, y0], dtype=np.float32)

        # Build crisp facial skin mask inside [x0:x1, y0:x1], carving out eyes, brows, and lips
        skin_u8 = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(skin_u8, [(oval_pts - offset).astype(np.int32)], 255)
        cutouts = [
            (pts[LEFT_EYE] - offset).astype(np.int32),
            (pts[RIGHT_EYE] - offset).astype(np.int32),
            (pts[LEFT_EYEBROW] - offset).astype(np.int32),
            (pts[RIGHT_EYEBROW] - offset).astype(np.int32),
            (pts[LIPS_OUTER] - offset).astype(np.int32),
        ]
        cv2.fillPoly(skin_u8, cutouts, 0)
        # Half-scale mask feathering is 3.5x faster while yielding ultra-smooth contour transitions
        mw, mh = max(8, rw // 2), max(8, rh // 2)
        skin_s = cv2.resize(skin_u8, (mw, mh), interpolation=cv2.INTER_AREA)
        k_f = max(5, (int(obs.head_scale * 0.03) | 1))
        skin_s_blur = cv2.GaussianBlur(skin_s, (k_f, k_f), 0).astype(np.float32) * (1.0 / 255.0)
        skin_alpha = cv2.resize(skin_s_blur, (rw, rh), interpolation=cv2.INTER_LINEAR)

        beauty_roi = roi
        # 1. AI Edge-Preserving Skin Smooth (capped pyramid scale keeps bilateral <0.3ms even at 1080p/2x zoom)
        if smooth > 0:
            s_norm = smooth / 100.0
            scale_b = min(0.5, 144.0 / max(rw, rh, 1))
            sw, sh = max(8, int(round(rw * scale_b))), max(8, int(round(rh * scale_b)))
            roi_s = cv2.resize(beauty_roi, (sw, sh), interpolation=cv2.INTER_AREA)
            sigma_c = int(38 + 56 * s_norm)
            bil_s = cv2.bilateralFilter(roi_s, d=5, sigmaColor=sigma_c, sigmaSpace=24)
            smooth_up = cv2.resize(bil_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
            w_smooth = float(np.clip(0.92 * (s_norm ** 0.80), 0.0, 0.92))
            beauty_roi = cv2.addWeighted(beauty_roi, 1.0 - w_smooth, smooth_up, w_smooth, 0)

        # 2. Cold-Ivory Skin Brightening
        if whiten > 0:
            beauty_roi = cv2.LUT(beauty_roi, self._get_whiten_lut(whiten))

        if smooth > 0 or whiten > 0:
            roi = cv2.blendLinear(beauty_roi, roi, skin_alpha, cv2.subtract(1.0, skin_alpha))

        # 3. Rosy Complexion: Tight-ROI Lip Vitality + Analytical Quartic Airbrush Cheek Blush
        if rosy > 0:
            r_norm = rosy / 100.0
            lip_pts = (pts[LIPS_OUTER] - offset).astype(np.int32)
            lx0 = max(0, int(lip_pts[:, 0].min()) - 6)
            ly0 = max(0, int(lip_pts[:, 1].min()) - 6)
            lx1 = min(rw, int(lip_pts[:, 0].max()) + 7)
            ly1 = min(rh, int(lip_pts[:, 1].max()) + 7)
            if lx1 - lx0 > 6 and ly1 - ly0 > 4:
                l_sub = roi[ly0:ly1, lx0:lx1]
                lip_off = np.array([lx0, ly0], dtype=np.int32)
                lip_u8 = np.zeros((ly1 - ly0, lx1 - lx0), dtype=np.uint8)
                cv2.fillPoly(lip_u8, [lip_pts - lip_off], 255)
                cv2.fillPoly(lip_u8, [(pts[LIPS_INNER] - offset).astype(np.int32) - lip_off], 0)
                lip_alpha = cv2.GaussianBlur(lip_u8, (7, 7), 0).astype(np.float32) * (0.34 * r_norm / 255.0)
                lip_tinted = l_sub.copy()
                lip_tinted[:, :, 2] = cv2.add(lip_tinted[:, :, 2], int(34 * r_norm))
                lip_tinted[:, :, 1] = cv2.subtract(lip_tinted[:, :, 1], int(10 * r_norm))
                lip_tinted[:, :, 0] = cv2.add(lip_tinted[:, :, 0], int(6 * r_norm))
                roi[ly0:ly1, lx0:lx1] = cv2.blendLinear(
                    lip_tinted, l_sub, lip_alpha, cv2.subtract(1.0, lip_alpha)
                )

            cheek_rad = max(12.0, obs.head_scale * 0.17)
            ir = int(cheek_rad) + 1
            for idx in (50, 280):
                cx_f = float(pts[idx, 0]) - x0
                cy_f = float(pts[idx, 1]) - y0
                bx0 = max(0, int(cx_f) - ir)
                by0 = max(0, int(cy_f) - ir)
                bx1 = min(rw, int(cx_f) + ir + 1)
                by1 = min(rh, int(cy_f) + ir + 1)
                if bx1 - bx0 > 6 and by1 - by0 > 6:
                    b_sub = roi[by0:by1, bx0:bx1]
                    dx = (np.arange(bx0, bx1, dtype=np.float32)[None, :] - cx_f) * (1.0 / cheek_rad)
                    dy = (np.arange(by0, by1, dtype=np.float32)[:, None] - cy_f) * (1.0 / cheek_rad)
                    t = np.clip(1.0 - (dx * dx + dy * dy), 0.0, 1.0)
                    b_alpha = (t * t) * skin_alpha[by0:by1, bx0:bx1] * (0.17 * r_norm)
                    b_layer = b_sub.copy()
                    b_layer[:, :, 2] = cv2.add(b_layer[:, :, 2], int(26 * r_norm))
                    b_layer[:, :, 1] = cv2.subtract(b_layer[:, :, 1], int(6 * r_norm))
                    roi[by0:by1, bx0:bx1] = cv2.blendLinear(
                        b_layer, b_sub, b_alpha, cv2.subtract(1.0, b_alpha)
                    )

        # 4. Tight-ROI Eye Sparkle / Clarity Boost
        if eye_bright > 0:
            e_norm = eye_bright / 100.0
            for eye_idxs in (LEFT_EYE, RIGHT_EYE):
                e_pts = (pts[eye_idxs] - offset).astype(np.int32)
                ex0 = max(0, int(e_pts[:, 0].min()) - 5)
                ey0 = max(0, int(e_pts[:, 1].min()) - 5)
                ex1 = min(rw, int(e_pts[:, 0].max()) + 6)
                ey1 = min(rh, int(e_pts[:, 1].max()) + 6)
                if ex1 - ex0 > 6 and ey1 - ey0 > 4:
                    e_sub = roi[ey0:ey1, ex0:ex1]
                    e_u8 = np.zeros((ey1 - ey0, ex1 - ex0), dtype=np.uint8)
                    cv2.fillPoly(e_u8, [e_pts - np.array([ex0, ey0], dtype=np.int32)], 255)
                    e_alpha = cv2.GaussianBlur(e_u8, (5, 5), 0).astype(np.float32) * (0.45 * e_norm / 255.0)
                    blur_e = cv2.GaussianBlur(e_sub, (3, 3), 1.0)
                    crisp_e = cv2.addWeighted(e_sub, 1.45, blur_e, -0.45, 6.0 * e_norm)
                    roi[ey0:ey1, ex0:ex1] = cv2.blendLinear(
                        crisp_e, e_sub, e_alpha, cv2.subtract(1.0, e_alpha)
                    )

        out[y0:y1, x0:x1] = roi
        return out

    def populate_warps(
        self, warp: WarpField, obs: FaceObservation | None, cfg: AppConfig
    ) -> None:
        """Add symmetric V-face slimming, iris-centered eye enlargement, and nose refinement to WarpField."""
        if not cfg.beauty_enabled or obs is None or obs.landmarks is None:
            return

        pts = obs.landmarks[:, :2]
        n_pts = len(pts)
        face_w = max(24.0, float(np.linalg.norm(pts[454] - pts[234])))

        # 1. V-Line Face Slimming (multi-anchor cheek + jawline inward sculpt)
        if cfg.beauty_slim_face > 0:
            s_face = (cfg.beauty_slim_face / 100.0) * 0.22
            sculpt_pairs = [
                (234, 454, 4, 0.32, 0.55),
                (93, 323, 4, 0.34, 0.80),
                (132, 361, 2, 0.36, 1.00),
                (58, 288, 17, 0.35, 0.95),
                (172, 397, 152, 0.32, 0.78),
                (136, 365, 152, 0.28, 0.55),
            ]
            for l_idx, r_idx, tgt_idx, rad_k, w_k in sculpt_pairs:
                rad = face_w * rad_k
                tx, ty = float(pts[tgt_idx, 0]), float(pts[tgt_idx, 1])
                warp.add_local_translate(float(pts[l_idx, 0]), float(pts[l_idx, 1]), tx, ty, rad, s_face * w_k)
                warp.add_local_translate(float(pts[r_idx, 0]), float(pts[r_idx, 1]), tx, ty, rad, s_face * w_k)

        # 2. Iris-Centered Eye Enlargement
        if cfg.beauty_big_eyes > 0:
            s_eye = (cfg.beauty_big_eyes / 100.0) * 0.34
            eye_w_l = float(np.linalg.norm(pts[133] - pts[33]))
            eye_w_r = float(np.linalg.norm(pts[263] - pts[362]))
            if n_pts >= 478:
                lc = pts[IRIS_LEFT[0]]
                rc = pts[IRIS_RIGHT[0]]
            else:
                lc = pts[LEFT_EYE].mean(axis=0)
                rc = pts[RIGHT_EYE].mean(axis=0)
            warp.add_radial_scale(float(lc[0]), float(lc[1]), max(12.0, eye_w_l * 1.55), s_eye)
            warp.add_radial_scale(float(rc[0]), float(rc[1]), max(12.0, eye_w_r * 1.55), s_eye)

        # 3. Alar Nose Wing Refinement
        if cfg.beauty_slim_nose > 0:
            s_nose = (cfg.beauty_slim_nose / 100.0) * 0.24
            rad_n = max(10.0, face_w * 0.16)
            tx, ty = float(pts[4, 0]), float(pts[4, 1])
            warp.add_local_translate(float(pts[129, 0]), float(pts[129, 1]), tx, ty, rad_n, s_nose)
            warp.add_local_translate(float(pts[358, 0]), float(pts[358, 1]), tx, ty, rad_n, s_nose)
