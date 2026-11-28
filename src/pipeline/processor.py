"""High-throughput GPU/SIMD background video processing pipeline for SmartCam Studio."""
from __future__ import annotations

import time
import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from src.camera.capture import QtCameraCapture
from src.camera.virtual_out import VirtualCamOutput
from src.config import MODELS_DIR, AppConfig
from src.vision.auto_frame import AutoFramer
from src.vision.background import BackgroundComposer
from src.vision.beauty import BeautyEngine
from src.vision.enhancer import FrameEnhancer
from src.vision.face_mesh import FaceMeshEngine
from src.vision.funny_fx import FunnyEffectsEngine
from src.vision.matting import RVMMattingEngine
from src.vision.warp_grid import WarpField


class VideoProcessor(QThread):
    """Processes live frames: Enhance -> 478-pt Mesh -> 1€ AutoFrame -> Beauty+Funny -> RVM Matting -> VCam."""

    MAX_WORK_W = 1280
    frame_ready = Signal(QImage, dict)

    def __init__(self, cfg: AppConfig, camera_source: QtCameraCapture) -> None:
        super().__init__()
        self.cfg = cfg
        self.camera_source = camera_source
        self.compare_raw = False
        self.preview_visible = True
        self._ui_frame_inflight = False
        self._ui_inflight_since = 0.0
        self._pending_full_reset = False
        self._pending_mesh_reset = False

        self.enhancer = FrameEnhancer()
        self.face_mesh = FaceMeshEngine(
            MODELS_DIR / "face_detection_yunet_2023mar.onnx",
            MODELS_DIR / "face_landmarker_Nx3x256x256.onnx",
        )
        self.auto_framer = AutoFramer(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
        self.beauty = BeautyEngine()
        self.funny_fx = FunnyEffectsEngine()
        self.warp_field = WarpField()
        self.matting = RVMMattingEngine(MODELS_DIR / "rvm_mobilenetv3_fp32.onnx")
        self.bg_composer = BackgroundComposer()
        self.vcam = VirtualCamOutput()

    def mark_ui_frame_consumed(self) -> None:
        self._ui_frame_inflight = False

    def reset_temporal_states(self) -> None:
        """Thread-safe deferred reset of RVM recurrent states, 478-pt mesh & 1€ trajectory filters."""
        self._pending_full_reset = True

    def request_mesh_reset(self) -> None:
        """Thread-safe deferred reset of FaceMesh temporal ROI lock (e.g. when mirror is toggled)."""
        self._pending_mesh_reset = True

    def stop(self) -> None:
        self.requestInterruption()
        self.wait(2500)

    def _compute_work_size(self, raw_w: int, raw_h: int) -> tuple[int, int]:
        """Cap internal vision work canvas at 720p-equivalent (<=1280w) for >45 FPS even on 1080p/4K sensors."""
        tgt_w, tgt_h = self.cfg.width, self.cfg.height
        aspect = tgt_w / max(tgt_h, 1)
        cap_w = min(raw_w, tgt_w, self.MAX_WORK_W) & ~1
        cap_w = max(64, cap_w)
        cap_h = max(36, int(round(cap_w / aspect)) & ~1)
        if cap_h > raw_h:
            cap_h = max(36, raw_h & ~1)
            cap_w = max(64, int(round(cap_h * aspect)) & ~1)
        return cap_w, cap_h

    def _is_beauty_active(self) -> bool:
        return bool(
            self.cfg.beauty_enabled
            and (
                self.cfg.beauty_smooth > 0
                or self.cfg.beauty_whiten > 0
                or self.cfg.beauty_rosy > 0
                or self.cfg.beauty_slim_face > 0
                or self.cfg.beauty_big_eyes > 0
                or self.cfg.beauty_slim_nose > 0
            )
        )

    def _needs_face_perception(self) -> tuple[bool, bool, bool]:
        """Return (need_detection, need_dense_478_landmarks, beauty_active)."""
        beauty_active = self._is_beauty_active()
        funny_face = self.cfg.funny_mode not in ("none", "wave_mirror", "toon_pop")
        need_lmk = beauty_active or funny_face or self.cfg.auto_frame_enabled
        need_det = need_lmk or self.cfg.show_face_box
        return need_det, need_lmk, beauty_active

    def run(self) -> None:
        fps_ema = float(self.cfg.fps)
        last_tick = time.perf_counter()
        t_origin = last_tick
        last_seq = -1
        black_streak = 0

        while not self.isInterruptionRequested():
            if not self.cfg.virtual_cam_enabled and self.vcam.active:
                self.vcam.close()

            if self._pending_full_reset:
                self._pending_full_reset = False
                self._pending_mesh_reset = False
                self.matting.reset_states()
                self.face_mesh.reset()
                self.auto_framer.reset()
            elif self._pending_mesh_reset:
                self._pending_mesh_reset = False
                self.face_mesh.reset()

            raw, seq = self.camera_source.read_latest()
            if raw is None or seq == last_seq:
                self.camera_source.wait_for_frame(0.025)
                continue
            last_seq = seq
            loop_start = time.perf_counter()

            # Detect closed privacy shutter
            if float(raw[::8, ::8].mean()) < 2.0:
                black_streak += 1
            else:
                black_streak = 0
            cam_warning = "镜头画面全黑：请检查笔记本侧面摄像头电控开关或 Fn+F10 隐私键" if black_streak > 20 else ""

            raw_h, raw_w = raw.shape[:2]
            work_w, work_h = self._compute_work_size(raw_w, raw_h)
            work = (
                cv2.resize(raw, (work_w, work_h), interpolation=cv2.INTER_AREA)
                if (raw_w, raw_h) != (work_w, work_h)
                else raw
            )

            beauty_active = self._is_beauty_active()
            if self.compare_raw:
                stage_out = cv2.flip(work, 1) if self.cfg.mirror else work
                framed_obs = None
            else:
                # 1. Optical Exposure, Adaptive Low-Light LUT & Crisp USM
                enhanced = self.enhancer.process(work, self.cfg)

                # 2. Unified YuNet + Continuous 478-pt 3D FaceMesh Perception
                need_det, need_lmk, beauty_active = self._needs_face_perception()
                obs = self.face_mesh.analyze(enhanced, need_landmarks=need_lmk) if need_det else None

                # 3. 1€ Filter + Soft-Deadband + Gimbal Pan-Zoom Sub-Pixel Auto-Framing
                framed, framed_obs = self.auto_framer.process_tracked(enhanced, self.cfg, obs)

                # 4. AI Skin-Masked Smoothing, Cold-Ivory Whitening, Blush/Lips & Eye Sparkle
                beautified = self.beauty.apply_skin_and_makeup(
                    framed, framed_obs, self.cfg, inplace=(framed is not raw)
                )

                # 5. Fused Single-Pass ROI Liquify Warp (Beauty Sculpting + Funny AR Face Warps)
                self.warp_field.begin(work_h, work_w)
                self.beauty.populate_warps(self.warp_field, framed_obs, self.cfg)
                self.funny_fx.populate_warps(self.warp_field, framed_obs, self.cfg, (work_h, work_w))
                warped = self.warp_field.apply(beautified, inplace=(beautified is not raw))
                warped = self.funny_fx.apply_ar_props(
                    warped, framed_obs, self.cfg, inplace=(warped is not raw)
                )

                # 6. GPU Hair-Strand Portrait Matting + SIMD Background Composition
                if self.cfg.bg_mode != "none":
                    fgr, alpha = self.matting.infer(
                        warped,
                        downsample_ratio=self.cfg.rvm_downsample,
                        edge_feather=self.cfg.edge_feather,
                        decontaminate=(self.cfg.bg_mode != "blur"),
                    )
                    composed = self.bg_composer.compose(warped, fgr, alpha, self.cfg)
                else:
                    if self.bg_composer._video_cap is not None:
                        self.bg_composer.release()
                    composed = warped

                # 7. Full-Scene Artistic / Funhouse Effects (Wave Mirror / Comic Pop-Art)
                stage_out = self.funny_fx.apply_post_scene(composed, self.cfg, loop_start - t_origin)

            # 8. Output to OBS Virtual Camera (upscaling cleanly at final step if 1080p VCam requested)
            if self.isInterruptionRequested():
                break
            if (work_w, work_h) != (self.cfg.width, self.cfg.height):
                final_vcam = cv2.resize(stage_out, (self.cfg.width, self.cfg.height), interpolation=cv2.INTER_LINEAR)
            else:
                final_vcam = stage_out

            if self.cfg.virtual_cam_enabled:
                self.vcam.send(final_vcam, fps=self.cfg.fps)
            elif self.vcam.active:
                self.vcam.close()

            proc_ms = (time.perf_counter() - loop_start) * 1000.0
            now = time.perf_counter()
            dt = max(now - last_tick, 1e-4)
            last_tick = now
            fps_ema = 0.88 * fps_ema + 0.12 * min(1.0 / dt, 120.0)

            # 9. Zero-Backlog Native RGB32 Preview Handoff (skipped when minimized to tray)
            if not self.preview_visible:
                continue
            if self._ui_frame_inflight and (now - self._ui_inflight_since < 0.25):
                continue

            preview_bgr = stage_out
            if self.cfg.show_face_box and framed_obs is not None and not self.compare_raw:
                preview_bgr = stage_out.copy()
                fx, fy, fw, fh = framed_obs.bbox
                cv2.rectangle(preview_bgr, (fx, fy), (fx + fw, fy + fh), (11, 158, 245), 2, cv2.LINE_AA)
                if framed_obs.landmarks is not None:
                    for idx in (468, 473, 4, 33, 263, 61, 291):
                        if idx < len(framed_obs.landmarks):
                            px, py = int(framed_obs.landmarks[idx, 0]), int(framed_obs.landmarks[idx, 1])
                            cv2.circle(preview_bgr, (px, py), 2, (129, 185, 16), -1, cv2.LINE_AA)

            ph, pw = preview_bgr.shape[:2]
            if pw > 960:
                scale_p = 960.0 / pw
                pw_s, ph_s = 960, max(36, int(round(ph * scale_p)))
                preview_bgr = cv2.resize(preview_bgr, (pw_s, ph_s), interpolation=cv2.INTER_AREA)
                ph, pw = ph_s, pw_s

            bgra = cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2BGRA)
            qimg = QImage(bgra.data, pw, ph, pw * 4, QImage.Format.Format_RGB32)
            qimg._keepalive = bgra  # type: ignore[attr-defined]

            stats = {
                "fps": fps_ema,
                "proc_ms": proc_ms,
                "provider": self.matting.provider_name,
                "vcam_active": self.vcam.active,
                "vcam_status": self.vcam.status_text,
                "zoom": self.auto_framer._cur_zoom,
                "af_state": self.auto_framer.state_mode,
                "cam_warning": cam_warning,
                "beauty_on": beauty_active,
                "funny_mode": self.cfg.funny_mode,
            }
            self._ui_frame_inflight = True
            self._ui_inflight_since = now
            self.frame_ready.emit(qimg, stats)

        self.vcam.close()
        self.bg_composer.release()
