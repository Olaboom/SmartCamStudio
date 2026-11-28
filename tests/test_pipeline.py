"""End-to-end automated verification & RTX 5080 GPU benchmark for SmartCam Studio."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.camera.capture import list_physical_cameras
from src.camera.virtual_out import VirtualCamOutput
from src.config import MODELS_DIR, PRESETS_DIR, AppConfig
from src.vision.auto_frame import AutoFramer
from src.vision.background import BackgroundComposer
from src.vision.enhancer import FrameEnhancer
from src.vision.matting import RVMMattingEngine


def run_verification() -> None:
    cfg = AppConfig.load()
    h, w = 720, 1280
    dummy = np.full((h, w, 3), (80, 95, 110), dtype=np.uint8)
    cv2.circle(dummy, (640, 320), 110, (185, 200, 225), -1)

    # 1. Enhancer test
    enhancer = FrameEnhancer()
    cfg.brightness = 12
    cfg.contrast = 10
    cfg.temperature = 15
    cfg.auto_low_light = True
    enhanced = enhancer.process(dummy, cfg)
    assert enhanced.shape == (h, w, 3) and enhanced.dtype == np.uint8
    print("[PASS] FrameEnhancer OK")

    # 2. RVM Matting GPU test & benchmark
    matting = RVMMattingEngine(MODELS_DIR / "rvm_mobilenetv3_fp32.onnx")
    print(f"[INFO] Active Matting Provider: {matting.provider_name}")
    assert matting.session is not None, "RVM ONNX session failed to load!"
    # Warmup
    for _ in range(3):
        matting.infer(enhanced, downsample_ratio=0.35)
    t0 = time.perf_counter()
    iters = 15
    for _ in range(iters):
        fgr, alpha = matting.infer(enhanced, downsample_ratio=0.35)
    avg_ms = ((time.perf_counter() - t0) / iters) * 1000.0
    assert fgr.shape == (h, w, 3) and alpha.shape == (h, w)
    print(f"[PASS] RVMMattingEngine OK — {avg_ms:.2f} ms/frame ({1000.0 / avg_ms:.1f} FPS theoretical)")

    # 3. Background Composer all modes
    composer = BackgroundComposer()
    for mode in ("none", "blur", "image", "color"):
        cfg.bg_mode = mode
        cfg.bg_image_path = str(PRESETS_DIR / "studio_slate.jpg")
        out = composer.compose(enhanced, fgr, alpha, cfg)
        assert out.shape == (h, w, 3) and out.dtype == np.uint8
    print("[PASS] BackgroundComposer (none/blur/image/color) OK")

    # 4. AutoFramer test
    framer = AutoFramer(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
    assert framer.detector is not None, "YuNet FaceDetectorYN failed to load!"
    # Simulate a detected face at typical webcam distance (130px tall in 720p) and verify smooth zoom convergence
    framer.last_face_box = (720, 240, 110, 130)
    framer._last_face_time = time.perf_counter()
    cfg.auto_frame_enabled = True
    for _ in range(10):
        framed, _ = framer.process(enhanced, cfg)
    assert framed.shape == (h, w, 3) and framer._cur_zoom > 1.25
    print(f"[PASS] AutoFramer OK (converged zoom={framer._cur_zoom:.2f}x)")

    # 5. VirtualCamOutput test (OBS Virtual Camera)
    vcam = VirtualCamOutput()
    opened = vcam.ensure_open(w, h, fps=30)
    print(f"[INFO] VirtualCam status: {vcam.status_text} (opened={opened})")
    if opened:
        vcam.send(framed, fps=30)
        vcam.close()
        print("[PASS] OBS Virtual Camera frame push OK")


if __name__ == "__main__":
    run_verification()
