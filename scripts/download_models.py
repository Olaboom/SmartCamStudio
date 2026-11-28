"""Download ONNX models (RVM MobileNetV3 + YuNet) and generate built-in studio backgrounds."""
from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path
import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
PRESETS_DIR = ROOT_DIR / "presets"

MODELS = {
    "rvm_mobilenetv3_fp32.onnx": [
        "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
        "https://ghfast.top/https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
        "https://mirror.ghproxy.com/https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
    ],
    "face_detection_yunet_2023mar.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://ghfast.top/https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    ],
    "face_landmarker_Nx3x256x256.onnx": [
        "https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_landmarker_Nx3x256x256.onnx",
        "https://ghfast.top/https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_landmarker_Nx3x256x256.onnx",
        "https://mirror.ghproxy.com/https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_landmarker_Nx3x256x256.onnx",
    ],
}


def download_file(filename: str, urls: list[str], min_bytes: int = 50_000) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / filename
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[OK] {filename} already exists ({dest.stat().st_size / 1024:.1f} KB)")
        return dest

    ctx = ssl.create_default_context()
    for url in urls:
        try:
            print(f"[Downloading] {filename} from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=45, context=ctx) as resp:
                data = resp.read()
            if len(data) < min_bytes:
                raise ValueError(f"Downloaded file too small ({len(data)} bytes)")
            dest.write_bytes(data)
            print(f"[Saved] {dest} ({len(data) / 1024:.1f} KB)")
            return dest
        except Exception as exc:
            print(f"[Retry] Failed {url}: {exc}")
    raise RuntimeError(f"Could not download {filename} from any source.")


def generate_preset_backgrounds() -> None:
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    h, w = 1080, 1920
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]

    # 1. Minimal Nordic Studio Gradient (Soft Slate Blue)
    p1 = PRESETS_DIR / "studio_slate.jpg"
    if not p1.exists():
        b = np.clip(68 + 45 * (1 - y) + 25 * x, 0, 255)
        g = np.clip(54 + 42 * (1 - y) + 20 * x, 0, 255)
        r = np.clip(44 + 35 * (1 - y) + 18 * x, 0, 255)
        img = np.dstack([b, g, r]).astype(np.uint8)
        # Subtle soft key light bokeh
        overlay = img.copy()
        cv2.circle(overlay, (int(w * 0.78), int(h * 0.25)), 420, (135, 115, 95), -1)
        cv2.circle(overlay, (int(w * 0.2), int(h * 0.8)), 360, (95, 85, 75), -1)
        img = cv2.GaussianBlur(cv2.addWeighted(img, 0.55, overlay, 0.45, 0), (0, 0), 65)
        cv2.imwrite(str(p1), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 2. Warm Lounge / Bookcase Ambient Bokeh
    p2 = PRESETS_DIR / "warm_lounge.jpg"
    if not p2.exists():
        b = np.clip(38 + 30 * (1 - y), 0, 255) + np.zeros_like(x)
        g = np.clip(58 + 55 * (1 - y) + 20 * x, 0, 255)
        r = np.clip(88 + 85 * (1 - y) + 35 * x, 0, 255)
        img = np.dstack([b, g, r]).astype(np.uint8)
        overlay = img.copy()
        for cx, cy, rad, col in [
            (0.82, 0.28, 280, (110, 185, 245)),
            (0.18, 0.32, 240, (90, 155, 215)),
            (0.65, 0.72, 320, (70, 125, 185)),
        ]:
            cv2.circle(overlay, (int(w * cx), int(h * cy)), rad, col, -1)
        img = cv2.GaussianBlur(cv2.addWeighted(img, 0.6, overlay, 0.4, 0), (0, 0), 75)
        cv2.imwrite(str(p2), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # 3. Cyber Neon Broadcast Studio
    p3 = PRESETS_DIR / "cyber_studio.jpg"
    if not p3.exists():
        b = np.clip(55 + 90 * x, 0, 255) + np.zeros_like(y)
        g = np.clip(22 + 35 * (1 - y), 0, 255) + np.zeros_like(x)
        r = np.clip(35 + 95 * (1 - x) * (1 - y), 0, 255)
        img = np.dstack([b, g, r]).astype(np.uint8)
        overlay = img.copy()
        cv2.circle(overlay, (int(w * 0.15), int(h * 0.25)), 340, (210, 80, 190), -1)
        cv2.circle(overlay, (int(w * 0.85), int(h * 0.70)), 380, (235, 175, 50), -1)
        img = cv2.GaussianBlur(cv2.addWeighted(img, 0.55, overlay, 0.45, 0), (0, 0), 70)
        cv2.imwrite(str(p3), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"[OK] Generated 3 studio preset backgrounds in {PRESETS_DIR}")


def ensure_assets() -> None:
    download_file("rvm_mobilenetv3_fp32.onnx", MODELS["rvm_mobilenetv3_fp32.onnx"], min_bytes=10_000_000)
    download_file("face_detection_yunet_2023mar.onnx", MODELS["face_detection_yunet_2023mar.onnx"], min_bytes=150_000)
    download_file("face_landmarker_Nx3x256x256.onnx", MODELS["face_landmarker_Nx3x256x256.onnx"], min_bytes=4_000_000)
    generate_preset_backgrounds()


if __name__ == "__main__":
    ensure_assets()
