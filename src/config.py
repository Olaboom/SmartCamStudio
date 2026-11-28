"""Configuration management with JSON persistence."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

if getattr(sys, "frozen", False):
    BUNDLE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    EXE_DIR = Path(sys.executable).resolve().parent
    # Prefer storing config.json beside the installed exe (e.g. D:\SmartCamStudio) if writable
    if os.access(EXE_DIR, os.W_OK):
        ROOT_DIR = EXE_DIR
    else:
        ROOT_DIR = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "SmartCamStudio"
        ROOT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR = BUNDLE_DIR / "models" if (BUNDLE_DIR / "models").exists() else EXE_DIR / "models"
    PRESETS_DIR = BUNDLE_DIR / "presets" if (BUNDLE_DIR / "presets").exists() else EXE_DIR / "presets"
    DRIVERS_DIR = BUNDLE_DIR / "drivers" if (BUNDLE_DIR / "drivers").exists() else EXE_DIR / "drivers"
else:
    ROOT_DIR = Path(__file__).resolve().parent.parent
    MODELS_DIR = ROOT_DIR / "models"
    PRESETS_DIR = ROOT_DIR / "presets"
    DRIVERS_DIR = ROOT_DIR / "drivers"

CONFIG_PATH = ROOT_DIR / "config.json"


@dataclass
class AppConfig:
    # Camera & Output
    camera_index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    lock_full_fps: bool = True   # Disable UVC low-light auto-exposure frame-rate halving (15 FPS bug)
    mirror: bool = True
    virtual_cam_enabled: bool = True

    # Microphone preferences only; capture never persists across app launches.
    mic_input: str = ""
    mic_denoise: bool = True

    # Camera Optimization (Enhancer)
    brightness: int = 0          # -50 .. +50
    contrast: int = 0            # -50 .. +50
    saturation: int = 0          # -50 .. +50
    temperature: int = 0         # -50 (cool) .. +50 (warm)
    auto_low_light: bool = True  # Auto-lift shadows in software when hardware shutter is capped at 1/30s
    skin_smooth: int = 0         # 0 .. 100 (global optical denoise; AI face smooth is beauty_smooth)
    sharpness: int = 15          # 0 .. 100

    # AI Portrait Beauty (478-Point FaceMesh Skin & Micro-Sculpting)
    beauty_enabled: bool = True
    beauty_preset: str = "natural"    # "off" | "natural" | "goddess" | "custom"
    beauty_smooth: int = 38           # 0 .. 100 (AI facial skin-mask smoothing)
    beauty_whiten: int = 22           # 0 .. 100 (cold-ivory skin brightening)
    beauty_rosy: int = 18             # 0 .. 100 (apple-cheek blush & natural lip vitality)
    beauty_slim_face: int = 25        # 0 .. 100 (V-line cheek/jaw slimming)
    beauty_big_eyes: int = 22         # 0 .. 100 (iris magnification & eye catchlight)
    beauty_slim_nose: int = 12        # 0 .. 100 (alar nose wing refinement)

    # Funny / Wacky AR Effects
    funny_mode: str = "none"          # "none" | "big_head" | "alien" | "clown_nose" | "wide_mouth" | "pinch_face" | "swirl" | "wave_mirror" | "toon_pop"
    funny_intensity: int = 65         # 10 .. 100

    # Auto-Framing (Tripod Settle-then-Lock Head Tracking)
    auto_frame_enabled: bool = True
    target_face_ratio: float = 0.36   # 0.20 .. 0.55
    max_zoom: float = 2.2             # 1.2 .. 3.0
    settle_delay: float = 0.50        # 0.15 .. 1.50s (wait until head is steady for N sec before reframing)
    deadzone_size: float = 0.10       # 0.04 .. 0.20  (10% comfort safe-zone: zero camera movement inside)
    tracking_smoothness: float = 0.16 # 0.04 (slow cinema glide) .. 0.35 (quick reframe)
    lead_room_enabled: bool = False   # Off by default so glancing left/right never sways the tripod
    show_face_box: bool = False       # Preview-only debug overlay

    # Background Replacement
    bg_mode: str = "blur"             # "none" | "blur" | "image" | "video" | "color"
    blur_strength: int = 45           # 5 .. 99
    bg_image_path: str = ""
    bg_video_path: str = ""
    bg_color_hex: str = "#1E293B"
    edge_feather: int = 1             # 0 .. 8
    rvm_downsample: float = 0.35      # 0.25 .. 0.50
    custom_backgrounds: list[str] = field(default_factory=list)

    def save(self, path: Path | None = None) -> None:
        target = path if path is not None else CONFIG_PATH
        try:
            payload = json.dumps(asdict(self), indent=2, ensure_ascii=False)
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(target)
        except Exception as exc:
            print(f"[Config] Failed to save config: {exc}")

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        target = path if path is not None else CONFIG_PATH
        cfg = cls()
        if target.exists():
            try:
                raw = json.loads(target.read_text(encoding="utf-8"))
                valid_fields = {f for f in cls.__dataclass_fields__}
                for k, v in raw.items():
                    if k in valid_fields:
                        setattr(cfg, k, v)
                # Migrate legacy global skin_smooth=20 when beauty fields were absent
                if "beauty_smooth" not in raw and raw.get("skin_smooth", 0) == 20:
                    cfg.skin_smooth = 0
            except Exception as exc:
                print(f"[Config] Failed to load config, using defaults: {exc}")

        default_img = PRESETS_DIR / "studio_slate.jpg"
        if not cfg.bg_image_path and default_img.exists():
            cfg.bg_image_path = str(default_img)
        return cfg
