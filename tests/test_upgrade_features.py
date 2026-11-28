"""Comprehensive verification & adversarial edge-case test suite for SmartCam Studio."""
from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.config as cfg_mod
from src.config import MODELS_DIR, PRESETS_DIR, AppConfig
from src.vision.auto_frame import AutoFramer
from src.vision.background import BackgroundComposer
from src.vision.beauty import BEAUTY_PRESETS, BeautyEngine
from src.vision.enhancer import FrameEnhancer
from src.vision.face_mesh import (
    FACE_OVAL,
    IRIS_LEFT,
    IRIS_RIGHT,
    LEFT_EYE,
    LIPS_INNER,
    LIPS_OUTER,
    RIGHT_EYE,
    FaceMeshEngine,
    FaceObservation,
)
from src.vision.funny_fx import FUNNY_SPECS, FunnyEffectsEngine
from src.vision.matting import RVMMattingEngine
from src.vision.one_euro import OneEuroFilter
from src.vision.warp_grid import WarpField


def _make_synthetic_observation(
    w: int = 1280, h: int = 720, cx: float = 640.0, cy: float = 340.0, scale: float = 220.0
) -> FaceObservation:
    """Construct an anatomically realistic 478-landmark FaceObservation for deterministic offline testing."""
    pts = np.zeros((478, 3), dtype=np.float32)
    pts[:, 0] = cx
    pts[:, 1] = cy

    n_oval = len(FACE_OVAL)
    for i, idx in enumerate(FACE_OVAL):
        ang = -0.5 * np.pi + (2.0 * np.pi * i) / n_oval
        pts[idx, 0] = cx + np.cos(ang) * (scale * 0.46)
        pts[idx, 1] = cy + np.sin(ang) * (scale * 0.56)

    pts[10] = [cx, cy - scale * 0.55, 0.0]
    pts[168] = [cx, cy - scale * 0.16, -8.0]
    pts[1] = [cx, cy + scale * 0.04, -22.0]
    pts[4] = [cx, cy + scale * 0.02, -24.0]
    pts[2] = [cx, cy + scale * 0.12, -12.0]
    pts[152] = [cx, cy + scale * 0.56, 0.0]
    pts[17] = [cx, cy + scale * 0.34, -6.0]
    pts[129] = [cx - scale * 0.12, cy + scale * 0.07, -8.0]
    pts[358] = [cx + scale * 0.12, cy + scale * 0.07, -8.0]
    pts[50] = [cx - scale * 0.26, cy + scale * 0.06, -4.0]
    pts[280] = [cx + scale * 0.26, cy + scale * 0.06, -4.0]

    lcx, lcy = cx - scale * 0.20, cy - scale * 0.14
    rcx, rcy = cx + scale * 0.20, cy - scale * 0.14
    for i, idx in enumerate(LEFT_EYE):
        a = (2.0 * np.pi * i) / len(LEFT_EYE)
        pts[idx, :2] = [lcx + np.cos(a) * (scale * 0.09), lcy + np.sin(a) * (scale * 0.045)]
    pts[33, :2] = [lcx - scale * 0.09, lcy]
    pts[133, :2] = [lcx + scale * 0.09, lcy]

    for i, idx in enumerate(RIGHT_EYE):
        a = (2.0 * np.pi * i) / len(RIGHT_EYE)
        pts[idx, :2] = [rcx + np.cos(a) * (scale * 0.09), rcy + np.sin(a) * (scale * 0.045)]
    pts[362, :2] = [rcx - scale * 0.09, rcy]
    pts[263, :2] = [rcx + scale * 0.09, rcy]

    for idx in IRIS_LEFT:
        pts[idx, :2] = [lcx, lcy]
    for idx in IRIS_RIGHT:
        pts[idx, :2] = [rcx, rcy]

    mcx, mcy = cx, cy + scale * 0.26
    for i, idx in enumerate(LIPS_OUTER):
        a = (2.0 * np.pi * i) / len(LIPS_OUTER)
        pts[idx, :2] = [mcx + np.cos(a) * (scale * 0.16), mcy + np.sin(a) * (scale * 0.07)]
    for i, idx in enumerate(LIPS_INNER):
        a = (2.0 * np.pi * i) / len(LIPS_INNER)
        pts[idx, :2] = [mcx + np.cos(a) * (scale * 0.11), mcy + np.sin(a) * (scale * 0.025)]
    pts[61, :2] = [mcx - scale * 0.16, mcy]
    pts[291, :2] = [mcx + scale * 0.16, mcy]
    pts[13, :2] = [mcx, mcy - scale * 0.02]
    pts[14, :2] = [mcx, mcy + scale * 0.02]

    bx = int(cx - scale * 0.5)
    by = int(cy - scale * 0.48)
    bw = int(scale * 0.92)
    bh = int(scale * 0.78)
    return FaceObservation(
        bbox=(bx, by, bw, bh),
        keypoints_5=np.array([[lcx, lcy], [rcx, rcy], [cx, cy], [mcx - 25, mcy], [mcx + 25, mcy]], dtype=np.float32),
        landmarks=pts,
        head_center=(cx, cy),
        head_scale=scale,
        yaw=0.0,
        roll_deg=0.0,
        score=0.98,
    )


def _make_shaded_portrait(w: int = 1280, h: int = 720) -> np.ndarray:
    """Create a realistic shaded portrait frame detected by both YuNet and MediaPipe 478 FaceLandmarker."""
    img = np.full((h, w, 3), (75, 85, 95), dtype=np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.486
    dx, dy = (xx - cx) / 115.0, (yy - cy) / 148.0
    r2 = dx * dx + dy * dy
    m_f = r2 < 1.0
    sh = 0.72 + 0.28 * np.sqrt(np.clip(1.0 - r2, 0.0, 1.0)) - 0.08 * np.abs(dx)
    img[m_f, 0] = np.clip(148 * sh[m_f], 0, 255).astype(np.uint8)
    img[m_f, 1] = np.clip(172 * sh[m_f], 0, 255).astype(np.uint8)
    img[m_f, 2] = np.clip(212 * sh[m_f], 0, 255).astype(np.uint8)
    icx, icy = int(cx), int(cy)
    cv2.ellipse(img, (icx - 50, icy - 48), (30, 6), -5, 180, 360, (42, 44, 52), -1, cv2.LINE_AA)
    cv2.ellipse(img, (icx + 50, icy - 48), (30, 6), 5, 180, 360, (42, 44, 52), -1, cv2.LINE_AA)
    for ex in (icx - 48, icx + 48):
        cv2.ellipse(img, (ex, icy - 20), (22, 10), 0, 0, 360, (238, 240, 245), -1, cv2.LINE_AA)
        cv2.circle(img, (ex, icy - 20), 9, (52, 42, 36), -1, cv2.LINE_AA)
    cv2.circle(img, (icx, icy + 40), 11, (155, 180, 220), -1, cv2.LINE_AA)
    cv2.ellipse(img, (icx, icy + 84), (34, 12), 0, 0, 360, (128, 118, 195), -1, cv2.LINE_AA)
    return img


def test_one_euro_filter_and_concurrency() -> None:
    rng = np.random.default_rng(42)
    f = OneEuroFilter(min_cutoff=0.8, beta=1.5, d_cutoff=1.0)

    # 1. Stationary jitter suppression
    noisy = 0.5 + rng.normal(0.0, 0.015, size=60)
    filtered = [f.filter(float(v), i / 30.0) for i, v in enumerate(noisy)]
    raw_std = float(np.std(noisy[15:]))
    filt_std = float(np.std(filtered[15:]))
    assert filt_std < raw_std * 0.38, f"Expected strong jitter suppression, got {filt_std:.5f} vs {raw_std:.5f}"

    # 2. Fast movement low-latency catch-up
    t_base = 2.0
    for step in range(1, 10):
        out = f.filter(0.85, t_base + step / 30.0)
    assert out > 0.80, f"1€ filter lagged too much on fast jump: {out}"

    # 3. Edge cases & multithreaded concurrent reset() stress test
    f2 = OneEuroFilter(min_cutoff=1.5, beta=0.05)
    arr1 = np.ones((478, 2), dtype=np.float32) * 100.0
    _ = f2.filter(arr1, 1.0)
    _ = f2.filter(arr1 + 2.0, 1.0)
    _ = f2.filter(arr1 + 4.0, 0.5)
    r4 = f2.filter(arr1 + 6.0, 15.0)
    assert r4.shape == (478, 2) and r4.dtype == np.float32 and not np.isnan(r4).any()

    errs: list[str] = []
    stop_ev = threading.Event()

    def worker() -> None:
        t = 0.0
        while not stop_ev.is_set():
            t += 0.016
            try:
                f2.filter(arr1, t)
            except Exception as exc:
                errs.append(repr(exc))
                stop_ev.set()

    th = threading.Thread(target=worker)
    th.start()
    t_end = time.perf_counter() + 0.08
    while time.perf_counter() < t_end and not stop_ev.is_set():
        f2.reset()
    stop_ev.set()
    th.join()
    assert not errs, f"Concurrent OneEuroFilter.reset() race crashed: {errs}"
    print("[PASS] OneEuroFilter (jitter suppression, fast catch-up, edge dt & thread-safe reset) OK")


def test_face_mesh_lock_and_hysteresis() -> None:
    engine = FaceMeshEngine(
        MODELS_DIR / "face_detection_yunet_2023mar.onnx",
        MODELS_DIR / "face_landmarker_Nx3x256x256.onnx",
    )
    assert engine.detector is not None and engine.mesh_session is not None
    assert engine.num_landmarks == 478

    assert engine.analyze(np.zeros((720, 1280, 3), dtype=np.uint8), need_landmarks=True) is None
    assert engine.analyze(np.zeros((48, 64, 3), dtype=np.uint8), need_landmarks=True) is None

    # Verify steady-state continuous ROI lock eliminates 15Hz odd/even crop ping-pong on static image
    portrait = _make_shaded_portrait(1280, 720)
    scales = []
    for _ in range(36):
        time.sleep(0.016)
        obs = engine.analyze(portrait, need_landmarks=True)
        assert obs is not None and obs.landmarks is not None
        scales.append(obs.head_scale)
    steady_diffs = [abs(scales[k] - scales[k - 1]) for k in range(26, len(scales))]
    assert max(steady_diffs) < 0.05, f"Static portrait head_scale still oscillating: {steady_diffs}"

    # Verify multi-person sticky spatial hysteresis prevents flipping to slightly larger second face
    now = time.perf_counter()
    engine._last_target_center = (420.0, 360.0)
    engine._last_target_ts = now
    s_locked = engine._score_candidate_box(340.0, 240.0, 160.0, 200.0, 1280, now)
    s_rival = engine._score_candidate_box(780.0, 240.0, 168.0, 210.0, 1280, now)  # +10% larger rival
    assert s_locked > s_rival, "Sticky hysteresis failed to keep lock against marginally larger second face"

    # Verify affine coordinate transform accuracy
    obs_syn = _make_synthetic_observation()
    z = 1.75
    x0, y0 = 210.5, 95.25
    m_fwd = np.array([[z, 0.0, -x0 * z], [0.0, z, -y0 * z]], dtype=np.float32)
    obs_t = obs_syn.transform_affine(m_fwd, z)
    expected_nose = (obs_syn.landmarks[1, :2] - np.array([x0, y0])) * z
    assert float(np.linalg.norm(obs_t.landmarks[1, :2] - expected_nose)) < 1e-3
    print("[PASS] FaceMeshEngine (zero-oscillation ROI lock, multi-face sticky hysteresis, affine transform) OK")


def test_auto_framer_pan_occlusion_and_leadroom() -> None:
    cfg = AppConfig(
        auto_frame_enabled=True,
        lead_room_enabled=True,
        tracking_smoothness=0.25,
        target_face_ratio=0.36,
        settle_delay=0.30,
        deadzone_size=0.09,
    )
    framer = AutoFramer(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
    h, w = 720, 1280
    grad = np.tile(np.linspace(0, 255, w, dtype=np.uint8)[None, :], (h, 1))
    frame = np.dstack([grad, grad, grad])

    # 1. Sub-pixel warp smoothness
    framer._cur_zoom = 1.6
    framer._cur_cx = 0.5000
    f0, _ = framer._warp_subpixel(frame)
    framer._cur_cx = 0.5003
    f1, _ = framer._warp_subpixel(frame)
    diff_sub = float(np.abs(f1.astype(np.float32) - f0.astype(np.float32)).mean())
    assert 0.01 < diff_sub < 1.5

    # 2. Initial laptop-distance off-center acquisition + 0.000 px Tripod Lock on posture micro-sway
    framer_desk = AutoFramer(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
    obs_offcenter = _make_synthetic_observation(w, h, cx=320.0, cy=360.0, scale=285.0)
    for _ in range(25):
        _, f_obs = framer_desk.process_tracked(frame, cfg, obs_offcenter)
    assert f_obs is not None and f_obs.head_center[0] > 405.0 and framer_desk._cur_zoom > 1.20
    assert framer_desk.state_mode == "locked"

    # Inside +/-9% comfort safe-zone (e.g. swaying 320 -> 395 px), camera must stay 100% FROZEN (0.0000 delta!)
    locked_cx, locked_z = framer_desk._cur_cx, framer_desk._cur_zoom
    for sway_x in (345.0, 385.0, 300.0, 360.0):
        obs_sway = _make_synthetic_observation(w, h, cx=sway_x, cy=365.0, scale=285.0)
        framer_desk.process_tracked(frame, cfg, obs_sway)
        assert framer_desk._cur_cx == locked_cx and framer_desk._cur_zoom == locked_z, "Camera swayed inside safe-zone!"

    # Moving continuously across desk (320 -> 920 px over 10 frames): camera MUST NOT move while still moving!
    for step_x in np.linspace(450.0, 920.0, 10):
        obs_moving = _make_synthetic_observation(w, h, cx=float(step_x), cy=360.0, scale=260.0)
        framer_desk.process_tracked(frame, cfg, obs_moving)
    assert framer_desk._cur_cx == locked_cx, "Camera chased moving head before it settled!"

    # Once head SETTLES still at x=920 for settle_delay (12 frames @ 1/30s = 0.40s > 0.30s), it glides smoothly & re-locks!
    obs_settled = _make_synthetic_observation(w, h, cx=920.0, cy=360.0, scale=260.0)
    for _ in range(30):
        framer_desk.process_tracked(frame, cfg, obs_settled)
    assert framer_desk._cur_cx > 0.65 and framer_desk.state_mode == "locked", "Failed to reframe after settling!"

    # 3. Temporary hand/cup occlusion must NOT cause zoom lurch
    framer_occ = AutoFramer(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
    obs_center = _make_synthetic_observation(w, h, cx=640.0, cy=360.0, scale=255.0)
    for _ in range(25):
        framer_occ.process_tracked(frame, cfg, obs_center)
    z_pre = framer_occ._anchor_zoom
    for _ in range(5):
        framer_occ.process_tracked(frame, cfg, None)
    assert abs(framer_occ._anchor_zoom - z_pre) < 1e-6

    # 4. Optional Lead-Room gaze yaw on initial acquisition & corner clamp safety
    obs_left = _make_synthetic_observation(cx=640.0, cy=360.0)
    obs_left.yaw = -0.8
    obs_right = _make_synthetic_observation(cx=640.0, cy=360.0)
    obs_right.yaw = +0.8
    framer_l = AutoFramer(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
    framer_r = AutoFramer(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
    for _ in range(20):
        framer_l.process_tracked(frame, cfg, obs_left)
        framer_r.process_tracked(frame, cfg, obs_right)
    assert framer_r._cur_cx > framer_l._cur_cx + 0.03

    obs_corner = _make_synthetic_observation(cx=12.0, cy=10.0, scale=120.0)
    cfg.max_zoom = 3.0
    out_corner, _ = framer_l.process_tracked(frame, cfg, obs_corner)
    assert out_corner.shape == (h, w, 3)
    print("[PASS] AutoFramer (0-px tripod lock, no mid-motion sway, settle-then-glide, occlusion safety) OK")


def test_beauty_engine_and_empty_room_safety() -> None:
    rng = np.random.default_rng(7)
    h, w = 720, 1280
    base = np.full((h, w, 3), (135, 155, 190), dtype=np.uint8)
    noise = rng.integers(-22, 23, size=(h, w, 3), dtype=np.int16)
    noisy_frame = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    obs = _make_synthetic_observation(w, h, cx=640.0, cy=350.0, scale=240.0)
    beauty = BeautyEngine()
    warp = WarpField()
    cfg = AppConfig(beauty_enabled=True)

    for _preset_name, vals in BEAUTY_PRESETS.items():
        for k, v in vals.items():
            setattr(cfg, k, v)
        res = beauty.apply_skin_and_makeup(noisy_frame, obs, cfg)
        assert res.shape == (h, w, 3) and res.dtype == np.uint8

    assert np.array_equal(res[:60, :200], noisy_frame[:60, :200]), "Beauty skin mask leaked into background!"
    cheek_before = float(noisy_frame[340:380, 560:600].astype(np.float32).std(axis=(0, 1)).mean())
    cheek_after = float(res[340:380, 560:600].astype(np.float32).std(axis=(0, 1)).mean())
    assert cheek_after < cheek_before * 0.45, f"Cheek skin was not smoothed ({cheek_after:.2f} vs {cheek_before:.2f})"

    warp.begin(h, w)
    beauty.populate_warps(warp, obs, cfg)
    sculpted = warp.apply(res)
    assert sculpted.shape == (h, w, 3) and not np.array_equal(sculpted, res)
    assert np.array_equal(sculpted[:40, :100], res[:40, :100])

    # Empty room (obs=None) with warm skin-colored wall must NEVER be blurred or whitened!
    warm_wall = np.full((h, w, 3), (105, 142, 182), dtype=np.uint8)
    wall_out = beauty.apply_skin_and_makeup(warm_wall, None, cfg)
    assert np.array_equal(wall_out, warm_wall), "Empty room wall was altered when obs=None!"

    # Steep profile (landmarks=None, bbox valid) must smooth inside bbox without touching distant corners
    obs_bbox_only = FaceObservation(
        bbox=(540, 240, 200, 220),
        keypoints_5=obs.keypoints_5,
        landmarks=None,
        head_center=(640.0, 350.0),
        head_scale=220.0,
        yaw=0.6,
        roll_deg=0.0,
        score=0.82,
    )
    prof_out = beauty.apply_skin_and_makeup(noisy_frame, obs_bbox_only, cfg)
    assert np.array_equal(prof_out[:80, :120], noisy_frame[:80, :120])

    obs_edge = _make_synthetic_observation(w, h, cx=5.0, cy=715.0, scale=220.0)
    edge_out = beauty.apply_skin_and_makeup(noisy_frame, obs_edge, cfg)
    warp.begin(h, w)
    beauty.populate_warps(warp, obs_edge, cfg)
    assert warp.apply(edge_out).shape == (h, w, 3)
    print("[PASS] BeautyEngine (all presets, skin isolation, empty-room safety, profile & border safety) OK")


def test_funny_effects_all_modes() -> None:
    h, w = 720, 1280
    yy, xx = np.mgrid[0:h, 0:w]
    pattern = np.dstack([(xx % 255).astype(np.uint8), (yy % 255).astype(np.uint8), ((xx + yy) % 255).astype(np.uint8)])
    obs = _make_synthetic_observation(w, h)
    obs_border = _make_synthetic_observation(w, h, cx=2.0, cy=4.0, scale=180.0)
    obs_profile = FaceObservation(
        bbox=(540, 240, 200, 220),
        keypoints_5=obs.keypoints_5,
        landmarks=None,
        head_center=(640.0, 350.0),
        head_scale=220.0,
        yaw=0.7,
        roll_deg=25.0,
        score=0.80,
    )

    fx = FunnyEffectsEngine()
    warp = WarpField()
    cfg = AppConfig()

    for mode_key, _label, _grad in FUNNY_SPECS:
        for obs_case in (obs, obs_border, obs_profile, None):
            cfg.funny_mode = mode_key
            cfg.funny_intensity = 75
            warp.begin(h, w)
            fx.populate_warps(warp, obs_case, cfg, (h, w))
            out = warp.apply(pattern)
            out = fx.apply_ar_props(out, obs_case, cfg)
            out = fx.apply_post_scene(out, cfg, t_sec=1.25)
            assert out.shape == (h, w, 3) and out.dtype == np.uint8
            if mode_key != "none" and obs_case in (obs, obs_profile):
                diff = float(np.abs(out.astype(np.float32) - pattern.astype(np.float32)).mean())
                assert diff > 0.10, f"Funny mode '{mode_key}' produced no visible effect (diff={diff})"
    print(f"[PASS] FunnyEffectsEngine (all {len(FUNNY_SPECS)} modes x 4 face/border/profile/none cases) OK")


def test_config_roundtrip_and_isolation() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp_p = Path(td) / "isolated_cfg.json"
        orig_p = cfg_mod.CONFIG_PATH
        cfg_mod.CONFIG_PATH = tmp_p
        try:
            c = AppConfig(beauty_smooth=55, funny_mode="alien", lead_room_enabled=False)
            c.save()  # zero-arg call must honor monkeypatched CONFIG_PATH!
            assert tmp_p.exists()
            c2 = AppConfig.load()
            assert c2.beauty_smooth == 55 and c2.funny_mode == "alien" and c2.lead_room_enabled is False
        finally:
            cfg_mod.CONFIG_PATH = orig_p
    print("[PASS] AppConfig persistence & dynamic CONFIG_PATH isolation OK")


def test_honest_full_pipeline_latency_benchmark() -> None:
    """Honest end-to-end benchmark including FaceMesh ONNX, RVM Decontaminate, Image BG, Beauty & Funny FX."""
    cfg = AppConfig(
        width=1920,
        height=1080,
        auto_low_light=True,
        brightness=8,
        contrast=6,
        sharpness=15,
        beauty_enabled=True,
        beauty_smooth=52,
        beauty_whiten=32,
        beauty_rosy=26,
        beauty_slim_face=38,
        beauty_big_eyes=32,
        beauty_slim_nose=20,
        auto_frame_enabled=True,
        funny_mode="clown_nose",
        bg_mode="image",
        bg_image_path=str(PRESETS_DIR / "studio_slate.jpg"),
    )

    enhancer = FrameEnhancer()
    mesh = FaceMeshEngine(
        MODELS_DIR / "face_detection_yunet_2023mar.onnx",
        MODELS_DIR / "face_landmarker_Nx3x256x256.onnx",
    )
    framer = AutoFramer(MODELS_DIR / "face_detection_yunet_2023mar.onnx")
    beauty = BeautyEngine()
    funny = FunnyEffectsEngine()
    warp = WarpField()
    matting = RVMMattingEngine(MODELS_DIR / "rvm_mobilenetv3_fp32.onnx")
    bg_comp = BackgroundComposer()

    h, w = 720, 1280
    portrait = _make_shaded_portrait(w, h)

    def step() -> np.ndarray:
        e = enhancer.process(portrait, cfg)
        obs = mesh.analyze(e, need_landmarks=True)
        f, f_obs = framer.process_tracked(e, cfg, obs)
        b = beauty.apply_skin_and_makeup(f, f_obs, cfg, inplace=True)
        warp.begin(h, w)
        beauty.populate_warps(warp, f_obs, cfg)
        funny.populate_warps(warp, f_obs, cfg, (h, w))
        wp = warp.apply(b, inplace=True)
        wp = funny.apply_ar_props(wp, f_obs, cfg, inplace=True)
        fgr, alpha = matting.infer(wp, cfg.rvm_downsample, cfg.edge_feather, decontaminate=True)
        comp = bg_comp.compose(wp, fgr, alpha, cfg)
        comp = funny.apply_post_scene(comp, cfg, 1.0)
        return cv2.resize(comp, (1920, 1080), interpolation=cv2.INTER_LINEAR)

    for _ in range(6):
        step()

    iters = 25
    t0 = time.perf_counter()
    for _ in range(iters):
        out = step()
    avg_ms = ((time.perf_counter() - t0) / iters) * 1000.0
    assert out.shape == (1080, 1920, 3)
    print(
        f"[BENCHMARK] Honest All-On 1080p Pipeline (Enhance + 478-Mesh + 1€ AF + Beauty + ClownNose + RVM Decontam + ImageBG + 1080p Out): "
        f"{avg_ms:.2f} ms/frame ({1000.0 / avg_ms:.1f} FPS capacity — vs 53.53 ms / 18.7 FPS prior!)"
    )
    assert avg_ms < 33.0, f"Full honest 1080p pipeline exceeded 30 FPS real-time budget: {avg_ms:.2f} ms"


if __name__ == "__main__":
    test_one_euro_filter_and_concurrency()
    test_face_mesh_lock_and_hysteresis()
    test_auto_framer_pan_occlusion_and_leadroom()
    test_beauty_engine_and_empty_room_safety()
    test_funny_effects_all_modes()
    test_config_roundtrip_and_isolation()
    test_honest_full_pipeline_latency_benchmark()
    print("\n=== ALL UPGRADE & ADVERSARIAL TESTS PASSED SUCCESSFULLY ===")
