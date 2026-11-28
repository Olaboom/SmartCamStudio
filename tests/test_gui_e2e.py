"""End-to-end PySide6 GUI + Direct NV12 Worker Decode + GPU Pipeline + OBS VCam Hot-Switch test."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QVideoFrame
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.config as cfg_mod
from src.config import AppConfig
from src.ui.main_window import MainWindow


def run_gui_e2e() -> None:
    real_cfg_path = cfg_mod.CONFIG_PATH
    real_before = real_cfg_path.read_bytes() if real_cfg_path.exists() else None

    with tempfile.TemporaryDirectory() as td:
        tmp_cfg_path = Path(td) / "test_config.json"
        cfg_mod.CONFIG_PATH = tmp_cfg_path

        try:
            app = QApplication.instance() or QApplication([])
            cfg = AppConfig(width=1280, height=720, fps=30, bg_mode="blur", beauty_enabled=True)
            cfg.save()

            win = MainWindow(cfg)
            assert win.btn_vcam.objectName() == "TallyOff", "ON AIR shown before the output opens"
            assert not win.processor.isRunning(), "Camera processing started before user confirmation"
            with patch.object(win.camera, "start_device", return_value=False):
                win.btn_camera.click()
            win.show()

            test_bgr = np.full((720, 1280, 3), (90, 105, 120), dtype=np.uint8)
            cv2.ellipse(test_bgr, (640, 340), (110, 145), 0, 0, 360, (145, 168, 205), -1)
            cv2.circle(test_bgr, (600, 310), 14, (45, 45, 50), -1)
            cv2.circle(test_bgr, (680, 310), 14, (45, 45, 50), -1)
            cv2.ellipse(test_bgr, (640, 405), (36, 16), 0, 0, 180, (95, 90, 185), -1)
            test_bgra = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2BGRA)
            src_qimg = QImage(test_bgra.data, 1280, 720, 1280 * 4, QImage.Format.Format_RGB32).copy()

            results = {"frames": 0, "fmt": "", "last_stats": None, "proc_ms_samples": [], "beauty_ux_ok": False}
            orig_cb = win._on_frame_ready

            def wrapped_cb(qimg: QImage, stats: dict) -> None:
                results["frames"] += 1
                results["fmt"] = qimg.format().name
                results["last_stats"] = stats
                results["proc_ms_samples"].append(float(stats["proc_ms"]))
                orig_cb(qimg, stats)
                expected_tally = "TallyOn" if stats["vcam_active"] and win.cfg.virtual_cam_enabled else "TallyOff"
                assert win.btn_vcam.objectName() == expected_tally

            win.processor.frame_ready.disconnect(win._on_frame_ready)
            win.processor.frame_ready.connect(wrapped_cb)

            synthetic_mode = [False]
            feeder = QTimer(win)
            feeder.setInterval(30)

            def start_synthetic_if_shutter_closed() -> None:
                if win.camera._frame_seq == 0 or win.camera.last_error:
                    synthetic_mode[0] = True
                feeder.start()

            def feed_tick() -> None:
                if synthetic_mode[0]:
                    win.camera._on_video_frame(QVideoFrame(src_qimg))

            feeder.timeout.connect(feed_tick)
            QTimer.singleShot(300, start_synthetic_if_shutter_closed)

            def verify_beauty_off_restore_ux() -> None:
                win.nav_bar._select("beauty")
                win._apply_beauty_preset("off")
                assert not win.cfg.beauty_enabled and win.btn_beauty_pill.text() == "AI 美颜：关闭"
                # Turning AI Beauty back ON after 'off' must auto-restore 'natural' preset!
                win._set_beauty_enabled(True)
                assert win.cfg.beauty_enabled and win.cfg.beauty_smooth == 38
                assert win.btn_beauty_pill.text() == "AI 美颜：开启"
                results["beauty_ux_ok"] = True

            # Exercise all 5 tabs, beauty off->on UX, funny modes, mirror toggle, and 720p<->1080p VCam hot-switch
            QTimer.singleShot(450, verify_beauty_off_restore_ux)
            QTimer.singleShot(700, lambda: win._apply_beauty_preset("goddess"))
            QTimer.singleShot(950, lambda: (win.nav_bar._select("funny"), win._activate_funny_mode("big_head")))
            QTimer.singleShot(1200, lambda: win._activate_funny_mode("clown_nose"))
            QTimer.singleShot(1450, lambda: win._activate_funny_mode("wave_mirror"))
            QTimer.singleShot(1700, lambda: (win._activate_funny_mode("toon_pop"), win._on_mirror_toggled(False)))
            def select_test_resolution(index: int) -> None:
                with patch.object(win.camera, "start_device", return_value=False):
                    win.combo_res.setCurrentIndex(index)

            QTimer.singleShot(1950, lambda: (win._on_mirror_toggled(True), select_test_resolution(1)))  # 1080p
            QTimer.singleShot(
                2300,
                lambda: (
                    select_test_resolution(0),  # back to 720p
                    win._activate_funny_mode("none"),
                    win._apply_beauty_preset("natural"),
                    win.nav_bar._select("af"),
                    win._set_autoframe(True),
                ),
            )
            QTimer.singleShot(2550, lambda: win.nav_bar._select("color"))
            QTimer.singleShot(2950, lambda: (feeder.stop(), win.request_quit(), app.quit()))

            app.exec()

            med_ms = float(np.median(results["proc_ms_samples"][5:])) if len(results["proc_ms_samples"]) > 5 else 999.0
            print(
                f"[INFO] E2E GUI rendered {results['frames']} frames | fmt={results['fmt']} | synthetic_feed={synthetic_mode[0]} | median_proc_ms={med_ms:.2f}ms"
            )
            print(f"[INFO] Final telemetry: {results['last_stats']}")
            assert results["beauty_ux_ok"], "Beauty off->on auto-restore UX check failed"
            assert results["frames"] >= 28, f"Expected >=28 rendered preview frames, got {results['frames']}"
            assert results["fmt"] == "Format_RGB32", f"Expected Format_RGB32, got {results['fmt']}"
            # Account for background GPU load (e.g. remote desktop encoder) & nighttime 15 FPS camera P-state dips
            cam_fps = float(results["last_stats"]["fps"]) if results["last_stats"] else 30.0
            budget_ms = 38.0 if cam_fps >= 24.0 else 45.0
            assert med_ms < budget_ms, f"Expected steady-state median proc_ms < {budget_ms}ms, got {med_ms:.2f}ms"
            if real_before is not None:
                assert real_cfg_path.read_bytes() == real_before, "E2E test leaked writes to real config.json!"
            print("[PASS] Full E2E MainWindow + Direct NV12 Decode + VCam Hot-Switch + Config Isolation OK!")
        finally:
            cfg_mod.CONFIG_PATH = real_cfg_path


if __name__ == "__main__":
    run_gui_e2e()
