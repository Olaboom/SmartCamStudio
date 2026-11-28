"""GPU-accelerated RobustVideoMatting (RVM) ONNX inference engine."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

from src.vision.ort_helper import create_gpu_ort_session


class RVMMattingEngine:
    """Temporal portrait matting with hair-strand alpha precision & SIMD planar BGR conversion."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.session: ort.InferenceSession | None = None
        self.provider_name: str = "未加载"
        self._rec: list[np.ndarray] = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]
        self._last_hw: tuple[int, int] = (0, 0)
        self._load_session()

    def _load_session(self) -> None:
        if not self.model_path.exists():
            self.provider_name = "模型缺失"
            return

        self.session, self.provider_name = create_gpu_ort_session(str(self.model_path))

    def reset_states(self) -> None:
        self._rec = [np.zeros((1, 1, 1, 1), dtype=np.float32) for _ in range(4)]

    def infer(
        self,
        frame_bgr: np.ndarray,
        downsample_ratio: float = 0.35,
        edge_feather: int = 1,
        decontaminate: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (foreground_bgr_uint8, alpha_HxW_float32_in_0_1)."""
        h, w = frame_bgr.shape[:2]
        if self.session is None:
            return frame_bgr, np.ones((h, w), dtype=np.float32)

        max_infer_w = 384 if downsample_ratio <= 0.38 else 512
        if w > max_infer_w:
            scale = max_infer_w / w
            iw = max(64, int(round(w * scale)) & ~1)
            ih = max(36, int(round(h * scale)) & ~1)
            eff_ds = 0.50
        else:
            iw, ih = w, h
            eff_ds = downsample_ratio

        if (ih, iw) != self._last_hw:
            if self._last_hw != (0, 0):
                # Re-initialize DirectML session on resolution/aspect change to avoid 4x dynamic-shape fallback penalty
                self._load_session()
            self.reset_states()
            self._last_hw = (ih, iw)

        # Single C++ multi-threaded resize + BGR->RGB + float32 [0,1] + NCHW layout
        src = cv2.dnn.blobFromImage(frame_bgr, 1.0 / 255.0, (iw, ih), swapRB=True, crop=False)
        ds = np.array([eff_ds], dtype=np.float32)

        fgr, pha, r1, r2, r3, r4 = self.session.run(
            None,
            {
                "src": src,
                "r1i": self._rec[0],
                "r2i": self._rec[1],
                "r3i": self._rec[2],
                "r4i": self._rec[3],
                "downsample_ratio": ds,
            },
        )
        self._rec = [r1, r2, r3, r4]

        alpha_small = pha[0, 0]
        if edge_feather > 0:
            k = max(3, (edge_feather * 2) | 1)
            alpha_small = cv2.GaussianBlur(alpha_small, (k, k), 0)

        alpha = (
            cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
            if (iw, ih) != (w, h)
            else alpha_small
        )

        if not decontaminate:
            return frame_bgr, alpha

        # Fast SIMD planar float32 RGB -> interleaved uint8 BGR (~0.1ms vs ~1.4ms in NumPy)
        fgr_planes = fgr[0]
        fgr_bgr_small = cv2.merge(
            [
                cv2.convertScaleAbs(fgr_planes[2], alpha=255.0),
                cv2.convertScaleAbs(fgr_planes[1], alpha=255.0),
                cv2.convertScaleAbs(fgr_planes[0], alpha=255.0),
            ]
        )
        if (iw, ih) != (w, h):
            fgr_bgr = cv2.resize(fgr_bgr_small, (w, h), interpolation=cv2.INTER_LINEAR)
            interior_mask = cv2.compare(alpha, 0.93, cv2.CMP_GT)
            cv2.copyTo(frame_bgr, interior_mask, fgr_bgr)
        else:
            fgr_bgr = fgr_bgr_small

        return fgr_bgr, alpha
