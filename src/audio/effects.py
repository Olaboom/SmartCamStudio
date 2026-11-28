"""Block-based microphone effects, applied after noise suppression."""
from __future__ import annotations

import numpy as np

from src.audio.denoise import FRAME_SIZE

OVERDRIVE_PEAK = 0.28


class MicOverdrive:
    def __init__(self) -> None:
        self._active = False
        self._wet = np.empty(FRAME_SIZE, dtype=np.float32)
        self._blend = np.empty_like(self._wet)
        self._fade_in = np.linspace(0, 1, FRAME_SIZE, dtype=np.float32)
        self._fade_out = self._fade_in[::-1]

    def reset(self) -> None:
        self._active = False

    def process(self, samples: np.ndarray, enabled: bool) -> np.ndarray:
        """Return dry samples or a scratch buffer valid until the next frame."""
        if not enabled and not self._active:
            return samples

        # Distort the main signal; retain a little dry voice for intelligibility.
        np.multiply(samples, 1.8, out=self._wet)
        np.clip(self._wet, -0.08, 0.08, out=self._wet)
        np.multiply(samples, 0.2, out=self._blend)
        np.add(self._wet, self._blend, out=self._wet)
        np.clip(self._wet, -OVERDRIVE_PEAK, OVERDRIVE_PEAK, out=self._wet)

        if enabled != self._active:
            np.subtract(self._wet, samples, out=self._wet)
            np.multiply(self._wet, self._fade_in if enabled else self._fade_out, out=self._wet)
            np.add(self._wet, samples, out=self._wet)
            self._active = enabled
        return self._wet
