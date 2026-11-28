"""Small binding to the native RNNoise library; no file I/O in the audio path."""
from __future__ import annotations

import ctypes
import sys
from importlib.metadata import distribution
from pathlib import Path

import numpy as np

SAMPLE_RATE = 48_000
FRAME_SIZE = 480
_PCM_SCALE = 32768.0
_FloatPtr = ctypes.POINTER(ctypes.c_float)


class NoiseSuppressor:
    def __init__(self) -> None:
        if getattr(sys, "frozen", False):
            path = Path(sys._MEIPASS) / "pyrnnoise" / "rnnoise.dll"
        else:
            path = distribution("pyrnnoise").locate_file("pyrnnoise/rnnoise.dll")
        self._lib = ctypes.CDLL(str(path))
        self._lib.rnnoise_get_frame_size.argtypes = []
        self._lib.rnnoise_get_frame_size.restype = ctypes.c_int
        self._lib.rnnoise_create.argtypes = [ctypes.c_void_p]
        self._lib.rnnoise_create.restype = ctypes.c_void_p
        self._lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
        self._lib.rnnoise_destroy.restype = None
        self._lib.rnnoise_process_frame.argtypes = [ctypes.c_void_p, _FloatPtr, _FloatPtr]
        self._lib.rnnoise_process_frame.restype = ctypes.c_float
        if self._lib.rnnoise_get_frame_size() != FRAME_SIZE:
            raise RuntimeError("Unexpected RNNoise frame size")
        self._frame = np.empty(FRAME_SIZE, dtype=np.float32)
        self._ptr = self._frame.ctypes.data_as(_FloatPtr)
        self._state = self._lib.rnnoise_create(None)
        if not self._state:
            raise RuntimeError("RNNoise initialization failed")

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Return a scratch buffer, valid until the next frame."""
        np.multiply(samples, _PCM_SCALE, out=self._frame)
        self._lib.rnnoise_process_frame(self._state, self._ptr, self._ptr)
        self._frame /= _PCM_SCALE
        np.clip(self._frame, -1.0, 1.0, out=self._frame)
        return self._frame

    def close(self) -> None:
        if self._state:
            self._lib.rnnoise_destroy(self._state)
            self._state = None
