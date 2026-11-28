"""1€ Filter (One Euro Filter) for jitter-free, low-latency real-time tracking.

Reference:
    Géry Casiez, Nicolas Roussel, Daniel Vogel. "1€ Filter: A Simple Speed-based
    Low-pass Filter for Noisy Input in Interactive Systems", ACM CHI 2012.
    Open-source reference: https://github.com/casiez/OneEuroFilter
"""
from __future__ import annotations

import math
import threading
import numpy as np


def _smoothing_factor(dt: float, cutoff: float | np.ndarray) -> float | np.ndarray:
    r = (2.0 * math.pi) * cutoff * dt
    return r / (r + 1.0)


class OneEuroFilter:
    """Thread-safe speed-adaptive low-pass filter supporting both float scalars and NumPy arrays."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
    ) -> None:
        self._lock = threading.Lock()
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | np.ndarray | None = None
        self._dx_prev: float | np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        with self._lock:
            self._x_prev = None
            self._dx_prev = None
            self._t_prev = None

    def configure(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        with self._lock:
            self.min_cutoff = max(1e-3, float(min_cutoff))
            self.beta = max(0.0, float(beta))
            self.d_cutoff = max(1e-2, float(d_cutoff))

    def filter(self, x: float | np.ndarray, t: float) -> float | np.ndarray:
        is_arr = isinstance(x, np.ndarray)
        val = x.astype(np.float64, copy=True) if is_arr else float(x)
        t_val = float(t)

        with self._lock:
            x_prev = self._x_prev
            dx_prev = self._dx_prev
            t_prev = self._t_prev

            if t_prev is None or x_prev is None or dx_prev is None:
                self._x_prev = val.copy() if is_arr else val
                self._dx_prev = np.zeros_like(val) if is_arr else 0.0
                self._t_prev = t_val
                return val.astype(np.float32) if is_arr else val

            if is_arr and isinstance(x_prev, np.ndarray) and x_prev.shape != val.shape:
                self._x_prev = val.copy()
                self._dx_prev = np.zeros_like(val)
                self._t_prev = t_val
                return val.astype(np.float32)

            dt = t_val - t_prev
            if dt <= 1e-5:
                dt = 1.0 / 60.0
            elif dt > 0.5:
                dt = 0.5
            self._t_prev = t_val

            # Filtered derivative
            a_d = _smoothing_factor(dt, self.d_cutoff)
            dx = (val - x_prev) / dt
            dx_hat = a_d * dx + (1.0 - a_d) * dx_prev

            # Adaptive cutoff frequency rises with speed
            cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
            a = _smoothing_factor(dt, cutoff)
            x_hat = a * val + (1.0 - a) * x_prev

            self._x_prev = x_hat
            self._dx_prev = dx_hat
            return x_hat.astype(np.float32) if is_arr else float(x_hat)
