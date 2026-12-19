"""One Euro filter for smoothing noisy 2D tracking points.

Reference: Casiez, Roussel and Vogel, "1 Euro Filter" (CHI 2012).
The filter lowers jitter when the finger is slow and stays responsive when it moves fast.
"""

from __future__ import annotations

import math

MIN_DT = 1e-3


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class _LowPass:
    """First-order exponential smoothing with an explicit alpha per sample."""

    __slots__ = ("_value",)

    def __init__(self) -> None:
        self._value: float | None = None

    def apply(self, x: float, alpha: float) -> float:
        if self._value is None:
            self._value = x
        else:
            self._value = alpha * x + (1.0 - alpha) * self._value
        return self._value

    def reset(self) -> None:
        self._value = None


class OneEuroFilter:
    """Adaptive low-pass filter for a single scalar signal."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("cutoff frequencies must be positive")
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x = _LowPass()
        self._dx = _LowPass()
        self._prev_raw: float | None = None

    def __call__(self, x: float, dt: float) -> float:
        dt = max(dt, MIN_DT)
        dx = 0.0 if self._prev_raw is None else (x - self._prev_raw) / dt
        self._prev_raw = x
        smoothed_dx = self._dx.apply(dx, _alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(smoothed_dx)
        return self._x.apply(x, _alpha(cutoff, dt))

    def reset(self) -> None:
        self._x.reset()
        self._dx.reset()
        self._prev_raw = None


class PointFilter:
    """Applies a One Euro filter independently to x and y."""

    def __init__(self, min_cutoff: float, beta: float) -> None:
        self._fx = OneEuroFilter(min_cutoff, beta)
        self._fy = OneEuroFilter(min_cutoff, beta)

    def __call__(self, pt: tuple[float, float], dt: float) -> tuple[int, int]:
        return round(self._fx(pt[0], dt)), round(self._fy(pt[1], dt))

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
