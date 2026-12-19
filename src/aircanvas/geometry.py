"""Small 2D geometry helpers shared by tracking and drawing code."""

from __future__ import annotations

import math
from collections.abc import Sequence

Point = tuple[float, float]


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance using only the x and y components."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def midpoint(a: Sequence[float], b: Sequence[float]) -> Point:
    """Point halfway between ``a`` and ``b``."""
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def interpolate(start: Point, end: Point, max_step: float) -> list[Point]:
    """Points from ``start`` (exclusive) to ``end`` (inclusive), at most ``max_step`` apart."""
    if max_step <= 0:
        raise ValueError("max_step must be positive")
    gap = distance(start, end)
    if gap <= max_step:
        return [(float(end[0]), float(end[1]))]
    steps = math.ceil(gap / max_step)
    return [
        (
            start[0] + (end[0] - start[0]) * i / steps,
            start[1] + (end[1] - start[1]) * i / steps,
        )
        for i in range(1, steps + 1)
    ]
