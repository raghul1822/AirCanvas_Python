"""Whole-drawing transforms: pan, zoom and spin every stroke together."""

from __future__ import annotations

from collections.abc import Sequence

from .geometry import Point
from .stroke import Stroke


def centroid(strokes: Sequence[Stroke]) -> Point:
    """Mean of all stroke points, or the origin when there is nothing to measure."""
    points = [p for stroke in strokes for p in stroke.points]
    if not points:
        return (0.0, 0.0)
    count = len(points)
    return (sum(x for x, _ in points) / count, sum(y for _, y in points) / count)


def translate_all(strokes: Sequence[Stroke], dx: float, dy: float) -> None:
    for stroke in strokes:
        stroke.translate(dx, dy)


def scale_all(strokes: Sequence[Stroke], factor: float, center: Point | None = None) -> None:
    pivot = center if center is not None else centroid(strokes)
    for stroke in strokes:
        stroke.scale(factor, pivot)


def rotate_all(strokes: Sequence[Stroke], angle: float, center: Point | None = None) -> None:
    pivot = center if center is not None else centroid(strokes)
    for stroke in strokes:
        stroke.rotate(angle, pivot)
