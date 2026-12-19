"""A single continuous stroke.

Points are stored as floats so that repeated rotate and scale operations do not
accumulate integer truncation error. Rounding happens only when rendering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import BGR
from .geometry import Point, distance, interpolate


@dataclass(slots=True)
class Stroke:
    color: BGR
    thickness: int
    points: list[Point] = field(default_factory=list)

    def add_point(self, pt: Point, max_step: float = 8.0) -> None:
        """Append a point, filling in intermediate points if the finger moved quickly."""
        if not self.points:
            self.points.append((float(pt[0]), float(pt[1])))
        else:
            self.points.extend(interpolate(self.points[-1], pt, max_step))

    def copy(self) -> Stroke:
        return Stroke(self.color, self.thickness, list(self.points))

    def translate(self, dx: float, dy: float) -> None:
        self.points = [(x + dx, y + dy) for x, y in self.points]

    def scale(self, factor: float, center: Point) -> None:
        cx, cy = center
        self.points = [(cx + (x - cx) * factor, cy + (y - cy) * factor) for x, y in self.points]

    def rotate(self, angle: float, center: Point) -> None:
        cx, cy = center
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        rotated: list[Point] = []
        for x, y in self.points:
            tx, ty = x - cx, y - cy
            rotated.append((cx + tx * cos_a - ty * sin_a, cy + tx * sin_a + ty * cos_a))
        self.points = rotated

    def erase(self, center: Point, radius: float) -> list[Stroke] | None:
        """Remove points within ``radius`` of ``center``.

        Returns ``None`` if nothing was hit. Otherwise returns the remaining
        pieces as new strokes, which may be empty.
        """
        hit = False
        pieces: list[Stroke] = []
        current: list[Point] = []
        for pt in self.points:
            if distance(pt, center) <= radius:
                hit = True
                if current:
                    pieces.append(Stroke(self.color, self.thickness, current))
                    current = []
            else:
                current.append(pt)
        if not hit:
            return None
        if current:
            pieces.append(Stroke(self.color, self.thickness, current))
        return pieces

    def render(self, img: np.ndarray, transparent: bool = False) -> None:
        """Draw onto a BGR image, or onto a BGRA image when ``transparent`` is set."""
        if not self.points:
            return
        color: tuple[int, ...] = (*self.color, 255) if transparent else self.color
        pts = [(round(x), round(y)) for x, y in self.points]
        if len(pts) == 1:
            cv2.circle(img, pts[0], max(1, self.thickness // 2), color, -1, cv2.LINE_AA)
            return
        polyline = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [polyline], False, color, self.thickness, cv2.LINE_AA)
