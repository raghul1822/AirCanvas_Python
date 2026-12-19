"""Canvas state: strokes, undo/redo history, erasing, and PNG export."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .geometry import Point
from .stroke import Stroke


class Canvas:
    """Owns the strokes and their history. Contains no drawing-mode logic."""

    def __init__(self, width: int, height: int, max_history: int = 50) -> None:
        self.width = width
        self.height = height
        self.strokes: list[Stroke] = []
        self._undo: deque[list[Stroke]] = deque(maxlen=max_history)
        self._redo: list[list[Stroke]] = []

    def _copy_strokes(self) -> list[Stroke]:
        return [stroke.copy() for stroke in self.strokes]

    def snapshot(self) -> None:
        """Record the current state so the next change can be undone. Clears redo history."""
        self._undo.append(self._copy_strokes())
        self._redo.clear()

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._copy_strokes())
        self.strokes = self._undo.pop()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._copy_strokes())
        self.strokes = self._redo.pop()
        return True

    def clear(self) -> bool:
        """Remove every stroke. Returns False if the canvas was already empty."""
        if not self.strokes:
            return False
        self.snapshot()
        self.strokes = []
        return True

    def add_stroke(self, stroke: Stroke) -> None:
        self.strokes.append(stroke)

    def erase_at(self, center: Point, radius: float) -> bool:
        """Erase inside a circle. Returns True if any stroke changed."""
        result: list[Stroke] = []
        changed = False
        for stroke in self.strokes:
            pieces = stroke.erase(center, radius)
            if pieces is None:
                result.append(stroke)
            else:
                changed = True
                result.extend(pieces)
        if changed:
            self.strokes = result
        return changed

    def render(self, frame: np.ndarray) -> None:
        for stroke in self.strokes:
            stroke.render(frame)

    def export_png(self, path: Path) -> bool:
        """Write a transparent PNG containing only the strokes. Raises OSError on I/O failure."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        for stroke in self.strokes:
            stroke.render(image, transparent=True)
        return bool(cv2.imwrite(str(path), image))
