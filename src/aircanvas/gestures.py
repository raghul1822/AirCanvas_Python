"""Classify hand landmarks into drawing and control gestures.

Landmark indices follow MediaPipe Hands: 0 wrist, 4 thumb tip, 8 index tip,
9 middle-finger knuckle, 12 middle tip, 16 ring tip, 20 pinky tip.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import Enum

from .geometry import distance

Landmarks = Sequence[Sequence[float]]

# finger name -> (tip index, PIP joint index)
_FINGERS: dict[str, tuple[int, int]] = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}


class Gesture(Enum):
    NONE = "none"
    DRAW = "draw"
    ERASE = "erase"
    CLEAR = "clear"
    MOVE = "move"
    SCALE = "scale"
    ROTATE = "rotate"


class GestureDetector:
    def __init__(self, pinch_threshold: float = 0.35) -> None:
        self.pinch_threshold = pinch_threshold

    @staticmethod
    def _extended(lms: Landmarks, tip: int, pip: int) -> bool:
        wrist = lms[0]
        return distance(lms[tip], wrist) > distance(lms[pip], wrist)

    def finger_states(self, lms: Landmarks) -> dict[str, bool]:
        """Map each non-thumb finger to whether it is extended."""
        return {name: self._extended(lms, tip, pip) for name, (tip, pip) in _FINGERS.items()}

    def is_pinching(self, lms: Landmarks) -> bool:
        """Thumb tip and index tip are close, relative to hand size."""
        hand_scale = distance(lms[0], lms[9])
        if hand_scale == 0:
            return False
        return distance(lms[4], lms[8]) / hand_scale < self.pinch_threshold

    def classify_drawing(self, lms: Landmarks) -> Gesture:
        """Gestures for the drawing hand: draw, erase, or clear (fist)."""
        if len(lms) < 21:
            return Gesture.NONE
        states = self.finger_states(lms)
        if not any(states.values()):
            return Gesture.CLEAR
        if self.is_pinching(lms):
            return Gesture.ERASE
        if states["index"] and not (states["middle"] or states["ring"] or states["pinky"]):
            return Gesture.DRAW
        return Gesture.NONE

    def classify_control(self, lms: Landmarks) -> Gesture:
        """Gestures for the control hand: move, scale, or rotate the whole drawing."""
        if len(lms) < 21:
            return Gesture.NONE
        if self.is_pinching(lms):
            return Gesture.SCALE
        states = self.finger_states(lms)
        if states["index"] and states["middle"] and not (states["ring"] or states["pinky"]):
            return Gesture.MOVE
        if all(states.values()):
            return Gesture.ROTATE
        return Gesture.NONE

    @staticmethod
    def palm_angle(lms: Landmarks) -> float:
        """Angle in radians of the wrist-to-middle-knuckle vector."""
        return math.atan2(lms[9][1] - lms[0][1], lms[9][0] - lms[0][0])
