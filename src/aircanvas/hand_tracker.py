"""MediaPipe Hands wrapper. The only module that talks to mediapipe directly.

Uses MediaPipe's ``solutions`` API, which is legacy. The exact version is pinned in
uv.lock. Keeping every call in this file makes a later migration to the Tasks API
a single-file change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from .config import CONNECTION_COLOR, LANDMARK_COLOR

# Pixel x, pixel y, and MediaPipe's relative depth for one joint.
Landmark = tuple[int, int, float]


@dataclass(frozen=True, slots=True)
class Hand:
    landmarks: tuple[Landmark, ...]
    label: str  # "Left" or "Right", as reported by MediaPipe
    raw: Any  # MediaPipe landmark list, kept only for drawing the skeleton


class HandTracker:
    def __init__(
        self,
        max_hands: int = 2,
        detection_confidence: float = 0.75,
        tracking_confidence: float = 0.75,
    ) -> None:
        self._solutions = mp.solutions
        self._hands = self._solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmark_spec = self._solutions.drawing_utils.DrawingSpec(
            color=LANDMARK_COLOR, thickness=2, circle_radius=3
        )
        self._connection_spec = self._solutions.drawing_utils.DrawingSpec(
            color=CONNECTION_COLOR, thickness=1, circle_radius=1
        )

    def process(self, frame_bgr: np.ndarray) -> list[Hand]:
        """Detect hands in a BGR frame and return their landmarks in pixel coordinates."""
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._hands.process(rgb)
        if not result.multi_hand_landmarks or not result.multi_handedness:
            return []

        hands: list[Hand] = []
        for landmarks, handedness in zip(result.multi_hand_landmarks, result.multi_handedness):
            points = tuple(
                (int(lm.x * width), int(lm.y * height), float(lm.z)) for lm in landmarks.landmark
            )
            hands.append(
                Hand(
                    landmarks=points,
                    label=handedness.classification[0].label,
                    raw=landmarks,
                )
            )
        return hands

    def draw(self, frame: np.ndarray, hand: Hand) -> None:
        """Draw the hand skeleton onto ``frame`` in place."""
        self._solutions.drawing_utils.draw_landmarks(
            frame,
            hand.raw,
            self._solutions.hands.HAND_CONNECTIONS,
            landmark_drawing_spec=self._landmark_spec,
            connection_drawing_spec=self._connection_spec,
        )

    def close(self) -> None:
        self._hands.close()
