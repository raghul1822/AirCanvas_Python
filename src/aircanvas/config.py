"""Application configuration and shared visual constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# OpenCV uses BGR channel order everywhere in this package.
BGR = tuple[int, int, int]

WHITE: BGR = (245, 245, 245)
BLACK: BGR = (20, 20, 20)
GRAY: BGR = (120, 120, 120)
RED: BGR = (60, 60, 255)
GREEN: BGR = (100, 230, 100)
YELLOW: BGR = (80, 220, 255)
BLUE: BGR = (255, 120, 60)
PURPLE: BGR = (220, 100, 255)
HUD_BG: BGR = (35, 30, 30)
STATUS_BG: BGR = (25, 20, 20)
DIVIDER: BGR = (60, 60, 60)
LANDMARK_COLOR: BGR = (100, 240, 240)
CONNECTION_COLOR: BGR = (220, 220, 220)

PALETTE: tuple[tuple[str, BGR], ...] = (
    ("Red", RED),
    ("Blue", BLUE),
    ("Green", GREEN),
    ("Yellow", YELLOW),
    ("Purple", PURPLE),
    ("White", WHITE),
)


@dataclass(frozen=True, slots=True)
class Config:
    """Runtime options. Built once by the CLI and passed explicitly to the app."""

    camera_index: int = 0
    width: int = 1280
    height: int = 720
    sound_enabled: bool = True
    output_dir: Path = Path("outputs")
    default_color: BGR = BLUE
    brush_size: int = 8
    eraser_radius: int = 40
    header_height: int = 90
    pinch_threshold: float = 0.35
    fist_hold_seconds: float = 1.5
    max_undo_states: int = 50
    max_hands: int = 2
    detection_confidence: float = 0.75
    tracking_confidence: float = 0.75
