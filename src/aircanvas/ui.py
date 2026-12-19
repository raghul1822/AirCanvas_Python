"""Heads-up display: colour palette, brush sizes, action buttons, cursors and status bar.

Horizontal positions are designed for a 1280-pixel-wide frame and scaled to the
real frame width, so the layout works at other camera resolutions.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import BGR, BLACK, DIVIDER, GRAY, GREEN, HUD_BG, RED, STATUS_BG, WHITE, YELLOW
from .geometry import Point

DESIGN_WIDTH = 1280
FONT = cv2.FONT_HERSHEY_SIMPLEX

COLOR_X0 = 50
COLOR_STEP = 65
COLOR_Y = 45
COLOR_RADIUS = 20

SIZE_VALUES = (8, 16, 24)
SIZE_PREVIEW_RADII = (6, 12, 18)
SIZE_X0 = 480
SIZE_STEP = 65
SIZE_Y = 45
SIZE_HIT_RADIUS = 22

ACTIONS = ("UNDO", "REDO", "SAVE", "CLEAR")
BUTTON_W = 90
BUTTON_H = 50
BUTTON_GAP = 20
BUTTON_Y = 20
BUTTON_MARGIN = 20


@dataclass(frozen=True, slots=True)
class Target:
    """What the pointer is over. Exactly one field is set."""

    color: BGR | None = None
    size: int | None = None
    action: str | None = None


@dataclass(frozen=True, slots=True)
class Button:
    label: str
    x0: int
    y0: int
    x1: int
    y1: int

    def contains(self, pt: Point) -> bool:
        return self.x0 <= pt[0] <= self.x1 and self.y0 <= pt[1] <= self.y1


def _in_circle(pt: Point, center: tuple[int, int], radius: int) -> bool:
    dx = pt[0] - center[0]
    dy = pt[1] - center[1]
    return dx * dx + dy * dy <= radius * radius


class HUD:
    def __init__(
        self, width: int, header_height: int, palette: tuple[tuple[str, BGR], ...]
    ) -> None:
        scale = width / DESIGN_WIDTH
        self._header = header_height
        self._palette = palette
        self._colors = [
            (round((COLOR_X0 + i * COLOR_STEP) * scale), COLOR_Y) for i in range(len(palette))
        ]
        self._sizes = [
            (round((SIZE_X0 + i * SIZE_STEP) * scale), SIZE_Y) for i in range(len(SIZE_VALUES))
        ]
        button_w = round(BUTTON_W * scale)
        gap = round(BUTTON_GAP * scale)
        right = width - round(BUTTON_MARGIN * scale)
        self._buttons: list[Button] = []
        for i, label in enumerate(ACTIONS):
            x1 = right - (len(ACTIONS) - 1 - i) * (button_w + gap)
            self._buttons.append(Button(label, x1 - button_w, BUTTON_Y, x1, BUTTON_Y + BUTTON_H))

    # ----- hit testing -------------------------------------------------------

    def hit_test(self, pt: Point) -> Target | None:
        """Return the HUD element under ``pt``, or None if the point is outside the header."""
        if pt[1] > self._header:
            return None
        for center, (_, color) in zip(self._colors, self._palette):
            if _in_circle(pt, center, COLOR_RADIUS):
                return Target(color=color)
        for center, size in zip(self._sizes, SIZE_VALUES):
            if _in_circle(pt, center, SIZE_HIT_RADIUS):
                return Target(size=size)
        for button in self._buttons:
            if button.contains(pt):
                return Target(action=button.label)
        return None

    # ----- drawing -----------------------------------------------------------

    def draw(
        self,
        frame: np.ndarray,
        color: BGR,
        brush: int,
        hover: Point | None,
        progress: float,
    ) -> None:
        """Draw the header bar and all of its controls onto ``frame`` in place."""
        h, w = frame.shape[:2]
        band = frame[: self._header]
        tint = np.empty_like(band)
        tint[:] = HUD_BG
        frame[: self._header] = cv2.addWeighted(band, 0.25, tint, 0.75, 0)
        cv2.line(frame, (0, self._header), (w, self._header), DIVIDER, 1, cv2.LINE_AA)

        target = self.hit_test(hover) if hover is not None else None
        self._draw_palette(frame, color, target)
        self._draw_sizes(frame, brush, target)
        self._draw_buttons(frame, target)
        if progress > 0:
            self._draw_clear_progress(frame, progress)

    def _draw_palette(self, frame: np.ndarray, active: BGR, target: Target | None) -> None:
        for (cx, cy), (_, color) in zip(self._colors, self._palette):
            hovered = target == Target(color=color)
            cv2.circle(frame, (cx, cy), COLOR_RADIUS, color, -1, cv2.LINE_AA)
            if color == active:
                cv2.circle(frame, (cx, cy), COLOR_RADIUS + 4, WHITE, 2, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), COLOR_RADIUS + 7, color, 1, cv2.LINE_AA)
            elif hovered:
                cv2.circle(frame, (cx, cy), COLOR_RADIUS + 4, WHITE, 2, cv2.LINE_AA)
        cv2.putText(frame, "COLORS", (15, 80), FONT, 0.35, GRAY, 1, cv2.LINE_AA)

    def _draw_sizes(self, frame: np.ndarray, active: int, target: Target | None) -> None:
        for (cx, cy), size, radius in zip(self._sizes, SIZE_VALUES, SIZE_PREVIEW_RADII):
            hovered = target == Target(size=size)
            cv2.circle(frame, (cx, cy), radius, WHITE if size == active else GRAY, -1, cv2.LINE_AA)
            if size == active:
                cv2.circle(frame, (cx, cy), SIZE_HIT_RADIUS, WHITE, 2, cv2.LINE_AA)
            elif hovered:
                cv2.circle(frame, (cx, cy), SIZE_HIT_RADIUS, GRAY, 1, cv2.LINE_AA)
        cv2.putText(
            frame, "BRUSH SIZE", (self._sizes[0][0] - 25, 80), FONT, 0.35, GRAY, 1, cv2.LINE_AA
        )

    def _draw_buttons(self, frame: np.ndarray, target: Target | None) -> None:
        for button in self._buttons:
            hovered = target == Target(action=button.label)
            background = (60, 60, 60) if hovered else (45, 40, 40)
            border = RED if hovered and button.label == "CLEAR" else (YELLOW if hovered else GRAY)
            text_color = WHITE if hovered else GRAY
            corners = ((button.x0, button.y0), (button.x1, button.y1))
            cv2.rectangle(frame, corners[0], corners[1], background, -1, cv2.LINE_AA)
            cv2.rectangle(frame, corners[0], corners[1], border, 1, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(button.label, FONT, 0.45, 1)
            tx = button.x0 + (button.x1 - button.x0 - tw) // 2
            ty = button.y0 + (button.y1 - button.y0 + th) // 2
            cv2.putText(frame, button.label, (tx, ty), FONT, 0.45, text_color, 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            "CONTROLS",
            (self._buttons[0].x0, 80),
            FONT,
            0.35,
            GRAY,
            1,
            cv2.LINE_AA,
        )

    def _draw_clear_progress(self, frame: np.ndarray, progress: float) -> None:
        h, w = frame.shape[:2]
        cv2.addWeighted(frame, 0.6, np.zeros_like(frame), 0.4, 0, frame)
        cx, cy, radius = w // 2, h // 2, 70
        cv2.circle(frame, (cx, cy), radius, (50, 50, 50), 6, cv2.LINE_AA)
        cv2.ellipse(
            frame, (cx, cy), (radius, radius), -90, 0, int(360 * progress), RED, 6, cv2.LINE_AA
        )
        cv2.putText(
            frame, "HOLD FIST TO CLEAR", (cx - 110, cy - 90), FONT, 0.6, WHITE, 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, f"{int(progress * 100)}%", (cx - 28, cy + 10), FONT, 0.7, RED, 2, cv2.LINE_AA
        )

    def draw_brush_cursor(self, frame: np.ndarray, pt: Point, color: BGR, size: int) -> None:
        x, y = round(pt[0]), round(pt[1])
        cv2.circle(frame, (x, y), size // 2 + 2, WHITE, 1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), size // 2, color, -1, cv2.LINE_AA)

    def draw_eraser_cursor(self, frame: np.ndarray, pt: Point, radius: int) -> None:
        x, y = round(pt[0]), round(pt[1])
        cv2.circle(frame, (x, y), radius, WHITE, 1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 2, RED, -1, cv2.LINE_AA)
        cv2.putText(frame, "ERASING", (x + 12, y - 12), FONT, 0.35, RED, 1, cv2.LINE_AA)

    def draw_idle_cursor(self, frame: np.ndarray, pt: Point) -> None:
        x, y = round(pt[0]), round(pt[1])
        cv2.circle(frame, (x, y), 5, WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 3, BLACK, -1, cv2.LINE_AA)

    def draw_label(self, frame: np.ndarray, pt: Point, text: str) -> None:
        x, y = round(pt[0]), round(pt[1])
        cv2.circle(frame, (x, y), 8, YELLOW, 1, cv2.LINE_AA)
        cv2.putText(frame, text, (x + 12, y - 12), FONT, 0.35, YELLOW, 1, cv2.LINE_AA)

    def draw_status(
        self,
        frame: np.ndarray,
        fps: int,
        draw_gesture: str,
        control_gesture: str,
        hands: int,
        max_hands: int = 2,
    ) -> None:
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h - 35), (w, h), STATUS_BG, -1)
        cv2.line(frame, (0, h - 35), (w, h - 35), (50, 50, 50), 1, cv2.LINE_AA)
        cv2.putText(frame, f"FPS: {fps}", (20, h - 12), FONT, 0.4, GREEN, 1, cv2.LINE_AA)
        cv2.putText(
            frame, f"Hands: {hands}/{max_hands}", (130, h - 12), FONT, 0.4, WHITE, 1, cv2.LINE_AA
        )
        gestures = f"Draw hand: {draw_gesture.upper()} | Control hand: {control_gesture.upper()}"
        cv2.putText(frame, gestures, (250, h - 12), FONT, 0.4, YELLOW, 1, cv2.LINE_AA)
        help_text = "ESC: Exit | C: Clear | S: Save | Z: Undo | Y: Redo"
        (tw, _), _ = cv2.getTextSize(help_text, FONT, 0.4, 1)
        cv2.putText(frame, help_text, (w - tw - 20, h - 12), FONT, 0.4, WHITE, 1, cv2.LINE_AA)
