"""Main loop: camera -> hand tracking -> gestures -> canvas -> HUD."""

from __future__ import annotations

import logging
import math
import time

import cv2
import numpy as np

from .audio import SoundPlayer
from .camera import Camera
from .canvas import Canvas
from .config import BGR, PALETTE, Config
from .filters import PointFilter
from .geometry import Point, distance, midpoint
from .gestures import Gesture, GestureDetector
from .hand_tracker import Hand, HandTracker
from .stroke import Stroke
from .transform import rotate_all, scale_all, translate_all
from .ui import HUD

log = logging.getLogger(__name__)

WINDOW_NAME = "AirCanvas"
ESC_KEY = 27
SCALE_LIMITS = (0.6, 1.4)  # ignore per-frame scale jumps outside this range
TRANSFORM_GESTURES = (Gesture.MOVE, Gesture.SCALE, Gesture.ROTATE)
TRANSFORM_LABELS = {"move": "MOVING", "scale": "SCALING", "rotate": "ROTATING"}


def _wrap_angle(angle: float) -> float:
    """Map an angle difference into [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class AirCanvasApp:
    """Owns all runtime state. Gesture handling is split into small, named methods."""

    def __init__(self, config: Config) -> None:
        self.cfg = config
        self.camera = Camera(config.camera_index, config.width, config.height)
        self.tracker = HandTracker(
            config.max_hands, config.detection_confidence, config.tracking_confidence
        )
        self.gestures = GestureDetector(config.pinch_threshold)
        self.sounds = SoundPlayer(config.sound_enabled)
        self.finger_filter = PointFilter(min_cutoff=0.4, beta=0.04)

        # Replaced in open() once the camera reports its real resolution.
        self.canvas = Canvas(config.width, config.height, config.max_undo_states)
        self.hud = HUD(config.width, config.header_height, PALETTE)

        self.color: BGR = config.default_color
        self.brush = config.brush_size
        self.current: Stroke | None = None
        self.erasing = False
        self.fist_started: float | None = None
        self.last_action: str | None = None

        self._transform = Gesture.NONE
        self._transforming = False
        self._prev_mid: Point | None = None
        self._prev_dist: float | None = None
        self._prev_angle: float | None = None

        # Per-frame overlay state, reset at the start of every frame.
        self._cursor: tuple[str, Point] | None = None
        self._hover: Point | None = None
        self._progress = 0.0

        self._last_tick = time.perf_counter()
        self._fps = 0.0
        self._window_shown = False

    # ----- lifecycle ---------------------------------------------------------

    def open(self) -> bool:
        """Open the camera and size the canvas and HUD to its real resolution."""
        if not self.camera.open():
            return False
        self.canvas = Canvas(self.camera.width, self.camera.height, self.cfg.max_undo_states)
        self.hud = HUD(self.camera.width, self.cfg.header_height, PALETTE)
        return True

    def run(self) -> None:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        log.info("AirCanvas running. Press ESC to quit.")
        try:
            while True:
                frame = self.camera.read()
                if frame is None:
                    time.sleep(0.005)
                else:
                    self._process(frame)
                    cv2.imshow(WINDOW_NAME, frame)
                    self._window_shown = True

                # waitKey must run every iteration, even without a frame, so the
                # window keeps receiving events (ESC and the close button).
                key = cv2.waitKey(1) & 0xFF
                if key == ESC_KEY or self._window_closed():
                    break
                self._handle_key(key)
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        self.tracker.close()
        self.camera.close()
        cv2.destroyAllWindows()
        log.info("AirCanvas closed")

    def _window_closed(self) -> bool:
        return self._window_shown and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1

    # ----- per-frame pipeline ------------------------------------------------

    def _process(self, frame: np.ndarray) -> None:
        now = time.perf_counter()
        dt = max(now - self._last_tick, 1e-3)
        self._last_tick = now
        instant_fps = 1.0 / dt
        self._fps = instant_fps if self._fps == 0.0 else 0.9 * self._fps + 0.1 * instant_fps

        self._cursor = None
        self._hover = None
        self._progress = 0.0

        hands = self.tracker.process(frame)
        for hand in hands:
            self.tracker.draw(frame, hand)

        control_hand, drawing_hand = self._assign_hands(hands)
        control_gesture = self._update_control(control_hand)
        draw_gesture = self._update_drawing(drawing_hand, dt, now)

        self.canvas.render(frame)
        if self._cursor is not None:
            self._draw_cursor(frame, *self._cursor)
        self.hud.draw(frame, self.color, self.brush, self._hover, self._progress)
        self.hud.draw_status(
            frame,
            int(self._fps),
            draw_gesture.value,
            control_gesture.value,
            len(hands),
            self.cfg.max_hands,
        )

    @staticmethod
    def _assign_hands(hands: list[Hand]) -> tuple[Hand | None, Hand | None]:
        """Return (control hand, drawing hand). On the mirrored image the left one controls."""
        if len(hands) >= 2:
            left, right = sorted(hands[:2], key=lambda h: h.landmarks[0][0])
            return left, right
        if len(hands) == 1:
            return None, hands[0]
        return None, None

    def _draw_cursor(self, frame: np.ndarray, kind: str, pt: Point) -> None:
        if kind == "draw":
            self.hud.draw_brush_cursor(frame, pt, self.color, self.brush)
        elif kind == "erase":
            self.hud.draw_eraser_cursor(frame, pt, self.cfg.eraser_radius)
        elif kind == "idle":
            self.hud.draw_idle_cursor(frame, pt)
        else:
            self.hud.draw_label(frame, pt, TRANSFORM_LABELS[kind])

    # ----- control hand: move, scale, rotate the whole drawing ---------------

    def _update_control(self, hand: Hand | None) -> Gesture:
        gesture = self.gestures.classify_control(hand.landmarks) if hand else Gesture.NONE
        if gesture not in TRANSFORM_GESTURES:
            self._end_transform()
            return gesture

        if not self._transforming:
            self.canvas.snapshot()
            self._transforming = True
        if gesture is not self._transform:
            self._reset_transform_history()
            self._transform = gesture

        assert hand is not None
        lms = hand.landmarks
        strokes = self.canvas.strokes

        if gesture is Gesture.MOVE:
            mid = midpoint(lms[8], lms[12])
            if self._prev_mid is not None:
                translate_all(strokes, mid[0] - self._prev_mid[0], mid[1] - self._prev_mid[1])
            self._prev_mid = mid
            self._cursor = ("move", mid)

        elif gesture is Gesture.SCALE:
            span = distance(lms[4], lms[8])
            if self._prev_dist:
                factor = span / self._prev_dist
                if SCALE_LIMITS[0] < factor < SCALE_LIMITS[1]:
                    scale_all(strokes, factor)
            self._prev_dist = span
            self._cursor = ("scale", midpoint(lms[4], lms[8]))

        else:  # Gesture.ROTATE
            angle = self.gestures.palm_angle(lms)
            if self._prev_angle is not None:
                rotate_all(strokes, _wrap_angle(angle - self._prev_angle))
            self._prev_angle = angle
            self._cursor = ("rotate", (float(lms[9][0]), float(lms[9][1])))

        return gesture

    def _end_transform(self) -> None:
        self._transforming = False
        self._transform = Gesture.NONE
        self._reset_transform_history()

    def _reset_transform_history(self) -> None:
        self._prev_mid = None
        self._prev_dist = None
        self._prev_angle = None

    # ----- drawing hand: draw, erase, clear, menu hover ----------------------

    def _update_drawing(self, hand: Hand | None, dt: float, now: float) -> Gesture:
        if hand is None:
            self._release_drawing()
            return Gesture.NONE

        gesture = self.gestures.classify_drawing(hand.landmarks)
        tip = self.finger_filter(hand.landmarks[8][:2], dt)

        if tip[1] < self.cfg.header_height:
            # Menu zone: the fingertip acts as a pointer and nothing is drawn.
            self._end_stroke()
            self.erasing = False
            self.fist_started = None
            self._hover = tip
            self._handle_hover(tip)
            return gesture

        self.last_action = None
        if gesture is Gesture.DRAW:
            self._draw_at(tip)
        elif gesture is Gesture.ERASE:
            self._erase_at(midpoint(hand.landmarks[4], hand.landmarks[8]))
        elif gesture is Gesture.CLEAR:
            self._hold_fist(now)
        else:
            self._release_drawing()
            self._cursor = ("idle", tip)
        return gesture

    def _draw_at(self, tip: Point) -> None:
        self.erasing = False
        self.fist_started = None
        if self.current is None:
            self.canvas.snapshot()
            self.current = Stroke(color=self.color, thickness=self.brush)
            self.canvas.add_stroke(self.current)
        self.current.add_point(tip)
        self._cursor = ("draw", tip)

    def _erase_at(self, pt: Point) -> None:
        self._end_stroke()
        self.fist_started = None
        if not self.erasing:
            self.canvas.snapshot()
            self.erasing = True
        self.canvas.erase_at(pt, self.cfg.eraser_radius)
        self._cursor = ("erase", pt)

    def _hold_fist(self, now: float) -> None:
        self._end_stroke()
        self.erasing = False
        if self.fist_started is None:
            self.fist_started = now
        self._progress = min(1.0, (now - self.fist_started) / self.cfg.fist_hold_seconds)
        if self._progress >= 1.0:
            if self.canvas.clear():
                self.sounds.play("clear")
            self.fist_started = None
            self._progress = 0.0

    def _release_drawing(self) -> None:
        self._end_stroke()
        self.erasing = False
        self.fist_started = None
        self.finger_filter.reset()
        self.last_action = None

    def _end_stroke(self) -> None:
        self.current = None

    # ----- menu and keyboard -------------------------------------------------

    def _handle_hover(self, pt: Point) -> None:
        target = self.hud.hit_test(pt)
        if target is None:
            self.last_action = None
            return
        if target.color is not None:
            self.last_action = None
            if target.color != self.color:
                self.color = target.color
                self.sounds.play("click")
        elif target.size is not None:
            self.last_action = None
            if target.size != self.brush:
                self.brush = target.size
                self.sounds.play("click")
        elif target.action is not None and target.action != self.last_action:
            # Debounce: an action fires once per visit to its button.
            self.last_action = target.action
            self._run_action(target.action)

    def _run_action(self, name: str) -> None:
        if name == "UNDO":
            self._undo()
        elif name == "REDO":
            self._redo()
        elif name == "SAVE":
            self._save()
        elif name == "CLEAR":
            self._end_stroke()
            if self.canvas.clear():
                self.sounds.play("clear")

    def _handle_key(self, key: int) -> None:
        char = chr(key).lower()
        if char == "c":
            self._run_action("CLEAR")
        elif char == "z":
            self._undo()
        elif char == "y":
            self._redo()
        elif char == "s":
            self._save()

    def _undo(self) -> None:
        self._end_stroke()
        self.erasing = False
        if self.canvas.undo():
            self.sounds.play("undo")

    def _redo(self) -> None:
        self._end_stroke()
        self.erasing = False
        if self.canvas.redo():
            self.sounds.play("redo")

    def _save(self) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = self.cfg.output_dir / f"drawing_{stamp}.png"
        try:
            saved = self.canvas.export_png(path)
        except OSError as exc:
            log.error("Could not save %s: %s", path, exc)
            return
        if saved:
            self.sounds.play("save")
            log.info("Saved drawing to %s", path)
        else:
            log.error("OpenCV failed to write %s", path)
