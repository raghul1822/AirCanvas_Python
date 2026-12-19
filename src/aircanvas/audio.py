"""Synthesized UI sound effects. Silent when disabled or when no audio device exists."""

from __future__ import annotations

import logging
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402

log = logging.getLogger(__name__)

SAMPLE_RATE = 22050


def _envelope(n: int) -> np.ndarray:
    """Short fade-in and fade-out so tones do not click."""
    env = np.ones(n)
    fade = min(100, n // 10)
    if fade:
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
    return env


def _tone(f_start: float, f_end: float, duration: float, volume: float) -> np.ndarray:
    """Sine tone that glides from ``f_start`` to ``f_end`` Hz. Returns 16-bit mono samples."""
    n = max(1, int(SAMPLE_RATE * duration))
    freqs = np.linspace(f_start, f_end, n)
    phase = 2.0 * np.pi * np.cumsum(freqs) / SAMPLE_RATE
    wave = np.sin(phase) * _envelope(n) * volume * 32767
    return wave.astype(np.int16)


def _silence(duration: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * duration), dtype=np.int16)


_SOUND_DATA: dict[str, np.ndarray] = {
    "click": _tone(1000, 1000, 0.05, 0.10),
    "clear": _tone(800, 200, 0.25, 0.15),
    "save": np.concatenate(
        [_tone(600, 600, 0.08, 0.10), _silence(0.01), _tone(1200, 1200, 0.12, 0.10)]
    ),
    "undo": _tone(450, 450, 0.10, 0.10),
    "redo": _tone(700, 700, 0.10, 0.10),
}


class SoundPlayer:
    """Plays named effects. Every sound is pre-rendered, so playback never blocks the UI loop."""

    def __init__(self, enabled: bool) -> None:
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        if not enabled:
            return
        try:
            pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=1)
        except pygame.error as exc:
            log.warning("Audio unavailable, continuing silently: %s", exc)
            return
        self._sounds = {
            name: pygame.mixer.Sound(buffer=data.tobytes()) for name, data in _SOUND_DATA.items()
        }

    def play(self, name: str) -> None:
        sound = self._sounds.get(name)
        if sound is not None:
            sound.play()
