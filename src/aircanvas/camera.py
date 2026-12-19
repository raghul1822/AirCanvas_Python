"""Threaded webcam capture that always exposes the newest frame."""

from __future__ import annotations

import logging
import sys
import threading
import time

import cv2
import numpy as np

log = logging.getLogger(__name__)


class Camera:
    """Reads frames on a background thread so the UI loop is never blocked by I/O."""

    def __init__(self, index: int, width: int, height: int) -> None:
        self.index = index
        self.width = width
        self.height = height
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

    def open(self) -> bool:
        """Open the requested camera, falling back to the first working index."""
        for index in dict.fromkeys([self.index, 0, 1, 2, 3]):
            if self._try_open(index):
                if index != self.index:
                    log.info("Camera %d unavailable, using camera %d", self.index, index)
                self.index = index
                self._running = True
                self._thread = threading.Thread(target=self._pump, name="camera", daemon=True)
                self._thread.start()
                log.info("Camera %d ready at %dx%d", self.index, self.width, self.height)
                return True
        log.error("No working camera found")
        return False

    def _try_open(self, index: int) -> bool:
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
            ok, frame = cap.read()
            if ok:
                self._cap = cap
                self._frame = frame
                self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.width
                self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.height
                return True
            cap.release()
        return False

    def _pump(self) -> None:
        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.005)

    def read(self) -> np.ndarray | None:
        """Return a mirrored copy of the newest frame, or None if none is available yet."""
        with self._lock:
            frame = self._frame
        if frame is None:
            return None
        return cv2.flip(frame, 1)

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        log.info("Camera released")
