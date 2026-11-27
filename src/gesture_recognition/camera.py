"""Camera abstraction module for robust frame capture with FPS tracking."""

import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


class Camera:
    """OpenCV VideoCapture wrapper with fallback device indexing, timestamps, and FPS smoothing."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, device_index: Optional[int] = None):
        cfg = config or {}
        cam_cfg = cfg.get("camera", {})

        self.device_index: int = device_index if device_index is not None else cam_cfg.get("device_index", 0)
        self.target_width: int = cam_cfg.get("width", 640)
        self.target_height: int = cam_cfg.get("height", 480)
        self.target_fps: int = cam_cfg.get("fps", 30)
        self.mirror: bool = cam_cfg.get("mirror", True)

        self._cap: Optional[cv2.VideoCapture] = None
        self._fps: float = 0.0
        self._last_time: float = 0.0
        self._frame_count: int = 0

    def start(self) -> "Camera":
        """Initialize and open the video capture device."""
        self._cap = cv2.VideoCapture(self.device_index)
        if not self._cap.isOpened():
            # Try fallback device 0
            if self.device_index != 0:
                self._cap = cv2.VideoCapture(0)
                self.device_index = 0

        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        self._last_time = time.time()
        return self

    def is_opened(self) -> bool:
        """Check if video capture device is active."""
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """Read a single frame from the camera stream."""
        now = time.time()
        if not self.is_opened():
            return False, None, now

        ret, frame = self._cap.read()
        if not ret or frame is None:
            return False, None, now

        if self.mirror:
            frame = cv2.flip(frame, 1)

        # Smooth FPS calculation
        dt = now - self._last_time
        if dt > 1e-4:
            current_fps = 1.0 / dt
            self._fps = 0.9 * self._fps + 0.1 * current_fps if self._fps > 0 else current_fps
        self._last_time = now
        self._frame_count += 1

        return True, frame, now

    def release(self) -> None:
        """Close capture device and free camera hardware."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        """Get the current smoothed frames-per-second measurement."""
        return self._fps

    @property
    def resolution(self) -> Tuple[int, int]:
        """Get actual (width, height) resolution of the capture device."""
        if not self.is_opened():
            return (self.target_width, self.target_height)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

