"""Simulated / Mock HandInputSource for hardware-free testing and interactive control."""

import threading
from typing import Optional

import numpy as np

from so101_teleop.backends.base import HandInputSource, HandState


class MockHandSource(HandInputSource):
    """
    Simulated hand source controllable programmatically or via MuJoCo viewer key_callback.

    Key bindings (when wired to MuJoCo key_callback):
      Arrow Up / Down    : Move hand forward / back   (Leap -Z / +Z -> Robot +X / -X)
      Arrow Left / Right : Move hand left / right     (Leap -X / +X -> Robot +Y / -Y)
      PageUp / PageDown  : Move hand up / down        (Leap +Y / -Y -> Robot +Z / -Z)
      I / K              : Tilt wrist pitch +/- 5 deg
      J / L              : Roll wrist +/- 5 deg
      U / O              : Pinch less / more (gripper open / close)
      G                  : Toggle fist (grab = 1.0 vs 0.0) for pause/resume
      H                  : Toggle hand visibility (in frame vs pulled away)
    """

    def __init__(
        self,
        initial_palm: Optional[np.ndarray] = None,
        step_meters: float = 0.02,
        angle_step_deg: float = 5.0,
        pinch_step: float = 0.1,
    ):
        self._lock = threading.Lock()
        self._step_m = step_meters
        self._angle_step = angle_step_deg
        self._pinch_step = pinch_step
        self._visible = True
        self._palm = (
            np.array(initial_palm, dtype=float)
            if initial_palm is not None
            else np.array([0.0, 0.20, 0.0], dtype=float)
        )
        self._pinch = 0.0
        self._pitch = 0.0
        self._roll = 0.0
        self._grab = 0.0

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def read(self) -> HandState:
        with self._lock:
            return HandState(
                palm=self._palm.copy() if self._visible else None,
                pinch=self._pinch,
                pitch=self._pitch,
                roll=self._roll,
                grab=self._grab,
            )

    def set_state(
        self,
        palm: Optional[np.ndarray] = None,
        pinch: Optional[float] = None,
        pitch: Optional[float] = None,
        roll: Optional[float] = None,
        grab: Optional[float] = None,
        visible: Optional[bool] = None,
    ) -> None:
        """Programmatically set simulated hand state (useful in tests & scripted demos)."""
        with self._lock:
            if visible is not None:
                self._visible = visible
            if palm is not None:
                self._palm = np.array(palm, dtype=float)
            if pinch is not None:
                self._pinch = float(np.clip(pinch, 0.0, 1.0))
            if pitch is not None:
                self._pitch = float(pitch)
            if roll is not None:
                self._roll = float(roll)
            if grab is not None:
                self._grab = float(np.clip(grab, 0.0, 1.0))

    def key_callback(self, key: int) -> None:
        """GLFW key callback compatible with mujoco.viewer.launch_passive."""
        with self._lock:
            # Position in Leap frame: x right, y up, z toward user
            if key == 265:    # Up -> forward (Leap -Z)
                self._palm[2] -= self._step_m
            elif key == 264:  # Down -> back (Leap +Z)
                self._palm[2] += self._step_m
            elif key == 263:  # Left -> left (Leap -X)
                self._palm[0] -= self._step_m
            elif key == 262:  # Right -> right (Leap +X)
                self._palm[0] += self._step_m
            elif key == 266:  # PageUp -> up (Leap +Y)
                self._palm[1] += self._step_m
            elif key == 267:  # PageDown -> down (Leap -Y)
                self._palm[1] -= self._step_m
            elif key == ord("I"):
                self._pitch += self._angle_step
            elif key == ord("K"):
                self._pitch -= self._angle_step
            elif key == ord("J"):
                self._roll -= self._angle_step
            elif key == ord("L"):
                self._roll += self._angle_step
            elif key == ord("U"):
                self._pinch = float(np.clip(self._pinch - self._pinch_step, 0.0, 0.8))
            elif key == ord("O"):
                self._pinch = float(np.clip(self._pinch + self._pinch_step, 0.0, 0.8))
            elif key == ord("G"):
                self._grab = 0.0 if self._grab > 0.5 else 1.0
            elif key == ord("H"):
                self._visible = not self._visible

