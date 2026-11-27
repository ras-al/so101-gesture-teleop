"""Abstract base classes for Robot Backends and Hand Input Sources."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class HandState:
    """Normalized hand tracking frame matching Leap Motion and Vision conventions."""
    palm: Optional[np.ndarray] = None  # [x, y, z] in meters (relative to base) or None if unseen
    pinch: float = 0.0                 # 0.0 (open) .. 1.0 (closed)
    pitch: float = 0.0                 # degrees
    roll: float = 0.0                  # degrees
    grab: float = 0.0                  # 0.0 (open) .. 1.0 (fist)
    dual_mode: bool = False            # True when two-hand decoupled control is active
    gesture: str = "NONE"              # Recognized static gesture name
    dynamic_gesture: str = "NONE"      # Recognized dynamic gesture name
    confidence: float = 0.0            # Classification confidence 0..1
    active_message: str = ""           # Live on-screen notification text
    mode: str = "NORMAL"               # CALIBRATING, STANDBY, NORMAL, PRECISION, E-STOP
    calibrated: bool = False           # True once 5s baseline calibration locks
    calibration_progress: float = 0.0  # 0.0..1.0 progress fraction
    calibrated_origin: Optional[np.ndarray] = None  # Calibrated [x, y, z] neutral position
    emergency_stop: bool = False       # True if E-Stop software interlock is tripped
    raw_velocity: Optional[np.ndarray] = None       # Measured velocity [vx, vy, vz] in m/s


class RobotBackend(ABC):
    """Unified interface for Simulated (MuJoCo) and Physical (LeRobot SOFollower) arms."""

    @abstractmethod
    def connect(self) -> None:
        """Connect to the robot or initialize simulation state."""

    @abstractmethod
    def disconnect(self) -> None:
        """Disconnect cleanly."""

    @abstractmethod
    def get_observation(self) -> Dict[str, float]:
        """Return current joint positions as {'joint_name.pos': degrees}."""

    @abstractmethod
    def send_action(self, action: Dict[str, float]) -> None:
        """Send target joint positions as {'joint_name.pos': degrees}."""

    @abstractmethod
    def get_joint_limits(self, joint_name: str) -> Tuple[float, float]:
        """Return (min_deg, max_deg) safety limits for the joint."""

    def tune_servos(self) -> None:
        """Apply servo PID/torque tuning (no-op in pure simulation)."""

    def set_torque(self, enabled: bool) -> None:
        """Enable or disable servo torque (no-op in pure simulation)."""


class HandInputSource(ABC):
    """Unified interface for Physical Leap Motion and Simulated/Mock Hand Input."""

    @abstractmethod
    def open(self) -> None:
        """Start reading hand tracking events."""

    @abstractmethod
    def close(self) -> None:
        """Stop reading and release resources."""

    @abstractmethod
    def read(self) -> HandState:
        """Return the latest HandState snapshot."""

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

