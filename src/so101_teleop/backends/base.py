"""Abstract base classes for Robot Backends and Hand Input Sources."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class HandState:
    """Normalized hand tracking frame matching Leap Motion and 2-hand vision conventions."""
    palm: Optional[np.ndarray] = None  # Right hand [x, y, z] in meters (Leap frame) or None if unseen
    pinch: float = 0.0                 # Right hand pinch 0.0 (open) .. 1.0 (closed)
    pitch: float = 0.0                 # Right hand pitch (degrees)
    roll: float = 0.0                  # Right hand roll (degrees)
    grab: float = 0.0                  # Right hand grab 0.0 (open) .. 1.0 (fist)

    # 2-Hand Bimanual controls
    left_palm: Optional[np.ndarray] = None
    left_pinch: float = 0.0            # Left hand pinch (drives gripper in 2-hand mode)
    left_grab: float = 0.0             # Left hand fist (clutch toggle / deadman)
    is_two_hand: bool = False          # True when both hands are detected

    # In-Air Virtual UI & Trigger state
    engaged: bool = True               # Deadman safety trigger: False = arm motion frozen
    ui_speed_scale: float = 0.5        # Speed scale slider (0.1x to 1.0x)
    ui_gripper_val: Optional[float] = None  # Direct slider override for gripper (0 to 100)
    ui_reset_home: bool = False        # True when [RESET HOME] button is pressed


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

