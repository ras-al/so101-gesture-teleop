"""Gesture definitions: enums, landmark constants, and telemetry dataclasses."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np


class StaticGesture(Enum):
    NONE = "None"
    UNKNOWN = "Unknown"
    OPEN_PALM = "Open Palm"
    CLOSED_FIST = "Closed Fist"
    THUMBS_UP = "Thumbs Up"
    THUMBS_DOWN = "Thumbs Down"
    INDEX_POINTING = "Index Pointing"
    V_SIGN = "V Sign"
    THREE_FINGERS = "Three Fingers"
    FOUR_FINGERS = "Four Fingers"
    OK_SIGN = "OK Sign"
    PINCH = "Pinch"
    CROSSED_FINGERS = "Crossed Fingers"
    # Aliases
    OPEN_HAND = "Open Hand"
    FIST = "Fist"


class DynamicGesture(Enum):
    NONE = "None"
    MOVE_LEFT = "Move Left"
    MOVE_RIGHT = "Move Right"
    MOVE_UP = "Move Up"
    MOVE_DOWN = "Move Down"
    MOVE_FORWARD = "Move Forward"
    MOVE_BACKWARD = "Move Backward"
    WRIST_ROTATE_LEFT = "Wrist Rotate Left"
    WRIST_ROTATE_RIGHT = "Wrist Rotate Right"


class FingerName(Enum):
    THUMB = "Thumb"
    INDEX = "Index"
    MIDDLE = "Middle"
    RING = "Ring"
    PINKY = "Pinky"


class Handedness(Enum):
    LEFT = "Left"
    RIGHT = "Right"
    UNKNOWN = "Unknown"


FINGER_LANDMARK_MAP: Dict[FingerName, List[int]] = {
    FingerName.THUMB: [1, 2, 3, 4],
    FingerName.INDEX: [5, 6, 7, 8],
    FingerName.MIDDLE: [9, 10, 11, 12],
    FingerName.RING: [13, 14, 15, 16],
    FingerName.PINKY: [17, 18, 19, 20],
}

FINGER_MCP_INDICES: Dict[FingerName, int] = {
    FingerName.THUMB: 2,
    FingerName.INDEX: 5,
    FingerName.MIDDLE: 9,
    FingerName.RING: 13,
    FingerName.PINKY: 17,
}

FINGER_TIP_INDICES: Dict[FingerName, int] = {
    FingerName.THUMB: 4,
    FingerName.INDEX: 8,
    FingerName.MIDDLE: 12,
    FingerName.RING: 16,
    FingerName.PINKY: 20,
}

HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),      # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),      # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),# Ring
    (0, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (5, 9), (9, 13), (13, 17), (0, 17),  # Palm knuckle bridge & heel
]


@dataclass
class FingerState:
    name: FingerName
    is_extended: bool
    extension_ratio: float
    joint_angle_deg: float
    tip_mcp_ratio: float


@dataclass
class HandOrientationData:
    pitch_deg: float
    roll_deg: float
    yaw_deg: float
    palm_normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    facing_camera: bool = True


@dataclass
class DynamicMovementData:
    gesture: DynamicGesture = DynamicGesture.NONE
    confidence: float = 0.0
    velocity_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    velocity_z: float = 0.0
    displacement_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    displacement_z: float = 0.0
    angular_velocity_deg_s: float = 0.0
    angular_displacement_deg: float = 0.0
    direction_label: str = "Stationary"


@dataclass
class HandLandmarkData:
    landmarks_norm: np.ndarray
    landmarks_px: np.ndarray
    landmarks_world: Optional[np.ndarray] = None
    palm_center_norm: np.ndarray = field(default_factory=lambda: np.zeros(2))
    palm_center_px: np.ndarray = field(default_factory=lambda: np.zeros(2))
    hand_scale: float = 1.0
    handedness: Handedness = Handedness.UNKNOWN
    handedness_confidence: float = 0.0
    fingers: Dict[FingerName, FingerState] = field(default_factory=dict)
    pinch_distance_norm: float = 1.0
    pinch_strength: float = 0.0
    orientation: HandOrientationData = field(default_factory=lambda: HandOrientationData(0.0, 0.0, 0.0))
    timestamp: float = 0.0


@dataclass
class GestureResult:
    static_gesture: StaticGesture = StaticGesture.NONE
    static_confidence: float = 0.0
    dynamic_gesture: DynamicGesture = DynamicGesture.NONE
    dynamic_confidence: float = 0.0
    pinch_strength: float = 0.0
    pinch_distance_norm: float = 1.0
    hand_data: Optional[HandLandmarkData] = None
    dynamic_data: Optional[DynamicMovementData] = None
    is_confirmed: bool = False
    active_message: str = "Tracking..."
