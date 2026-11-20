"""Hand gesture recognition package."""

from gesture_recognition.camera import Camera
from gesture_recognition.dynamic_gesture import DynamicGestureTracker
from gesture_recognition.gesture_classifier import GestureClassifier
from gesture_recognition.gesture_definitions import (
    DynamicGesture,
    DynamicMovementData,
    FingerName,
    FingerState,
    GestureResult,
    HandLandmarkData,
    HandOrientationData,
    Handedness,
    StaticGesture,
)
from gesture_recognition.hand_orientation import HandOrientationEstimator, calculate_hand_orientation
from gesture_recognition.hand_tracker import HandTracker
from gesture_recognition.landmark_processor import LandmarkProcessor, OneEuroFilter, compute_angle_3points
from gesture_recognition.visualization import Visualizer

__all__ = [
    "Camera",
    "DynamicGesture",
    "DynamicGestureTracker",
    "DynamicMovementData",
    "FingerName",
    "FingerState",
    "GestureClassifier",
    "GestureResult",
    "HandLandmarkData",
    "HandOrientationData",
    "HandOrientationEstimator",
    "HandTracker",
    "Handedness",
    "LandmarkProcessor",
    "OneEuroFilter",
    "StaticGesture",
    "Visualizer",
    "calculate_hand_orientation",
    "compute_angle_3points",
]

