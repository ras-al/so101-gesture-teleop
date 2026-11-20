"""High-level hand tracking pipeline connecting MediaPipe, LandmarkProcessor, and GestureClassifier."""

import os
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from gesture_recognition.dynamic_gesture import DynamicGestureTracker
from gesture_recognition.gesture_classifier import GestureClassifier
from gesture_recognition.gesture_definitions import (
    DynamicGesture,
    DynamicMovementData,
    GestureResult,
    HandLandmarkData,
    Handedness,
    StaticGesture,
)
from gesture_recognition.landmark_processor import LandmarkProcessor


class HandTracker:
    """End-to-end multi-hand tracking, landmark processing, and gesture recognition pipeline."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        tracker_cfg = cfg.get("tracker", {})

        model_path = tracker_cfg.get("model_path", "models/hand_landmarker.task")
        if not os.path.isabs(model_path):
            candidates = [
                model_path,
                os.path.join(os.getcwd(), model_path),
                os.path.join(os.path.dirname(os.path.dirname(__file__)), model_path),
                os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "hand_landmarker.task"),
            ]
            for p in candidates:
                if os.path.isfile(p):
                    model_path = p
                    break

        self.model_path: str = model_path
        self.num_hands: int = int(tracker_cfg.get("max_num_hands", 2))
        self.min_detection_confidence: float = float(tracker_cfg.get("min_detection_confidence", 0.5))
        self.min_presence_confidence: float = float(tracker_cfg.get("min_presence_confidence", 0.5))
        self.min_tracking_confidence: float = float(tracker_cfg.get("min_tracking_confidence", 0.5))

        self.processor = LandmarkProcessor(cfg)
        self.classifier = GestureClassifier(cfg)
        self.dynamic_trackers: Dict[Handedness, DynamicGestureTracker] = {
            Handedness.LEFT: DynamicGestureTracker(cfg),
            Handedness.RIGHT: DynamicGestureTracker(cfg),
            Handedness.UNKNOWN: DynamicGestureTracker(cfg),
        }

        self._t0: float = time.time()
        self._landmarker: Optional[vision.HandLandmarker] = None

        if os.path.isfile(self.model_path):
            base_opts = python.BaseOptions(model_asset_path=self.model_path)
            opts = vision.HandLandmarkerOptions(
                base_options=base_opts,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.num_hands,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=self.min_presence_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(opts)

    def close(self) -> None:
        """Release underlying MediaPipe native resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def reset(self) -> None:
        """Reset internal filters and motion history queues."""
        self.processor.reset()
        self.classifier.reset()
        for dt in self.dynamic_trackers.values():
            dt.reset()

    def get_trail_points(self, handedness: Handedness) -> List[Tuple[int, int]]:
        """Retrieve recent palm center pixel positions for motion trail rendering."""
        dt = self.dynamic_trackers.get(handedness)
        return dt.trail_points if dt else []

    def process_frame(
        self, frame_bgr: np.ndarray, timestamp_seconds: Optional[float] = None
    ) -> List[GestureResult]:
        """Detect and classify all hands in a single BGR video frame."""
        now = timestamp_seconds if timestamp_seconds is not None else time.time()
        if self._landmarker is None:
            return []

        h, w, _ = frame_bgr.shape
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((now - self._t0) * 1000)

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.hand_landmarks:
            return []

        gesture_results: List[GestureResult] = []

        for idx, lms in enumerate(result.hand_landmarks):
            raw_pts = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=float)

            handedness = Handedness.RIGHT
            conf = 1.0
            if result.handedness and idx < len(result.handedness):
                h_cat = result.handedness[idx][0]
                h_name = h_cat.category_name
                conf = float(h_cat.score)
                # MediaPipe treats mirrored/selfie view: Right hand looks like Left in camera without flip
                if h_name == "Left":
                    handedness = Handedness.LEFT
                elif h_name == "Right":
                    handedness = Handedness.RIGHT
                else:
                    handedness = Handedness.UNKNOWN

            world_pts = None
            if result.hand_world_landmarks and idx < len(result.hand_world_landmarks):
                world_pts = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_world_landmarks[idx]], dtype=float)

            hand_data = self.processor.process(
                raw_pts,
                image_shape=(h, w),
                handedness=handedness,
                handedness_confidence=conf,
                world_landmarks=world_pts,
                timestamp=now,
            )

            static_gesture, static_conf, is_confirmed = self.classifier.classify(hand_data)

            dt = self.dynamic_trackers.get(handedness, self.dynamic_trackers[Handedness.UNKNOWN])
            dynamic_data = dt.process(hand_data)

            msg = f"{static_gesture.value}"
            if dynamic_data.gesture != DynamicGesture.NONE:
                msg = f"{static_gesture.value} | {dynamic_data.gesture.value}"

            res = GestureResult(
                static_gesture=static_gesture,
                static_confidence=static_conf,
                dynamic_gesture=dynamic_data.gesture,
                dynamic_confidence=dynamic_data.confidence,
                pinch_strength=hand_data.pinch_strength,
                pinch_distance_norm=hand_data.pinch_distance_norm,
                hand_data=hand_data,
                dynamic_data=dynamic_data,
                is_confirmed=is_confirmed,
                active_message=msg,
            )
            gesture_results.append(res)

        return gesture_results

