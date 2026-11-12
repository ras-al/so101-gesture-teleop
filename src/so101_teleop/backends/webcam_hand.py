"""Webcam HandInputSource using OpenCV and MediaPipe HandLandmarker.

Supports both:
  - DUAL-HAND CONTROL (Recommended):
      * Right Hand : Moves the arm in 3D (X, Y, Z) and Fist pauses/resumes.
      * Left Hand  : Controls wrist pitch tilt, wrist roll twist, and pinch gripper.
  - SINGLE-HAND CONTROL (Fallback when 1 hand is visible):
      * Single hand controls all position, wrist orientation, and gripper.
"""

import os
from pathlib import Path
import threading
import time
from typing import Optional, Dict, Any
import numpy as np

from so101_teleop.backends.base import HandInputSource, HandState


MODEL_PATH = str(Path(__file__).resolve().parent.parent.parent.parent / "models" / "hand_landmarker.task")


def _extract_hand(pts: np.ndarray) -> Dict[str, Any]:
    """Extract kinematic and gesture properties from 21 MediaPipe hand landmarks."""
    wrist = pts[0]
    thumb_tip = pts[4]
    index_mcp = pts[5]
    index_tip = pts[8]
    middle_mcp = pts[9]
    middle_tip = pts[12]
    ring_mcp = pts[13]
    ring_tip = pts[16]
    pinky_mcp = pts[17]
    pinky_tip = pts[20]

    hand_span = float(np.linalg.norm(middle_mcp[:2] - wrist[:2]))
    hand_span = max(1e-4, hand_span)

    # Palm Center in Leap-like coordinates
    # x: right is +X, left is -X
    # y: up is +Y, down is -Y
    # z: closer to camera is +Z, farther is -Z
    palm_center = (wrist + middle_mcp + index_mcp + pinky_mcp) / 4.0
    x_norm = (palm_center[0] - 0.5) * 2.0
    y_norm = -(palm_center[1] - 0.5) * 2.0
    z_norm = (hand_span - 0.22) * 1.5
    palm_3d = np.array([x_norm * 0.20, y_norm * 0.20, z_norm])

    # Pinch strength between thumb tip and index tip
    pinch_dist = float(np.linalg.norm(thumb_tip - index_tip)) / hand_span
    pinch = float(np.clip((0.60 - pinch_dist) / 0.45, 0.0, 1.0))

    # Fist / grab strength (fingertips curled toward wrist)
    tip_dists = [
        np.linalg.norm(index_tip - wrist),
        np.linalg.norm(middle_tip - wrist),
        np.linalg.norm(ring_tip - wrist),
        np.linalg.norm(pinky_tip - wrist),
    ]
    mcp_dists = [
        np.linalg.norm(index_mcp - wrist),
        np.linalg.norm(middle_mcp - wrist),
        np.linalg.norm(ring_mcp - wrist),
        np.linalg.norm(pinky_mcp - wrist),
    ]
    avg_curl = float(np.mean([t / max(1e-4, m) for t, m in zip(tip_dists, mcp_dists)]))
    grab = 1.0 if avg_curl < 1.15 else 0.0

    # Wrist pitch & roll
    dir_vec = middle_mcp - wrist
    cross_vec = pinky_mcp - index_mcp
    normal = np.cross(dir_vec, cross_vec)
    norm_len = np.linalg.norm(normal)
    if norm_len > 1e-6:
        normal /= norm_len

    pitch = float(np.degrees(np.arctan2(-dir_vec[1], -dir_vec[2] if abs(dir_vec[2]) > 0.02 else 0.2)))
    roll = float(np.degrees(np.arctan2(normal[0], -normal[1])))

    return {
        "palm_3d": palm_3d,
        "pinch": pinch,
        "pitch": pitch,
        "roll": roll,
        "grab": grab,
        "pts": pts,
        "center_x": palm_center[0],
        "wrist_px": wrist[:2],
        "thumb_tip": thumb_tip,
        "index_tip": index_tip,
    }


class WebcamHandSource(HandInputSource):
    """
    Tracks bare hand(s) in 3D using standard USB/built-in webcam and MediaPipe.

    When 2 hands are present:
      - Right Hand: Position in 3D (X, Y, Z) and Fist (pause/resume)
      - Left Hand : Orientation (wrist pitch & roll) and Gripper pinch
    """

    def __init__(
        self,
        camera_id: int = 0,
        model_path: Optional[str] = None,
        show_preview: bool = True,
        mirror: bool = True,
    ):
        self.camera_id = camera_id
        self.model_path = model_path or MODEL_PATH
        self.show_preview = show_preview
        self.mirror = mirror

        self._lock = threading.Lock()
        self._state = HandState()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def open(self) -> None:
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(
                f"MediaPipe hand model not found at {self.model_path}. "
                "Download hand_landmarker.task into the models/ directory."
            )

        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
            self._thread = None

    def read(self) -> HandState:
        with self._lock:
            return HandState(
                palm=self._state.palm.copy() if self._state.palm is not None else None,
                pinch=self._state.pinch,
                pitch=self._state.pitch,
                roll=self._state.roll,
                grab=self._state.grab,
                dual_mode=self._state.dual_mode,
            )

    def _worker(self) -> None:
        import cv2
        import mediapipe as mp

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=2,  # Track both hands
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print(f"[WebcamHandSource] Warning: Could not open camera {self.camera_id}")
            self._running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        with HandLandmarker.create_from_options(options) as landmarker:
            t0 = time.time()
            while self._running:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                if self.mirror:
                    frame = cv2.flip(frame, 1)

                h, w, _ = frame.shape
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int((time.time() - t0) * 1000)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                hands = []
                if result.hand_landmarks:
                    for lms in result.hand_landmarks:
                        pts = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=float)
                        hands.append(_extract_hand(pts))

                if len(hands) >= 2:
                    # Sort left-to-right across the mirrored screen:
                    # User's Left hand appears on left (lower center_x)
                    # User's Right hand appears on right (higher center_x)
                    hands.sort(key=lambda item: item["center_x"])
                    left_hand = hands[0]
                    right_hand = hands[1]

                    with self._lock:
                        # Right hand controls 3D position & fist pause
                        self._state.palm = right_hand["palm_3d"]
                        self._state.grab = right_hand["grab"]
                        # Left hand controls wrist orientation & gripper pinch
                        self._state.pitch = left_hand["pitch"]
                        self._state.roll = left_hand["roll"]
                        self._state.pinch = left_hand["pinch"]
                        self._state.dual_mode = True

                    if self.show_preview:
                        # Draw Left Hand (Orange/Yellow)
                        for pt in left_hand["pts"]:
                            cv2.circle(frame, (int(pt[0] * w), int(pt[1] * h)), 3, (0, 200, 255), -1)
                        # Pinch line for left hand
                        cv2.line(
                            frame,
                            (int(left_hand["thumb_tip"][0] * w), int(left_hand["thumb_tip"][1] * h)),
                            (int(left_hand["index_tip"][0] * w), int(left_hand["index_tip"][1] * h)),
                            (0, 0, 255) if left_hand["pinch"] > 0.5 else (0, 255, 255),
                            2,
                        )
                        cv2.putText(
                            frame,
                            f"LEFT: Wrist/Grip (Pinch {left_hand['pinch']:.2f})",
                            (int(left_hand["wrist_px"][0] * w) - 40, int(left_hand["wrist_px"][1] * h) - 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 220, 255),
                            2,
                        )

                        # Draw Right Hand (Cyan/Blue)
                        for pt in right_hand["pts"]:
                            cv2.circle(frame, (int(pt[0] * w), int(pt[1] * h)), 3, (255, 200, 0), -1)
                        r_status = "PAUSE (fist)" if right_hand["grab"] > 0.5 else "ARM XYZ"
                        cv2.putText(
                            frame,
                            f"RIGHT: {r_status}",
                            (int(right_hand["wrist_px"][0] * w) - 40, int(right_hand["wrist_px"][1] * h) - 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 200, 0),
                            2,
                        )

                elif len(hands) == 1:
                    single = hands[0]
                    with self._lock:
                        self._state.palm = single["palm_3d"]
                        self._state.grab = single["grab"]
                        self._state.pitch = single["pitch"]
                        self._state.roll = single["roll"]
                        self._state.pinch = single["pinch"]
                        self._state.dual_mode = False

                    if self.show_preview:
                        for pt in single["pts"]:
                            cv2.circle(frame, (int(pt[0] * w), int(pt[1] * h)), 3, (0, 255, 0), -1)
                        cv2.line(
                            frame,
                            (int(single["thumb_tip"][0] * w), int(single["thumb_tip"][1] * h)),
                            (int(single["index_tip"][0] * w), int(single["index_tip"][1] * h)),
                            (0, 0, 255) if single["pinch"] > 0.5 else (255, 0, 0),
                            2,
                        )
                        cv2.putText(
                            frame,
                            f"SINGLE HAND: Pinch {single['pinch']:.2f}",
                            (int(single["wrist_px"][0] * w) - 40, int(single["wrist_px"][1] * h) - 15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            2,
                        )

                else:
                    with self._lock:
                        self._state.palm = None
                        self._state.grab = 0.0
                        self._state.dual_mode = False

                if self.show_preview:
                    if self._state.dual_mode:
                        mode_str = "DUAL-HAND MODE [R: 3D Pos | L: Wrist+Grip]"
                        mode_col = (0, 255, 255)
                    elif self._state.palm is not None:
                        mode_str = "SINGLE-HAND MODE (Raise 2nd hand for dual)"
                        mode_col = (0, 255, 0)
                    else:
                        mode_str = "NO HAND DETECTED"
                        mode_col = (0, 0, 255)

                    cv2.putText(frame, mode_str, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, mode_col, 2)
                    cv2.imshow("SO-101 Vision Hand Tracker", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self._running = False
                        break

        cap.release()
        if self.show_preview:
            cv2.destroyAllWindows()
