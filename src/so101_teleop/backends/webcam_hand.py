"""Webcam HandInputSource using OpenCV and MediaPipe HandLandmarker."""

import os
from pathlib import Path
import threading
import time
from typing import Optional
import numpy as np

from so101_teleop.backends.base import HandInputSource, HandState


MODEL_PATH = str(Path(__file__).resolve().parent.parent.parent.parent / "models" / "hand_landmarker.task")


class WebcamHandSource(HandInputSource):
    """
    Tracks bare hand in 3D using standard USB/built-in webcam and MediaPipe.

    Translates 21 hand landmarks to Leap-compatible HandState:
      - palm: [x, y, z] in meters (x right, y up, z toward user)
      - pinch: 0.0 (open) to 1.0 (tips touching)
      - pitch: degrees tilt
      - roll: degrees twist
      - grab: 1.0 (fist for pause/resume) or 0.0 (open hand)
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
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print(f"[WebcamHandSource] Warning: Could not open camera {self.camera_id}")
            self._running = False
            return

        # Request reasonable resolution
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

                if result.hand_landmarks:
                    lms = result.hand_landmarks[0]
                    # Array of [x, y, z] for 21 points
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=float)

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

                    # Scale factor based on palm span (wrist to middle MCP)
                    hand_span = float(np.linalg.norm(middle_mcp[:2] - wrist[:2]))
                    hand_span = max(1e-4, hand_span)

                    # 1. Palm Center in Leap coordinates:
                    # x: right is +X, left is -X (relative to center)
                    # y: up is +Y, down is -Y
                    # z: closer to camera is +Z, farther is -Z (in Leap, z toward user is +Z)
                    palm_center = (wrist + middle_mcp + index_mcp + pinky_mcp) / 4.0
                    x_norm = (palm_center[0] - 0.5) * 2.0   # range [-1, 1]
                    y_norm = -(palm_center[1] - 0.5) * 2.0  # range [-1, 1], +Y is up
                    # Baseline hand_span ~ 0.22 at ~0.5m distance
                    z_norm = (hand_span - 0.22) * 1.5

                    # Position scaled in meters (matching Leap scale ~0.2m volume)
                    palm_3d = np.array([x_norm * 0.20, y_norm * 0.20, z_norm])

                    # 2. Pinch strength (thumb tip to index tip relative to hand span)
                    pinch_dist = float(np.linalg.norm(thumb_tip - index_tip)) / hand_span
                    # Typical pinch_dist: 0.15 (pinched) to 0.65+ (open)
                    pinch = float(np.clip((0.60 - pinch_dist) / 0.45, 0.0, 1.0))

                    # 3. Fist / grab strength (fingertips curled toward wrist)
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
                    # Open hand avg_curl ~ 1.8..2.2; fist avg_curl ~ 0.7..1.0
                    grab = 1.0 if avg_curl < 1.15 else 0.0

                    # 4. Wrist pitch & roll
                    # Direction pointing along palm toward fingers
                    dir_vec = middle_mcp - wrist
                    # Vector across palm from index to pinky
                    cross_vec = pinky_mcp - index_mcp
                    normal = np.cross(dir_vec, cross_vec)
                    norm_len = np.linalg.norm(normal)
                    if norm_len > 1e-6:
                        normal /= norm_len

                    pitch = float(np.degrees(np.arctan2(-dir_vec[1], -dir_vec[2] if abs(dir_vec[2]) > 0.02 else 0.2)))
                    roll = float(np.degrees(np.arctan2(normal[0], -normal[1])))

                    with self._lock:
                        self._state.palm = palm_3d
                        self._state.pinch = pinch
                        self._state.pitch = pitch
                        self._state.roll = roll
                        self._state.grab = grab

                    if self.show_preview:
                        # Draw landmarks on preview
                        for pt in pts:
                            px, py = int(pt[0] * w), int(pt[1] * h)
                            cv2.circle(frame, (px, py), 3, (0, 255, 0), -1)
                        # Pinch line
                        cv2.line(
                            frame,
                            (int(thumb_tip[0] * w), int(thumb_tip[1] * h)),
                            (int(index_tip[0] * w), int(index_tip[1] * h)),
                            (0, 0, 255) if pinch > 0.5 else (255, 0, 0),
                            2,
                        )
                else:
                    with self._lock:
                        self._state.palm = None
                        self._state.grab = 0.0

                if self.show_preview:
                    status_text = "PAUSED (fist)" if self._state.grab > 0.5 else "TRACKING"
                    color = (0, 0, 255) if self._state.grab > 0.5 else (0, 255, 0)
                    cv2.putText(
                        frame,
                        f"SO-101 Vision Hand: {status_text} | Pinch: {self._state.pinch:.2f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                    )
                    cv2.imshow("SO-101 Vision Hand Tracker", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self._running = False
                        break

        cap.release()
        if self.show_preview:
            cv2.destroyAllWindows()
