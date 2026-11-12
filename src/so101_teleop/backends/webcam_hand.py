"""Webcam HandInputSource using OpenCV and MediaPipe HandLandmarker.

Features:
  - DUAL-HAND CONTROL (Recommended):
      * Right Hand : Moves the arm in 3D (X, Y, Z) and Fist toggles Pause/Resume.
      * Left Hand  : Controls wrist pitch tilt, wrist roll twist, and pinch gripper.
  - SKELETAL WIREFRAME HUD:
      * Full bone connections drawn on fingers and palm (no plain dots).
      * Visual 2-jaw robotic gripper drawn at fingertips with dynamic pinch gauge.
      * 3D motion gimbal and clutch lock badges.
"""

import os
from pathlib import Path
import threading
import time
from typing import Optional, Dict, Any, List, Tuple
import numpy as np

from so101_teleop.backends.base import HandInputSource, HandState


MODEL_PATH = str(Path(__file__).resolve().parent.parent.parent.parent / "models" / "hand_landmarker.task")

# 21 Hand Landmarks Skeleton Connections
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index finger
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle finger
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring finger
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky finger
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm knuckle bridge
    (5, 9), (9, 13), (13, 17),
]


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

    # Palm Center in normalized camera coordinates
    palm_center = (wrist + middle_mcp + index_mcp + pinky_mcp) / 4.0
    x_norm = (palm_center[0] - 0.5) * 2.2
    y_norm = -(palm_center[1] - 0.5) * 2.2
    z_norm = (hand_span - 0.18) * 2.5

    # 3D Position vector in meters:
    # x: right (+X), left (-X)
    # y: up (+Y), down (-Y)
    # z: forward toward camera (+Z), backward (-Z)
    palm_3d = np.array([x_norm * 0.25, y_norm * 0.25, z_norm * 0.25])

    # Pinch strength between thumb tip and index tip
    pinch_dist = float(np.linalg.norm(thumb_tip - index_tip)) / hand_span
    # Responsive pinch curve: clamped when fingers touch
    pinch = float(np.clip((0.62 - pinch_dist) / 0.44, 0.0, 1.0))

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
        "palm_center_px": palm_center[:2],
        "thumb_tip": thumb_tip,
        "index_tip": index_tip,
        "middle_tip": middle_tip,
    }


def _draw_hand_skeleton(frame, pts: np.ndarray, color: Tuple[int, int, int], thickness: int = 2) -> None:
    """Draw full connected skeletal bones and joint nodes on camera frame."""
    import cv2
    h, w, _ = frame.shape
    # Draw all 22 bone connections
    for i1, i2 in HAND_CONNECTIONS:
        p1 = (int(pts[i1, 0] * w), int(pts[i1, 1] * h))
        p2 = (int(pts[i2, 0] * w), int(pts[i2, 1] * h))
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)

    # Draw joint nodes
    for i, pt in enumerate(pts):
        px, py = int(pt[0] * w), int(pt[1] * h)
        node_size = 4 if i in [4, 8, 12, 16, 20] else 3
        cv2.circle(frame, (px, py), node_size + 1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (px, py), node_size + 2, color, 1, cv2.LINE_AA)


def _draw_robot_gripper_claw(frame, thumb_pt: np.ndarray, index_pt: np.ndarray, pinch: float) -> None:
    """Draw a 2-jaw robotic claw overlay between thumb and index fingers."""
    import cv2
    h, w, _ = frame.shape
    p_thumb = np.array([int(thumb_pt[0] * w), int(thumb_pt[1] * h)])
    p_index = np.array([int(index_pt[0] * w), int(index_pt[1] * h)])

    mid = ((p_thumb + p_index) / 2).astype(int)
    diff = p_index - p_thumb
    dist = float(np.linalg.norm(diff))
    normal = np.array([-diff[1], diff[0]]) / max(1e-4, dist)

    # Claw color: Cyan/Green when open, Bright Red/Orange when clamped
    claw_col = (0, int(255 * (1.0 - pinch)), int(255 * pinch)) if pinch > 0.4 else (0, 255, 200)

    # Draw mechanical claw fingers
    ext = 22
    t_claw1 = p_thumb + (normal * ext).astype(int)
    t_claw2 = t_claw1 + (diff * 0.25).astype(int)

    i_claw1 = p_index + (normal * ext).astype(int)
    i_claw2 = i_claw1 - (diff * 0.25).astype(int)

    # Draw claw lines
    cv2.line(frame, tuple(p_thumb), tuple(t_claw1), claw_col, 3, cv2.LINE_AA)
    cv2.line(frame, tuple(t_claw1), tuple(t_claw2), claw_col, 3, cv2.LINE_AA)
    cv2.line(frame, tuple(p_index), tuple(i_claw1), claw_col, 3, cv2.LINE_AA)
    cv2.line(frame, tuple(i_claw1), tuple(i_claw2), claw_col, 3, cv2.LINE_AA)

    # Draw force clamping line between fingertips
    cv2.line(frame, tuple(p_thumb), tuple(p_index), claw_col, 2 if pinch < 0.7 else 4, cv2.LINE_AA)
    cv2.circle(frame, tuple(mid), 4 if pinch < 0.7 else 7, (0, 0, 255) if pinch > 0.7 else (255, 255, 255), -1)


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
            num_hands=2,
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
                        # 1. Left Hand: Golden Orange Skeleton + Robotic Gripper Claw
                        _draw_hand_skeleton(frame, left_hand["pts"], color=(0, 180, 255), thickness=2)
                        _draw_robot_gripper_claw(frame, left_hand["thumb_tip"], left_hand["index_tip"], left_hand["pinch"])

                        grip_label = "CLAMPED" if left_hand["pinch"] > 0.7 else f"GRIPPER {int(left_hand['pinch']*100)}%"
                        cv2.putText(
                            frame,
                            f"LEFT: {grip_label}",
                            (int(left_hand["wrist_px"][0] * w) - 50, int(left_hand["wrist_px"][1] * h) + 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 200, 255),
                            2,
                            cv2.LINE_AA,
                        )

                        # 2. Right Hand: Bright Cyan Skeleton + 3D Gimbal Crosshairs
                        _draw_hand_skeleton(frame, right_hand["pts"], color=(255, 220, 0), thickness=2)

                        # Draw palm center crosshair
                        r_cx, r_cy = int(right_hand["palm_center_px"][0] * w), int(right_hand["palm_center_px"][1] * h)
                        cv2.circle(frame, (r_cx, r_cy), 18, (255, 220, 0), 2, cv2.LINE_AA)
                        cv2.line(frame, (r_cx - 24, r_cy), (r_cx + 24, r_cy), (255, 220, 0), 1, cv2.LINE_AA)
                        cv2.line(frame, (r_cx, r_cy - 24), (r_cx, r_cy + 24), (255, 220, 0), 1, cv2.LINE_AA)

                        r_status = "PAUSE (fist)" if right_hand["grab"] > 0.5 else "ARM 3D"
                        r_col = (0, 0, 255) if right_hand["grab"] > 0.5 else (255, 220, 0)
                        cv2.putText(
                            frame,
                            f"RIGHT: {r_status}",
                            (int(right_hand["wrist_px"][0] * w) - 50, int(right_hand["wrist_px"][1] * h) + 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            r_col,
                            2,
                            cv2.LINE_AA,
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
                        _draw_hand_skeleton(frame, single["pts"], color=(0, 255, 120), thickness=2)
                        _draw_robot_gripper_claw(frame, single["thumb_tip"], single["index_tip"], single["pinch"])
                        cv2.putText(
                            frame,
                            f"SINGLE HAND: Pinch {int(single['pinch']*100)}%",
                            (int(single["wrist_px"][0] * w) - 40, int(single["wrist_px"][1] * h) + 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 120),
                            2,
                            cv2.LINE_AA,
                        )

                else:
                    with self._lock:
                        self._state.palm = None
                        self._state.grab = 0.0
                        self._state.dual_mode = False

                if self.show_preview:
                    # Top HUD status banner
                    if self._state.dual_mode:
                        mode_str = "DUAL-HAND MODE [Right: 3D Pos | Left: Wrist + Gripper]"
                        mode_col = (0, 255, 255)
                    elif self._state.palm is not None:
                        mode_str = "SINGLE-HAND MODE (Raise other hand for dual mode)"
                        mode_col = (0, 255, 120)
                    else:
                        mode_str = "NO HAND IN VIEW (Raise hand in front of webcam)"
                        mode_col = (0, 0, 255)

                    # Top dark semi-transparent banner bar
                    cv2.rectangle(frame, (0, 0), (w, 38), (20, 20, 20), -1)
                    cv2.putText(frame, mode_str, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, mode_col, 2, cv2.LINE_AA)

                    # Gripper percentage bar on bottom-left
                    bar_w = 120
                    bar_h = 10
                    bx, by = 15, h - 20
                    cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (50, 50, 50), -1)
                    fill_w = int(bar_w * self._state.pinch)
                    bar_col = (0, 0, 255) if self._state.pinch > 0.7 else (0, 220, 255)
                    cv2.rectangle(frame, (bx, by), (bx + fill_w, by + bar_h), bar_col, -1)
                    cv2.putText(frame, f"Gripper: {int(self._state.pinch * 100)}%", (bx, by - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

                    cv2.imshow("SO-101 Vision Hand Tracker", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self._running = False
                        break

        cap.release()
        if self.show_preview:
            cv2.destroyAllWindows()
