"""Webcam HandInputSource using OpenCV and MediaPipe HandLandmarker.

Features:
  - ANTI-SHIVER 1-EURO FILTER:
      * Adaptive cutoff filter kills landmark trembling when resting, with zero lag on quick motion.
  - COMPLETE HAND TRACKING:
      * Position is anchored on the rigid bony core of the entire hand (wrist + 5 MCP knuckles).
  - PLANAR ROBUST ORIENTATION:
      * Roll angle is computed directly in the 2D camera plane: perfectly stable even when hand is flat.
      * When hand returns to upright (0 deg), the robot wrist returns to 0 deg immediately.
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


class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al., CHI 2012) for jitter-free tracking."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None
        self.t_prev: Optional[float] = None

    def _smoothing_factor(self, dt: float, cutoff: float) -> float:
        r = 2.0 * np.pi * cutoff * dt
        return r / (r + 1.0)

    def filter(self, x: np.ndarray, t: float) -> np.ndarray:
        x_arr = np.array(x, dtype=float)
        if self.t_prev is None:
            self.x_prev = x_arr.copy()
            self.dx_prev = np.zeros_like(x_arr)
            self.t_prev = t
            return self.x_prev.copy()

        dt = max(1e-4, t - self.t_prev)
        self.t_prev = t

        dx = (x_arr - self.x_prev) / dt
        edx = self._smoothing_factor(dt, self.d_cutoff)
        dx_hat = edx * dx + (1.0 - edx) * self.dx_prev
        self.dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(dx_hat))
        a = self._smoothing_factor(dt, cutoff)
        x_hat = a * x_arr + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat


def _extract_hand(pts: np.ndarray) -> Dict[str, Any]:
    """Extract kinematic and gesture properties from complete hand structure."""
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

    # 1. Complete hand center using the rigid core of the hand
    # (wrist + 5 base knuckles: thumb base, index, middle, ring, pinky)
    core_landmarks = pts[[0, 2, 5, 9, 13, 17]]
    hand_center = np.mean(core_landmarks, axis=0)

    # Hand span (distance from wrist to middle knuckle)
    hand_span = float(np.linalg.norm(middle_mcp[:2] - wrist[:2]))
    hand_span = max(1e-4, hand_span)

    # Normalized camera coordinates
    x_norm = (hand_center[0] - 0.5) * 2.2
    y_norm = -(hand_center[1] - 0.5) * 2.2
    z_norm = (hand_span - 0.18) * 2.5

    # 3D Position vector in meters:
    # x: right (+X), left (-X)
    # y: up (+Y), down (-Y)
    # z: forward toward camera (+Z), backward (-Z)
    palm_3d = np.array([x_norm * 0.25, y_norm * 0.25, z_norm * 0.25])

    # 2. Planar Roll Angle (Computed directly in 2D image plane)
    # Vector from wrist (0) to middle knuckle (9)
    dx = middle_mcp[0] - wrist[0]
    dy = -(middle_mcp[1] - wrist[1])  # Up is positive
    # Upright hand -> dx=0, dy>0 -> arctan2(0, dy) = 0.0 degrees!
    # Tilting right -> positive degrees; tilting left -> negative degrees.
    roll = float(np.degrees(np.arctan2(dx, dy)))

    # 3. Planar Pitch Angle (Tilting fingers forward towards camera)
    tip_vec = middle_tip - middle_mcp
    d_plane = float(np.linalg.norm(tip_vec[:2]))
    # When fingers point straight up: tip_vec[2] ~ 0 -> pitch = 0 deg
    # When fingers bend toward camera: tip_vec[2] < 0 -> negative pitch
    pitch = float(np.degrees(np.arctan2(tip_vec[2], max(1e-4, d_plane)))) * 1.5

    # 4. Pinch strength between thumb tip and index tip
    pinch_dist = float(np.linalg.norm(thumb_tip - index_tip)) / hand_span
    raw_pinch = float(np.clip((0.60 - pinch_dist) / 0.40, 0.0, 1.0))
    # Deadband filter to prevent flickering
    if raw_pinch < 0.06:
        pinch = 0.0
    elif raw_pinch > 0.90:
        pinch = 1.0
    else:
        pinch = raw_pinch

    # 5. Fist / grab strength (fingertips curled toward wrist)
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

    return {
        "palm_3d": palm_3d,
        "pinch": pinch,
        "pitch": pitch,
        "roll": roll,
        "grab": grab,
        "pts": pts,
        "center_x": hand_center[0],
        "wrist_px": wrist[:2],
        "palm_center_px": hand_center[:2],
        "thumb_tip": thumb_tip,
        "index_tip": index_tip,
        "middle_tip": middle_tip,
    }


def _draw_hand_skeleton(frame, pts: np.ndarray, color: Tuple[int, int, int], thickness: int = 2) -> None:
    """Draw full connected skeletal bones and joint nodes on camera frame."""
    import cv2
    h, w, _ = frame.shape
    for i1, i2 in HAND_CONNECTIONS:
        p1 = (int(pts[i1, 0] * w), int(pts[i1, 1] * h))
        p2 = (int(pts[i2, 0] * w), int(pts[i2, 1] * h))
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)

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

    claw_col = (0, int(255 * (1.0 - pinch)), int(255 * pinch)) if pinch > 0.4 else (0, 255, 200)

    ext = 22
    t_claw1 = p_thumb + (normal * ext).astype(int)
    t_claw2 = t_claw1 + (diff * 0.25).astype(int)

    i_claw1 = p_index + (normal * ext).astype(int)
    i_claw2 = i_claw1 - (diff * 0.25).astype(int)

    cv2.line(frame, tuple(p_thumb), tuple(t_claw1), claw_col, 3, cv2.LINE_AA)
    cv2.line(frame, tuple(t_claw1), tuple(t_claw2), claw_col, 3, cv2.LINE_AA)
    cv2.line(frame, tuple(p_index), tuple(i_claw1), claw_col, 3, cv2.LINE_AA)
    cv2.line(frame, tuple(i_claw1), tuple(i_claw2), claw_col, 3, cv2.LINE_AA)

    cv2.line(frame, tuple(p_thumb), tuple(p_index), claw_col, 2 if pinch < 0.7 else 4, cv2.LINE_AA)
    cv2.circle(frame, tuple(mid), 4 if pinch < 0.7 else 7, (0, 0, 255) if pinch > 0.7 else (255, 255, 255), -1)


class WebcamHandSource(HandInputSource):
    """
    Tracks bare hand(s) in 3D using standard USB/built-in webcam and MediaPipe.

    Includes 1-Euro adaptive low-pass filtering to eliminate all trembling/shivering.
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

        # Anti-shiver 1-Euro adaptive filters
        self._pos_filter_r = OneEuroFilter(min_cutoff=0.8, beta=0.015)
        self._pos_filter_l = OneEuroFilter(min_cutoff=0.8, beta=0.015)
        self._angle_filter = OneEuroFilter(min_cutoff=1.0, beta=0.02)
        self._pinch_filter = OneEuroFilter(min_cutoff=1.2, beta=0.02)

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
                now_t = time.time()
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                if self.mirror:
                    frame = cv2.flip(frame, 1)

                h, w, _ = frame.shape
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int((now_t - t0) * 1000)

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

                    # Filter coordinates through 1-Euro filters to eliminate trembling
                    filtered_palm = self._pos_filter_r.filter(right_hand["palm_3d"], now_t)
                    filtered_angles = self._angle_filter.filter(
                        np.array([left_hand["pitch"], left_hand["roll"]]), now_t
                    )
                    filtered_pinch = float(
                        self._pinch_filter.filter(np.array([left_hand["pinch"]]), now_t)[0]
                    )

                    with self._lock:
                        self._state.palm = filtered_palm
                        self._state.grab = right_hand["grab"]
                        self._state.pitch = float(filtered_angles[0])
                        self._state.roll = float(filtered_angles[1])
                        self._state.pinch = float(np.clip(filtered_pinch, 0.0, 1.0))
                        self._state.dual_mode = True

                    if self.show_preview:
                        # 1. Left Hand: Golden Orange Skeleton + Robotic Gripper Claw
                        _draw_hand_skeleton(frame, left_hand["pts"], color=(0, 180, 255), thickness=2)
                        _draw_robot_gripper_claw(frame, left_hand["thumb_tip"], left_hand["index_tip"], self._state.pinch)

                        grip_label = "CLAMPED" if self._state.pinch > 0.7 else f"GRIPPER {int(self._state.pinch*100)}%"
                        cv2.putText(
                            frame,
                            f"LEFT: {grip_label} (Roll {self._state.roll:.0f}deg)",
                            (int(left_hand["wrist_px"][0] * w) - 50, int(left_hand["wrist_px"][1] * h) + 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.50,
                            (0, 200, 255),
                            2,
                            cv2.LINE_AA,
                        )

                        # 2. Right Hand: Bright Cyan Skeleton + 3D Gimbal Crosshairs
                        _draw_hand_skeleton(frame, right_hand["pts"], color=(255, 220, 0), thickness=2)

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
                            0.50,
                            r_col,
                            2,
                            cv2.LINE_AA,
                        )

                elif len(hands) == 1:
                    single = hands[0]
                    filtered_palm = self._pos_filter_r.filter(single["palm_3d"], now_t)
                    filtered_angles = self._angle_filter.filter(
                        np.array([single["pitch"], single["roll"]]), now_t
                    )
                    filtered_pinch = float(
                        self._pinch_filter.filter(np.array([single["pinch"]]), now_t)[0]
                    )

                    with self._lock:
                        self._state.palm = filtered_palm
                        self._state.grab = single["grab"]
                        self._state.pitch = float(filtered_angles[0])
                        self._state.roll = float(filtered_angles[1])
                        self._state.pinch = float(np.clip(filtered_pinch, 0.0, 1.0))
                        self._state.dual_mode = False

                    if self.show_preview:
                        _draw_hand_skeleton(frame, single["pts"], color=(0, 255, 120), thickness=2)
                        _draw_robot_gripper_claw(frame, single["thumb_tip"], single["index_tip"], self._state.pinch)
                        cv2.putText(
                            frame,
                            f"SINGLE HAND: Pinch {int(self._state.pinch*100)}%",
                            (int(single["wrist_px"][0] * w) - 40, int(single["wrist_px"][1] * h) + 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.50,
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
                    if self._state.dual_mode:
                        mode_str = "DUAL-HAND MODE [Right: 3D Pos | Left: Wrist + Gripper]"
                        mode_col = (0, 255, 255)
                    elif self._state.palm is not None:
                        mode_str = "SINGLE-HAND MODE (Raise other hand for dual mode)"
                        mode_col = (0, 255, 120)
                    else:
                        mode_str = "NO HAND IN VIEW (Raise hand in front of webcam)"
                        mode_col = (0, 0, 255)

                    cv2.rectangle(frame, (0, 0), (w, 38), (20, 20, 20), -1)
                    cv2.putText(frame, mode_str, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, mode_col, 2, cv2.LINE_AA)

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
