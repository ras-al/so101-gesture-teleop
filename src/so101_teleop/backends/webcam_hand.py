"""Webcam HandInputSource with Two-Hand Tracking, In-Air Touchless UI, and Safety Trigger."""

import os
from pathlib import Path
import threading
import time
from typing import Optional, Tuple, Dict, Any, List
import numpy as np

from so101_teleop.backends.base import HandInputSource, HandState


MODEL_PATH = str(Path(__file__).resolve().parent.parent.parent.parent / "models" / "hand_landmarker.task")


class VirtualButton:
    """Clickable in-air button with hover detection and dwell-timer / pinch click."""

    def __init__(self, name: str, x: int, y: int, w: int, h: int, label: str):
        self.name = name
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.label = label
        self.hover_start: Optional[float] = None
        self.dwell_time: float = 0.40  # Seconds of hover to trigger click
        self.is_clicked: bool = False
        self.flash_timer: float = 0.0

    def contains(self, px: int, py: int) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h

    def update(self, px: Optional[int], py: Optional[int], is_pinched: bool) -> bool:
        clicked = False
        now = time.time()
        if px is not None and py is not None and self.contains(px, py):
            if self.hover_start is None:
                self.hover_start = now

            hover_dur = now - self.hover_start
            # Trigger either on dwell time or instant pinch while hovering
            if (hover_dur >= self.dwell_time or is_pinched) and not self.is_clicked:
                clicked = True
                self.is_clicked = True
                self.flash_timer = now + 0.25
        else:
            self.hover_start = None
            self.is_clicked = False
        return clicked

    def draw(self, frame, cv2):
        now = time.time()
        is_hovered = self.hover_start is not None
        is_flashing = now < self.flash_timer

        if is_flashing:
            bg_color = (0, 255, 0)
            text_color = (0, 0, 0)
        elif is_hovered:
            bg_color = (60, 60, 160)
            text_color = (255, 255, 255)
        else:
            bg_color = (30, 30, 30)
            text_color = (200, 200, 200)

        # Draw box
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.w, self.y + self.h), bg_color, -1)
        border_color = (0, 255, 255) if is_hovered else (80, 80, 80)
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.w, self.y + self.h), border_color, 2)

        # Progress bar for dwell timer
        if is_hovered and not is_flashing and self.hover_start is not None:
            progress = min(1.0, (now - self.hover_start) / self.dwell_time)
            pw = int(self.w * progress)
            cv2.rectangle(frame, (self.x, self.y + self.h - 4), (self.x + pw, self.y + self.h), (0, 255, 255), -1)

        # Draw centered text
        text_size = cv2.getTextSize(self.label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        tx = self.x + (self.w - text_size[0]) // 2
        ty = self.y + (self.h + text_size[1]) // 2
        cv2.putText(frame, self.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)


class VirtualSlider:
    """Vertical in-air slider controllable by fingertip height."""

    def __init__(self, name: str, x: int, y: int, w: int, h: int, label: str, min_v: float, max_v: float, init_v: float):
        self.name = name
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.label = label
        self.min_v = min_v
        self.max_v = max_v
        self.value = init_v
        self.is_dragging = False

    def contains(self, px: int, py: int) -> bool:
        # Generous horizontal hover margin (20px extra)
        return (self.x - 20) <= px <= (self.x + self.w + 20) and self.y <= py <= (self.y + self.h)

    def update(self, px: Optional[int], py: Optional[int]) -> bool:
        changed = False
        if px is not None and py is not None and self.contains(px, py):
            self.is_dragging = True
            # Invert: top is max_v, bottom is min_v
            ratio = 1.0 - np.clip((py - self.y) / float(self.h), 0.0, 1.0)
            self.value = float(self.min_v + ratio * (self.max_v - self.min_v))
            changed = True
        else:
            self.is_dragging = False
        return changed

    def draw(self, frame, cv2):
        # Draw track background
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.w, self.y + self.h), (25, 25, 25), -1)
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.w, self.y + self.h), (80, 80, 80), 1)

        # Filled portion
        ratio = (self.value - self.min_v) / max(1e-6, (self.max_v - self.min_v))
        filled_h = int(self.h * ratio)
        fill_color = (0, 200, 255) if self.is_dragging else (0, 140, 200)
        cv2.rectangle(
            frame,
            (self.x + 2, self.y + self.h - filled_h),
            (self.x + self.w - 2, self.y + self.h),
            fill_color,
            -1,
        )

        # Knob handle
        knob_y = int(self.y + self.h - filled_h)
        cv2.rectangle(frame, (self.x - 4, knob_y - 4), (self.x + self.w + 4, knob_y + 4), (255, 255, 255), -1)

        # Labels
        cv2.putText(
            frame,
            self.label,
            (self.x - 5, self.y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        val_str = f"{self.value:.2f}" if (self.max_v - self.min_v) <= 1.0 else f"{int(self.value)}"
        cv2.putText(
            frame,
            val_str,
            (self.x - 2, self.y + self.h + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )


class WebcamHandSource(HandInputSource):
    """
    Two-Hand Vision Tracker with in-air touchless buttons & sliders HUD.

    Control Layout:
      - Right Hand: 3D spatial joystick (XYZ palm position + wrist pitch/roll).
      - Left Hand : Gripper pinch controller + In-Air UI Laser Pointer.
      - Buttons   : [ENGAGE / PAUSE], [RESET HOME]
      - Sliders   : [SPEED SCALE], [GRIPPER]
    """

    HAND_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
        (0, 5), (5, 6), (6, 7), (7, 8),        # Index
        (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
        (9, 13), (13, 14), (14, 15), (15, 16), # Ring
        (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
        (0, 17),                               # Palm base
    ]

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

        # Virtual in-air UI widgets
        self.btn_pause = VirtualButton("pause", 470, 20, 150, 40, "ENGAGE / PAUSE")
        self.btn_home = VirtualButton("home", 470, 70, 150, 40, "RESET HOME")
        self.slider_speed = VirtualSlider("speed", 25, 55, 26, 170, "SPEED", 0.1, 1.0, 0.5)
        self.slider_grip = VirtualSlider("grip", 85, 55, 26, 170, "GRIP %", 0.0, 100.0, 60.0)

    def open(self) -> None:
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"MediaPipe hand model not found at {self.model_path}")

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
            # Consume reset_home one-shot trigger
            st = HandState(
                palm=self._state.palm.copy() if self._state.palm is not None else None,
                pinch=self._state.pinch,
                pitch=self._state.pitch,
                roll=self._state.roll,
                grab=self._state.grab,
                left_palm=self._state.left_palm.copy() if self._state.left_palm is not None else None,
                left_pinch=self._state.left_pinch,
                left_grab=self._state.left_grab,
                is_two_hand=self._state.is_two_hand,
                engaged=self._state.engaged,
                ui_speed_scale=self._state.ui_speed_scale,
                ui_gripper_val=self._state.ui_gripper_val,
                ui_reset_home=self._state.ui_reset_home,
            )
            self._state.ui_reset_home = False
            return st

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
            print(f"[WebcamHandSource] Error: Unable to open webcam {self.camera_id}")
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

                right_pts = None
                left_pts = None
                n_hands = len(result.hand_landmarks) if result.hand_landmarks else 0

                # Separate Left and Right hands
                if n_hands == 1:
                    pts = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]], dtype=float)
                    wrist_x = pts[0][0]
                    if wrist_x > 0.55:
                        right_pts = pts
                    elif wrist_x < 0.45:
                        left_pts = pts
                    else:
                        right_pts = pts  # Default to right motion hand
                elif n_hands >= 2:
                    p1 = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]], dtype=float)
                    p2 = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[1]], dtype=float)
                    if p1[0][0] < p2[0][0]:
                        left_pts, right_pts = p1, p2
                    else:
                        left_pts, right_pts = p2, p1

                # 1. Process Right Hand (Spatial Joystick)
                r_palm_3d, r_pinch, r_pitch, r_roll, r_grab = None, 0.0, 0.0, 0.0, 0.0
                if right_pts is not None:
                    r_palm_3d, r_pinch, r_pitch, r_roll, r_grab = self._process_spatial_hand(right_pts)

                # 2. Process Left Hand (Gripper & UI Laser Pointer)
                l_palm_3d, l_pinch, l_grab = None, 0.0, 0.0
                pointer_px, pointer_py = None, None
                if left_pts is not None:
                    l_palm_3d, l_pinch, _, _, l_grab = self._process_spatial_hand(left_pts)
                    pointer_px = int(left_pts[8][0] * w)
                    pointer_py = int(left_pts[8][1] * h)
                elif right_pts is not None:
                    # Single hand mode: right index finger can also point to UI if placed near widgets
                    rx, ry = int(right_pts[8][0] * w), int(right_pts[8][1] * h)
                    if rx < 160 or rx > 450:
                        pointer_px, pointer_py = rx, ry

                # 3. In-Air UI Interaction
                ui_pinched = (l_pinch > 0.6) if left_pts is not None else (r_pinch > 0.6)
                if self.btn_pause.update(pointer_px, pointer_py, ui_pinched):
                    with self._lock:
                        self._state.engaged = not self._state.engaged

                if self.btn_home.update(pointer_px, pointer_py, ui_pinched):
                    with self._lock:
                        self._state.ui_reset_home = True

                if self.slider_speed.update(pointer_px, pointer_py):
                    with self._lock:
                        self._state.ui_speed_scale = self.slider_speed.value

                if self.slider_grip.update(pointer_px, pointer_py):
                    with self._lock:
                        self._state.ui_gripper_val = self.slider_grip.value

                # 4. Trigger / Deadman gesture safety
                # If left hand makes a tight fist, auto-pause
                if left_pts is not None and l_grab > 0.85:
                    with self._lock:
                        self._state.engaged = False

                # Sync back to shared HandState
                with self._lock:
                    self._state.palm = r_palm_3d
                    self._state.pinch = r_pinch
                    self._state.pitch = r_pitch
                    self._state.roll = r_roll
                    self._state.grab = r_grab

                    self._state.left_palm = l_palm_3d
                    self._state.left_pinch = l_pinch
                    self._state.left_grab = l_grab
                    self._state.is_two_hand = (right_pts is not None and left_pts is not None)

                # 5. Render HUD Overlay
                if self.show_preview:
                    self._draw_hud(
                        frame,
                        cv2,
                        right_pts,
                        left_pts,
                        pointer_px,
                        pointer_py,
                        w,
                        h,
                    )
                    cv2.imshow("SO-101 Hologram Teleop HUD", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self._running = False
                        break

        cap.release()
        if self.show_preview:
            cv2.destroyAllWindows()

    def _process_spatial_hand(self, pts: np.ndarray) -> Tuple[np.ndarray, float, float, float, float]:
        """Extract Leap-compatible 3D palm coordinate, pitch, roll, pinch, and grab."""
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

        # 3D Palm center: X right/left, Y up/down, Z depth
        palm_center = (wrist + middle_mcp + index_mcp + pinky_mcp) / 4.0
        x_norm = (palm_center[0] - 0.5) * 2.0
        y_norm = -(palm_center[1] - 0.5) * 2.0
        z_norm = (hand_span - 0.22) * 1.5
        palm_3d = np.array([x_norm * 0.20, y_norm * 0.20, z_norm])

        # Pinch
        pinch_dist = float(np.linalg.norm(thumb_tip - index_tip)) / hand_span
        pinch = float(np.clip((0.60 - pinch_dist) / 0.45, 0.0, 1.0))

        # Grab / Fist
        tip_dists = [np.linalg.norm(t - wrist) for t in [index_tip, middle_tip, ring_tip, pinky_tip]]
        mcp_dists = [np.linalg.norm(m - wrist) for m in [index_mcp, middle_mcp, ring_mcp, pinky_mcp]]
        avg_curl = float(np.mean([t / max(1e-4, m) for t, m in zip(tip_dists, mcp_dists)]))
        grab = 1.0 if avg_curl < 1.15 else 0.0

        # Pitch & Roll
        dir_vec = middle_mcp - wrist
        cross_vec = pinky_mcp - index_mcp
        normal = np.cross(dir_vec, cross_vec)
        n_len = np.linalg.norm(normal)
        if n_len > 1e-6:
            normal /= n_len

        pitch = float(np.degrees(np.arctan2(-dir_vec[1], -dir_vec[2] if abs(dir_vec[2]) > 0.02 else 0.2)))
        roll = float(np.degrees(np.arctan2(normal[0], -normal[1])))

        return palm_3d, pinch, pitch, roll, grab

    def _draw_hud(
        self,
        frame,
        cv2,
        right_pts: Optional[np.ndarray],
        left_pts: Optional[np.ndarray],
        pointer_px: Optional[int],
        pointer_py: Optional[int],
        w: int,
        h: int,
    ) -> None:
        """Render futuristic sci-fi HUD with widgets, skeleton links, and cursor."""
        # Top banner background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 40), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Status text
        with self._lock:
            engaged = self._state.engaged
            two_hand = self._state.is_two_hand
            speed_val = self._state.ui_speed_scale

        mode_str = "BIMANUAL 2-HAND" if two_hand else "SINGLE HAND"
        status_color = (0, 255, 0) if engaged else (0, 0, 255)
        status_str = "ACTIVE (ENGAGED)" if engaged else "PAUSED (LOCKED)"

        cv2.putText(frame, f"{mode_str} | {status_str} | Speed: {speed_val:.2f}x", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2, cv2.LINE_AA)

        # Draw interactive widgets
        self.btn_pause.draw(frame, cv2)
        self.btn_home.draw(frame, cv2)
        self.slider_speed.draw(frame, cv2)
        self.slider_grip.draw(frame, cv2)

        # Draw skeletons
        if right_pts is not None:
            # Cyan for Right hand (Motion)
            self._draw_skeleton(frame, cv2, right_pts, w, h, (0, 255, 255), "R: ARM POS")
        if left_pts is not None:
            # Orange for Left hand (Tool/Grip)
            self._draw_skeleton(frame, cv2, left_pts, w, h, (0, 140, 255), "L: GRIPPER")

        # Draw laser pointer / in-air mouse cursor
        if pointer_px is not None and pointer_py is not None:
            cv2.circle(frame, (pointer_px, pointer_py), 10, (0, 255, 255), 2)
            cv2.circle(frame, (pointer_px, pointer_py), 3, (0, 255, 255), -1)
            cv2.line(frame, (pointer_px - 15, pointer_py), (pointer_px + 15, pointer_py), (0, 255, 255), 1)
            cv2.line(frame, (pointer_px, pointer_py - 15), (pointer_px, pointer_py + 15), (0, 255, 255), 1)

    def _draw_skeleton(self, frame, cv2, pts: np.ndarray, w: int, h: int, color: Tuple[int, int, int], label: str) -> None:
        for p1, p2 in self.HAND_CONNECTIONS:
            x1, y1 = int(pts[p1][0] * w), int(pts[p1][1] * h)
            x2, y2 = int(pts[p2][0] * w), int(pts[p2][1] * h)
            cv2.line(frame, (x1, y1), (x2, y2), color, 2)
        for pt in pts:
            px, py = int(pt[0] * w), int(pt[1] * h)
            cv2.circle(frame, (px, py), 3, (255, 255, 255), -1)
        # Label above wrist
        wx, wy = int(pts[0][0] * w), int(pts[0][1] * h)
        cv2.putText(frame, label, (wx - 30, wy + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
