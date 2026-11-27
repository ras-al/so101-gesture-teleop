"""Webcam HandInputSource using OpenCV and MediaPipe HandLandmarker.

Features:
  - 5-SECOND BASE NEUTRAL HAND CALIBRATION:
      * Analyzes resting hand position and span for 5.0 seconds on startup (or on 'c' key).
      * Displays an on-screen animated progress countdown bar.
      * Locks calibrated baseline (X0, Y0, Z0) as the reference frame before teleop engages.
  - SMOOTH, LOW-LAG TRACKING:
      * 1-Euro adaptive low-pass filter tuned for these units: heavy smoothing when the
        hand is still, near-zero lag when it moves.
      * Small backlash filter (a few mm) removes resting jitter anywhere in the workspace
        without the "sticky then jumpy" feel of a dead zone around the start position.
      * Depth from apparent hand size uses the larger of palm length/width, so tilting
        or turning the hand doesn't push the arm forward/back.
      * Fist detection with hysteresis and debounced gestures, so modes don't flicker.
  - LIVE ON-SCREEN MOVEMENT MESSAGING & TELEMETRY HUD:
      * Prominent directional action banners (e.g. "--> MOVING RIGHT: 45 mm/s | TARGET: +X").
      * Full skeletal wireframe with 2-jaw robotic gripper lines and clamping gauge.
      * Real-time mode badges: CALIBRATING, STANDBY, NORMAL, PRECISION, EMERGENCY STOP.
  - 3-MODE GESTURE STATE MACHINE & SPECIAL ROBOTIC COMMANDS:
      * STANDBY: Safely holds position until confirmed by Open Palm or OK sign.
      * NORMAL: Hand displacement controls the gripper. Pinch closes it, fist = clutch/hold.
      * PRECISION: Toggled with the 'p' key. Reduces movement speed to 25% for fine control.
      * Special Gestures: V-Sign (save waypoint), OK Sign (confirm), Thumbs Up (resume),
        Thumbs Down (pause/hold), Crossed Fingers (return home).
      * Independent software Emergency Stop (Spacebar / ESC).
"""

import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from gesture_recognition.gesture_classifier import GestureClassifier
from gesture_recognition.gesture_definitions import (
    Handedness,
    StaticGesture,
)
from gesture_recognition.landmark_processor import LandmarkProcessor, OneEuroFilter
from so101_teleop.backends.base import HandInputSource, HandState
from so101_teleop.config import RATE_DEADZONE, RATE_FULLSCALE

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
    # Palm knuckle bridge & heel
    (5, 9), (9, 13), (13, 17), (0, 17),
]


# Fist hysteresis on fingertip curl ratio (open hand ~1.8, fist ~1.0)
FIST_ENTER_CURL = 1.15
FIST_EXIT_CURL = 1.35

# Hand pitch/roll are measured relative to the calibrated resting hand, and small
# tilts inside this band are ignored (hands naturally tilt as they move around).
ORIENT_DEADZONE_DEG = 12.0

# A second hand must be seen (or gone) this long before 1<->2-hand mode switches,
# so a flickering detection can't swap which hand drives the arm.
DUAL_SWITCH_S = 0.3

# Gestures must be held this long before they act (seconds)
GESTURE_HOLD_S = 0.15
COMMAND_GESTURE_HOLD_S = 0.45
_COMMAND_GESTURES = (
    StaticGesture.V_SIGN,
    StaticGesture.CROSSED_FINGERS,
    StaticGesture.OK_SIGN,
    StaticGesture.THUMBS_UP,
    StaticGesture.THUMBS_DOWN,
)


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

    # Rigid core of the complete hand (wrist + 5 MCP base knuckles)
    # Wrist + 4 finger knuckles. The thumb is excluded so pinching (closing the
    # gripper) doesn't shift the hand center and nudge the arm at the worst moment.
    core_landmarks = pts[[0, 5, 9, 13, 17]]
    hand_center = np.mean(core_landmarks, axis=0)

    # Apparent hand size -> depth. Palm length (wrist -> middle knuckle) shrinks when the
    # hand pitches, palm width (index -> pinky knuckle) shrinks when it yaws; the larger
    # of the two stays steady under either rotation. 1.25 ~= length / width of a palm.
    palm_len = float(np.linalg.norm(middle_mcp[:2] - wrist[:2]))
    palm_wid = float(np.linalg.norm(index_mcp[:2] - pinky_mcp[:2]))
    hand_span = max(1e-4, palm_len, 1.25 * palm_wid)

    # Normalized camera coordinates centered at (0.5, 0.5)
    x_norm = (hand_center[0] - 0.5) * 2.2
    y_norm = -(hand_center[1] - 0.5) * 2.2
    z_norm = (hand_span - 0.18) * 2.5

    # 3D Position vector in meters
    palm_3d = np.array([x_norm * 0.25, y_norm * 0.25, z_norm * 0.25])

    # Planar Roll Angle (Computed directly in 2D image plane)
    dx = middle_mcp[0] - wrist[0]
    dy = -(middle_mcp[1] - wrist[1])
    roll = float(np.degrees(np.arctan2(dx, dy)))

    # Planar Pitch Angle (Tilting fingers forward towards camera)
    tip_vec = middle_tip - middle_mcp
    d_plane = float(np.linalg.norm(tip_vec[:2]))
    pitch = float(np.degrees(np.arctan2(tip_vec[2], max(1e-4, d_plane)))) * 1.5
    pitch = float(np.clip(pitch, -90.0, 90.0))

    # Pinch strength between thumb tip and index tip
    pinch_dist = float(np.linalg.norm(thumb_tip - index_tip)) / hand_span
    raw_pinch = float(np.clip((0.60 - pinch_dist) / 0.40, 0.0, 1.0))
    if raw_pinch < 0.06:
        pinch = 0.0
    elif raw_pinch > 0.90:
        pinch = 1.0
    else:
        pinch = raw_pinch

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
    grab = 1.0 if avg_curl < FIST_ENTER_CURL else 0.0

    return {
        "palm_3d": palm_3d,
        "pinch": pinch,
        "pitch": pitch,
        "roll": roll,
        "grab": grab,
        "curl": avg_curl,
        "pts": pts,
        "center_x": hand_center[0],
        "wrist_px": wrist[:2],
        "palm_center_px": hand_center[:2],
        "thumb_tip": thumb_tip,
        "index_tip": index_tip,
        "middle_tip": middle_tip,
        "hand_span": hand_span,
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
    Vision-based hand controller with mandatory 5-second neutral calibration,
    anti-shiver deadband + force resistance shaping, 3-mode gesture state machine,
    and live on-screen messaging.
    """

    def __init__(
        self,
        camera_id: int = 0,
        model_path: Optional[str] = None,
        show_preview: bool = True,
        mirror: bool = True,
        calibration_duration: float = 5.0,
        deadzone_radius: float = 0.0,
        force_exponent: float = 1.0,
        backlash: float = 0.004,
        control_mode: str = "position",
    ):
        self.camera_id = camera_id
        self.model_path = model_path or MODEL_PATH
        self.show_preview = show_preview
        self.mirror = mirror
        self.calibration_duration = calibration_duration
        self.deadzone_radius = deadzone_radius
        self.force_exponent = force_exponent
        self.backlash = backlash
        # Only changes the on-screen guidance; the controller does the actual mapping
        self.control_mode = control_mode

        self._lock = threading.Lock()
        self._state = HandState()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # 1-Euro adaptive filters. beta must match the signal's units: positions here
        # move ~0.1-0.5 units/s, so beta ~8 lifts the cutoff to 2-5 Hz while moving
        # (low lag) and leaves it at min_cutoff when still (no jitter).
        self._pos_filter_r = OneEuroFilter(min_cutoff=0.7, beta=8.0)
        self._angle_filter = OneEuroFilter(min_cutoff=0.8, beta=0.03)
        self._pinch_filter = OneEuroFilter(min_cutoff=2.0, beta=0.5)

        # Backlash filter output, hand-count of the last frame, fist latch
        self._held_palm: Optional[np.ndarray] = None
        self._last_dual: Optional[bool] = None
        self._fist: bool = False

        # Gesture debouncing
        self._gesture_candidate: StaticGesture = StaticGesture.NONE
        self._gesture_since: float = 0.0
        self._stable_gesture: StaticGesture = StaticGesture.NONE

        # Orientation neutral (from calibration) and 1/2-hand debouncing
        self.calib_samples_angles: List[np.ndarray] = []
        self.neutral_pitch: float = 0.0
        self.neutral_roll: float = 0.0
        self._dual_state: bool = False
        self._dual_pending_since: Optional[float] = None
        self._last_pos_cx: Optional[float] = None

        # Requests polled by the teleop loop
        self._reset_objects_requested: bool = False

        # Standalone gesture classifier & landmark processor
        self.processor = LandmarkProcessor()
        self.classifier = GestureClassifier()

        # Calibration state
        self.calibrated: bool = False
        self.calibrating: bool = True
        self.calib_elapsed: float = 0.0
        self.calib_last_time: Optional[float] = None
        self.calib_samples_pos: List[np.ndarray] = []
        self.calib_samples_span: List[float] = []
        self.calibrated_origin: Optional[np.ndarray] = None
        self.calibrated_span: float = 0.18

        # Mode State Machine: CALIBRATING -> STANDBY -> NORMAL / PRECISION
        self.current_mode: str = "CALIBRATING"
        self.emergency_stop: bool = False

        # Live movement notification banner
        self.active_movement_msg: str = "INITIALIZING..."
        self.active_gesture: StaticGesture = StaticGesture.NONE
        self.gesture_confidence: float = 0.0
        self.saved_waypoints: List[np.ndarray] = []
        self.last_waypoint_saved_time: float = -1.0

        # Velocity tracking
        self._last_calc_pos: Optional[np.ndarray] = None
        self._last_calc_time: Optional[float] = None
        self._calculated_velocity: np.ndarray = np.zeros(3)

    def reset_calibration(self) -> None:
        """Trigger re-calibration of the 5-second neutral hand base."""
        with self._lock:
            self.calibrated = False
            self.calibrating = True
            self.calib_elapsed = 0.0
            self.calib_last_time = None
            self.calib_samples_pos.clear()
            self.calib_samples_span.clear()
            self.calib_samples_angles.clear()
            self.calibrated_origin = None
            self.current_mode = "CALIBRATING"
            self.active_movement_msg = "CALIBRATION RE-STARTED: HOLD HAND STEADY"

    def toggle_emergency_stop(self) -> bool:
        """Toggle the independent software safety emergency stop."""
        with self._lock:
            self.emergency_stop = not self.emergency_stop
            if self.emergency_stop:
                self.current_mode = "E-STOP"
                self.active_movement_msg = "EMERGENCY STOPPED! PRESS SPACE TO RESET"
            else:
                self.current_mode = "STANDBY" if self.calibrated else "CALIBRATING"
                self.active_movement_msg = "E-STOP CLEARED: IN STANDBY"
            return self.emergency_stop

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
            # The worker must leave MediaPipe/OpenCV cleanly before the interpreter
            # exits; killing it mid-inference aborts the process ("terminate called
            # without an active exception"). Model start-up alone can take seconds.
            self._thread.join(timeout=10.0)
            if self._thread.is_alive():
                print("[WebcamHandSource] Warning: camera thread did not stop in time")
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
                gesture=self._state.gesture,
                dynamic_gesture=self._state.dynamic_gesture,
                confidence=self._state.confidence,
                active_message=self._state.active_message,
                mode=self._state.mode,
                calibrated=self._state.calibrated,
                calibration_progress=self._state.calibration_progress,
                calibrated_origin=self._state.calibrated_origin.copy() if self._state.calibrated_origin is not None else None,
                emergency_stop=self._state.emergency_stop,
                raw_velocity=self._state.raw_velocity.copy() if self._state.raw_velocity is not None else None,
            )

    def consume_reset_request(self) -> bool:
        """True once after the user pressed 'r' (reset sim objects) in the preview."""
        req = self._reset_objects_requested
        self._reset_objects_requested = False
        return req

    def toggle_precision(self) -> None:
        """Switch between NORMAL and PRECISION (25% speed) while active."""
        with self._lock:
            if self.current_mode == "NORMAL":
                self.current_mode = "PRECISION"
            elif self.current_mode == "PRECISION":
                self.current_mode = "NORMAL"

    def _reset_tracking(self) -> None:
        """Forget filter history (hand lost or position hand switched)."""
        self._pos_filter_r.reset()
        self._held_palm = None

    def _apply_backlash(self, pos: np.ndarray) -> np.ndarray:
        """Output follows the input only once it moves more than `backlash` away.

        Continuous everywhere (unlike a dead zone around a fixed origin), so it
        removes resting jitter without adding a jump when motion starts.
        """
        if self._held_palm is None or self.backlash <= 0.0:
            self._held_palm = pos.copy()
            return pos.copy()
        d = pos - self._held_palm
        n = float(np.linalg.norm(d))
        if n > self.backlash:
            self._held_palm = self._held_palm + d * (1.0 - self.backlash / n)
        return self._held_palm.copy()

    def _rate_banner(self, diff: np.ndarray) -> str:
        """Joystick guidance text for an offset from the calibrated center."""
        dz = np.asarray(RATE_DEADZONE)
        fs = np.asarray(RATE_FULLSCALE)
        if np.all(np.abs(diff) <= dz):
            return "CENTERED - ARM STOPPED"
        parts = []
        names = (("RIGHT", "LEFT"), ("UP", "DOWN"), ("FORWARD", "BACK"))
        for i, (pos_name, neg_name) in enumerate(names):
            if abs(diff[i]) > dz[i]:
                pct = min(100, int(100 * ((abs(diff[i]) - dz[i]) / fs[i]) ** 2))
                parts.append(f"{pos_name if diff[i] > 0 else neg_name} {pct}%")
        return "JOYSTICK: " + " + ".join(parts)

    def _draw_joystick(self, frame, palm: Optional[np.ndarray]) -> None:
        """Center box (dead zone) at the calibrated spot and a stick line to the hand."""
        import cv2
        if self.calibrated_origin is None:
            return
        h, w, _ = frame.shape
        k = 1.0 / (0.25 * 2.2)  # palm units -> normalized image coordinates

        def to_px(p):
            return int((p[0] * k + 0.5) * w), int((0.5 - p[1] * k) * h)

        c = to_px(self.calibrated_origin)
        hx, hy = int(RATE_DEADZONE[0] * k * w), int(RATE_DEADZONE[1] * k * h)
        inside = palm is None or bool(
            np.all(np.abs(palm - self.calibrated_origin) <= np.asarray(RATE_DEADZONE))
        )
        box_col = (0, 255, 120) if inside else (0, 200, 255)
        cv2.rectangle(frame, (c[0] - hx, c[1] - hy), (c[0] + hx, c[1] + hy), box_col, 2, cv2.LINE_AA)
        cv2.drawMarker(frame, c, box_col, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
        cv2.putText(frame, "CENTER", (c[0] - hx, c[1] - hy - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, box_col, 1, cv2.LINE_AA)
        if palm is not None and not inside:
            cv2.arrowedLine(frame, c, to_px(palm), (0, 200, 255), 3, cv2.LINE_AA, tipLength=0.2)
            dzz = palm[2] - self.calibrated_origin[2]
            if abs(dzz) > RATE_DEADZONE[2]:
                label = "FORWARD" if dzz > 0 else "BACK"
                cv2.putText(frame, label, (c[0] + hx + 6, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 200, 255), 2, cv2.LINE_AA)

    def _relative_angles(self, pitch: float, roll: float) -> Tuple[float, float]:
        """Pitch/roll relative to the calibrated resting hand, with a soft dead band."""
        def soft(a: float) -> float:
            return float(np.sign(a) * max(0.0, abs(a) - ORIENT_DEADZONE_DEG))
        if not self.calibrated:
            return pitch, roll
        return soft(pitch - self.neutral_pitch), soft(roll - self.neutral_roll)

    def _update_dual(self, n_hands: int, now_t: float) -> bool:
        """Debounced 1<->2-hand mode."""
        want = n_hands >= 2
        if want == self._dual_state:
            self._dual_pending_since = None
        elif self._dual_pending_since is None:
            self._dual_pending_since = now_t
        elif now_t - self._dual_pending_since >= DUAL_SWITCH_S:
            self._dual_state = want
            self._dual_pending_since = None
        return self._dual_state

    def _closest_to_last(self, hands: List[Dict[str, Any]]) -> int:
        if self._last_pos_cx is None:
            return 0
        return int(np.argmin([abs(h["center_x"] - self._last_pos_cx) for h in hands]))

    def _update_fist(self, curl: float) -> float:
        if self._fist and curl > FIST_EXIT_CURL:
            self._fist = False
        elif not self._fist and curl < FIST_ENTER_CURL:
            self._fist = True
        return 1.0 if self._fist else 0.0

    def _debounce_gesture(self, gesture: StaticGesture, now_t: float) -> StaticGesture:
        """Report a gesture only after it has been seen continuously for a short hold."""
        if gesture != self._gesture_candidate:
            self._gesture_candidate = gesture
            self._gesture_since = now_t
        hold = COMMAND_GESTURE_HOLD_S if gesture in _COMMAND_GESTURES else GESTURE_HOLD_S
        if now_t - self._gesture_since >= hold:
            self._stable_gesture = gesture
        return self._stable_gesture

    def _apply_deadband_and_force_curve(self, raw_pos: np.ndarray) -> Tuple[np.ndarray, str]:
        """Apply anti-shiver deadband and power resistance shaping relative to calibrated base."""
        if self.calibrated_origin is None:
            return raw_pos, "UNSET BASE"

        diff = raw_pos - self.calibrated_origin
        r = float(np.linalg.norm(diff))

        # 1. Deadband filter: eliminates trembling/shivering inside 2.5 cm
        if r < self.deadzone_radius:
            return self.calibrated_origin.copy(), "STABLE HOLD (DEADZONE)"

        # 2. Shift displacement outside deadband
        excess_dir = diff / max(1e-4, r)
        excess_mag = r - self.deadzone_radius

        # 3. Optional progressive resistance curve (force_exponent=1.0 -> linear/off).
        # Not capped, so large reaches are never clipped here.
        d_max = 0.18
        u = excess_mag / d_max
        u_shaped = u ** self.force_exponent
        effective_mag = u_shaped * d_max
        effective_pos = self.calibrated_origin + excess_dir * effective_mag

        # Determine directional text for user feedback
        dx, dy, dz = diff[0], diff[1], diff[2]
        ax, ay, az = abs(dx), abs(dy), abs(dz)
        speed_mm = float(np.linalg.norm(self._calculated_velocity) * 1000.0)

        if ax >= ay and ax >= az:
            dir_text = f"--> MOVING RIGHT (X+) : {speed_mm:.0f} mm/s" if dx > 0 else f"<-- MOVING LEFT (X-) : {speed_mm:.0f} mm/s"
        elif ay >= ax and ay >= az:
            dir_text = f"^ MOVING UP (Z+) : {speed_mm:.0f} mm/s" if dy > 0 else f"v MOVING DOWN (Z-) : {speed_mm:.0f} mm/s"
        else:
            dir_text = f"[+] PUSHING FORWARD (Y+) : {speed_mm:.0f} mm/s" if dz > 0 else f"[-] PULLING BACKWARD (Y-) : {speed_mm:.0f} mm/s"

        return effective_pos, dir_text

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
                raw_landmarks_list = []
                if result.hand_landmarks:
                    for lms in result.hand_landmarks:
                        pts = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=float)
                        hands.append(_extract_hand(pts))
                        raw_landmarks_list.append(pts)

                is_dual = False
                pos_gesture = StaticGesture.NONE
                wrist_gesture = StaticGesture.NONE

                # Process detected hands (Decoupled Dual-Hand or Single-Hand)
                if len(hands) >= 1:
                    is_dual = self._update_dual(len(hands), now_t) and len(hands) >= 2

                    if is_dual:
                        # Mirrored webcam convention:
                        # Left side of screen (smaller center_x): Left hand -> Wrist orientation (P/R) & Gripper
                        # Right side of screen (larger center_x): Right hand -> Arm position XYZ translation
                        if hands[0]["center_x"] < hands[1]["center_x"]:
                            hand_wrist = hands[0]
                            hand_pos = hands[1]
                            raw_wrist = raw_landmarks_list[0]
                            raw_pos = raw_landmarks_list[1]
                        else:
                            hand_wrist = hands[1]
                            hand_pos = hands[0]
                            raw_wrist = raw_landmarks_list[1]
                            raw_pos = raw_landmarks_list[0]
                    else:
                        # One hand drives everything. If a second detection flickers
                        # in, keep following the hand we were already tracking.
                        i = self._closest_to_last(hands)
                        hand_pos = hands[i]
                        hand_wrist = hands[i]
                        raw_pos = raw_landmarks_list[i]
                        raw_wrist = raw_landmarks_list[i]
                    self._last_pos_cx = hand_pos["center_x"]

                    # The position hand changes identity when a 2nd hand appears or
                    # leaves: restart filtering so the target doesn't glide across.
                    if self._last_dual is not None and is_dual != self._last_dual:
                        self._reset_tracking()
                    self._last_dual = is_dual

                    filtered_palm = self._pos_filter_r.filter(hand_pos["palm_3d"], now_t)
                    grab_val = self._update_fist(hand_pos["curl"])

                    # Filter orientation and pinch from Wrist/Gripper Hand
                    filtered_angles = self._angle_filter.filter(
                        np.array([hand_wrist["pitch"], hand_wrist["roll"]]), now_t
                    )
                    filtered_pinch = float(
                        self._pinch_filter.filter(np.array([hand_wrist["pinch"]]), now_t)[0]
                    )

                    # Compute real velocity on position hand
                    if self._last_calc_time is not None:
                        dt = max(1e-4, now_t - self._last_calc_time)
                        self._calculated_velocity = (filtered_palm - self._last_calc_pos) / dt
                    self._last_calc_pos = filtered_palm.copy()
                    self._last_calc_time = now_t

                    # Landmark processing & gesture classification
                    hand_data_pos = self.processor.process(
                        raw_pos, (h, w), handedness=Handedness.RIGHT, timestamp=now_t
                    )
                    pos_gesture, pos_conf, _ = self.classifier.classify(hand_data_pos)

                    if is_dual:
                        hand_data_wrist = self.processor.process(
                            raw_wrist, (h, w), handedness=Handedness.LEFT, timestamp=now_t
                        )
                        wrist_gesture, wrist_conf, _ = self.classifier.classify(hand_data_wrist)
                    else:
                        wrist_gesture = pos_gesture
                        wrist_conf = pos_conf

                    # Gesture resolution: Special commands from either hand, gripper from wrist hand
                    if pos_gesture in (StaticGesture.V_SIGN, StaticGesture.CROSSED_FINGERS, StaticGesture.OK_SIGN, StaticGesture.THUMBS_UP, StaticGesture.THUMBS_DOWN):
                        gesture = pos_gesture
                        conf = pos_conf
                    elif wrist_gesture in (StaticGesture.V_SIGN, StaticGesture.CROSSED_FINGERS, StaticGesture.OK_SIGN, StaticGesture.THUMBS_UP, StaticGesture.THUMBS_DOWN):
                        gesture = wrist_gesture
                        conf = wrist_conf
                    elif wrist_gesture in (StaticGesture.OPEN_PALM, StaticGesture.CLOSED_FIST, StaticGesture.PINCH):
                        gesture = wrist_gesture
                        conf = wrist_conf
                    else:
                        gesture = pos_gesture if pos_gesture != StaticGesture.NONE else wrist_gesture
                        conf = max(pos_conf, wrist_conf)

                    gesture = self._debounce_gesture(gesture, now_t)
                    self.active_gesture = gesture
                    self.gesture_confidence = conf

                    # 1. 5-SECOND BASE NEUTRAL CALIBRATION LOGIC
                    if self.calibrating:
                        if self.calib_last_time is not None:
                            self.calib_elapsed += (now_t - self.calib_last_time)
                        self.calib_last_time = now_t

                        self.calib_samples_pos.append(filtered_palm)
                        self.calib_samples_span.append(hand_pos["hand_span"])
                        self.calib_samples_angles.append(np.array(filtered_angles))

                        calib_progress = min(1.0, self.calib_elapsed / self.calibration_duration)
                        remain = max(0.0, self.calibration_duration - self.calib_elapsed)

                        if self.calib_elapsed >= self.calibration_duration:
                            self.calibrated_origin = np.mean(self.calib_samples_pos, axis=0)
                            self.calibrated_span = float(np.mean(self.calib_samples_span))
                            if self.calib_samples_angles:
                                ang = np.median(np.array(self.calib_samples_angles), axis=0)
                                self.neutral_pitch, self.neutral_roll = float(ang[0]), float(ang[1])
                            self.calibrated = True
                            self.calibrating = False
                            self.current_mode = "STANDBY"
                            self.active_movement_msg = "BASE LOCKED! SHOW OPEN PALM OR OK TO START"
                        else:
                            self.active_movement_msg = f"CALIBRATING BASE: {remain:.1f}s - HOLD HAND STEADY"

                        effective_palm = filtered_palm.copy()

                    # 2. POST-CALIBRATION: MODES & FORCE DEADBAND
                    else:
                        calib_progress = 1.0
                        if self.emergency_stop:
                            self.current_mode = "E-STOP"
                            self.active_movement_msg = "EMERGENCY STOPPED! PRESS SPACE TO RESET"
                            effective_palm = self.calibrated_origin.copy()

                        elif self.current_mode == "STANDBY":
                            effective_palm = self.calibrated_origin.copy()
                            # Explicit activation: Open Palm or OK Sign engages normal mode
                            if gesture in (StaticGesture.OPEN_PALM, StaticGesture.OK_SIGN):
                                self.current_mode = "NORMAL"
                                self.active_movement_msg = "NORMAL MODE ENGAGED - ROBOT ACTIVE"
                            else:
                                self.active_movement_msg = "STANDBY MODE: SHOW OPEN PALM OR OK TO START"

                        elif self.current_mode in ("NORMAL", "PRECISION"):
                            # Gesture Mode Transitions (precision is the 'p' key):
                            if gesture == StaticGesture.THUMBS_DOWN:
                                self.current_mode = "STANDBY"
                                self.active_movement_msg = "PAUSED (STANDBY MODE)"
                            elif gesture == StaticGesture.V_SIGN:
                                if now_t - self.last_waypoint_saved_time > 1.5:
                                    self.saved_waypoints.append(filtered_palm.copy())
                                    self.last_waypoint_saved_time = now_t
                                self.active_movement_msg = f"WAYPOINT #{len(self.saved_waypoints)} SAVED!"
                            elif gesture == StaticGesture.CROSSED_FINGERS:
                                self.active_movement_msg = "HOME COMMAND: RETURNING TO CALIBRATED BASE"

                            # Jitter removal (backlash) + optional shaping; the 25% precision
                            # scaling is applied once, in the controller.
                            shaped, move_text = self._apply_deadband_and_force_curve(filtered_palm)
                            effective_palm = self._apply_backlash(shaped)
                            if self.control_mode == "rate" and self.calibrated_origin is not None:
                                move_text = self._rate_banner(effective_palm - self.calibrated_origin)
                            if self.current_mode == "PRECISION":
                                self.active_movement_msg = f"PRECISION (25% SPEED) | {move_text}"
                            elif gesture not in (StaticGesture.V_SIGN, StaticGesture.CROSSED_FINGERS):
                                self.active_movement_msg = move_text

                    with self._lock:
                        self._state.palm = effective_palm
                        self._state.grab = grab_val
                        rel_pitch, rel_roll = self._relative_angles(
                            float(filtered_angles[0]), float(filtered_angles[1])
                        )
                        self._state.pitch = rel_pitch
                        self._state.roll = rel_roll
                        self._state.pinch = float(np.clip(filtered_pinch, 0.0, 1.0))
                        self._state.dual_mode = is_dual
                        self._state.gesture = gesture.name
                        self._state.confidence = conf
                        self._state.active_message = self.active_movement_msg
                        self._state.mode = self.current_mode
                        self._state.calibrated = self.calibrated
                        self._state.calibration_progress = calib_progress
                        self._state.calibrated_origin = self.calibrated_origin
                        self._state.emergency_stop = self.emergency_stop
                        self._state.raw_velocity = self._calculated_velocity

                    # Render preview HUD
                    if self.show_preview:
                        color = (0, 255, 120) if self.current_mode == "NORMAL" else (
                            (0, 255, 255) if self.current_mode == "PRECISION" else (
                                (0, 165, 255) if self.current_mode == "CALIBRATING" else (
                                    (0, 0, 255) if self.current_mode == "E-STOP" else (200, 200, 200)
                                )
                            )
                        )

                        if self.control_mode == "rate" and self.calibrated:
                            active = self.current_mode in ("NORMAL", "PRECISION")
                            self._draw_joystick(frame, effective_palm if active else None)

                        if is_dual:
                            # 1. Right Hand: Arm XYZ Position (Cyan)
                            _draw_hand_skeleton(frame, hand_pos["pts"], color=(255, 200, 0), thickness=2)
                            wx, wy = int(hand_pos["wrist_px"][0] * w), int(hand_pos["wrist_px"][1] * h)
                            cv2.putText(frame, "RIGHT: POS (XYZ)", (max(10, wx - 65), max(20, wy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)

                            # 2. Left Hand: Wrist Orientation & Gripper (Orange)
                            _draw_hand_skeleton(frame, hand_wrist["pts"], color=(0, 140, 255), thickness=2)
                            _draw_robot_gripper_claw(frame, hand_wrist["thumb_tip"], hand_wrist["index_tip"], self._state.pinch)
                            wwx, wwy = int(hand_wrist["wrist_px"][0] * w), int(hand_wrist["wrist_px"][1] * h)
                            cv2.putText(frame, "LEFT: WRIST & GRIPPER", (max(10, wwx - 75), max(20, wwy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv2.LINE_AA)
                        else:
                            # Single Hand All-In-One
                            _draw_hand_skeleton(frame, hand_pos["pts"], color=color, thickness=2)
                            _draw_robot_gripper_claw(frame, hand_pos["thumb_tip"], hand_pos["index_tip"], self._state.pinch)
                            wx, wy = int(hand_pos["wrist_px"][0] * w), int(hand_pos["wrist_px"][1] * h)
                            cv2.putText(frame, "1-HAND ALL-IN-ONE", (max(10, wx - 65), max(20, wy - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

                else:
                    # Hand not in view: pause calibration timer, drop filter history
                    self.calib_last_time = None
                    self._reset_tracking()
                    self._last_dual = None
                    self._fist = False
                    self._last_pos_cx = None
                    with self._lock:
                        self._state.palm = None
                        self._state.grab = 0.0
                        self._state.dual_mode = False
                        self._state.gesture = "NONE"
                        if self.calibrating:
                            self.active_movement_msg = "HAND LOST! RETURN TO CAMERA TO CONTINUE CALIBRATION"
                        else:
                            self.active_movement_msg = "NO HAND DETECTED (SAFE HOLD)"
                        self._state.active_message = self.active_movement_msg

                # 3. ON-SCREEN HUD OVERLAY RENDERING
                if self.show_preview:
                    # A. Top status bar
                    cv2.rectangle(frame, (0, 0), (w, 42), (20, 20, 20), -1)
                    cv2.line(frame, (0, 42), (w, 42), (60, 60, 60), 1)

                    mode_colors = {
                        "CALIBRATING": (0, 165, 255),
                        "STANDBY": (0, 220, 255),
                        "NORMAL": (0, 255, 120),
                        "PRECISION": (255, 255, 0),
                        "E-STOP": (0, 0, 255),
                    }
                    mode_c = mode_colors.get(self.current_mode, (200, 200, 200))
                    if is_dual:
                        cv2.putText(frame, f"MODE: {self.current_mode} [DUAL-HAND]", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, mode_c, 2, cv2.LINE_AA)
                        pos_str = pos_gesture.value if hasattr(pos_gesture, "value") else str(pos_gesture)
                        wrist_str = wrist_gesture.value if hasattr(wrist_gesture, "value") else str(wrist_gesture)
                        cv2.putText(frame, f"R(Pos): {pos_str} | L(Grip): {wrist_str}", (300, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                    else:
                        tag = " [1-HAND]" if len(hands) == 1 else ""
                        cv2.putText(frame, f"MODE: {self.current_mode}{tag}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, mode_c, 2, cv2.LINE_AA)
                        g_name = self.active_gesture.value if hasattr(self.active_gesture, "value") else str(self.active_gesture)
                        cv2.putText(frame, f"Gesture: {g_name}", (270, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

                    # B. 5-Second Calibration Progress Bar
                    if self.calibrating:
                        cal_w = w - 40
                        cal_x = 20
                        cal_y = 65
                        prog = min(1.0, self.calib_elapsed / self.calibration_duration)
                        cv2.rectangle(frame, (cal_x, cal_y), (cal_x + cal_w, cal_y + 16), (40, 40, 40), -1)
                        fill_w = int(cal_w * prog)
                        cv2.rectangle(frame, (cal_x, cal_y), (cal_x + fill_w, cal_y + 16), (0, 165, 255), -1)
                        cv2.rectangle(frame, (cal_x, cal_y), (cal_x + cal_w, cal_y + 16), (255, 255, 255), 1)
                        rem = max(0.0, self.calibration_duration - self.calib_elapsed)
                        cv2.putText(frame, f"CALIBRATING NEUTRAL BASE: {rem:.1f}s REMAINING ({int(prog*100)}%)", (cal_x, cal_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 200, 255), 1, cv2.LINE_AA)

                    # C. Real-Time Movement Banner (Center Bottom)
                    by = h - 45
                    cv2.rectangle(frame, (10, by - 26), (w - 10, by + 12), (15, 15, 15), -1)
                    banner_color = (0, 255, 120) if "CENTERED" in self.active_movement_msg else (0, 255, 255) if ("MOVING" in self.active_movement_msg or "JOYSTICK" in self.active_movement_msg) else (
                        (0, 255, 120) if "ACTIVE" in self.active_movement_msg or "ENGAGED" in self.active_movement_msg else (
                            (0, 0, 255) if "STOP" in self.active_movement_msg or "LOST" in self.active_movement_msg else (255, 255, 255)
                        )
                    )
                    cv2.rectangle(frame, (10, by - 26), (w - 10, by + 12), banner_color, 2)
                    cv2.putText(frame, self.active_movement_msg, (20, by - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.60, banner_color, 2, cv2.LINE_AA)

                    # D. Gripper Gauge & Instructions
                    grip_pct = int(self._state.pinch * 100)
                    cv2.putText(frame, f"Gripper: {grip_pct}%", (14, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.putText(frame, "[P] Precision [R] Reset [C] Calib [Space] Stop [Q] Quit", (w - 420, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

                    cv2.imshow("SO-101 Vision Hand Controller", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        self._running = False
                        break
                    elif key == ord("c"):
                        self.reset_calibration()
                    elif key == ord(" "):
                        self.toggle_emergency_stop()
                    elif key == ord("p"):
                        self.toggle_precision()
                    elif key == ord("r"):
                        self._reset_objects_requested = True

        cap.release()
        if self.show_preview:
            cv2.destroyAllWindows()
