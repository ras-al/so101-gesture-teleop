"""Dynamic movement and gesture tracking (directional motion, velocities, wrist rotation)."""

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from gesture_recognition.gesture_definitions import (
    DynamicGesture,
    DynamicMovementData,
    HandLandmarkData,
)


@dataclass
class _TrajectorySample:
    timestamp: float
    pos_norm: np.ndarray
    roll_deg: float
    hand_scale: float
    pos_px: np.ndarray


class DynamicGestureTracker:
    """Tracks continuous hand velocity, spatial displacements, and classifies dynamic motion gestures."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        gestures_cfg = cfg.get("gestures", {})
        dyn_cfg = gestures_cfg.get("dynamic_movement", {})

        self.window_duration: float = float(dyn_cfg.get("history_window_seconds", 0.4))
        self.dead_zone_xy: float = float(dyn_cfg.get("dead_zone_xy", 0.04))
        self.dead_zone_z: float = float(dyn_cfg.get("dead_zone_z", 0.05))
        self.min_velocity: float = float(dyn_cfg.get("min_velocity_threshold", 0.3))
        self.wrist_rot_deg_thresh: float = float(dyn_cfg.get("wrist_rotation_deg_threshold", 25.0))
        self.min_angular_velocity: float = float(dyn_cfg.get("min_angular_velocity_deg_s", 45.0))
        self.cooldown_duration: float = float(dyn_cfg.get("dynamic_cooldown_seconds", 0.5))

        vis_cfg = cfg.get("visualization", {})
        self.trail_length: int = int(vis_cfg.get("trail_length", 16))

        self._history: Deque[_TrajectorySample] = deque()
        self._pixel_trail: Deque[Tuple[int, int]] = deque(maxlen=self.trail_length)

        self._last_trigger_time: float = -1.0
        self._last_triggered_gesture: DynamicGesture = DynamicGesture.NONE
        self._gesture_display_hold_until: float = -1.0

    def reset(self) -> None:
        """Reset historical tracking state."""
        self._history.clear()
        self._pixel_trail.clear()
        self._last_trigger_time = -1.0
        self._last_triggered_gesture = DynamicGesture.NONE
        self._gesture_display_hold_until = -1.0

    @property
    def trail_points(self) -> List[Tuple[int, int]]:
        """Return the recent palm center pixel positions for visualization."""
        return list(self._pixel_trail)

    def _compute_direction_label(self, dx: float, dy: float, dz: float) -> str:
        """Determine human-readable dominant movement direction for HUD."""
        ax = abs(dx)
        ay = abs(dy)
        az = abs(dz)

        if ax < 0.5 * self.dead_zone_xy and ay < 0.5 * self.dead_zone_xy and az < 0.5 * self.dead_zone_z:
            return "Stationary"

        if ax >= ay and ax >= az:
            return "Left" if dx < 0 else "Right"
        if ay >= ax and ay >= az:
            return "Up" if dy < 0 else "Down"
        return "Forward" if dz < 0 else "Backward"

    def _classify_dynamic_gesture(
        self,
        dx: float,
        dy: float,
        dz: float,
        d_roll: float,
        v_xy_mag: float,
        vz: float,
        angular_vel: float,
        dt: float,
    ) -> Tuple[DynamicGesture, float]:
        """Classify dynamic gesture using intentional movement thresholds."""
        abs_dx = abs(dx)
        abs_dy = abs(dy)
        abs_dz = abs(dz)
        abs_droll = abs(d_roll)
        abs_vxy = v_xy_mag
        abs_vz = abs(vz)
        abs_ang_vel = abs(angular_vel)

        candidates: List[Tuple[DynamicGesture, float, float]] = []

        # 1. Wrist rotation gestures
        if abs_droll >= self.wrist_rot_deg_thresh and abs_ang_vel >= self.min_angular_velocity:
            conf = min(1.0, 0.6 * (abs_droll / self.wrist_rot_deg_thresh) + 0.4 * (abs_ang_vel / self.min_angular_velocity))
            if d_roll < 0:
                candidates.append((DynamicGesture.WRIST_ROTATE_LEFT, conf, abs_droll))
            else:
                candidates.append((DynamicGesture.WRIST_ROTATE_RIGHT, conf, abs_droll))

        # 2. Planar XY directional movement gestures
        if abs_vxy >= self.min_velocity:
            if abs_dx > self.dead_zone_xy and abs_dx > 1.25 * abs_dy:
                conf = min(1.0, 0.5 * (abs_dx / self.dead_zone_xy) + 0.5 * (abs_vxy / self.min_velocity))
                if dx < 0:
                    candidates.append((DynamicGesture.MOVE_LEFT, conf, abs_dx))
                else:
                    candidates.append((DynamicGesture.MOVE_RIGHT, conf, abs_dx))
            elif abs_dy > self.dead_zone_xy and abs_dy > 1.25 * abs_dx:
                conf = min(1.0, 0.5 * (abs_dy / self.dead_zone_xy) + 0.5 * (abs_vxy / self.min_velocity))
                if dy < 0:
                    candidates.append((DynamicGesture.MOVE_UP, conf, abs_dy))
                else:
                    candidates.append((DynamicGesture.MOVE_DOWN, conf, abs_dy))

        # 3. Depth Z movement gestures
        if abs_dz >= self.dead_zone_z and abs_vz >= 0.75 * self.min_velocity:
            if abs_dz > 0.75 * abs_dx and abs_dz > 0.75 * abs_dy:
                conf = min(1.0, 0.5 * (abs_dz / self.dead_zone_z) + 0.5 * (abs_vz / (0.75 * self.min_velocity)))
                if dz < 0:
                    candidates.append((DynamicGesture.MOVE_FORWARD, conf, abs_dz))
                else:
                    candidates.append((DynamicGesture.MOVE_BACKWARD, conf, abs_dz))

        if not candidates:
            return DynamicGesture.NONE, 0.0

        candidates.sort(key=lambda item: item[1], reverse=True)
        return candidates[0][0], candidates[0][1]

    def process(self, hand_data: HandLandmarkData) -> DynamicMovementData:
        """Process a new hand frame and return motion analysis with dynamic gesture."""
        now = hand_data.timestamp
        pos = hand_data.palm_center_norm.copy()
        roll = hand_data.orientation.roll_deg
        scale = hand_data.hand_scale
        px = hand_data.palm_center_px.copy()

        self._pixel_trail.append((int(px[0]), int(px[1])))

        if self._history and (now - self._history[-1].timestamp > 0.5):
            self._history.clear()

        sample = _TrajectorySample(
            timestamp=now,
            pos_norm=pos,
            roll_deg=roll,
            hand_scale=scale,
            pos_px=px,
        )
        self._history.append(sample)

        while self._history and (now - self._history[0].timestamp > self.window_duration):
            self._history.popleft()

        if len(self._history) < 2:
            return DynamicMovementData()

        first = self._history[0]
        dt = now - first.timestamp
        if dt < 0.05:
            return DynamicMovementData()

        dx = pos[0] - first.pos_norm[0]
        dy = pos[1] - first.pos_norm[1]
        scale_ratio = (scale - first.hand_scale) / max(first.hand_scale, 1e-4)
        dz_raw = (pos[2] - first.pos_norm[2]) if len(pos) > 2 else 0.0
        dz = 0.5 * dz_raw - 0.5 * scale_ratio

        d_roll = (roll - first.roll_deg + 180.0) % 360.0 - 180.0

        vx = dx / dt
        vy = dy / dt
        vz = dz / dt
        v_xy_mag = float(np.hypot(vx, vy))
        angular_vel = d_roll / dt

        direction_label = self._compute_direction_label(dx, dy, dz)

        movement_data = DynamicMovementData(
            gesture=DynamicGesture.NONE,
            confidence=0.0,
            velocity_xy=np.array([vx, vy]),
            velocity_z=vz,
            displacement_xy=np.array([dx, dy]),
            displacement_z=dz,
            angular_velocity_deg_s=angular_vel,
            angular_displacement_deg=d_roll,
            direction_label=direction_label,
        )

        if now < self._gesture_display_hold_until:
            movement_data.gesture = self._last_triggered_gesture
            movement_data.confidence = 0.85
        else:
            if now - self._last_trigger_time >= self.cooldown_duration:
                dyn_gesture, conf = self._classify_dynamic_gesture(
                    dx, dy, dz, d_roll, v_xy_mag, vz, angular_vel, dt
                )
                if dyn_gesture != DynamicGesture.NONE:
                    movement_data.gesture = dyn_gesture
                    movement_data.confidence = conf
                    self._last_trigger_time = now
                    self._last_triggered_gesture = dyn_gesture
                    self._gesture_display_hold_until = now + 0.35

        return movement_data

