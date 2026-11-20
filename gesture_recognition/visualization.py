"""Visualization HUD: skeletal overlay, gesture banners, telemetry cards, and trails."""

from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from gesture_recognition.gesture_definitions import (
    HAND_CONNECTIONS,
    DynamicGesture,
    DynamicMovementData,
    FingerName,
    GestureResult,
    HandLandmarkData,
    Handedness,
    StaticGesture,
)


class Visualizer:
    """Renders comprehensive HUD overlay for hand telemetry, skeletal lines, and gestures."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        vis_cfg = cfg.get("visualization", {})

        self.config: Dict[str, Any] = cfg
        self.show_landmarks: bool = vis_cfg.get("show_landmarks", True)
        self.show_skeleton: bool = vis_cfg.get("show_skeleton", True)
        self.show_hud: bool = vis_cfg.get("show_hud", True)
        self.show_dynamic: bool = vis_cfg.get("show_dynamic_indicators", True)
        self.show_trails: bool = vis_cfg.get("show_trails", True)

        colors_cfg = vis_cfg.get("colors", {})
        self.col_left: Tuple[int, int, int] = tuple(colors_cfg.get("left_hand", (0, 180, 255)))
        self.col_right: Tuple[int, int, int] = tuple(colors_cfg.get("right_hand", (255, 220, 0)))
        self.col_active: Tuple[int, int, int] = tuple(colors_cfg.get("active_gesture", (0, 255, 120)))
        self.col_alert: Tuple[int, int, int] = (0, 0, 255)
        self.col_text: Tuple[int, int, int] = (255, 255, 255)
        self.col_bg: Tuple[int, int, int] = (20, 20, 20)

    def _render_top_bar(self, canvas: np.ndarray, fps: float, hand_count: int) -> None:
        """Render top status bar banner."""
        h, w, _ = canvas.shape
        cv2.rectangle(canvas, (0, 0), (w, 36), self.col_bg, -1)
        cv2.line(canvas, (0, 36), (w, 36), (60, 60, 60), 1)

        fps_text = f"FPS: {fps:4.1f}"
        hand_text = f"Hands: {hand_count}"
        cv2.putText(canvas, "SO-101 GESTURE TELEOP", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2, cv2.LINE_AA)
        cv2.putText(canvas, hand_text, (w - 220, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.col_text, 1, cv2.LINE_AA)
        cv2.putText(canvas, fps_text, (w - 110, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)

    def _render_tracking_lost(self, canvas: np.ndarray) -> None:
        """Display notice when no hands are within camera view."""
        h, w, _ = canvas.shape
        msg = "NO HAND DETECTED - PLACE HAND IN VIEW"
        cv2.putText(canvas, msg, (w // 2 - 200, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    def _render_skeleton(self, canvas: np.ndarray, landmarks_px: np.ndarray, color: Tuple[int, int, int]) -> None:
        """Render the 21-landmark skeletal bones with anti-aliasing."""
        for i1, i2 in HAND_CONNECTIONS:
            p1 = (int(landmarks_px[i1, 0]), int(landmarks_px[i1, 1]))
            p2 = (int(landmarks_px[i2, 0]), int(landmarks_px[i2, 1]))
            cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)

    def _render_landmarks(self, canvas: np.ndarray, landmarks_px: np.ndarray) -> None:
        """Render circles on all 21 hand landmarks."""
        for i, pt in enumerate(landmarks_px):
            px, py = int(pt[0]), int(pt[1])
            node_r = 5 if i in [4, 8, 12, 16, 20] else 3
            cv2.circle(canvas, (px, py), node_r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), node_r + 1, (40, 40, 40), 1, cv2.LINE_AA)

    def _render_gripper_line(
        self, canvas: np.ndarray, thumb_tip_px: np.ndarray, index_tip_px: np.ndarray, pinch_strength: float
    ) -> None:
        """Render dynamic gripper clamp line between thumb tip and index tip."""
        p_thumb = (int(thumb_tip_px[0]), int(thumb_tip_px[1]))
        p_index = (int(index_tip_px[0]), int(index_tip_px[1]))
        mid = ((p_thumb[0] + p_index[0]) // 2, (p_thumb[1] + p_index[1]) // 2)

        claw_col = (0, int(255 * (1.0 - pinch_strength)), int(255 * pinch_strength)) if pinch_strength > 0.4 else (0, 255, 200)
        thickness = 4 if pinch_strength > 0.7 else 2
        cv2.line(canvas, p_thumb, p_index, claw_col, thickness, cv2.LINE_AA)
        cv2.circle(canvas, mid, 5 if pinch_strength > 0.7 else 3, (0, 0, 255) if pinch_strength > 0.7 else (255, 255, 255), -1)

    def _render_orientation_ray(
        self, canvas: np.ndarray, wrist_px: np.ndarray, roll_deg: float, hand_scale_px: float
    ) -> None:
        """Render 2D roll direction ray from wrist along the palm axis."""
        wx, wy = int(wrist_px[0]), int(wrist_px[1])
        rad = np.radians(roll_deg)
        ray_len = int(hand_scale_px * 0.8)
        # Roll 0 is upright (dy < 0)
        end_x = int(wx + ray_len * np.sin(rad))
        end_y = int(wy - ray_len * np.cos(rad))
        cv2.arrowedLine(canvas, (wx, wy), (end_x, end_y), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.2)

    def _render_motion_trails(
        self, canvas: np.ndarray, trail_points: List[Tuple[int, int]], color: Tuple[int, int, int]
    ) -> None:
        """Render fading motion trail circles following the palm centroid."""
        if not trail_points:
            return
        n = len(trail_points)
        for i, pt in enumerate(trail_points):
            alpha = (i + 1) / n
            r = int(2 + 4 * alpha)
            cv2.circle(canvas, pt, r, color, -1, cv2.LINE_AA)

    def _render_dynamic_banners(self, canvas: np.ndarray, results: List[GestureResult]) -> None:
        """Render prominent movement notification banner when a dynamic gesture is active."""
        h, w, _ = canvas.shape
        for res in results:
            if res.dynamic_gesture != DynamicGesture.NONE:
                banner_text = f">>> DYNAMIC ACTION: {res.dynamic_gesture.value.upper()} ({res.dynamic_confidence:.0%}) <<<"
                by = h - 60
                overlay = canvas.copy()
                cv2.rectangle(overlay, (20, by - 30), (w - 20, by + 10), (0, 40, 80), -1)
                cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)
                cv2.rectangle(canvas, (20, by - 30), (w - 20, by + 10), (0, 200, 255), 2)
                cv2.putText(canvas, banner_text, (40, by - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)

    def _render_hand_cards(self, canvas: np.ndarray, gesture_results: List[GestureResult]) -> None:
        """Render telemetry information cards for each detected hand."""
        h, w, _ = canvas.shape
        for idx, res in enumerate(gesture_results):
            hand = res.hand_data
            if not hand:
                continue

            base_col = self.col_left if hand.handedness == Handedness.LEFT else self.col_right
            card_w = 230
            card_h = 130
            x0 = 15 if hand.handedness == Handedness.LEFT else (w - card_w - 15)
            y0 = 45

            overlay = canvas.copy()
            cv2.rectangle(overlay, (x0, y0), (x0 + card_w, y0 + card_h), (25, 25, 25), -1)
            cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)
            cv2.rectangle(canvas, (x0, y0), (x0 + card_w, y0 + card_h), base_col, 2)

            title = f"{hand.handedness.value.upper()} HAND"
            cv2.putText(canvas, title, (x0 + 10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, base_col, 2, cv2.LINE_AA)

            g_text = f"Pose: {res.static_gesture.value} ({res.static_confidence:.0%})"
            cv2.putText(canvas, g_text, (x0 + 10, y0 + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.col_text, 1, cv2.LINE_AA)

            grip_text = f"Pinch: {res.pinch_strength * 100:.0f}%"
            cv2.putText(canvas, grip_text, (x0 + 10, y0 + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.col_text, 1, cv2.LINE_AA)

            rot_text = f"Roll: {hand.orientation.roll_deg:.0f}° | Pitch: {hand.orientation.pitch_deg:.0f}°"
            cv2.putText(canvas, rot_text, (x0 + 10, y0 + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.42, self.col_text, 1, cv2.LINE_AA)

            if res.dynamic_data and res.dynamic_data.direction_label:
                dir_text = f"Move: {res.dynamic_data.direction_label}"
                cv2.putText(canvas, dir_text, (x0 + 10, y0 + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 200), 1, cv2.LINE_AA)

    def render(
        self,
        frame_bgr: np.ndarray,
        gesture_results: List[GestureResult],
        fps: float = 0.0,
        trails_by_hand: Optional[Dict[Handedness, List[Tuple[int, int]]]] = None,
    ) -> np.ndarray:
        """Render complete overlay on the camera frame."""
        canvas = frame_bgr.copy()
        hand_count = len(gesture_results)

        if self.show_hud:
            self._render_top_bar(canvas, fps, hand_count)

        if hand_count == 0:
            if self.show_hud:
                self._render_tracking_lost(canvas)
            return canvas

        for res in gesture_results:
            hand = res.hand_data
            if not hand:
                continue

            base_col = self.col_left if hand.handedness == Handedness.LEFT else self.col_right

            if self.show_trails and trails_by_hand and hand.handedness in trails_by_hand:
                self._render_motion_trails(canvas, trails_by_hand[hand.handedness], base_col)

            if self.show_skeleton:
                self._render_skeleton(canvas, hand.landmarks_px, base_col)

            if self.show_landmarks:
                self._render_landmarks(canvas, hand.landmarks_px)

            thumb_tip_px = hand.landmarks_px[4]
            index_tip_px = hand.landmarks_px[8]
            self._render_gripper_line(canvas, thumb_tip_px, index_tip_px, res.pinch_strength)

            wrist_px = hand.landmarks_px[0]
            scale_px = float(np.linalg.norm(hand.landmarks_px[9] - wrist_px))
            self._render_orientation_ray(canvas, wrist_px, hand.orientation.roll_deg, scale_px)

        if self.show_dynamic:
            self._render_dynamic_banners(canvas, gesture_results)

        if self.show_hud:
            self._render_hand_cards(canvas, gesture_results)

        return canvas

