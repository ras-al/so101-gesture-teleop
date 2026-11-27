"""Rule-based static hand gesture classifier with temporal debounce and confirmation."""

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from gesture_recognition.gesture_definitions import (
    FINGER_MCP_INDICES,
    FINGER_TIP_INDICES,
    FingerName,
    Handedness,
    HandLandmarkData,
    StaticGesture,
)


class GestureClassifier:
    """Classifies static hand poses (Open Palm, Fist, Pinch, V-Sign, OK, Thumbs Up/Down, etc.)."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        gestures_cfg = cfg.get("gestures", {})

        self.min_confidence: float = gestures_cfg.get("min_confidence", 0.65)
        self.consecutive_frames_required: int = gestures_cfg.get("consecutive_frames_required", 4)
        self.cooldown_seconds: float = gestures_cfg.get("cooldown_seconds", 0.35)

        pinch_cfg = gestures_cfg.get("pinch", {})
        self.pinch_thresh: float = pinch_cfg.get("pinch_threshold", 0.3)
        self.ok_circle_thresh: float = pinch_cfg.get("ok_circle_threshold", 0.28)

        self._consecutive_counts: Dict[Handedness, int] = {
            Handedness.LEFT: 0,
            Handedness.RIGHT: 0,
            Handedness.UNKNOWN: 0,
        }
        self._candidate_gestures: Dict[Handedness, StaticGesture] = {
            Handedness.LEFT: StaticGesture.NONE,
            Handedness.RIGHT: StaticGesture.NONE,
            Handedness.UNKNOWN: StaticGesture.NONE,
        }
        self._confirmed_gestures: Dict[Handedness, StaticGesture] = {
            Handedness.LEFT: StaticGesture.NONE,
            Handedness.RIGHT: StaticGesture.NONE,
            Handedness.UNKNOWN: StaticGesture.NONE,
        }
        self._last_confirmation_time: Dict[Handedness, float] = {
            Handedness.LEFT: 0.0,
            Handedness.RIGHT: 0.0,
            Handedness.UNKNOWN: 0.0,
        }

    def reset(self) -> None:
        """Reset temporal state counters."""
        for h in [Handedness.LEFT, Handedness.RIGHT, Handedness.UNKNOWN]:
            self._consecutive_counts[h] = 0
            self._candidate_gestures[h] = StaticGesture.NONE
            self._confirmed_gestures[h] = StaticGesture.NONE
            self._last_confirmation_time[h] = 0.0

    def _evaluate_rules(self, hand: HandLandmarkData) -> Tuple[StaticGesture, float]:
        """Rule-based decision tree with Euclidean and angular verification."""
        fingers = hand.fingers
        if not fingers:
            return StaticGesture.UNKNOWN, 0.0

        t = fingers.get(FingerName.THUMB)
        i = fingers.get(FingerName.INDEX)
        m = fingers.get(FingerName.MIDDLE)
        r = fingers.get(FingerName.RING)
        p = fingers.get(FingerName.PINKY)

        if not (t and i and m and r and p):
            return StaticGesture.UNKNOWN, 0.0

        t_ext = t.is_extended
        i_ext = i.is_extended
        m_ext = m.is_extended
        r_ext = r.is_extended
        p_ext = p.is_extended

        lms = hand.landmarks_norm
        scale = max(1e-4, hand.hand_scale)
        thumb_tip = lms[FINGER_TIP_INDICES[FingerName.THUMB]]
        index_tip = lms[FINGER_TIP_INDICES[FingerName.INDEX]]
        middle_tip = lms[FINGER_TIP_INDICES[FingerName.MIDDLE]]
        thumb_mcp = lms[FINGER_MCP_INDICES[FingerName.THUMB]]

        thumb_index_dist = float(np.linalg.norm(thumb_tip[:2] - index_tip[:2])) / scale

        # 1. OK SIGN: Thumb and index tips form circle, other 3 extended
        if (thumb_index_dist <= self.ok_circle_thresh) and m_ext and r_ext and p_ext:
            conf = 0.75 + 0.25 * (1.0 - min(1.0, thumb_index_dist / self.ok_circle_thresh))
            return StaticGesture.OK_SIGN, min(1.0, conf)

        # Thumb vector geometry
        v_thumb = thumb_tip - thumb_mcp
        dx_thumb = v_thumb[0]
        dy_thumb = -v_thumb[1]  # positive up
        angle_from_vertical = float(np.degrees(np.arctan2(abs(dx_thumb), dy_thumb)))
        angle_from_down = float(np.degrees(np.arctan2(abs(dx_thumb), -dy_thumb)))

        # 2. THUMBS UP: Thumb pointing up, others folded, thumb not pinched with index
        if t_ext and (dy_thumb > 0.03) and (angle_from_vertical < 50.0) and (thumb_index_dist > self.pinch_thresh):
            conf = 0.75 + 0.25 * t.extension_ratio
            return StaticGesture.THUMBS_UP, min(1.0, conf)

        # 3. THUMBS DOWN: Thumb pointing down, others folded, thumb not pinched with index
        if t_ext and (dy_thumb < -0.03) and (angle_from_down < 50.0) and (thumb_index_dist > self.pinch_thresh):
            conf = 0.75 + 0.25 * t.extension_ratio
            return StaticGesture.THUMBS_DOWN, min(1.0, conf)

        # 4. PINCH: Thumb & index close together, other 3 fingers folded
        if ((thumb_index_dist <= self.pinch_thresh) or (hand.pinch_strength >= 0.7)) and (not (m_ext and r_ext and p_ext)):
            conf = 0.65 + 0.35 * hand.pinch_strength
            return StaticGesture.PINCH, min(1.0, conf)

        # 5. CLOSED FIST: All 5 fingers folded
        if (not t_ext) and (not i_ext) and (not m_ext) and (not r_ext) and (not p_ext):
            avg_fold = 1.0 - (t.extension_ratio + i.extension_ratio + m.extension_ratio + r.extension_ratio + p.extension_ratio) / 5.0
            conf = 0.70 + 0.30 * max(0.0, avg_fold)
            return StaticGesture.CLOSED_FIST, min(1.0, conf)

        # 6. OPEN PALM: All 5 fingers extended
        if t_ext and i_ext and m_ext and r_ext and p_ext:
            avg_ext = (t.extension_ratio + i.extension_ratio + m.extension_ratio + r.extension_ratio + p.extension_ratio) / 5.0
            conf = 0.70 + 0.30 * min(1.0, avg_ext)
            return StaticGesture.OPEN_PALM, min(1.0, conf)

        # 7. FOUR FINGERS: 4 fingers extended, thumb folded
        if (not t_ext) and i_ext and m_ext and r_ext and p_ext:
            conf = 0.75 + 0.25 * ((i.extension_ratio + m.extension_ratio + r.extension_ratio + p.extension_ratio) / 4.0)
            return StaticGesture.FOUR_FINGERS, min(1.0, conf)

        # 8. THREE FINGERS: (Thumb, index, middle) or (Index, middle, ring)
        if (t_ext and i_ext and m_ext and (not r_ext) and (not p_ext)) or (
            (not t_ext) and i_ext and m_ext and r_ext and (not p_ext)
        ):
            conf = 0.75 + 0.25 * ((i.extension_ratio + m.extension_ratio) / 2.0)
            return StaticGesture.THREE_FINGERS, min(1.0, conf)

        # 9. CROSSED FINGERS: Index and middle fingers crossed (Home Command)
        if i_ext and m_ext and (not r_ext) and (not p_ext):
            is_crossed = (index_tip[0] > middle_tip[0]) if hand.handedness == Handedness.RIGHT else (index_tip[0] < middle_tip[0])
            tip_dist = float(np.linalg.norm(index_tip[:2] - middle_tip[:2])) / scale
            if is_crossed and tip_dist < 0.18:
                return StaticGesture.CROSSED_FINGERS, 0.85

        # 10. V SIGN: Index and middle extended, ring, pinky, thumb folded, with separation
        if i_ext and m_ext and (not r_ext) and (not p_ext) and (not t_ext):
            tip_sep = float(np.linalg.norm(index_tip[:2] - middle_tip[:2])) / scale
            if tip_sep > 0.20:
                conf = 0.75 + 0.25 * min(1.0, tip_sep / 0.40)
                return StaticGesture.V_SIGN, min(1.0, conf)
            return StaticGesture.V_SIGN, 0.68

        # 10. INDEX POINTING: Index extended, others folded
        if i_ext and (not m_ext) and (not r_ext) and (not p_ext):
            conf = 0.75 + 0.25 * i.extension_ratio
            return StaticGesture.INDEX_POINTING, min(1.0, conf)

        return StaticGesture.UNKNOWN, 0.40

    def classify(self, hand: HandLandmarkData) -> Tuple[StaticGesture, float, bool]:
        """Classifies static gesture from HandLandmarkData."""
        handedness = hand.handedness
        raw_gesture, raw_conf = self._evaluate_rules(hand)
        now = hand.timestamp if hand.timestamp > 0 else time.time()

        prev_candidate = self._candidate_gestures.get(handedness, StaticGesture.NONE)
        if raw_gesture == prev_candidate and raw_conf >= self.min_confidence:
            self._consecutive_counts[handedness] = self._consecutive_counts.get(handedness, 0) + 1
        else:
            self._candidate_gestures[handedness] = raw_gesture
            self._consecutive_counts[handedness] = 1

        count = self._consecutive_counts[handedness]
        is_confirmed = False

        if count >= self.consecutive_frames_required and raw_conf >= self.min_confidence:
            last_time = self._last_confirmation_time.get(handedness, 0.0)
            confirmed = self._confirmed_gestures.get(handedness, StaticGesture.NONE)
            if (now - last_time >= self.cooldown_seconds) or (raw_gesture != confirmed):
                self._confirmed_gestures[handedness] = raw_gesture
                self._last_confirmation_time[handedness] = now
                is_confirmed = True

        return raw_gesture, raw_conf, is_confirmed
