"""Landmark processor: 1-Euro adaptive filtering, joint angle geometry, and finger state extraction."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from gesture_recognition.gesture_definitions import (
    FINGER_LANDMARK_MAP,
    FINGER_MCP_INDICES,
    FINGER_TIP_INDICES,
    FingerName,
    FingerState,
    HandLandmarkData,
    Handedness,
)
from gesture_recognition.hand_orientation import calculate_hand_orientation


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

    def reset(self) -> None:
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None


def compute_angle_3points(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute angle at point p2 formed by (p1, p2, p3) in degrees [0, 180]."""
    v1 = p1 - p2
    v2 = p3 - p2
    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if norm1 < 1e-6 or norm2 < 1e-6:
        return 180.0
    cosine = np.dot(v1, v2) / (norm1 * norm2)
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


class LandmarkProcessor:
    """Converts raw MediaPipe landmarks into anatomical finger states, metrics, and orientations."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        gestures_cfg = cfg.get("gestures", {})
        tracker_cfg = cfg.get("tracker", {})
        filter_cfg = tracker_cfg.get("one_euro_filter", {})

        self.filter_enabled: bool = filter_cfg.get("enabled", True)
        self.min_cutoff: float = filter_cfg.get("min_cutoff", 1.2)
        self.beta: float = filter_cfg.get("beta", 0.02)
        self.d_cutoff: float = filter_cfg.get("d_cutoff", 1.0)

        ext_cfg = gestures_cfg.get("finger_extension", {})
        self.extended_angle: float = ext_cfg.get("extended_angle_threshold", 155.0)
        self.folded_angle: float = ext_cfg.get("folded_angle_threshold", 110.0)
        self.tip_mcp_ratio_ext: float = ext_cfg.get("tip_mcp_dist_ratio_extended", 1.25)
        self.tip_mcp_ratio_fold: float = ext_cfg.get("tip_mcp_dist_ratio_folded", 0.95)

        self.thumb_ext_angle: float = ext_cfg.get("thumb_extended_angle", 145.0)
        self.thumb_fold_angle: float = ext_cfg.get("thumb_folded_angle", 110.0)
        self.thumb_ratio_ext: float = ext_cfg.get("thumb_tip_mcp_ratio_extended", 1.15)

        pinch_cfg = gestures_cfg.get("pinch", {})
        self.pinch_threshold: float = pinch_cfg.get("pinch_threshold", 0.3)
        self.pinch_release_threshold: float = pinch_cfg.get("pinch_release_threshold", 0.45)

        self._filters: Dict[Handedness, OneEuroFilter] = {
            Handedness.LEFT: OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff),
            Handedness.RIGHT: OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff),
            Handedness.UNKNOWN: OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff),
        }

    def reset(self) -> None:
        """Reset filters for all hands."""
        for f in self._filters.values():
            f.reset()

    def _evaluate_four_finger(
        self,
        finger_name: FingerName,
        indices: List[int],
        landmarks: np.ndarray,
    ) -> FingerState:
        """Evaluate extension for index, middle, ring, or pinky finger."""
        mcp_idx, pip_idx, dip_idx, tip_idx = indices
        wrist = landmarks[0]
        mcp = landmarks[mcp_idx]
        pip = landmarks[pip_idx]
        dip = landmarks[dip_idx]
        tip = landmarks[tip_idx]

        pip_angle = compute_angle_3points(mcp, pip, dip)
        dip_angle = compute_angle_3points(pip, dip, tip)
        avg_joint_angle = (pip_angle + dip_angle) / 2.0

        dist_wrist_tip = float(np.linalg.norm(tip[:2] - wrist[:2]))
        dist_wrist_mcp = float(np.linalg.norm(mcp[:2] - wrist[:2]))
        tip_mcp_ratio = dist_wrist_tip / max(1e-4, dist_wrist_mcp)

        is_extended_by_angle = avg_joint_angle >= self.extended_angle
        is_folded_by_angle = avg_joint_angle <= self.folded_angle
        is_extended_by_dist = tip_mcp_ratio >= self.tip_mcp_ratio_ext
        is_folded_by_dist = tip_mcp_ratio <= self.tip_mcp_ratio_fold

        if is_extended_by_angle and is_extended_by_dist:
            is_extended = True
            extension_ratio = 1.0
        elif is_folded_by_angle or is_folded_by_dist:
            is_extended = False
            extension_ratio = 0.0
        else:
            ratio_angle = np.clip(
                (avg_joint_angle - self.folded_angle) / (self.extended_angle - self.folded_angle),
                0.0,
                1.0,
            )
            ratio_dist = np.clip(
                (tip_mcp_ratio - self.tip_mcp_ratio_fold) / (self.tip_mcp_ratio_ext - self.tip_mcp_ratio_fold),
                0.0,
                1.0,
            )
            extension_ratio = float(0.5 * ratio_angle + 0.5 * ratio_dist)
            is_extended = bool(extension_ratio >= 0.55)

        return FingerState(
            name=finger_name,
            is_extended=is_extended,
            extension_ratio=extension_ratio,
            joint_angle_deg=avg_joint_angle,
            tip_mcp_ratio=tip_mcp_ratio,
        )

    def _evaluate_thumb(self, landmarks: np.ndarray, hand_scale: float) -> FingerState:
        """Evaluate thumb extension considering anatomical abduction and joint angles."""
        wrist = landmarks[0]
        cmc = landmarks[1]
        mcp = landmarks[2]
        ip = landmarks[3]
        tip = landmarks[4]
        pinky_mcp = landmarks[17]

        mcp_angle = compute_angle_3points(cmc, mcp, ip)
        ip_angle = compute_angle_3points(mcp, ip, tip)
        avg_thumb_angle = (mcp_angle + ip_angle) / 2.0

        dist_mcp_tip_norm = float(np.linalg.norm(tip[:2] - mcp[:2])) / max(1e-4, hand_scale)
        dist_thumb_pinky = float(np.linalg.norm(tip[:2] - pinky_mcp[:2])) / max(1e-4, hand_scale)

        dist_wrist_tip = float(np.linalg.norm(tip[:2] - wrist[:2]))
        dist_wrist_mcp = float(np.linalg.norm(mcp[:2] - wrist[:2]))
        tip_mcp_ratio = dist_wrist_tip / max(1e-4, dist_wrist_mcp)

        is_extended_angle = avg_thumb_angle >= self.thumb_ext_angle
        is_extended_reach = (dist_mcp_tip_norm >= 0.45) or (
            dist_thumb_pinky >= 0.65 and tip_mcp_ratio >= self.thumb_ratio_ext
        )
        is_folded = (dist_mcp_tip_norm < 0.28) or (avg_thumb_angle <= self.thumb_fold_angle)

        if is_extended_angle and is_extended_reach:
            is_extended = True
            extension_ratio = 1.0
        elif is_folded:
            is_extended = False
            extension_ratio = 0.0
        else:
            ratio_angle = np.clip(
                (avg_thumb_angle - self.thumb_fold_angle) / (self.thumb_ext_angle - self.thumb_fold_angle),
                0.0,
                1.0,
            )
            ratio_reach = np.clip((dist_mcp_tip_norm - 0.28) / 0.20, 0.0, 1.0)
            extension_ratio = float(0.5 * ratio_angle + 0.5 * ratio_reach)
            is_extended = bool(extension_ratio >= 0.50)

        return FingerState(
            name=FingerName.THUMB,
            is_extended=is_extended,
            extension_ratio=extension_ratio,
            joint_angle_deg=avg_thumb_angle,
            tip_mcp_ratio=tip_mcp_ratio,
        )

    def process(
        self,
        raw_landmarks_norm: np.ndarray,
        image_shape: Tuple[int, int],
        handedness: Handedness = Handedness.RIGHT,
        handedness_confidence: float = 1.0,
        world_landmarks: Optional[np.ndarray] = None,
        timestamp: float = 0.0,
    ) -> HandLandmarkData:
        """Process a 21-landmark array into a fully structured HandLandmarkData instance."""
        height, width = image_shape

        if self.filter_enabled:
            filter_inst = self._filters.get(handedness, self._filters[Handedness.UNKNOWN])
            landmarks_norm = filter_inst.filter(raw_landmarks_norm, timestamp)
        else:
            landmarks_norm = raw_landmarks_norm.copy()

        landmarks_px = np.zeros((21, 2), dtype=float)
        landmarks_px[:, 0] = landmarks_norm[:, 0] * width
        landmarks_px[:, 1] = landmarks_norm[:, 1] * height

        wrist_pt = landmarks_norm[0]
        middle_mcp_pt = landmarks_norm[9]
        hand_scale = float(np.linalg.norm(middle_mcp_pt[:2] - wrist_pt[:2]))
        hand_scale = max(1e-4, hand_scale)

        palm_indices = [0, 5, 9, 13, 17]
        palm_center_norm = np.mean(landmarks_norm[palm_indices, :2], axis=0)
        palm_center_px = np.mean(landmarks_px[palm_indices], axis=0)

        fingers: Dict[FingerName, FingerState] = {}
        fingers[FingerName.THUMB] = self._evaluate_thumb(landmarks_norm, hand_scale)
        for name in [FingerName.INDEX, FingerName.MIDDLE, FingerName.RING, FingerName.PINKY]:
            fingers[name] = self._evaluate_four_finger(name, FINGER_LANDMARK_MAP[name], landmarks_norm)

        thumb_tip = landmarks_norm[FINGER_TIP_INDICES[FingerName.THUMB]]
        index_tip = landmarks_norm[FINGER_TIP_INDICES[FingerName.INDEX]]
        raw_pinch_dist = float(np.linalg.norm(thumb_tip - index_tip))
        pinch_dist_norm = raw_pinch_dist / hand_scale

        if pinch_dist_norm <= self.pinch_threshold:
            pinch_strength = 1.0
        elif pinch_dist_norm >= self.pinch_release_threshold:
            pinch_strength = 0.0
        else:
            t = (self.pinch_release_threshold - pinch_dist_norm) / (
                self.pinch_release_threshold - self.pinch_threshold
            )
            pinch_strength = float(np.clip(t, 0.0, 1.0))

        orientation = calculate_hand_orientation(landmarks_norm, handedness)

        return HandLandmarkData(
            landmarks_norm=landmarks_norm,
            landmarks_px=landmarks_px,
            landmarks_world=world_landmarks,
            palm_center_norm=palm_center_norm,
            palm_center_px=palm_center_px,
            hand_scale=hand_scale,
            handedness=handedness,
            handedness_confidence=handedness_confidence,
            fingers=fingers,
            pinch_distance_norm=pinch_dist_norm,
            pinch_strength=pinch_strength,
            orientation=orientation,
            timestamp=timestamp,
        )

