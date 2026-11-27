"""Unit tests for gesture recognition pipeline: filters, static gestures, dynamic movement, and HUD."""

from typing import Dict, List, Tuple

import numpy as np
import pytest

from gesture_recognition.dynamic_gesture import DynamicGestureTracker
from gesture_recognition.gesture_classifier import GestureClassifier
from gesture_recognition.gesture_definitions import (
    DynamicGesture,
    DynamicMovementData,
    FingerName,
    GestureResult,
    Handedness,
    StaticGesture,
)
from gesture_recognition.landmark_processor import LandmarkProcessor, OneEuroFilter
from gesture_recognition.visualization import Visualizer


def create_synthetic_hand(
    finger_extensions: Dict[FingerName, bool],
    handedness: Handedness = Handedness.RIGHT,
    thumb_direction: str = "neutral",
    pinch_thumb_index: bool = False,
    wrist_pos: Tuple[float, float, float] = (0.5, 0.7, 0.0),
    roll_deg: float = 0.0,
    timestamp: float = 1.0,
) -> np.ndarray:
    landmarks = np.zeros((21, 3), dtype=float)
    wx, wy, wz = wrist_pos
    landmarks[0] = [wx, wy, wz]

    mcp_offsets = {
        FingerName.THUMB: (-0.08, -0.08, 0.0) if handedness == Handedness.RIGHT else (0.08, -0.08, 0.0),
        FingerName.INDEX: (-0.05, -0.22, 0.0) if handedness == Handedness.RIGHT else (0.05, -0.22, 0.0),
        FingerName.MIDDLE: (0.0, -0.25, 0.0),
        FingerName.RING: (0.05, -0.22, 0.0) if handedness == Handedness.RIGHT else (-0.05, -0.22, 0.0),
        FingerName.PINKY: (0.09, -0.19, 0.0) if handedness == Handedness.RIGHT else (-0.09, -0.19, 0.0),
    }

    thumb_cmc_offset = (-0.04, -0.04, 0.0) if handedness == Handedness.RIGHT else (0.04, -0.04, 0.0)
    landmarks[1] = [wx + thumb_cmc_offset[0], wy + thumb_cmc_offset[1], wz]
    landmarks[2] = [wx + mcp_offsets[FingerName.THUMB][0], wy + mcp_offsets[FingerName.THUMB][1], wz]
    landmarks[5] = [wx + mcp_offsets[FingerName.INDEX][0], wy + mcp_offsets[FingerName.INDEX][1], wz]
    landmarks[9] = [wx + mcp_offsets[FingerName.MIDDLE][0], wy + mcp_offsets[FingerName.MIDDLE][1], wz]
    landmarks[13] = [wx + mcp_offsets[FingerName.RING][0], wy + mcp_offsets[FingerName.RING][1], wz]
    landmarks[17] = [wx + mcp_offsets[FingerName.PINKY][0], wy + mcp_offsets[FingerName.PINKY][1], wz]

    mcp = landmarks[2]
    is_thumb_ext = finger_extensions.get(FingerName.THUMB, True)

    if thumb_direction == "up":
        dx = -0.04 if handedness == Handedness.RIGHT else 0.04
        landmarks[3] = [mcp[0] + dx, mcp[1] - 0.08, wz]
        landmarks[4] = [mcp[0] + dx, mcp[1] - 0.16, wz]
    elif thumb_direction == "down":
        dx = -0.04 if handedness == Handedness.RIGHT else 0.04
        landmarks[3] = [mcp[0] + dx, mcp[1] + 0.08, wz]
        landmarks[4] = [mcp[0] + dx, mcp[1] + 0.16, wz]
    elif pinch_thumb_index:
        landmarks[3] = [mcp[0] + 0.03, mcp[1] - 0.05, wz]
        landmarks[4] = [wx - 0.05, wy - 0.22, wz]
    elif is_thumb_ext:
        dx = -0.06 if handedness == Handedness.RIGHT else 0.06
        landmarks[3] = [mcp[0] + dx, mcp[1] - 0.05, wz]
        landmarks[4] = [mcp[0] + 2.0 * dx, mcp[1] - 0.09, wz]
    else:
        tuck_dx = 0.02 if handedness == Handedness.RIGHT else -0.02
        landmarks[3] = [mcp[0] + tuck_dx, mcp[1] - 0.02, wz]
        landmarks[4] = [mcp[0] + 1.5 * tuck_dx, mcp[1] + 0.01, wz]

    for fname, (mcp_idx, pip_idx, dip_idx, tip_idx) in [
        (FingerName.INDEX, (5, 6, 7, 8)),
        (FingerName.MIDDLE, (9, 10, 11, 12)),
        (FingerName.RING, (13, 14, 15, 16)),
        (FingerName.PINKY, (17, 18, 19, 20)),
    ]:
        is_ext = finger_extensions.get(fname, True)
        f_mcp = landmarks[mcp_idx]
        if pinch_thumb_index and fname == FingerName.INDEX:
            landmarks[pip_idx] = [f_mcp[0], f_mcp[1] - 0.04, wz]
            landmarks[dip_idx] = [f_mcp[0], f_mcp[1] - 0.06, wz]
            landmarks[tip_idx] = [wx - 0.05, wy - 0.22, wz]
        elif is_ext:
            landmarks[pip_idx] = [f_mcp[0], f_mcp[1] - 0.06, wz]
            landmarks[dip_idx] = [f_mcp[0], f_mcp[1] - 0.11, wz]
            landmarks[tip_idx] = [f_mcp[0], f_mcp[1] - 0.16, wz]
        else:
            landmarks[pip_idx] = [f_mcp[0], f_mcp[1] - 0.02, wz + 0.02]
            landmarks[dip_idx] = [f_mcp[0], f_mcp[1] + 0.01, wz + 0.03]
            landmarks[tip_idx] = [f_mcp[0], f_mcp[1] + 0.03, wz + 0.03]

    if abs(roll_deg) > 0.1:
        rad = np.radians(roll_deg)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        centered = landmarks[:, :2] - [wx, wy]
        rot_x = centered[:, 0] * cos_a - centered[:, 1] * sin_a
        rot_y = centered[:, 0] * sin_a + centered[:, 1] * cos_a
        landmarks[:, 0] = rot_x + wx
        landmarks[:, 1] = rot_y + wy

    return landmarks


@pytest.fixture
def processor():
    return LandmarkProcessor()


@pytest.fixture
def classifier():
    return GestureClassifier()


@pytest.fixture
def dynamic_tracker():
    return DynamicGestureTracker()


class TestOneEuroFilter:
    def test_filter_attenuates_noise(self):
        filt = OneEuroFilter(min_cutoff=1.0, beta=0.01)
        t = 0.0
        dt = 0.033
        base_val = 0.5
        noise = [0.05, -0.05, 0.04, -0.04, 0.05]
        filtered_outputs = []
        for n in noise:
            raw = np.array([base_val + n])
            filtered = filt.filter(raw, t)
            filtered_outputs.append(filtered[0])
            t += dt

        raw_std = float(np.std(noise))
        filtered_deviations = [x - base_val for x in filtered_outputs]
        filt_std = float(np.std(filtered_deviations))
        assert filt_std < raw_std


class TestStaticGestures:
    def test_open_palm(self, processor, classifier):
        raw = create_synthetic_hand({f: True for f in FingerName})
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.OPEN_PALM
        assert conf >= 0.70

    def test_open_hand_alias(self, processor, classifier):
        assert StaticGesture.OPEN_HAND.value == "Open Hand"

    def test_closed_fist(self, processor, classifier):
        raw = create_synthetic_hand({f: False for f in FingerName})
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.CLOSED_FIST
        assert conf >= 0.70

    def test_fist_alias(self, processor, classifier):
        assert StaticGesture.FIST.value == "Fist"

    def test_thumbs_up(self, processor, classifier):
        raw = create_synthetic_hand(
            {FingerName.THUMB: True, FingerName.INDEX: False, FingerName.MIDDLE: False, FingerName.RING: False, FingerName.PINKY: False},
            thumb_direction="up",
        )
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.THUMBS_UP
        assert conf >= 0.70

    def test_thumbs_down(self, processor, classifier):
        raw = create_synthetic_hand(
            {FingerName.THUMB: True, FingerName.INDEX: False, FingerName.MIDDLE: False, FingerName.RING: False, FingerName.PINKY: False},
            thumb_direction="down",
        )
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.THUMBS_DOWN
        assert conf >= 0.70

    def test_v_sign(self, processor, classifier):
        raw = create_synthetic_hand(
            {FingerName.THUMB: False, FingerName.INDEX: True, FingerName.MIDDLE: True, FingerName.RING: False, FingerName.PINKY: False}
        )
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.V_SIGN
        assert conf >= 0.65

    def test_ok_sign(self, processor, classifier):
        raw = create_synthetic_hand(
            {FingerName.THUMB: False, FingerName.INDEX: False, FingerName.MIDDLE: True, FingerName.RING: True, FingerName.PINKY: True},
            pinch_thumb_index=True,
        )
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.OK_SIGN
        assert conf >= 0.70

    def test_pinch_gesture(self, processor, classifier):
        raw = create_synthetic_hand(
            {FingerName.THUMB: False, FingerName.INDEX: False, FingerName.MIDDLE: False, FingerName.RING: False, FingerName.PINKY: False},
            pinch_thumb_index=True,
        )
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.PINCH
        assert conf >= 0.70

    def test_index_pointing(self, processor, classifier):
        raw = create_synthetic_hand(
            {FingerName.THUMB: False, FingerName.INDEX: True, FingerName.MIDDLE: False, FingerName.RING: False, FingerName.PINKY: False}
        )
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.INDEX_POINTING
        assert conf >= 0.70

    def test_three_fingers(self, processor, classifier):
        raw = create_synthetic_hand(
            {FingerName.THUMB: True, FingerName.INDEX: True, FingerName.MIDDLE: True, FingerName.RING: False, FingerName.PINKY: False}
        )
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.THREE_FINGERS

    def test_four_fingers(self, processor, classifier):
        raw = create_synthetic_hand(
            {FingerName.THUMB: False, FingerName.INDEX: True, FingerName.MIDDLE: True, FingerName.RING: True, FingerName.PINKY: True}
        )
        hand_data = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=1.0)
        gesture, conf, _ = classifier.classify(hand_data)
        assert gesture == StaticGesture.FOUR_FINGERS


class TestDynamicGestures:
    def _simulate_trajectory(
        self,
        tracker: DynamicGestureTracker,
        positions: List[Tuple[float, float, float]],
        rolls: List[float],
        scales: List[float],
    ) -> DynamicMovementData:
        tracker.reset()
        result = DynamicMovementData()
        t = 1.0
        processor = LandmarkProcessor({"tracker": {"one_euro_filter": {"enabled": False}}})
        for (x, y, z), r, s in zip(positions, rolls, scales):
            raw = create_synthetic_hand(
                {f: True for f in FingerName},
                wrist_pos=(x, y, z),
                roll_deg=r,
                timestamp=t,
            )
            h = processor.process(raw, (480, 640), Handedness.RIGHT, timestamp=t)
            h.hand_scale = s
            h.palm_center_norm = np.array([x, y, z])
            h.orientation.roll_deg = r
            result = tracker.process(h)
            t += 0.04
        return result

    def test_dead_zone_rejection(self, dynamic_tracker):
        positions = [(0.5 + 0.003 * (i % 2), 0.5 - 0.003 * (i % 2), 0.0) for i in range(8)]
        rolls = [2.0 * (i % 2) for i in range(8)]
        scales = [0.25] * 8
        dyn = self._simulate_trajectory(dynamic_tracker, positions, rolls, scales)
        assert dyn.gesture == DynamicGesture.NONE

    def test_move_left(self, dynamic_tracker):
        positions = [(0.6 - 0.03 * i, 0.5, 0.0) for i in range(8)]
        rolls = [0.0] * 8
        scales = [0.25] * 8
        dyn = self._simulate_trajectory(dynamic_tracker, positions, rolls, scales)
        assert dyn.gesture == DynamicGesture.MOVE_LEFT
        assert dyn.confidence > 0.6

    def test_move_right(self, dynamic_tracker):
        positions = [(0.4 + 0.03 * i, 0.5, 0.0) for i in range(8)]
        rolls = [0.0] * 8
        scales = [0.25] * 8
        dyn = self._simulate_trajectory(dynamic_tracker, positions, rolls, scales)
        assert dyn.gesture == DynamicGesture.MOVE_RIGHT
        assert dyn.confidence > 0.6

    def test_move_up(self, dynamic_tracker):
        positions = [(0.5, 0.65 - 0.03 * i, 0.0) for i in range(8)]
        rolls = [0.0] * 8
        scales = [0.25] * 8
        dyn = self._simulate_trajectory(dynamic_tracker, positions, rolls, scales)
        assert dyn.gesture == DynamicGesture.MOVE_UP
        assert dyn.confidence > 0.6

    def test_move_down(self, dynamic_tracker):
        positions = [(0.5, 0.35 + 0.03 * i, 0.0) for i in range(8)]
        rolls = [0.0] * 8
        scales = [0.25] * 8
        dyn = self._simulate_trajectory(dynamic_tracker, positions, rolls, scales)
        assert dyn.gesture == DynamicGesture.MOVE_DOWN
        assert dyn.confidence > 0.6

    def test_move_forward(self, dynamic_tracker):
        positions = [(0.5, 0.5, 0.0) for _ in range(8)]
        rolls = [0.0] * 8
        scales = [0.20 + 0.015 * i for i in range(8)]
        dyn = self._simulate_trajectory(dynamic_tracker, positions, rolls, scales)
        assert dyn.gesture == DynamicGesture.MOVE_FORWARD

    def test_move_backward(self, dynamic_tracker):
        positions = [(0.5, 0.5, 0.0) for _ in range(8)]
        rolls = [0.0] * 8
        scales = [0.30 - 0.015 * i for i in range(8)]
        dyn = self._simulate_trajectory(dynamic_tracker, positions, rolls, scales)
        assert dyn.gesture == DynamicGesture.MOVE_BACKWARD

    def test_wrist_rotate_left(self, dynamic_tracker):
        positions = [(0.5, 0.5, 0.0)] * 8
        rolls = [0.0 - 5.0 * i for i in range(8)]
        scales = [0.25] * 8
        dyn = self._simulate_trajectory(dynamic_tracker, positions, rolls, scales)
        assert dyn.gesture == DynamicGesture.WRIST_ROTATE_LEFT

    def test_wrist_rotate_right(self, dynamic_tracker):
        positions = [(0.5, 0.5, 0.0)] * 8
        rolls = [0.0 + 5.0 * i for i in range(8)]
        scales = [0.25] * 8
        dyn = self._simulate_trajectory(dynamic_tracker, positions, rolls, scales)
        assert dyn.gesture == DynamicGesture.WRIST_ROTATE_RIGHT


class TestDisambiguationAndHandedness:
    def test_left_and_right_hand_support(self, processor, classifier):
        raw_left = create_synthetic_hand({f: True for f in FingerName}, handedness=Handedness.LEFT)
        h_left = processor.process(raw_left, (480, 640), handedness=Handedness.LEFT, timestamp=1.0)
        g_l, _, _ = classifier.classify(h_left)
        assert g_l == StaticGesture.OPEN_PALM

        raw_right = create_synthetic_hand({f: True for f in FingerName}, handedness=Handedness.RIGHT)
        h_right = processor.process(raw_right, (480, 640), handedness=Handedness.RIGHT, timestamp=1.0)
        g_r, _, _ = classifier.classify(h_right)
        assert g_r == StaticGesture.OPEN_PALM

    def test_ok_sign_vs_pinch_differentiation(self, processor, classifier):
        processor.reset()
        classifier.reset()
        raw_ok = create_synthetic_hand(
            {FingerName.THUMB: False, FingerName.INDEX: False, FingerName.MIDDLE: True, FingerName.RING: True, FingerName.PINKY: True},
            pinch_thumb_index=True,
        )
        data_ok = processor.process(raw_ok, (480, 640), Handedness.RIGHT, timestamp=1.0)
        g_ok, _, _ = classifier.classify(data_ok)
        assert g_ok == StaticGesture.OK_SIGN

        processor.reset()
        classifier.reset()
        raw_pinch = create_synthetic_hand(
            {FingerName.THUMB: False, FingerName.INDEX: False, FingerName.MIDDLE: False, FingerName.RING: False, FingerName.PINKY: False},
            pinch_thumb_index=True,
        )
        data_pinch = processor.process(raw_pinch, (480, 640), Handedness.RIGHT, timestamp=1.1)
        g_pinch, _, _ = classifier.classify(data_pinch)
        assert g_pinch == StaticGesture.PINCH

    def test_thumbs_up_vs_closed_fist(self, processor, classifier):
        raw_up = create_synthetic_hand(
            {FingerName.THUMB: True, FingerName.INDEX: False, FingerName.MIDDLE: False, FingerName.RING: False, FingerName.PINKY: False},
            thumb_direction="up",
        )
        data_up = processor.process(raw_up, (480, 640), Handedness.RIGHT, timestamp=1.0)
        g_up, _, _ = classifier.classify(data_up)
        assert g_up == StaticGesture.THUMBS_UP
        assert g_up not in (StaticGesture.CLOSED_FIST, StaticGesture.FIST)


class TestTemporalStability:
    def test_consecutive_frame_requirement(self, processor, classifier):
        classifier.reset()
        raw = create_synthetic_hand({f: True for f in FingerName})
        h = processor.process(raw, (480, 640), timestamp=1.0)

        # Requires 4 consecutive frames before is_confirmed=True
        _, _, c1 = classifier.classify(h)
        assert not c1
        _, _, c2 = classifier.classify(h)
        assert not c2
        _, _, c3 = classifier.classify(h)
        assert not c3
        _, _, c4 = classifier.classify(h)
        assert c4


class TestVisualizer:
    def test_visualizer_rendering(self, processor, classifier):
        vis = Visualizer()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        raw = create_synthetic_hand({f: True for f in FingerName})
        h = processor.process(raw, (480, 640), timestamp=1.0)
        g, conf, is_c = classifier.classify(h)
        res = GestureResult(static_gesture=g, static_confidence=conf, hand_data=h)
        annotated = vis.render(frame, [res], fps=30.0)
        assert annotated.shape == (480, 640, 3)
        assert not np.all(annotated == 0)
