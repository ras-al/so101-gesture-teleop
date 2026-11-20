"""Unit tests for WebcamHandSource integration."""

from so101_teleop.backends.webcam_hand import WebcamHandSource, MODEL_PATH
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.teleop import TeleopController
import os
import numpy as np


def test_webcam_model_file_exists():
    assert os.path.isfile(MODEL_PATH), f"Model missing at {MODEL_PATH}"


def test_webcam_hand_source_interface():
    # Instantiate without starting live camera capture
    source = WebcamHandSource(show_preview=False)
    state = source.read()
    assert state.palm is None
    assert state.pinch == 0.0
    assert state.grab == 0.0


def test_extract_hand_features():
    from so101_teleop.backends.webcam_hand import _extract_hand
    # Synthetic 21-landmark array
    pts = np.zeros((21, 3))
    pts[0] = [0.5, 0.7, 0.0]   # wrist
    pts[4] = [0.45, 0.4, 0.0]  # thumb tip
    pts[8] = [0.46, 0.38, 0.0] # index tip (close to thumb -> pinched)
    pts[9] = [0.5, 0.45, 0.0]  # middle mcp

    features = _extract_hand(pts)
    assert "palm_3d" in features
    assert "pinch" in features
    assert "pitch" in features
    assert "roll" in features
    assert "grab" in features
    assert features["pinch"] > 0.0


def test_teleop_controller_steps_with_webcam_source():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    source = WebcamHandSource(show_preview=False)
    # Read empty state
    info = ctrl.step(source.read())
    assert "holding" in info["status"] or "PAUSED" in info["status"]
    robot.disconnect()


def test_deadband_and_force_curve():
    source = WebcamHandSource(show_preview=False, deadzone_radius=0.025, force_exponent=1.6)
    source.calibrated_origin = np.array([0.0, 0.20, 0.0])

    # 1. Inside deadzone (e.g. 1.5 cm jitter): should return origin and deadzone message
    jitter_pos = np.array([0.010, 0.205, 0.005])  # dist ~ 0.012 m < 0.025 m
    pos_filtered, msg = source._apply_deadband_and_force_curve(jitter_pos)
    assert np.allclose(pos_filtered, source.calibrated_origin)
    assert "DEADZONE" in msg

    # 2. Outside deadzone (e.g. 8.0 cm intentional displacement to the right +X)
    delib_pos = np.array([0.08, 0.20, 0.0])  # dx = +0.08 m
    pos_filtered2, msg2 = source._apply_deadband_and_force_curve(delib_pos)
    assert pos_filtered2[0] > source.calibrated_origin[0]
    assert "MOVING RIGHT" in msg2

    # 3. Test other directions
    _, msg_left = source._apply_deadband_and_force_curve(np.array([-0.08, 0.20, 0.0]))
    assert "MOVING LEFT" in msg_left

    _, msg_up = source._apply_deadband_and_force_curve(np.array([0.0, 0.28, 0.0]))
    assert "MOVING UP" in msg_up

    _, msg_down = source._apply_deadband_and_force_curve(np.array([0.0, 0.12, 0.0]))
    assert "MOVING DOWN" in msg_down

    _, msg_fwd = source._apply_deadband_and_force_curve(np.array([0.0, 0.20, 0.08]))
    assert "PUSHING FORWARD" in msg_fwd

    _, msg_back = source._apply_deadband_and_force_curve(np.array([0.0, 0.20, -0.08]))
    assert "PULLING BACKWARD" in msg_back


def test_webcam_hand_source_estop_toggle():
    source = WebcamHandSource(show_preview=False)
    assert not source.emergency_stop

    # Toggle on
    is_stopped = source.toggle_emergency_stop()
    assert is_stopped
    assert source.emergency_stop
    assert source.current_mode == "E-STOP"

    # Toggle off
    is_stopped_again = source.toggle_emergency_stop()
    assert not is_stopped_again
    assert not source.emergency_stop
    assert source.current_mode == "CALIBRATING"


def test_webcam_hand_source_reset_calibration():
    source = WebcamHandSource(show_preview=False)
    source.calibrated = True
    source.calibrating = False
    source.calibrated_origin = np.array([0.1, 0.2, 0.3])
    source.current_mode = "NORMAL"

    source.reset_calibration()
    assert not source.calibrated
    assert source.calibrating
    assert source.current_mode == "CALIBRATING"
    assert source.calibrated_origin is None


def test_two_hands_extraction_and_dual_sorting():
    from so101_teleop.backends.webcam_hand import _extract_hand

    # Hand 1: Left side of screen (center_x ~ 0.25)
    pts_left = np.zeros((21, 3))
    pts_left[:, 0] = 0.25
    pts_left[0] = [0.25, 0.7, 0.0]
    pts_left[4] = [0.22, 0.4, 0.0]  # thumb
    pts_left[8] = [0.23, 0.4, 0.0]  # index (pinched)
    pts_left[9] = [0.25, 0.45, 0.0]
    hand_left = _extract_hand(pts_left)

    # Hand 2: Right side of screen (center_x ~ 0.75)
    pts_right = np.zeros((21, 3))
    pts_right[:, 0] = 0.75
    pts_right[0] = [0.75, 0.7, 0.0]
    pts_right[4] = [0.70, 0.4, 0.0]
    pts_right[8] = [0.80, 0.4, 0.0]
    pts_right[9] = [0.75, 0.45, 0.0]
    hand_right = _extract_hand(pts_right)

    hands = [hand_left, hand_right]
    assert hands[0]["center_x"] < hands[1]["center_x"]
    assert hand_left["pinch"] > 0.5


