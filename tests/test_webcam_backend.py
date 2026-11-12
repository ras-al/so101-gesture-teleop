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
