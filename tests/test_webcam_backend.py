"""Unit tests for WebcamHandSource integration."""

from so101_teleop.backends.webcam_hand import WebcamHandSource, MODEL_PATH
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.teleop import TeleopController
import os


def test_webcam_model_file_exists():
    assert os.path.isfile(MODEL_PATH), f"Model missing at {MODEL_PATH}"


def test_webcam_hand_source_interface():
    # Instantiate without starting live camera capture
    source = WebcamHandSource(show_preview=False)
    state = source.read()
    assert state.palm is None
    assert state.pinch == 0.0
    assert state.grab == 0.0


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
