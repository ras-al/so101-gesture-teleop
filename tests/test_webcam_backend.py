"""Unit tests for WebcamHandSource, 2-hand bimanual control, and virtual UI widgets."""

import os
import time
import numpy as np

from so101_teleop.backends.base import HandState
from so101_teleop.backends.webcam_hand import WebcamHandSource, VirtualButton, VirtualSlider, MODEL_PATH
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.teleop import TeleopController


def test_webcam_model_file_exists():
    assert os.path.isfile(MODEL_PATH), f"Model missing at {MODEL_PATH}"


def test_webcam_hand_source_interface():
    source = WebcamHandSource(show_preview=False)
    state = source.read()
    assert state.palm is None
    assert state.pinch == 0.0
    assert state.grab == 0.0
    assert not state.is_two_hand
    assert state.engaged


def test_virtual_button_hover_and_click():
    btn = VirtualButton("test", 100, 100, 80, 40, "TEST")
    # Outside -> no click
    assert not btn.update(10, 10, is_pinched=False)
    assert btn.hover_start is None

    # Inside without pinch, instantaneous -> no click yet (dwell timer)
    assert not btn.update(120, 120, is_pinched=False)
    assert btn.hover_start is not None

    # Inside with pinch -> clicks immediately!
    assert btn.update(120, 120, is_pinched=True)
    assert btn.is_clicked


def test_virtual_slider_drag():
    slider = VirtualSlider("speed", 100, 100, 30, 100, "SPEED", 0.0, 1.0, 0.5)
    # Outside -> no change
    assert not slider.update(10, 10)

    # Hover near top (y=100) -> value goes toward 1.0
    assert slider.update(110, 100)
    assert np.isclose(slider.value, 1.0, atol=0.05)

    # Hover near bottom (y=200) -> value goes toward 0.0
    assert slider.update(110, 200)
    assert np.isclose(slider.value, 0.0, atol=0.05)


def test_two_hand_teleop_control():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    # In 2-hand mode: right hand moves in space, left hand pinches gripper
    r_palm = np.array([0.05, 0.20, 0.0])
    l_palm = np.array([-0.15, 0.20, 0.0])

    hand = HandState(
        palm=r_palm,
        pinch=0.0,            # Right hand open
        left_palm=l_palm,
        left_pinch=0.8,       # Left hand pinches!
        is_two_hand=True,
        engaged=True,
        ui_speed_scale=0.35,  # Speed slider set to 0.35x
    )

    info = ctrl.step(hand)
    assert "[2-HAND]" in info["status"]
    assert np.isclose(ctrl.scale, 0.35)

    # Step more frames to let left pinch close the gripper
    for _ in range(25):
        ctrl.step(hand)

    assert ctrl.grip < 15.0  # Gripper closed via left hand pinch!

    # Test reset home
    reset_hand = HandState(
        palm=r_palm,
        is_two_hand=True,
        ui_reset_home=True,
    )
    ctrl.step(reset_hand)
    for j in ["shoulder_pan", "shoulder_lift", "elbow_flex"]:
        assert np.isclose(ctrl.sent[j], 0.0)

    robot.disconnect()
