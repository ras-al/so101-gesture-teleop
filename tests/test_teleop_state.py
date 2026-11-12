"""Unit tests for TeleopController state machine (clutch, fist pause, gripper lock, rate limits)."""

import numpy as np

from so101_teleop.config import ARM_JOINTS, MAX_STEP, ROLL_LIM, FLEX_LIM
from so101_teleop.backends.base import HandState
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.teleop import TeleopController


def test_relative_clutch_no_jump_on_entry():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    start_target = ctrl.ik_data.mocap_pos[0].copy()

    # Hand appears at an arbitrary Leap coordinate
    hand = HandState(palm=np.array([0.12, 0.25, -0.05]), pinch=0.0, pitch=15.0, roll=-10.0, grab=0.0)
    info = ctrl.step(hand)

    # First frame anchors at current ball position -> zero displacement
    assert np.allclose(info["target"], start_target, atol=1e-6)

    # Move hand forward in Leap (-Z) -> target moves forward in Robot (+X)
    hand2 = HandState(palm=np.array([0.12, 0.25, -0.15]), pinch=0.0, pitch=15.0, roll=-10.0, grab=0.0)
    info2 = ctrl.step(hand2)
    assert info2["target"][0] > start_target[0]
    robot.disconnect()


def test_fist_pause_and_resume_reanchors():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    # Active frame
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), grab=0.0))
    assert not ctrl.paused
    assert ctrl.anchor_hand is not None

    # Make fist -> toggles paused=True and clears anchor
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), grab=1.0))
    assert ctrl.paused
    assert ctrl.anchor_hand is None
    assert ctrl.grip_locked

    frozen_target = ctrl.ik_data.mocap_pos[0].copy()

    # Open hand while still paused (fist_down resets on grab < 0.5)
    ctrl.step(HandState(palm=np.array([0.2, 0.3, -0.2]), grab=0.0))
    assert ctrl.paused
    assert np.allclose(ctrl.ik_data.mocap_pos[0], frozen_target)

    # Second fist -> resumes
    ctrl.step(HandState(palm=np.array([0.2, 0.3, -0.2]), grab=1.0))
    assert not ctrl.paused

    # Open hand at new position -> re-anchors at frozen_target without jumping
    info = ctrl.step(HandState(palm=np.array([0.2, 0.3, -0.2]), grab=0.0))
    assert np.allclose(info["target"], frozen_target, atol=1e-6)
    robot.disconnect()


def test_gripper_lock_catchup():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    # Close gripper via pinch=0.8 (normalized 1.0 -> target_grip = 0.0)
    for _ in range(30):
        ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), pinch=0.8, grab=0.0))
    closed_grip = ctrl.grip
    assert closed_grip < 10.0

    # Pull hand away -> locks gripper
    ctrl.step(HandState(palm=None))
    assert ctrl.grip_locked

    # Return with open hand (pinch=0.0 -> target_grip=60.0): must stay locked!
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), pinch=0.0, grab=0.0))
    assert ctrl.grip_locked
    assert np.isclose(ctrl.grip, closed_grip)

    # Pinch down to catch up (pinch=0.8 -> target_grip=0.0 <= grip + 2)
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), pinch=0.8, grab=0.0))
    assert not ctrl.grip_locked
    robot.disconnect()


def test_rate_limiting_and_wrist_limits():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    prev_sent = ctrl.sent.copy()
    # Anchor
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), pitch=0.0, roll=0.0))
    # Huge sudden jump + extreme pitch/roll
    ctrl.step(HandState(palm=np.array([0.5, 0.6, -0.5]), pitch=500.0, roll=500.0))

    for j in ARM_JOINTS:
        delta = abs(ctrl.sent[j] - prev_sent[j])
        assert delta <= MAX_STEP + 1e-6

    # Run many steps at extreme roll/pitch to ensure clipping inside ROLL_LIM/FLEX_LIM
    for _ in range(100):
        ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), pitch=500.0, roll=500.0))

    assert ROLL_LIM[0] - 1.0 <= ctrl.sent["wrist_roll"] <= ROLL_LIM[1] + 1.0
    assert FLEX_LIM[0] - 1.0 <= ctrl.sent["wrist_flex"] <= FLEX_LIM[1] + 1.0
    robot.disconnect()

