"""Unit tests for TeleopController state machine (clutch, fist pause, gripper lock, rate limits)."""

import numpy as np

from so101_teleop.backends.base import HandState
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.config import ARM_JOINTS, FLEX_LIM, MAX_STEP, ROLL_LIM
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

    # Move hand forward (+Z) -> target moves forward in Robot (+X)
    hand2 = HandState(palm=np.array([0.12, 0.25, 0.05]), pinch=0.0, pitch=15.0, roll=-10.0, grab=0.0)
    info2 = ctrl.step(hand2)
    assert info2["target"][0] > start_target[0]
    robot.disconnect()


def test_fist_clutch_holds_and_reanchors():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    # Active frame
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), grab=0.0))
    assert ctrl.anchor_hand is not None

    # Fist -> clutch: arm holds, anchor cleared (not a pause toggle)
    info = ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), grab=1.0))
    assert "CLUTCH" in info["status"]
    assert not ctrl.paused
    assert ctrl.anchor_hand is None
    assert ctrl.grip_locked
    frozen_target = ctrl.ik_data.mocap_pos[0].copy()

    # Move the hand while the fist is closed -> target stays frozen
    ctrl.step(HandState(palm=np.array([0.2, 0.3, -0.2]), grab=1.0))
    assert np.allclose(ctrl.ik_data.mocap_pos[0], frozen_target)

    # Open hand at the new position -> resumes from frozen_target without jumping
    info = ctrl.step(HandState(palm=np.array([0.2, 0.3, -0.2]), grab=0.0))
    assert np.allclose(info["target"], frozen_target, atol=1e-6)
    robot.disconnect()


def test_mode_and_hand_count_changes_do_not_jump():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0])))
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.06])))
    before = ctrl.ik_data.mocap_pos[0].copy()

    # Switching to precision mode must not rescale the existing offset (no jump back)
    info = ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.06]), mode="PRECISION"))
    assert np.allclose(info["target"], before, atol=1e-6)

    # A second hand appearing changes which hand drives position -> re-anchor
    info = ctrl.step(HandState(palm=np.array([0.15, 0.1, -0.1]), dual_mode=True))
    assert np.allclose(info["target"], before, atol=1e-6)
    robot.disconnect()


def test_pinch_closes_gripper_without_slowing_arm():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), pinch=1.0))
    for _ in range(10):
        info = ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), pinch=1.0))
    assert info["mode"] == "NORMAL"
    assert ctrl.grip < 20.0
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

    # Anchor
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), pitch=0.0, roll=0.0))
    prev_sent = ctrl.sent.copy()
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


def test_emergency_stop_locks_motion():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    initial_target = ctrl.ik_data.mocap_pos[0].copy()

    # Step with emergency_stop=True
    hand = HandState(palm=np.array([0.2, 0.3, 0.1]), emergency_stop=True)
    info = ctrl.step(hand)

    assert info["mode"] == "E-STOP"
    assert "EMERGENCY STOPPED" in info["status"]
    assert np.allclose(ctrl.ik_data.mocap_pos[0], initial_target)

    # Further movement attempts without clearing E-stop remain blocked
    hand2 = HandState(palm=np.array([0.4, 0.5, 0.3]), emergency_stop=False)
    info2 = ctrl.step(hand2)
    assert info2["mode"] == "E-STOP"
    assert np.allclose(ctrl.ik_data.mocap_pos[0], initial_target)

    # Resetting E-stop allows control again
    ctrl.reset_emergency_stop()
    assert ctrl.mode == "STANDBY"
    robot.disconnect()


def test_calibrating_phase_locks_motion():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    initial_target = ctrl.ik_data.mocap_pos[0].copy()

    # Hand moves around while mode is CALIBRATING
    hand = HandState(palm=np.array([0.15, 0.25, 0.05]), mode="CALIBRATING", calibration_progress=0.4)
    info = ctrl.step(hand)

    assert info["mode"] == "CALIBRATING"
    assert "CALIBRATING NEUTRAL BASE" in info["status"]
    assert np.allclose(ctrl.ik_data.mocap_pos[0], initial_target)
    robot.disconnect()


def test_standby_requires_explicit_activation():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()
    ctrl.mode = "STANDBY"

    initial_target = ctrl.ik_data.mocap_pos[0].copy()

    # Moving hand in STANDBY without activation does not move robot
    hand = HandState(palm=np.array([0.2, 0.25, 0.05]), mode="STANDBY", gesture="NONE")
    info = ctrl.step(hand)
    assert "STANDBY" in info["status"]
    assert np.allclose(ctrl.ik_data.mocap_pos[0], initial_target)

    # Show OK_SIGN or OPEN_PALM to activate
    hand_activate = HandState(palm=np.array([0.2, 0.25, 0.05]), mode="STANDBY", gesture="OK_SIGN")
    ctrl.step(hand_activate)
    assert ctrl.mode == "NORMAL"
    robot.disconnect()


def test_precision_mode_sensitivity_reduction():
    robot = SimRobotBackend()
    robot.connect()

    # 1. Normal mode movement
    ctrl_norm = TeleopController(robot)
    ctrl_norm.initialize()
    ctrl_norm.step(HandState(palm=np.array([0.0, 0.2, 0.0]), mode="NORMAL"))
    info_norm = ctrl_norm.step(HandState(palm=np.array([0.0, 0.2, 0.1]), mode="NORMAL"))
    disp_norm = np.linalg.norm(info_norm["target"] - ctrl_norm.home_target)

    # 2. Precision mode movement with identical hand displacement
    ctrl_prec = TeleopController(robot)
    ctrl_prec.initialize()
    ctrl_prec.step(HandState(palm=np.array([0.0, 0.2, 0.0]), mode="PRECISION"))
    info_prec = ctrl_prec.step(HandState(palm=np.array([0.0, 0.2, 0.1]), mode="PRECISION"))
    disp_prec = np.linalg.norm(info_prec["target"] - ctrl_prec.home_target)

    # Precision mode displacement must be significantly smaller (around 25% of normal)
    assert disp_prec < 0.5 * disp_norm
    robot.disconnect()


def test_waypoint_saving_v_sign():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    # Anchor and move
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0])))
    ctrl.step(HandState(palm=np.array([0.05, 0.2, 0.02]), gesture="V_SIGN"))

    waypoints = ctrl.get_waypoints()
    assert len(waypoints) == 1
    assert "target" in waypoints[0]
    assert "joints" in waypoints[0]
    assert waypoints[0]["index"] == 1
    robot.disconnect()


def test_crossed_fingers_returns_home():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    # Move away from home
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0])))
    for _ in range(10):
        ctrl.step(HandState(palm=np.array([0.1, 0.2, 0.08])))
    displaced_target = ctrl.ik_data.mocap_pos[0].copy()
    assert not np.allclose(displaced_target, ctrl.home_target)

    # Gesture CROSSED_FINGERS: target moves back toward home
    for _ in range(20):
        ctrl.step(HandState(palm=np.array([0.1, 0.2, 0.08]), gesture="CROSSED_FINGERS"))

    new_target = ctrl.ik_data.mocap_pos[0].copy()
    assert np.linalg.norm(new_target - ctrl.home_target) < np.linalg.norm(displaced_target - ctrl.home_target)
    robot.disconnect()


def test_gripper_gestures():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    # Anchor
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0])))

    # Fist closes gripper
    for _ in range(30):
        ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), gesture="CLOSED_FIST"))
    assert ctrl.grip < 15.0

    # Open palm opens gripper
    for _ in range(30):
        ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), gesture="OPEN_PALM"))
    assert ctrl.grip > 40.0
    robot.disconnect()


def test_two_hand_decoupled_control():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    # Anchor frame
    ctrl.step(HandState(palm=np.array([0.0, 0.2, 0.0]), dual_mode=True))

    # Move right hand forward (+Z in Leap -> +X in Robot)
    # While left hand tilts wrist pitch +30 deg and pinches gripper to 0.7
    for _ in range(20):
        info = ctrl.step(HandState(
            palm=np.array([0.0, 0.2, 0.08]),
            pitch=30.0,
            roll=-15.0,
            pinch=0.7,
            dual_mode=True,
        ))

    # Target translated forward
    assert info["target"][0] > ctrl.home_target[0]
    # Hand pitch +30 with WRIST_GAIN -1 -> gripper tilts up from the 60 deg neutral
    assert ctrl.tool_pitch < ctrl.home_pitch - 10.0
    # Status indicates 2-HANDS active
    assert "2-HANDS" in info["status"]
    robot.disconnect()



