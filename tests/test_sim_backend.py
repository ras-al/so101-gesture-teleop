"""Unit tests for SimRobotBackend."""

import numpy as np
from so101_teleop.config import ALL_JOINTS, ROLL_LIM
from so101_teleop.backends.sim_robot import SimRobotBackend


def test_sim_backend_connect_and_observe():
    robot = SimRobotBackend()
    robot.connect()
    assert robot.connected

    obs = robot.get_observation()
    for j in ALL_JOINTS:
        assert f"{j}.pos" in obs

    # Joint limits check
    assert robot.get_joint_limits("wrist_roll") == ROLL_LIM
    robot.disconnect()
    assert not robot.connected


def test_sim_backend_send_action_drives_joints():
    robot = SimRobotBackend(physics_substeps=10)
    robot.connect()

    obs0 = robot.get_observation()
    target_pan = obs0["shoulder_pan.pos"] + 25.0

    # Step several control cycles so physics actuator moves toward target
    for _ in range(15):
        robot.send_action({"shoulder_pan.pos": target_pan, "gripper.pos": 50.0})

    obs1 = robot.get_observation()
    assert abs(obs1["shoulder_pan.pos"] - target_pan) < 5.0
    assert obs1["gripper.pos"] > 20.0
    robot.disconnect()

