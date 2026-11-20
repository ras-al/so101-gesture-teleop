"""Unit tests for SO-101 Gesture Controller ROS 2 Node."""

import json
import numpy as np
import pytest
import rclpy
from std_msgs.msg import Bool, Float64MultiArray, String
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory

from so101_teleop.config import ARM_JOINTS, ALL_JOINTS
from so101_teleop.backends.base import HandState
from so101_teleop.ros2.gesture_controller_node import SO101GestureControllerNode


@pytest.fixture(autouse=True)
def rclpy_init_shutdown():
    if not rclpy.ok():
        rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


def test_ros2_node_initialization():
    node = SO101GestureControllerNode(
        backend_name="sim",
        hand_name="mock",
        show_preview=False,
        rate_hz=50.0,
    )
    assert node.get_name() == "so101_gesture_controller"
    assert node.backend_name == "sim"
    assert node.hand_name == "mock"
    assert node.traj_pub is not None
    assert node.cmd_pub is not None
    assert node.status_pub is not None
    assert node.waypoint_pub is not None
    node.destroy_node()


def test_ros2_node_control_loop_step():
    node = SO101GestureControllerNode(
        backend_name="sim",
        hand_name="mock",
        show_preview=False,
    )

    # Intercept published messages
    published_trajectories = []
    published_commands = []
    published_statuses = []

    node.traj_pub.publish = lambda msg: published_trajectories.append(msg)
    node.cmd_pub.publish = lambda msg: published_commands.append(msg)
    node.status_pub.publish = lambda msg: published_statuses.append(msg)

    # Trigger control loop step
    node._control_loop()

    assert len(published_trajectories) == 1
    traj = published_trajectories[0]
    assert traj.joint_names == ALL_JOINTS
    assert len(traj.points) == 1
    assert len(traj.points[0].positions) == len(ALL_JOINTS)

    assert len(published_commands) == 1
    cmd = published_commands[0]
    assert len(cmd.data) == len(ALL_JOINTS)

    assert len(published_statuses) == 1
    status = json.loads(published_statuses[0].data)
    assert "mode" in status
    assert "gesture" in status
    assert "sent_degrees" in status
    assert "target_mocap" in status
    node.destroy_node()


def test_ros2_node_emergency_stop_interlock():
    node = SO101GestureControllerNode(
        backend_name="sim",
        hand_name="mock",
        show_preview=False,
    )

    # External safety trigger: E-Stop True
    node._estop_callback(Bool(data=True))
    assert node.controller.emergency_stop
    assert node.controller.mode == "E-STOP"

    # External safety release: E-Stop False
    node._estop_callback(Bool(data=False))
    assert not node.controller.emergency_stop
    assert node.controller.mode == "STANDBY"
    node.destroy_node()


def test_ros2_node_joint_state_monitoring():
    node = SO101GestureControllerNode(
        backend_name="sim",
        hand_name="mock",
        show_preview=False,
    )

    # Simulate hardware joint feedback message
    js = JointState()
    js.name = ARM_JOINTS + ["gripper"]
    js.position = [0.1, -0.2, 0.3, 0.0, 0.5, 45.0]

    node._joint_state_callback(js)
    assert node.last_joint_state_time is not None
    assert "shoulder_pan" in node.actual_joint_positions
    assert "gripper" in node.actual_joint_positions
    node.destroy_node()

