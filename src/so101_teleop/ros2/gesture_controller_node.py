"""ROS 2 Humble Gesture Control Node for SO-101 Robotic Arm.

Bridges Vision Gesture Tracking -> MuJoCo Digital Twin Simulation -> ROS 2 Controllers / Physical Robot.

Subscribed Topics:
  - /joint_states (sensor_msgs/JointState): Hardware actual joint positions and feedback monitoring.
  - /robot_arm/emergency_stop (std_msgs/Bool): External hardware/safety interlock emergency stop.

Published Topics:
  - /so101/joint_trajectory_controller/joint_trajectory (trajectory_msgs/JointTrajectory):
      Standard ROS 2 JointTrajectory for joint_trajectory_controller and MoveIt 2.
  - /robot_arm/joint_commands (std_msgs/Float64MultiArray):
      Direct joint position setpoints in degrees for micro-ROS or serial motor controllers.
  - /robot_arm/teleop_status (std_msgs/String):
      Live JSON telemetry of operating mode, active gesture, coordinates, IK error, and safety state.
  - /robot_arm/waypoints (std_msgs/String):
      Recorded waypoints triggered by V-Sign gesture.
"""

import argparse
import json
from typing import Dict, Optional

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from so101_teleop.backends.base import HandInputSource, RobotBackend
from so101_teleop.backends.mock_hand import MockHandSource
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.backends.webcam_hand import WebcamHandSource
from so101_teleop.config import (
    ALL_JOINTS,
    ARM_JOINTS,
    CALIBRATION_ID,
    DEFAULT_PORT,
    real_to_sim,
    sim_to_real,
)
from so101_teleop.teleop import TeleopController


class SO101GestureControllerNode(Node):
    """
    ROS 2 Node that integrates hand gesture tracking, coordinate transformations,
    5-second neutral base calibration, anti-shiver deadzone, intentional force curve,
    MuJoCo digital twin IK solving, and safe robot trajectory dispatching.
    """

    def __init__(
        self,
        backend_name: str = "sim",
        hand_name: str = "webcam",
        cam_id: int = 0,
        show_preview: bool = True,
        rate_hz: float = 50.0,
        port: str = DEFAULT_PORT,
        calibration_id: str = CALIBRATION_ID,
    ):
        super().__init__("so101_gesture_controller")

        # Declare ROS 2 parameters
        self.declare_parameter("backend", backend_name)
        self.declare_parameter("hand_source", hand_name)
        self.declare_parameter("cam_id", cam_id)
        self.declare_parameter("show_preview", show_preview)
        self.declare_parameter("rate_hz", rate_hz)
        self.declare_parameter("port", port)
        self.declare_parameter("calibration_id", calibration_id)
        self.declare_parameter("timeout_sec", 1.0)

        self.backend_name = self.get_parameter("backend").get_parameter_value().string_value
        self.hand_name = self.get_parameter("hand_source").get_parameter_value().string_value
        self.cam_id = self.get_parameter("cam_id").get_parameter_value().integer_value
        self.show_preview = self.get_parameter("show_preview").get_parameter_value().bool_value
        self.rate_hz = self.get_parameter("rate_hz").get_parameter_value().double_value
        self.timeout_sec = self.get_parameter("timeout_sec").get_parameter_value().double_value

        self.get_logger().info(
            f"Initializing SO-101 Gesture Controller Node [Backend: {self.backend_name}, Hand: {self.hand_name}]"
        )

        # 1. Setup Robot Backend (Digital Twin Simulation or Physical Hardware)
        if self.backend_name == "sim":
            self.robot: RobotBackend = SimRobotBackend()
        elif self.backend_name == "real":
            from so101_teleop.backends.real_robot import RealRobotBackend
            self.robot = RealRobotBackend(port=port, calibration_id=calibration_id)
        else:
            raise ValueError(f"Unknown robot backend: {self.backend_name}")

        self.robot.connect()

        # 2. Setup Teleop Controller & Kinematic Digital Twin
        # Webcam uses joystick-style rate control around the calibrated hand position
        control_mode = "rate" if self.hand_name == "webcam" else "position"
        self.controller = TeleopController(
            self.robot, control_mode=control_mode, dt=1.0 / max(1.0, self.rate_hz)
        )
        self.controller.initialize()

        # 3. Setup Hand Input Source
        if self.hand_name == "webcam":
            self.hand_source: HandInputSource = WebcamHandSource(
                camera_id=self.cam_id,
                show_preview=self.show_preview,
                control_mode=control_mode,
            )
        elif self.hand_name == "mock":
            self.hand_source = MockHandSource()
        else:
            raise ValueError(f"Unknown hand source: {self.hand_name}")

        self.hand_source.open()

        # 4. ROS 2 Publishers
        self.traj_pub = self.create_publisher(
            JointTrajectory,
            "/so101/joint_trajectory_controller/joint_trajectory",
            10,
        )
        self.cmd_pub = self.create_publisher(
            Float64MultiArray,
            "/robot_arm/joint_commands",
            10,
        )
        self.status_pub = self.create_publisher(
            String,
            "/robot_arm/teleop_status",
            10,
        )
        self.waypoint_pub = self.create_publisher(
            String,
            "/robot_arm/waypoints",
            10,
        )

        # 5. ROS 2 Subscribers
        self.joint_state_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self._joint_state_callback,
            10,
        )
        self.estop_sub = self.create_subscription(
            Bool,
            "/robot_arm/emergency_stop",
            self._estop_callback,
            10,
        )

        # Health & State Monitoring
        self.actual_joint_positions: Dict[str, float] = {}
        self.last_joint_state_time: Optional[float] = None
        self.last_waypoint_count: int = 0

        # Periodic Timer Loop
        timer_period = 1.0 / max(1.0, self.rate_hz)
        self.timer = self.create_timer(timer_period, self._control_loop)
        self.get_logger().info(f"Gesture Controller control loop started at {self.rate_hz:.1f} Hz.")

    def _joint_state_callback(self, msg: JointState) -> None:
        """Receive actual physical robot joint states for safety monitoring."""
        self.last_joint_state_time = self.get_clock().now().nanoseconds * 1e-9
        for name, pos in zip(msg.name, msg.position):
            if name in ARM_JOINTS:
                self.actual_joint_positions[name] = sim_to_real(pos, name)
            elif name == "gripper":
                self.actual_joint_positions["gripper"] = pos

    def _estop_callback(self, msg: Bool) -> None:
        """External hardware emergency stop trigger."""
        if msg.data:
            self.get_logger().warn("Hardware/external Emergency Stop received!")
            self.controller.emergency_stop = True
            self.controller.mode = "E-STOP"
        else:
            self.get_logger().info("Emergency Stop release received. Arm in STANDBY.")
            self.controller.reset_emergency_stop()

    def _control_loop(self) -> None:
        """Execute one control cycle and broadcast ROS 2 command messages."""
        now_sec = self.get_clock().now().nanoseconds * 1e-9

        # Safety Check: Communication timeout in hardware mode
        if self.backend_name == "real" and self.last_joint_state_time is not None:
            if now_sec - self.last_joint_state_time > self.timeout_sec:
                self.get_logger().error(
                    f"Communication Timeout: No /joint_states for {now_sec - self.last_joint_state_time:.2f}s! Engaging safe hold."
                )
                self.controller.paused = True

        # Read latest vision tracking frame
        hand_state = self.hand_source.read()

        # Step the teleop controller
        info = self.controller.step(hand_state)
        action = info["action"]

        # 1. Publish JointTrajectory (Standard for ROS 2 Control / MoveIt 2)
        traj_msg = JointTrajectory()
        traj_msg.header.stamp = self.get_clock().now().to_msg()
        traj_msg.header.frame_id = "base_link"
        traj_msg.joint_names = ALL_JOINTS

        pt = JointTrajectoryPoint()
        # Joint positions in radians
        rad_positions = [real_to_sim(action[f"{j}.pos"], j) for j in ARM_JOINTS]
        # Gripper in radians
        grip_lo, grip_hi = self.controller.ik_model.joint("gripper").range
        grip_rad = grip_lo + (action["gripper.pos"] / 100.0) * (grip_hi - grip_lo)
        rad_positions.append(float(grip_rad))

        pt.positions = rad_positions
        pt.time_from_start = Duration(seconds=1.0 / self.rate_hz * 2.0).to_msg()
        traj_msg.points = [pt]
        self.traj_pub.publish(traj_msg)

        # 2. Publish Float64MultiArray for direct motor controllers / micro-ROS
        cmd_msg = Float64MultiArray()
        cmd_msg.data = [action[f"{j}.pos"] for j in ARM_JOINTS] + [action["gripper.pos"]]
        self.cmd_pub.publish(cmd_msg)

        # 3. Publish Telemetry Status JSON
        status_payload = {
            "timestamp": now_sec,
            "mode": info["mode"],
            "gesture": info["gesture"],
            "status_text": info["status"],
            "ik_err_mm": float(info["ik_err_mm"]),
            "target_mocap": info["target"].tolist(),
            "sent_degrees": action,
            "actual_degrees": self.actual_joint_positions,
            "emergency_stop": self.controller.emergency_stop,
            "waypoints_count": info["waypoints_count"],
        }
        self.status_pub.publish(String(data=json.dumps(status_payload)))

        # 4. Broadcast Waypoints when a new one is saved
        if info["waypoints_count"] != self.last_waypoint_count:
            self.last_waypoint_count = info["waypoints_count"]
            wps = self.controller.get_waypoints()
            self.waypoint_pub.publish(String(data=json.dumps(wps)))
            self.get_logger().info(f"Broadcasted {len(wps)} waypoints to /robot_arm/waypoints")

    def destroy_node(self) -> bool:
        """Clean resource release on shutdown."""
        self.get_logger().info("Shutting down SO-101 Gesture Controller Node...")
        try:
            self.hand_source.close()
        except Exception:
            pass
        try:
            self.robot.disconnect()
        except Exception:
            pass
        return super().destroy_node()


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="SO-101 Gesture Control ROS 2 Node")
    parser.add_argument("--backend", choices=["sim", "real"], default="sim")
    parser.add_argument("--hand", choices=["webcam", "mock"], default="webcam")
    parser.add_argument("--cam-id", type=int, default=0)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--rate", type=float, default=50.0)
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--id", dest="calibration_id", default=CALIBRATION_ID)
    cli_args, unknown = parser.parse_known_args()

    rclpy.init(args=args)
    node = SO101GestureControllerNode(
        backend_name=cli_args.backend,
        hand_name=cli_args.hand,
        cam_id=cli_args.cam_id,
        show_preview=not cli_args.no_preview,
        rate_hz=cli_args.rate,
        port=cli_args.port,
        calibration_id=cli_args.calibration_id,
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

