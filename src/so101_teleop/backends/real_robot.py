"""Physical Hardware Backend wrapping LeRobot SOFollower."""

from typing import Dict, Tuple

from so101_teleop.backends.base import RobotBackend
from so101_teleop.config import (
    ALL_JOINTS,
    CALIBRATION_ID,
    DEFAULT_PORT,
    MAX_TORQUE_LIMIT,
    P_COEFF_DEFAULT,
    P_COEFF_HEAVY,
    ROLL_LIM,
    TORQUE_LIMIT_GRIPPER,
)


class RealRobotBackend(RobotBackend):
    """Hardware SO-101 follower arm connected via LeRobot and Feetech STS3215 bus."""

    def __init__(self, port: str = DEFAULT_PORT, calibration_id: str = CALIBRATION_ID):
        self.port = port
        self.calibration_id = calibration_id
        self.robot = None

    def connect(self) -> None:
        try:
            from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
        except ImportError as exc:
            raise ImportError(
                "LeRobot is required for RealRobotBackend. "
                "Install lerobot when setting up physical hardware."
            ) from exc

        config = SOFollowerRobotConfig(
            port=self.port,
            id=self.calibration_id,
            use_degrees=True,
        )
        self.robot = SOFollower(config)
        self.robot.connect()

    def disconnect(self) -> None:
        if self.robot is not None:
            self.robot.disconnect()
            self.robot = None

    def get_observation(self) -> Dict[str, float]:
        assert self.robot is not None, "Robot not connected"
        return self.robot.get_observation()

    def send_action(self, action: Dict[str, float]) -> None:
        assert self.robot is not None, "Robot not connected"
        self.robot.send_action(action)

    def get_joint_limits(self, joint_name: str) -> Tuple[float, float]:
        assert self.robot is not None, "Robot not connected"
        if joint_name == "wrist_roll":
            return ROLL_LIM
        cal = self.robot.bus.calibration
        c = cal[joint_name]
        half = (c.range_max - c.range_min) / 2.0 * 360.0 / 4096.0
        return (-half + 2.0, half - 2.0)

    def tune_servos(self) -> None:
        assert self.robot is not None, "Robot not connected"
        with self.robot.bus.torque_disabled():
            for j in ALL_JOINTS:
                self.robot.bus.write("P_Coefficient", j, P_COEFF_DEFAULT)
            for j in ["shoulder_lift", "elbow_flex"]:
                self.robot.bus.write("P_Coefficient", j, P_COEFF_HEAVY)
                self.robot.bus.write("Max_Torque_Limit", j, MAX_TORQUE_LIMIT)
                self.robot.bus.write("Torque_Limit", j, MAX_TORQUE_LIMIT)
            self.robot.bus.write("P_Coefficient", "wrist_roll", P_COEFF_HEAVY)
            self.robot.bus.write("Torque_Limit", "gripper", TORQUE_LIMIT_GRIPPER)

    def set_torque(self, enabled: bool) -> None:
        assert self.robot is not None, "Robot not connected"
        if enabled:
            self.robot.bus.enable_torque()
        else:
            self.robot.bus.disable_torque()

