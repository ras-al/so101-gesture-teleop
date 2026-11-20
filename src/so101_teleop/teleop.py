"""Main SO-101 Teleoperation Controller and CLI Entry Point."""

import argparse
import time
from typing import Dict, Any, Optional
import numpy as np
import mujoco
import mujoco.viewer

from so101_teleop.config import (
    ARM_JOINTS,
    CALIBRATION_ID,
    DEFAULT_PORT,
    GRIP_CLOSED,
    GRIP_OPEN,
    MAX_STEP,
    ROLL_GAIN,
    SCALE,
    SMOOTH,
    WRIST_GAIN,
    leap_to_robot,
    real_to_sim,
    sim_to_real,
)
from so101_teleop.ik import IKSolver, WorkspaceReach, load_so101_model
from so101_teleop.backends.base import HandInputSource, HandState, RobotBackend
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.backends.mock_hand import MockHandSource
from so101_teleop.backends.webcam_hand import WebcamHandSource


class TeleopController:
    """
    Coordinates relative hand clutching, fist pause/resume, gripper catch-up lock,
    reach clamping, 3-DOF wrist-split IK, smoothing, and rate-limited robot commands.
    """

    def __init__(
        self,
        robot: RobotBackend,
        scene_path: Optional[str] = None,
        scale: float = SCALE,
        smooth: float = SMOOTH,
        max_step: float = MAX_STEP,
        wrist_gain: float = WRIST_GAIN,
        roll_gain: float = ROLL_GAIN,
        grip_open: float = GRIP_OPEN,
        grip_closed: float = GRIP_CLOSED,
    ):
        self.robot = robot
        self.scale = scale
        self.smooth = smooth
        self.max_step = max_step
        self.wrist_gain = wrist_gain
        self.roll_gain = roll_gain
        self.grip_open = grip_open
        self.grip_closed = grip_closed

        # Internal kinematic model for IK solving & target visualization
        self.ik_model, self.ik_data = load_so101_model(
            scene_path=scene_path,
            add_mocap_target=True,
        )
        self.ik_solver = IKSolver(self.ik_model, self.ik_data, tip_body_name="wrist")
        self.reach = WorkspaceReach(self.ik_model, self.ik_data)

        self.qadr = [self.ik_model.joint(j).qposadr[0] for j in ARM_JOINTS]
        self.grip_adr = self.ik_model.joint("gripper").qposadr[0]
        self.grip_lo, self.grip_hi = self.ik_model.joint("gripper").range

        self.roll_lim = (-164.0, 164.0)
        self.flex_lim = (-95.0, 95.0)

        self.sent: Dict[str, float] = {}
        self.grip: float = grip_open

        # Clutch / gesture state
        self.anchor_hand: Optional[np.ndarray] = None
        self.anchor_ball: Optional[np.ndarray] = None
        self.anchor_pitch: float = 0.0
        self.anchor_roll: float = 0.0
        self.anchor_flex: float = 0.0
        self.anchor_wroll: float = 0.0

        self.paused: bool = False
        self.fist_down: bool = False
        self.grip_locked: bool = False

        # Operating mode: STANDBY, NORMAL, PRECISION, E-STOP
        self.mode: str = "NORMAL"
        self.emergency_stop: bool = False
        self.precision_scale: float = 0.25

        # Waypoint recording & home pose
        self.saved_waypoints: list = []
        self.last_waypoint_time: float = 0.0
        self.home_target: Optional[np.ndarray] = None
        self.home_joints: Dict[str, float] = {}
        self.home_gripper: float = grip_open

    def initialize(self) -> None:
        """Connect/sync initial pose and query safety limits from robot."""
        self.robot.tune_servos()
        self.roll_lim = self.robot.get_joint_limits("wrist_roll")
        self.flex_lim = self.robot.get_joint_limits("wrist_flex")

        obs = self.robot.get_observation()
        for j, a in zip(ARM_JOINTS, self.qadr):
            self.ik_data.qpos[a] = real_to_sim(obs[f"{j}.pos"], j)

        mujoco.mj_forward(self.ik_model, self.ik_data)
        self.ik_data.mocap_pos[0] = self.ik_data.xpos[self.ik_solver.tip_id].copy()

        self.sent = {j: obs[f"{j}.pos"] for j in ARM_JOINTS}
        self.grip = obs.get("gripper.pos", self.grip_open)

        # Baseline home pose for crossed-fingers return
        self.home_target = self.ik_data.mocap_pos[0].copy()
        self.home_joints = self.sent.copy()
        self.home_gripper = self.grip

    def reset_emergency_stop(self) -> None:
        """Reset emergency stop state to STANDBY."""
        self.emergency_stop = False
        self.mode = "STANDBY"

    def toggle_emergency_stop(self) -> bool:
        """Toggle emergency stop interlock."""
        self.emergency_stop = not self.emergency_stop
        if self.emergency_stop:
            self.mode = "E-STOP"
            self.anchor_hand = None
            self.grip_locked = True
        else:
            self.mode = "STANDBY"
        return self.emergency_stop

    def get_waypoints(self) -> list:
        """Return recorded waypoints list."""
        return list(self.saved_waypoints)

    def clear_waypoints(self) -> None:
        """Clear recorded waypoints."""
        self.saved_waypoints.clear()

    def step(self, hand: HandState) -> Dict[str, Any]:
        """Execute one teleop control cycle given the current HandState."""
        palm = hand.palm
        pinch = min(1.0, hand.pinch / 0.8)
        pitch = hand.pitch
        roll = hand.roll
        grab = hand.grab

        g_name = hand.gesture.name if hasattr(hand.gesture, "name") else str(hand.gesture or "NONE")
        now_t = time.time()

        # 1. EMERGENCY STOP CHECK (Independent safety interlock)
        if hand.emergency_stop or self.emergency_stop:
            self.emergency_stop = True
            self.mode = "E-STOP"
            self.anchor_hand = None
            self.grip_locked = True
            status = "EMERGENCY STOPPED (Hold Space/Reset)"

            action = {f"{j}.pos": v for j, v in self.sent.items()}
            action["gripper.pos"] = self.grip
            self.robot.send_action(action)
            if isinstance(self.robot, SimRobotBackend):
                self.robot.set_mocap_target(self.ik_data.mocap_pos[0])

            return {
                "status": status,
                "ik_err_mm": 0.0,
                "action": action,
                "target": self.ik_data.mocap_pos[0].copy(),
                "mode": self.mode,
                "gesture": g_name,
                "waypoints_count": len(self.saved_waypoints),
            }

        # 2. CALIBRATION LOCK: Arm holds resting home pose until 5s base calibration locks
        if hand.mode == "CALIBRATING":
            self.mode = "CALIBRATING"
            self.anchor_hand = None
            self.grip_locked = True
            status = f"CALIBRATING NEUTRAL BASE: {int(hand.calibration_progress * 100)}%"

            action = {f"{j}.pos": v for j, v in self.sent.items()}
            action["gripper.pos"] = self.grip
            self.robot.send_action(action)
            if isinstance(self.robot, SimRobotBackend):
                self.robot.set_mocap_target(self.ik_data.mocap_pos[0])

            return {
                "status": status,
                "ik_err_mm": 0.0,
                "action": action,
                "target": self.ik_data.mocap_pos[0].copy(),
                "mode": self.mode,
                "gesture": g_name,
                "waypoints_count": len(self.saved_waypoints),
            }

        # 3. SPECIAL GESTURE COMMANDS
        status_prefix = ""
        # V-Sign: Save current waypoint
        if g_name in ("V_SIGN", "PEACE") or g_name.endswith(".V_SIGN"):
            if now_t - self.last_waypoint_time > 1.2:
                wp = {
                    "index": len(self.saved_waypoints) + 1,
                    "target": self.ik_data.mocap_pos[0].copy().tolist(),
                    "joints": self.sent.copy(),
                    "gripper": self.grip,
                    "timestamp": now_t,
                }
                self.saved_waypoints.append(wp)
                self.last_waypoint_time = now_t
            status_prefix = f"[WAYPOINT #{len(self.saved_waypoints)} SAVED] "

        # Crossed Fingers: Return to home position
        elif g_name in ("CROSSED_FINGERS",) or g_name.endswith(".CROSSED_FINGERS"):
            if self.home_target is not None:
                self.ik_data.mocap_pos[0] += self.smooth * (self.home_target - self.ik_data.mocap_pos[0])
            self.anchor_hand = None
            status_prefix = "[RETURNING HOME] "

        # OK Sign / Thumbs Up: Activate from Standby / Resume Paused
        if g_name in ("OK_SIGN", "THUMBS_UP") or g_name.endswith(".OK_SIGN") or g_name.endswith(".THUMBS_UP"):
            self.paused = False
            if self.mode == "STANDBY":
                self.mode = "NORMAL"

        # Thumbs Down: Pause into Standby
        if g_name in ("THUMBS_DOWN",) or g_name.endswith(".THUMBS_DOWN"):
            self.paused = True
            self.mode = "STANDBY"
            self.anchor_hand = None

        # Fist toggle clutching (for backward compatibility)
        if palm is not None:
            if not self.fist_down and grab > 0.9:
                self.fist_down = True
                self.paused = not self.paused
                self.anchor_hand = None
            elif self.fist_down and grab < 0.5:
                self.fist_down = False

        # 4. CONTROL MODES & TRACKING LOSS HANDLING
        is_standby = (self.mode == "STANDBY" or hand.mode == "STANDBY") and not (
            g_name in ("OPEN_PALM", "OK_SIGN", "THUMBS_UP") or (palm is not None and not self.paused and hand.mode == "NORMAL")
        )

        if palm is None or self.paused or grab > 0.6 or is_standby:
            self.anchor_hand = None
            self.grip_locked = True
            if self.paused:
                status = status_prefix + "PAUSED (fist to resume)"
            elif is_standby:
                status = status_prefix + "STANDBY (Show Open Palm or OK to start)"
            else:
                status = status_prefix + "holding"
        else:
            # Active tracking: NORMAL or PRECISION mode
            if hand.mode == "PRECISION" or g_name in ("PINCH",) or g_name.endswith(".PINCH") or pinch > 0.65:
                self.mode = "PRECISION"
                eff_scale = self.scale * self.precision_scale
            else:
                self.mode = "NORMAL"
                eff_scale = self.scale

            if self.anchor_hand is None:
                self.anchor_hand = palm.copy()
                self.anchor_ball = self.ik_data.mocap_pos[0].copy()
                self.anchor_pitch, self.anchor_roll = pitch, roll
                now = self.robot.get_observation()
                self.anchor_flex = now["wrist_flex.pos"]
                self.anchor_wroll = now["wrist_roll.pos"]

            raw = self.anchor_ball + eff_scale * leap_to_robot(palm - self.anchor_hand)
            goal = self.reach.clamp(raw)
            self.anchor_ball += goal - raw  # slide anchor when clamped at boundary
            self.ik_data.mocap_pos[0] += self.smooth * (goal - self.ik_data.mocap_pos[0])

            # Absolute orientation tracking: hand upright (0 deg) resets robot wrist to 0 deg
            flex_goal = float(np.clip(self.wrist_gain * pitch, *self.flex_lim))
            roll_goal = float(np.clip(self.roll_gain * roll, *self.roll_lim))

            self.ik_data.qpos[self.qadr[3]] += self.smooth * (
                real_to_sim(flex_goal, "wrist_flex") - self.ik_data.qpos[self.qadr[3]]
            )
            self.ik_data.qpos[self.qadr[4]] += self.smooth * (
                real_to_sim(roll_goal, "wrist_roll") - self.ik_data.qpos[self.qadr[4]]
            )

            # Gripper mapping:
            # Dual-hand: Left hand controls gripper via OPEN_PALM, CLOSED_FIST, or pinch
            # Single-hand: same hand controls XYZ, wrist, and gripper
            if g_name in ("OPEN_PALM",) or g_name.endswith(".OPEN_PALM"):
                target_grip = self.grip_open
            elif g_name in ("CLOSED_FIST", "FIST") or g_name.endswith(".CLOSED_FIST"):
                target_grip = self.grip_closed
            elif not hand.dual_mode and grab > 0.8:
                target_grip = self.grip_closed
            else:
                target_grip = self.grip_open + pinch * (self.grip_closed - self.grip_open)

            if self.grip_locked and target_grip <= self.grip + 2.0:
                self.grip_locked = False
            if not self.grip_locked:
                self.grip += self.smooth * (target_grip - self.grip)

            lock_msg = " | GRIP LOCKED" if self.grip_locked else ""
            mode_prefix = f"[{self.mode} | 2-HANDS] " if hand.dual_mode else (f"[{self.mode}] " if self.mode != "NORMAL" else "")
            status = f"{status_prefix}{mode_prefix}pinch {pinch:.2f} pitch {pitch:5.0f} roll {roll:5.0f}{lock_msg}"

        self.ik_data.qpos[self.grip_adr] = self.grip_lo + (self.grip / 100.0) * (
            self.grip_hi - self.grip_lo
        )
        ik_err = self.ik_solver.solve(self.ik_data.mocap_pos[0].copy())

        for j, a in zip(ARM_JOINTS, self.qadr):
            g = sim_to_real(self.ik_data.qpos[a], j)
            self.sent[j] += float(np.clip(g - self.sent[j], -self.max_step, self.max_step))

        action = {f"{j}.pos": v for j, v in self.sent.items()}
        action["gripper.pos"] = self.grip
        self.robot.send_action(action)

        # Keep simulated robot's mocap target synced for visualization
        if isinstance(self.robot, SimRobotBackend):
            self.robot.set_mocap_target(self.ik_data.mocap_pos[0])

        return {
            "status": status,
            "ik_err_mm": ik_err * 1000.0,
            "action": action,
            "target": self.ik_data.mocap_pos[0].copy(),
            "mode": self.mode,
            "gesture": g_name,
            "waypoints_count": len(self.saved_waypoints),
        }


def run_teleop(
    backend_name: str = "sim",
    hand_name: str = "webcam",
    port: str = DEFAULT_PORT,
    calibration_id: str = CALIBRATION_ID,
    cam_id: int = 0,
    show_preview: bool = True,
    headless: bool = False,
    max_steps: Optional[int] = None,
) -> None:
    """Launch the SO-101 teleoperation loop."""
    if backend_name == "sim":
        robot: RobotBackend = SimRobotBackend()
    elif backend_name == "real":
        from so101_teleop.backends.real_robot import RealRobotBackend
        robot = RealRobotBackend(port=port, calibration_id=calibration_id)
    else:
        raise ValueError(f"Unknown backend: {backend_name}")

    if hand_name == "webcam":
        hand_source: HandInputSource = WebcamHandSource(
            camera_id=cam_id,
            show_preview=show_preview and not headless,
        )
        key_cb = None
        print(
            f"WebcamHandSource active on camera {cam_id}.\n"
            "  Move palm in front of webcam: robot follows in 3D\n"
            "  Tilt/twist wrist: robot wrist follows\n"
            "  Pinch index & thumb: close gripper\n"
            "  Make a fist: pause / resume teleoperation\n"
            "  Press 'q' in webcam window or close MuJoCo viewer to exit"
        )
    elif hand_name == "mock":
        hand_source: HandInputSource = MockHandSource()
        key_cb = hand_source.key_callback
        print(
            "MockHandSource controls (focus MuJoCo window):\n"
            "  Arrows (Up/Down/Left/Right) + PageUp/PageDown : Move palm XYZ\n"
            "  I / K : Wrist pitch +/- | J / L : Wrist roll -/+\n"
            "  U / O : Open / Close pinch | G : Fist toggle | H : Hide/Show hand"
        )
    elif hand_name == "leap":
        from so101_teleop.backends.leap_hand import LeapHandSource
        hand_source = LeapHandSource()
        key_cb = None
    else:
        raise ValueError(f"Unknown hand source: {hand_name}")

    robot.connect()
    try:
        controller = TeleopController(robot)
        controller.initialize()

        # Render simulated physical robot if using SimRobotBackend, else IK digital twin
        view_model = robot.model if isinstance(robot, SimRobotBackend) else controller.ik_model
        view_data = robot.data if isinstance(robot, SimRobotBackend) else controller.ik_data

        with hand_source:
            if headless:
                step_count = 0
                while max_steps is None or step_count < max_steps:
                    info = controller.step(hand_source.read())
                    step_count += 1
                    time.sleep(0.02)
                print(f"Headless finished after {step_count} steps. Last: {info['status']}")
            else:
                with mujoco.viewer.launch_passive(
                    view_model, view_data, key_callback=key_cb
                ) as viewer:
                    step_count = 0
                    while viewer.is_running() and (max_steps is None or step_count < max_steps):
                        info = controller.step(hand_source.read())
                        obs = robot.get_observation()
                        print(
                            f"{info['status']} | IK {info['ik_err_mm']:4.1f}mm | "
                            f"roll cmd {controller.sent['wrist_roll']:6.1f} | "
                            f"actual {obs['wrist_roll.pos']:6.1f}      ",
                            end="\r",
                        )
                        viewer.sync()
                        step_count += 1
                        time.sleep(0.02)
    finally:
        robot.disconnect()


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-101 Teleoperation (Vision Webcam, Leap, or Mock)")
    parser.add_argument("--backend", choices=["sim", "real"], default="sim")
    parser.add_argument("--hand", choices=["webcam", "mock", "leap"], default="webcam")
    parser.add_argument("--cam-id", type=int, default=0, help="Camera index for webcam tracking")
    parser.add_argument("--no-preview", action="store_true", help="Disable OpenCV camera preview window")
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--id", dest="calibration_id", default=CALIBRATION_ID)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    run_teleop(
        backend_name=args.backend,
        hand_name=args.hand,
        port=args.port,
        calibration_id=args.calibration_id,
        cam_id=args.cam_id,
        show_preview=not args.no_preview,
        headless=args.headless,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()

