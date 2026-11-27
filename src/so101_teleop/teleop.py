"""Main SO-101 Teleoperation Controller and CLI Entry Point."""

import argparse
import time
from typing import Any, Dict, Optional

import mujoco
import mujoco.viewer
import numpy as np

from so101_teleop.backends.base import HandInputSource, HandState, RobotBackend
from so101_teleop.backends.mock_hand import MockHandSource
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.backends.webcam_hand import WebcamHandSource
from so101_teleop.config import (
    ARM_JOINTS,
    CALIBRATION_ID,
    DEFAULT_PORT,
    GRIP_CLOSED,
    GRIP_OPEN,
    MAX_STEP,
    OBJECTS_SCENE_XML,
    RATE_ACCEL,
    RATE_AXIS_SNAP,
    RATE_DEADZONE,
    RATE_DECEL,
    RATE_EXPONENT,
    RATE_FULLSCALE,
    RATE_MAX_SPEED,
    ROLL_GAIN,
    SCALE,
    SMOOTH,
    TIP_Z_MIN,
    TOOL_PITCH_LIM,
    TOOL_PITCH_NEUTRAL,
    WRIST_GAIN,
    leap_to_robot,
    real_to_sim,
    sim_to_real,
)
from so101_teleop.ik import GRASP_SITE, ToolIKSolver, WorkspaceReach, load_so101_model


class TeleopController:
    """
    Coordinates relative hand clutching (fist = hold), gripper catch-up lock, reach
    clamping, gripper-tip IK with a held tool pitch, smoothing, and rate-limited
    robot commands.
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
        control_mode: str = "position",
        dt: float = 0.02,
    ):
        if control_mode not in ("position", "rate"):
            raise ValueError(f"Unknown control_mode: {control_mode}")
        self.robot = robot
        # "position": arm offset follows hand offset (relative clutch).
        # "rate": joystick - hand offset from the calibrated center sets arm velocity.
        self.control_mode = control_mode
        self.dt = dt
        self.rate_vel = np.zeros(3)      # current commanded tip velocity (m/s, robot frame)
        self.rate_armed = False          # hand must visit the center before rate motion starts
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
        # IK drives the point between the gripper fingers and holds the gripper's
        # angle to the floor, so the jaws go where the hand goes and stay level.
        self.ik_solver = ToolIKSolver(self.ik_model, self.ik_data, site_name=GRASP_SITE)
        self.reach = WorkspaceReach(
            self.ik_model, self.ik_data, z_min=TIP_Z_MIN, z_max=0.35, r_min=0.10, r_max=0.36
        )
        self.tool_pitch: float = TOOL_PITCH_NEUTRAL
        self.home_pitch: float = TOOL_PITCH_NEUTRAL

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
        self.grip_locked: bool = False
        # Settings the current anchor was taken with; a change re-anchors (no jumps)
        self._anchor_scale: float = scale
        self._anchor_dual: bool = False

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
        self.ik_data.mocap_pos[0] = self.ik_solver.tip_pos()
        self.tool_pitch = float(np.clip(self.ik_solver.tool_pitch_deg(), *TOOL_PITCH_LIM))
        self.home_pitch = self.tool_pitch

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

    def _rate_step(self, offset_hand: np.ndarray, speed_scale: float = 1.0) -> str:
        """Joystick control: integrate tip velocity from the hand's offset from center.

        Per axis: inside the dead zone -> 0; beyond it speed grows as
        ((|offset| - deadzone) / fullscale) ** RATE_EXPONENT, so small offsets creep
        and larger ones accelerate. Velocity changes are acceleration-limited
        (faster when slowing down) so starts are smooth and stops are prompt.
        """
        dz = np.asarray(RATE_DEADZONE)
        fs = np.asarray(RATE_FULLSCALE)
        mag = np.abs(offset_hand)
        centered = bool(np.all(mag <= dz))

        # Safety: after (re)activation the hand must come back to center first,
        # otherwise the arm would take off the moment the hand reappears off-center.
        if not self.rate_armed:
            if centered:
                self.rate_armed = True
            else:
                self.rate_vel[:] = 0.0
                return "[RETURN HAND TO CENTER] "

        n = np.clip((mag - dz) / fs, 0.0, 1.0)
        if n.max() > 0:
            n[n < RATE_AXIS_SNAP * n.max()] = 0.0
        u = n ** RATE_EXPONENT
        cmd_hand = np.sign(offset_hand) * u * RATE_MAX_SPEED * speed_scale
        v_goal = leap_to_robot(cmd_hand)

        dv = v_goal - self.rate_vel
        slowing = float(np.dot(v_goal, v_goal)) < float(np.dot(self.rate_vel, self.rate_vel))
        max_dv = (RATE_DECEL if slowing else RATE_ACCEL) * self.dt
        dv_norm = float(np.linalg.norm(dv))
        if dv_norm > max_dv:
            dv *= max_dv / dv_norm
        self.rate_vel += dv

        cur = self.ik_data.mocap_pos[0].copy()
        nxt = self.reach.clamp(cur + self.rate_vel * self.dt)
        # Don't keep pushing into a workspace wall
        if self.dt > 0:
            self.rate_vel = (nxt - cur) / self.dt
        self.ik_data.mocap_pos[0] = nxt

        speed_mm = float(np.linalg.norm(self.rate_vel)) * 1000.0
        return "[CENTER: STOPPED] " if centered and speed_mm < 1.0 else f"[{speed_mm:3.0f} mm/s] "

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
                self.tool_pitch += self.smooth * (self.home_pitch - self.tool_pitch)
            self.rate_vel[:] = 0.0
            self.rate_armed = False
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

        # Fist = clutch: the arm holds while the fist is closed. Open the hand
        # anywhere and control resumes from there (like lifting a mouse).
        clutched = palm is not None and grab > 0.6

        # 4. CONTROL MODES & TRACKING LOSS HANDLING
        is_standby = (self.mode == "STANDBY" or hand.mode == "STANDBY") and not (
            g_name in ("OPEN_PALM", "OK_SIGN", "THUMBS_UP") or (palm is not None and not self.paused and hand.mode == "NORMAL")
        )

        if palm is None or self.paused or clutched or is_standby:
            self.anchor_hand = None
            self.grip_locked = True
            self.rate_vel[:] = 0.0
            self.rate_armed = False
            if self.paused:
                status = status_prefix + "PAUSED (thumbs up / OK to resume)"
            elif clutched:
                status = status_prefix + "CLUTCH (fist): arm holding - open hand to continue"
            elif is_standby:
                status = status_prefix + "STANDBY (Show Open Palm or OK to start)"
            else:
                status = status_prefix + "holding"
        else:
            # Active tracking: NORMAL or PRECISION mode
            # Precision is an explicit mode (webcam: 'p' key). It is no longer tied to
            # pinching, so closing the gripper on an object doesn't slow the arm down.
            if hand.mode == "PRECISION":
                self.mode = "PRECISION"
                eff_scale = self.scale * self.precision_scale
            else:
                self.mode = "NORMAL"
                eff_scale = self.scale

            # Re-anchor whenever the mapping changes (new hand, 1<->2 hands, speed
            # mode) so the target never jumps.
            if (
                self.anchor_hand is None
                or eff_scale != self._anchor_scale
                or hand.dual_mode != self._anchor_dual
            ):
                self.anchor_hand = palm.copy()
                self.anchor_ball = self.ik_data.mocap_pos[0].copy()
                self.anchor_pitch, self.anchor_roll = pitch, roll
                if hand.dual_mode != self._anchor_dual:
                    # The hand driving position changed: re-center before rate motion
                    self.rate_vel[:] = 0.0
                    self.rate_armed = False
                self._anchor_scale = eff_scale
                self._anchor_dual = hand.dual_mode

            rate_msg = ""
            if self.control_mode == "rate":
                # Center = calibrated neutral hand (webcam) or where the hand was when
                # control started (sources without calibration, e.g. the mock hand).
                center = hand.calibrated_origin if hand.calibrated_origin is not None else self.anchor_hand
                speed_scale = self.precision_scale if self.mode == "PRECISION" else 1.0
                rate_msg = self._rate_step(palm - center, speed_scale)
            else:
                raw = self.anchor_ball + eff_scale * leap_to_robot(palm - self.anchor_hand)
                goal = self.reach.clamp(raw)
                self.anchor_ball += goal - raw  # slide anchor when clamped at boundary
                self.ik_data.mocap_pos[0] += self.smooth * (goal - self.ik_data.mocap_pos[0])

            # Hand pitch sets the gripper's angle to the floor (upright hand = neutral);
            # IK picks the wrist_flex that achieves it at the current arm pose.
            pitch_goal = float(np.clip(TOOL_PITCH_NEUTRAL + self.wrist_gain * pitch, *TOOL_PITCH_LIM))
            self.tool_pitch += self.smooth * (pitch_goal - self.tool_pitch)
            roll_goal = float(np.clip(self.roll_gain * roll, *self.roll_lim))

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
            else:
                target_grip = self.grip_open + pinch * (self.grip_closed - self.grip_open)

            if self.grip_locked and target_grip <= self.grip + 2.0:
                self.grip_locked = False
            if not self.grip_locked:
                self.grip += self.smooth * (target_grip - self.grip)

            lock_msg = " | GRIP LOCKED" if self.grip_locked else ""
            mode_prefix = f"[{self.mode} | 2-HANDS] " if hand.dual_mode else (f"[{self.mode}] " if self.mode != "NORMAL" else "")
            status = f"{status_prefix}{mode_prefix}{rate_msg}pinch {pinch:.2f} pitch {pitch:5.0f} roll {roll:5.0f}{lock_msg}"

        self.ik_data.qpos[self.grip_adr] = self.grip_lo + (self.grip / 100.0) * (
            self.grip_hi - self.grip_lo
        )
        ik_err = self.ik_solver.solve(self.ik_data.mocap_pos[0].copy(), self.tool_pitch)
        if ik_err > 0.008:
            # Target is outside what the arm can reach with this gripper angle. Pull
            # the target back onto the arm instead of letting it run away; otherwise
            # the arm feels stuck and reversing direction has a long dead delay.
            achieved = self.ik_solver.tip_pos()
            back = achieved - self.ik_data.mocap_pos[0]
            back *= 1.0 - 0.008 / ik_err  # leave it 8 mm ahead so the arm keeps pushing
            self.ik_data.mocap_pos[0] += back
            if self.anchor_ball is not None:
                self.anchor_ball += back
            if self.control_mode == "rate":
                self.rate_vel[:] = 0.0
        fa = self.qadr[3]
        self.ik_data.qpos[fa] = float(np.clip(
            self.ik_data.qpos[fa],
            real_to_sim(self.flex_lim[0], "wrist_flex"),
            real_to_sim(self.flex_lim[1], "wrist_flex"),
        ))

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


CONTROL_DT = 0.02  # 50 Hz control loop (10 x 2 ms physics substeps per tick)
GLFW_KEY_R = 82


def run_teleop(
    backend_name: str = "sim",
    hand_name: str = "webcam",
    port: str = DEFAULT_PORT,
    calibration_id: str = CALIBRATION_ID,
    cam_id: int = 0,
    show_preview: bool = True,
    headless: bool = False,
    max_steps: Optional[int] = None,
    scene: str = "objects",
    control: Optional[str] = None,
    record: Optional[str] = None,
) -> None:
    """Launch the SO-101 teleoperation loop.

    control: "rate" (joystick around the calibrated center) or "position" (arm
    follows hand offset). Default: rate for the webcam, position otherwise.
    """
    if control is None:
        control = "rate" if hand_name == "webcam" else "position"
    if backend_name == "sim":
        scene_path = OBJECTS_SCENE_XML if scene == "objects" else None
        robot: RobotBackend = SimRobotBackend(scene_path=scene_path)
    elif backend_name == "real":
        from so101_teleop.backends.real_robot import RealRobotBackend
        robot = RealRobotBackend(port=port, calibration_id=calibration_id)
    else:
        raise ValueError(f"Unknown backend: {backend_name}")

    hand_key_cb = None
    if hand_name == "webcam":
        hand_source: HandInputSource = WebcamHandSource(
            camera_id=cam_id,
            show_preview=show_preview and not headless,
            control_mode=control,
        )
        move_help = (
            "  JOYSTICK MODE: the calibrated spot is the center. Move your hand a little\n"
            "  away -> arm moves that way (farther = faster). Back to center -> arm stops.\n"
            if control == "rate" else
            "  Move hand: gripper follows in 3D\n"
        )
        print(
            f"WebcamHandSource active on camera {cam_id}.\n"
            "  Hold your hand still ~5 s to calibrate, then show an OPEN PALM to start.\n"
            + move_help +
            "  Tilt fingers forward/back: gripper tilts down/up\n"
            "  Twist hand: wrist roll | Pinch thumb + index: close gripper\n"
            "  Fist: clutch (arm holds; open hand anywhere to continue)\n"
            "  Webcam window keys: [P] precision mode  [R] reset objects  [C] recalibrate\n"
            "                      [Space] e-stop  [Q] quit"
        )
    elif hand_name == "mock":
        hand_source = MockHandSource()
        hand_key_cb = hand_source.key_callback
        print(
            "MockHandSource controls (focus MuJoCo window):\n"
            "  Arrows (Up/Down/Left/Right) + PageUp/PageDown : Move palm XYZ\n"
            "  I / K : Gripper pitch | J / L : Wrist roll -/+\n"
            "  U / O : Open / Close gripper | G : Fist (clutch) | H : Hide/Show hand"
        )
    elif hand_name == "leap":
        from so101_teleop.backends.leap_hand import LeapHandSource
        hand_source = LeapHandSource()
    else:
        raise ValueError(f"Unknown hand source: {hand_name}")

    is_sim = isinstance(robot, SimRobotBackend)
    if is_sim and scene == "objects":
        print("  Objects: 5 graspable items + grey drop-off bin. [R] in the MuJoCo window resets them.")

    reset_flag = {"pending": False}

    def key_cb(key: int) -> None:
        if key == GLFW_KEY_R:
            reset_flag["pending"] = True
        elif hand_key_cb is not None:
            hand_key_cb(key)

    def reset_requested() -> bool:
        webcam_req = getattr(hand_source, "consume_reset_request", None)
        req = reset_flag["pending"] or (webcam_req() if webcam_req else False)
        reset_flag["pending"] = False
        return req

    robot.connect()
    try:
        controller = TeleopController(robot, control_mode=control, dt=CONTROL_DT)
        controller.initialize()

        # Render simulated physical robot if using SimRobotBackend, else IK digital twin
        view_model = robot.model if is_sim else controller.ik_model
        view_data = robot.data if is_sim else controller.ik_data

        recorder = _Recorder(record) if record else None
        if recorder:
            print(f"  Recording hand + arm data to {record}")

        def tick() -> Dict[str, Any]:
            hand = hand_source.read()
            out = controller.step(hand)
            if recorder:
                recorder.write(hand, out, controller)
            return out

        with hand_source:
            step_count = 0
            info: Dict[str, Any] = {"status": "not started"}
            next_t = time.perf_counter()
            if headless:
                while max_steps is None or step_count < max_steps:
                    info = tick()
                    step_count += 1
                    next_t = _pace(next_t)
                print(f"Headless finished after {step_count} steps. Last: {info['status']}")
                return

            with mujoco.viewer.launch_passive(view_model, view_data, key_callback=key_cb) as viewer:
                while viewer.is_running() and (max_steps is None or step_count < max_steps):
                    with viewer.lock():
                        if is_sim and reset_requested():
                            robot.reset_objects()
                        info = tick()
                    print(
                        f"{info['status']} | IK {info['ik_err_mm']:4.1f}mm | "
                        f"tool pitch {controller.tool_pitch:5.1f} | grip {controller.grip:5.1f}      ",
                        end="\r",
                    )
                    viewer.sync()
                    step_count += 1
                    next_t = _pace(next_t)
    finally:
        if record and recorder:
            recorder.close()
        robot.disconnect()


class _Recorder:
    """CSV log of every control tick, for diagnosing how the control feels."""

    FIELDS = [
        "t", "palm_x", "palm_y", "palm_z", "origin_x", "origin_y", "origin_z",
        "pitch", "roll", "pinch", "grab", "dual", "gesture", "hand_mode", "mode",
        "target_x", "target_y", "target_z", "tip_x", "tip_y", "tip_z",
        "vel_x", "vel_y", "vel_z", "tool_pitch", "grip", "ik_err_mm", "status",
    ]

    def __init__(self, path: str):
        import csv
        self._f = open(path, "w", newline="")
        self._w = csv.writer(self._f)
        self._w.writerow(self.FIELDS)
        self._t0 = time.perf_counter()

    def write(self, hand: HandState, info: Dict[str, Any], ctrl: "TeleopController") -> None:
        def xyz(v):
            return [""] * 3 if v is None else [f"{float(a):.5f}" for a in v]
        self._w.writerow(
            [f"{time.perf_counter() - self._t0:.3f}"]
            + xyz(hand.palm) + xyz(hand.calibrated_origin)
            + [f"{hand.pitch:.1f}", f"{hand.roll:.1f}", f"{hand.pinch:.2f}", f"{hand.grab:.0f}",
               int(hand.dual_mode), hand.gesture, hand.mode, info.get("mode", "")]
            + xyz(info["target"]) + xyz(ctrl.ik_solver.tip_pos()) + xyz(ctrl.rate_vel)
            + [f"{ctrl.tool_pitch:.1f}", f"{ctrl.grip:.1f}", f"{info['ik_err_mm']:.1f}", info["status"]]
        )

    def close(self) -> None:
        self._f.close()


def _pace(next_t: float) -> float:
    """Sleep until the next control tick so the sim runs in real time without drift."""
    next_t += CONTROL_DT
    delay = next_t - time.perf_counter()
    if delay > 0:
        time.sleep(delay)
    else:
        next_t = time.perf_counter()  # fell behind: don't try to catch up in a burst
    return next_t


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
    parser.add_argument(
        "--scene", choices=["objects", "empty"], default="objects",
        help="Simulation scene: tabletop with test objects (default) or the bare arm",
    )
    parser.add_argument(
        "--control", choices=["rate", "position"], default=None,
        help="rate: joystick around the calibrated hand position (webcam default); "
             "position: arm follows hand displacement",
    )
    parser.add_argument(
        "--record", metavar="FILE.csv", default=None,
        help="Log hand tracking + arm target every tick to a CSV (for tuning/diagnosis)",
    )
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
        scene=args.scene,
        control=args.control,
        record=args.record,
    )


if __name__ == "__main__":
    main()

