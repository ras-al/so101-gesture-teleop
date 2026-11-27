"""MuJoCo Simulation Backend for SO-101 robot arm."""

from typing import Dict, Optional, Tuple

import mujoco
import numpy as np

from so101_teleop.backends.base import RobotBackend
from so101_teleop.config import (
    ALL_JOINTS,
    ARM_JOINTS,
    FLEX_LIM,
    HOME_POSE_DEG,
    ROLL_LIM,
    real_to_sim,
    sim_to_real,
)
from so101_teleop.ik import load_so101_model


class SimRobotBackend(RobotBackend):
    """Pure software simulated robot arm running in MuJoCo physics."""

    def __init__(
        self,
        scene_path: Optional[str] = None,
        physics_substeps: int = 10,
        add_mocap_target: bool = True,
        kinematic_mode: bool = False,
        start_at_home: bool = True,
    ):
        self.scene_path = scene_path
        self.substeps = physics_substeps
        self.add_mocap_target = add_mocap_target
        self.kinematic_mode = kinematic_mode
        self.connected = False
        self._torque_enabled = True

        self.model, self.data = load_so101_model(
            scene_path=scene_path,
            add_mocap_target=add_mocap_target,
        )

        self.qadr = {j: self.model.joint(j).qposadr[0] for j in ALL_JOINTS}
        self.act_idx = {self.model.actuator(i).name: i for i in range(self.model.nu)}

        self.grip_lo, self.grip_hi = self.model.joint("gripper").range
        self._target_mocap_id = 0 if add_mocap_target else None

        if start_at_home:
            self._apply_pose(HOME_POSE_DEG, gripper_pct=60.0)
        # Snapshot of the initial scene so free objects can be put back with reset_objects()
        self._qpos_init = self.data.qpos.copy()
        self._free_joints = [
            i for i in range(self.model.njnt)
            if self.model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE
        ]

    def _apply_pose(self, pose_deg: Dict[str, float], gripper_pct: float) -> None:
        for j, deg in pose_deg.items():
            rad = real_to_sim(deg, j)
            self.data.qpos[self.qadr[j]] = rad
            self.data.ctrl[self.act_idx[j]] = rad
        grip_rad = self.grip_lo + gripper_pct / 100.0 * (self.grip_hi - self.grip_lo)
        self.data.qpos[self.qadr["gripper"]] = grip_rad
        self.data.ctrl[self.act_idx["gripper"]] = grip_rad
        mujoco.mj_forward(self.model, self.data)

    def reset_objects(self) -> None:
        """Put every free-floating object back where the scene file placed it."""
        for jid in self._free_joints:
            qa = self.model.jnt_qposadr[jid]
            da = self.model.jnt_dofadr[jid]
            self.data.qpos[qa:qa + 7] = self._qpos_init[qa:qa + 7]
            self.data.qvel[da:da + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def connect(self) -> None:
        """Initialize simulation forward dynamics."""
        mujoco.mj_forward(self.model, self.data)
        self.connected = True

    def disconnect(self) -> None:
        """Clear connected state."""
        self.connected = False

    def get_observation(self) -> Dict[str, float]:
        """Return simulated joint positions in real-world degree units."""
        obs = {}
        for j in ARM_JOINTS:
            rad = float(self.data.qpos[self.qadr[j]])
            obs[f"{j}.pos"] = sim_to_real(rad, j)

        # Gripper 0..100 scale
        grip_rad = float(self.data.qpos[self.qadr["gripper"]])
        grip_pct = (grip_rad - self.grip_lo) / max(1e-6, (self.grip_hi - self.grip_lo)) * 100.0
        obs["gripper.pos"] = float(np.clip(grip_pct, 0.0, 100.0))
        return obs

    def send_action(self, action: Dict[str, float]) -> None:
        """Set actuator controls and step MuJoCo physics."""
        for j in ARM_JOINTS:
            key = f"{j}.pos"
            if key in action:
                rad = real_to_sim(action[key], j)
                if j in self.act_idx:
                    self.data.ctrl[self.act_idx[j]] = rad
                if self.kinematic_mode:
                    self.data.qpos[self.qadr[j]] = rad

        if "gripper.pos" in action:
            grip_val = action["gripper.pos"]
            grip_rad = self.grip_lo + (grip_val / 100.0) * (self.grip_hi - self.grip_lo)
            if "gripper" in self.act_idx:
                self.data.ctrl[self.act_idx["gripper"]] = grip_rad
            if self.kinematic_mode:
                self.data.qpos[self.qadr["gripper"]] = grip_rad

        if self.kinematic_mode:
            mujoco.mj_forward(self.model, self.data)
        else:
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)

    def set_torque(self, enabled: bool) -> None:
        """Toggle simulated torque state."""
        self._torque_enabled = enabled

    def set_mocap_target(self, pos: np.ndarray) -> None:
        """Move the red target mocap ball if present."""
        if self._target_mocap_id is not None and self.model.nmocap > 0:
            self.data.mocap_pos[self._target_mocap_id] = pos

    def get_joint_limits(self, joint_name: str) -> Tuple[float, float]:
        """Get safety limits in degrees."""
        if joint_name == "wrist_roll":
            return ROLL_LIM
        if joint_name == "wrist_flex":
            return FLEX_LIM
        lo, hi = self.model.joint(joint_name).range
        return sim_to_real(lo, joint_name), sim_to_real(hi, joint_name)
