"""Kinematics, workspace reach clamping, and Jacobian IK solver for SO-101."""

import os
from typing import Tuple, Optional, List
import numpy as np
import mujoco

from so101_teleop.config import (
    SCENE_XML,
    ARM_JOINTS,
    IK_JOINTS,
    Z_MIN,
    ROLL_LIM,
)


def load_so101_model(
    scene_path: Optional[str] = None,
    add_mocap_target: bool = True,
    target_pos: Optional[np.ndarray] = None,
) -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """Load and compile the SO-101 MuJoCo model with optional target mocap sphere."""
    path = scene_path or SCENE_XML
    if not os.path.isfile(path):
        raise FileNotFoundError(f"MuJoCo scene XML not found: {path}")

    spec = mujoco.MjSpec.from_file(path)
    # Set calibrated safe wrist roll limits
    spec.joint("wrist_roll").range = np.radians(list(ROLL_LIM))

    if add_mocap_target:
        ball = spec.worldbody.add_body(name="target", mocap=True)
        if target_pos is not None:
            ball.pos = target_pos
        ball.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.02, 0, 0],
            rgba=[1, 0, 0, 0.6],
            contype=0,
            conaffinity=0,
        )

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class WorkspaceReach:
    """Computes and enforces reachable cylindrical workspace envelope for the SO-101 arm."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        z_min: float = Z_MIN,
        z_max: float = 0.38,
        r_min: float = 0.08,
        r_max: float = 0.30,
        pan_max_deg: float = 105.0,
    ):
        self.z_min = z_min
        self.z_max = z_max
        self.r_min = r_min
        self.r_max = r_max
        self.pan_max_rad = float(np.radians(pan_max_deg))

        # Base rotation axis is at shoulder position (x_base, y_base)
        self.shoulder_id = model.body("shoulder").id
        mujoco.mj_forward(model, data)
        self.center = data.xpos[self.shoulder_id].copy()
        self.base_xy = self.center[:2].copy()

    def clamp(self, p: np.ndarray) -> np.ndarray:
        """Clamp position p within cylindrical reach, pan limits, and table floor."""
        clamped = np.array(p, dtype=float).copy()

        # 1. Height clamping
        clamped[2] = float(np.clip(clamped[2], self.z_min, self.z_max))

        # 2. Horizontal cylindrical reach & pan angle clamping
        dx = clamped[0] - self.base_xy[0]
        dy = clamped[1] - self.base_xy[1]
        r_xy = float(np.sqrt(dx * dx + dy * dy))
        theta = float(np.arctan2(dy, dx))

        # Clamp pan angle to physical joint limits
        theta = float(np.clip(theta, -self.pan_max_rad, self.pan_max_rad))

        # Clamp horizontal radius
        if r_xy > self.r_max:
            r_xy = self.r_max
        elif 1e-6 < r_xy < self.r_min:
            r_xy = self.r_min

        clamped[0] = self.base_xy[0] + r_xy * np.cos(theta)
        clamped[1] = self.base_xy[1] + r_xy * np.sin(theta)
        return clamped


class IKSolver:
    """Damped Least Squares (DLS) Jacobian IK solver for SO-101 arm joints."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        joint_names: Optional[List[str]] = None,
        tip_body_name: str = "wrist",
        step_size: float = 0.5,
        damping: float = 0.01,
        tol_meters: float = 0.002,
    ):
        self.model = model
        self.data = data
        self.joint_names = joint_names or IK_JOINTS
        self.tip_id = model.body(tip_body_name).id
        self.step_size = step_size
        self.damping = damping
        self.tol = tol_meters

        self.qadr = [model.joint(j).qposadr[0] for j in self.joint_names]
        self.dadr = [model.joint(j).dofadr[0] for j in self.joint_names]
        self.ranges = [model.joint(j).range for j in self.joint_names]
        self.jacp = np.zeros((3, model.nv))

    def solve(self, target: np.ndarray, iters: int = 15) -> float:
        """Iteratively solves for joint positions to reach target. Returns final error in meters."""
        for _ in range(iters):
            mujoco.mj_forward(self.model, self.data)
            err = target - self.data.xpos[self.tip_id]
            err_norm = float(np.linalg.norm(err))
            if err_norm < self.tol:
                break

            mujoco.mj_jacBody(self.model, self.data, self.jacp, None, self.tip_id)
            J = self.jacp[:, self.dadr]  # shape (3, n_joints)
            # Damped pseudo-inverse: J^T @ (J @ J^T + lambda^2 * I)^-1 * err
            reg = self.damping * np.eye(3)
            dq = J.T @ np.linalg.solve(J @ J.T + reg, err)

            for i, a in enumerate(self.qadr):
                lo, hi = self.ranges[i]
                new_q = self.data.qpos[a] + self.step_size * dq[i]
                self.data.qpos[a] = np.clip(new_q, lo, hi)

        mujoco.mj_forward(self.model, self.data)
        final_err = float(np.linalg.norm(target - self.data.xpos[self.tip_id]))
        return final_err

