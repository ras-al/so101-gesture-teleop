"""Kinematics, workspace reach clamping, and Jacobian IK solver for SO-101."""

import os
import time
from typing import List, Optional, Tuple

import mujoco
import numpy as np

from so101_teleop.config import (
    ARM_JOINTS,
    HOME_POSE_DEG,
    IK_JOINTS,
    ROLL_LIM,
    SCENE_XML,
    Z_MIN,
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
    _add_grasp_geometry(spec)

    if add_mocap_target:
        ball = spec.worldbody.add_body(name="target", mocap=True)
        if target_pos is not None:
            ball.pos = target_pos
        ball.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.012, 0, 0],
            rgba=[1, 0, 0, 0.45],
            contype=0,
            conaffinity=0,
        )

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


# The upstream SO-101 MJCF collides with convex hulls of whole STL parts. The hull of
# the fixed jaw (wrist_roll_follower) and of the moving jaw fill the space between the
# fingers, so objects get pushed out instead of squeezed. Replace those two hulls with
# box finger pads matching the real finger faces (poses measured from the meshes at
# gripper=0, expressed in each body's frame).
_JAW_HULL_MESHES = ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")
GRASP_SITE = "grasp_point"


def _add_grasp_geometry(spec: "mujoco.MjSpec") -> None:
    try:
        gripper = spec.body("gripper")
        jaw = spec.body("moving_jaw_so101_v1")
    except Exception:
        return
    if gripper is None or jaw is None:
        return

    for body in (gripper, jaw):
        for g in body.geoms:
            if g.meshname in _JAW_HULL_MESHES and g.contype != 0:
                g.contype = 0
                g.conaffinity = 0

    pad = dict(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.03, 0.008, 0.0065],
        friction=[1.5, 0.02, 0.001],
        condim=4,
        rgba=[0.2, 0.2, 0.2, 0.0],  # invisible: visual meshes already show the fingers
        group=3,
    )
    gripper.add_geom(name="fixed_jaw_pad", pos=[-0.0174, -0.00022, -0.07313],
                     quat=[0.70711, 0.0, 0.70711, 0.0], **pad)
    pad["size"] = [0.028, 0.008, 0.0065]
    jaw.add_geom(name="moving_jaw_pad", pos=[-0.0031, -0.05273, 0.01902],
                 quat=[-0.5, 0.5, -0.5, 0.5], **pad)
    # Point between the finger pads (1.8 cm behind the tips): the teleop target.
    gripper.add_site(name=GRASP_SITE, pos=[0.0081, -0.00022, -0.08013],
                     quat=[0.70711, 0.0, 0.70711, 0.0], size=[0.004, 0, 0],
                     rgba=[0, 1, 0, 0.6], group=3)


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



class ToolIKSolver:
    """Damped-least-squares IK on the gripper tip with a tool-pitch constraint.

    Solves shoulder_pan, shoulder_lift, elbow_flex and wrist_flex together so that
    the gripper tip (``gripperframe`` site) reaches a 3D target while the gripper's
    approach axis keeps a requested pitch relative to the floor:
    0 deg = pointing horizontally forward, 90 deg = pointing straight down.
    Driving the tip (instead of the wrist) keeps the jaws where the operator's
    hand is, and holding a world pitch keeps the grasp orientation stable while
    the arm moves - both matter for picking objects.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        site_name: str = "gripperframe",
        joint_names: Optional[List[str]] = None,
        pitch_weight: float = 0.08,
        damping: float = 1e-3,
        step_size: float = 0.8,
        tol_meters: float = 0.001,
    ):
        self.model = model
        self.data = data
        self.site_id = model.site(site_name).id
        self.joint_names = joint_names or ARM_JOINTS[:4]
        self.pitch_weight = pitch_weight
        self.damping = damping
        self.step_size = step_size
        self.tol = tol_meters

        self.qadr = [model.joint(j).qposadr[0] for j in self.joint_names]
        self.dadr = [model.joint(j).dofadr[0] for j in self.joint_names]
        self.ranges = [model.joint(j).range for j in self.joint_names]
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.pan_axis_xy = data.xpos[model.body("shoulder").id][:2].copy()

        # Restart postures (lift, elbow, wrist_flex; pan is kept). Gradient IK with
        # joint clipping can stall against a limit, e.g. lifting straight up with the
        # gripper pointing down pins wrist_flex at 95 deg and flips the elbow. When
        # the warm-started solution is poor, these seeds are tried and the best kept.
        home = [np.radians(HOME_POSE_DEG[j]) for j in ("shoulder_lift", "elbow_flex", "wrist_flex")]
        self.seeds = [
            np.array(home),
            np.radians([-20.0, 60.0, 50.0]),
            np.radians([-80.0, 90.0, 60.0]),
            np.radians([10.0, 10.0, 60.0]),
        ]
        self.retry_tol = 0.002
        self.retry_budget_s = 0.012          # keep the 50 Hz loop responsive
        self._failed_target: Optional[np.ndarray] = None

    def tip_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.site_id].copy()

    def approach_axis(self) -> np.ndarray:
        return self.data.site_xmat[self.site_id].reshape(3, 3)[:, 0].copy()

    def tool_pitch_deg(self) -> float:
        """Current downward pitch of the gripper approach axis (deg, + = down)."""
        a = self.approach_axis()
        return float(np.degrees(np.arcsin(np.clip(-a[2], -1.0, 1.0))))

    def _desired_axis(self, target: np.ndarray, pitch_deg: float) -> np.ndarray:
        d = target[:2] - self.pan_axis_xy
        n = float(np.linalg.norm(d))
        h = d / n if n > 1e-6 else self.approach_axis()[:2] / max(1e-6, np.linalg.norm(self.approach_axis()[:2]))
        p = np.radians(pitch_deg)
        return np.array([np.cos(p) * h[0], np.cos(p) * h[1], -np.sin(p)])

    def solve(self, target: np.ndarray, pitch_deg: Optional[float] = None, iters: int = 20) -> float:
        """Move joints toward the target tip position/pitch. Returns tip error in meters."""
        target = np.asarray(target, dtype=float)
        a_des = self._desired_axis(target, pitch_deg) if pitch_deg is not None else None
        err = self._iterate(target, a_des, iters)
        if err <= self.retry_tol or len(self.qadr) < 4:
            self._failed_target = None
            return err
        # Still pushing at a spot the search already failed on (e.g. the operator
        # holding the arm against the edge of its reach): don't search again.
        if self._failed_target is not None and np.linalg.norm(target - self._failed_target) < 0.01:
            return err

        # Stalled. Either the requested gripper angle is not reachable at this point
        # (e.g. straight down just above the table near the base needs more wrist bend
        # than its 95 deg limit), or the solver is stuck against a joint limit. Ease
        # the angle off in small steps, first from the current posture, then from the
        # restart postures, and take the first solution that reaches the position.
        start_q = np.array([self.data.qpos[a] for a in self.qadr])
        best_q, best_err = start_q.copy(), err
        if pitch_deg is None:
            pitches = [None]
        else:
            pitches = [pitch_deg - k for k in (0, 5, 10, 15, 20, 30, 45)]
        attempts = [(None, p) for p in pitches[1:]] + [(s, p) for s in self.seeds for p in pitches]
        deadline = time.perf_counter() + self.retry_budget_s
        for seed, p in attempts:
            if time.perf_counter() > deadline:
                break
            if seed is None:
                q0 = best_q
            else:
                q0 = np.concatenate([[start_q[0]], seed])
            for adr, v in zip(self.qadr, q0):
                self.data.qpos[adr] = v
            a = self._desired_axis(target, p) if p is not None else None
            e = self._iterate(target, a, iters * 2)
            if e < best_err - 1e-4:
                best_err = e
                best_q = np.array([self.data.qpos[adr] for adr in self.qadr])
            if best_err <= self.retry_tol:
                break
        self._failed_target = target.copy() if best_err > self.retry_tol else None
        for adr, v in zip(self.qadr, best_q):
            self.data.qpos[adr] = v
        mujoco.mj_forward(self.model, self.data)
        return best_err

    def _iterate(self, target: np.ndarray, a_des: Optional[np.ndarray], iters: int) -> float:
        for _ in range(iters):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            err_p = target - self.data.site_xpos[self.site_id]
            if a_des is None and float(np.linalg.norm(err_p)) < self.tol:
                break

            mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site_id)
            a = self.approach_axis()
            if a_des is not None and float(np.linalg.norm(err_p)) < self.tol \
                    and float(np.linalg.norm(a_des - a)) < 1e-3:
                break
            q = np.array([self.data.qpos[adr] for adr in self.qadr])
            skew = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            Ja_full = -skew @ self.jacr[:, self.dadr]  # d(a)/dt = w x a

            # Joints sitting on a limit and being pushed further are locked (column
            # zeroed) and the step recomputed, so the remaining joints do the work
            # instead of the solver stalling against the limit.
            locked = np.zeros(len(self.qadr), dtype=bool)
            for _ in range(len(self.qadr)):
                mask = (~locked).astype(float)
                Jp = self.jacp[:, self.dadr] * mask
                # Primary task: tip position (damped least squares)
                Jp_pinv = Jp.T @ np.linalg.inv(Jp @ Jp.T + self.damping * np.eye(3))
                dq = Jp_pinv @ err_p
                if a_des is not None:
                    # Secondary task: gripper pitch, only in the null space of the
                    # position task - when both can't be met, position wins.
                    Ja = Ja_full * mask
                    N = (np.eye(len(self.dadr)) - Jp_pinv @ Jp) * mask[:, None] * mask[None, :]
                    JaN = Ja @ N
                    dq2 = JaN.T @ np.linalg.solve(JaN @ JaN.T + self.damping * np.eye(3), (a_des - a) - Ja @ dq)
                    dq = dq + N @ dq2
                lo = np.array([r[0] for r in self.ranges])
                hi = np.array([r[1] for r in self.ranges])
                pushing = (~locked) & (((q <= lo + 1e-6) & (dq < 0)) | ((q >= hi - 1e-6) & (dq > 0)))
                if not pushing.any():
                    break
                locked |= pushing

            for i, adr in enumerate(self.qadr):
                lo, hi = self.ranges[i]
                self.data.qpos[adr] = np.clip(self.data.qpos[adr] + self.step_size * dq[i], lo, hi)

        mujoco.mj_forward(self.model, self.data)
        return float(np.linalg.norm(target - self.data.site_xpos[self.site_id]))
