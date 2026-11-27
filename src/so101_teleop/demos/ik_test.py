"""Inverse Kinematics convergence test in MuJoCo (no hardware required)."""

import time

import mujoco
import mujoco.viewer
import numpy as np

from so101_teleop.config import ARM_JOINTS
from so101_teleop.ik import IKSolver, load_so101_model


def draw_target(viewer, target: np.ndarray) -> None:
    viewer.user_scn.ngeom = 0
    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[0],
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([0.015, 0, 0]),
        target,
        np.eye(3).flatten(),
        np.array([1, 0, 0, 1], dtype=np.float32),
    )
    viewer.user_scn.ngeom = 1


def main() -> None:
    model, data = load_so101_model(add_mocap_target=False)
    solver = IKSolver(
        model,
        data,
        joint_names=ARM_JOINTS,
        tip_body_name="gripper",
        step_size=0.5,
        damping=0.01,
    )
    target = np.array([0.20, 0.0, 0.15])

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            err = solver.solve(target, iters=1)
            print(f"Error: {err * 1000:.1f} mm   ", end="\r")
            draw_target(viewer, target)
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()

