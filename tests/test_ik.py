"""Unit tests for SO-101 kinematics, IK solver, and workspace clamping."""

import numpy as np
import mujoco

from so101_teleop.config import (
    ARM_JOINTS,
    ROLL_LIM,
    Z_MIN,
    leap_to_robot,
    real_to_sim,
    sim_to_real,
)
from so101_teleop.ik import IKSolver, WorkspaceReach, load_so101_model


def test_model_loads_with_roll_range_and_mocap():
    model, data = load_so101_model(add_mocap_target=True)
    assert model.nmocap == 1
    lo, hi = np.degrees(model.joint("wrist_roll").range)
    assert np.isclose(lo, ROLL_LIM[0], atol=1e-4)
    assert np.isclose(hi, ROLL_LIM[1], atol=1e-4)


def test_coordinate_transforms():
    # Leap: x right, y up, z toward user -> Robot: x forward, y left, z up
    disp = leap_to_robot(np.array([-0.05, 0.03, -0.10]))
    assert np.allclose(disp, [0.10, 0.05, 0.03])

    for j in ARM_JOINTS:
        for deg in [-45.0, 0.0, 30.0]:
            assert np.isclose(sim_to_real(real_to_sim(deg, j), j), deg, atol=1e-6)


def test_ik_convergence_3dof_wrist():
    model, data = load_so101_model(add_mocap_target=False)
    solver = IKSolver(model, data, tip_body_name="wrist", tol_meters=0.001)

    # Perturb to a reachable target near the default wrist position
    start_wrist = data.xpos[solver.tip_id].copy()
    target = start_wrist + np.array([-0.04, 0.05, -0.03])
    err = solver.solve(target, iters=60)
    assert err < 0.002, f"IK did not converge: {err*1000:.2f} mm"


def test_workspace_reach_clamping():
    model, data = load_so101_model(add_mocap_target=False)
    reach = WorkspaceReach(model, data)

    # Far out of reach -> clamped to r_max
    far_pt = reach.center + np.array([1.0, 0.0, 0.2])
    clamped_far = reach.clamp(far_pt)
    assert np.linalg.norm(clamped_far - reach.center) <= reach.r_max + 1e-6

    # Too close to shoulder -> pushed out to r_min
    near_pt = reach.center + np.array([0.01, 0.0, 0.1])
    clamped_near = reach.clamp(near_pt)
    assert np.linalg.norm(clamped_near - reach.center) >= reach.r_min - 1e-6

    # Below table floor -> clamped to Z_MIN
    low_pt = reach.center + np.array([0.15, 0.0, -0.5])
    clamped_low = reach.clamp(low_pt)
    assert clamped_low[2] >= Z_MIN - 1e-6

