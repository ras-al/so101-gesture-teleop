"""Unit tests for SO-101 kinematics, IK solver, and workspace clamping."""

import numpy as np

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
    # Hand: x right, y up, z forward toward camera -> Robot: x forward, y left, z up
    disp = leap_to_robot(np.array([0.05, 0.03, 0.10]))
    assert np.allclose(disp, [0.10, -0.05, 0.03])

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

    # Wide sideways reach is preserved (not choked)
    side_pt = np.array([0.15, 0.20, 0.20])
    assert np.allclose(reach.clamp(side_pt), side_pt, atol=1e-3)

    # Far out of reach -> clamped to r_max
    far_pt = np.array([1.0, 0.0, 0.2])
    clamped_far = reach.clamp(far_pt)
    dx = clamped_far[0] - reach.base_xy[0]
    dy = clamped_far[1] - reach.base_xy[1]
    assert np.sqrt(dx * dx + dy * dy) <= reach.r_max + 1e-5

    # Below table floor -> clamped to Z_MIN
    low_pt = np.array([0.20, 0.0, -0.5])
    clamped_low = reach.clamp(low_pt)
    assert clamped_low[2] >= Z_MIN - 1e-6



def test_tool_ik_does_not_stall_when_lifting_straight_up():
    """Lifting with the gripper pointing down used to pin wrist_flex at its limit
    and leave the tip 16 mm off target. Position must win over gripper angle."""
    from so101_teleop.config import real_to_sim
    from so101_teleop.ik import GRASP_SITE, ToolIKSolver

    model, data = load_so101_model(add_mocap_target=False)
    solver = ToolIKSolver(model, data, site_name=GRASP_SITE)
    for j, deg in {"shoulder_pan": -24, "shoulder_lift": 8, "elbow_flex": 25, "wrist_flex": 57}.items():
        data.qpos[model.joint(j).qposadr[0]] = real_to_sim(deg, j)

    cube = np.array([0.22, 0.08, 0.015])
    worst = 0.0
    for k in range(1, 61):
        target = cube + [0.0, 0.0, 0.11 * min(1.0, k / 30)]
        worst = max(worst, solver.solve(target, 90.0))
    assert worst < 0.003, f"tip lagged {worst * 1000:.1f} mm behind the target"
    assert solver.tool_pitch_deg() > 70.0  # still pointing mostly down
