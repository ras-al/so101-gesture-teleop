"""Joystick (rate) control: calibrated hand position = center, offset = velocity."""

import numpy as np

from so101_teleop.backends.base import HandState
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.config import RATE_DEADZONE, RATE_MAX_SPEED
from so101_teleop.teleop import TeleopController

ORIGIN = np.array([0.0, 0.0, 0.0])


def _ctrl():
    robot = SimRobotBackend()
    robot.connect()
    ctrl = TeleopController(robot, control_mode="rate", dt=0.02)
    ctrl.initialize()
    return robot, ctrl


def _hand(offset, **kw):
    return HandState(palm=ORIGIN + np.asarray(offset, float), calibrated_origin=ORIGIN.copy(), **kw)


def _tip(ctrl):
    return ctrl.ik_data.mocap_pos[0].copy()


def test_center_and_small_jitter_do_not_move():
    robot, ctrl = _ctrl()
    start = _tip(ctrl)
    jitter = 0.5 * np.asarray(RATE_DEADZONE)
    for i in range(50):
        ctrl.step(_hand(jitter * (1 if i % 2 else -1)))
    assert np.allclose(_tip(ctrl), start, atol=1e-9)
    robot.disconnect()


def test_offset_drives_accelerating_motion_and_center_stops():
    robot, ctrl = _ctrl()
    ctrl.step(_hand([0, 0, 0]))  # arm at center
    start = _tip(ctrl)

    # Hand slightly to the right (+x hand) -> robot moves to -y, speeding up
    speeds = []
    for _ in range(40):
        prev = _tip(ctrl)
        ctrl.step(_hand([0.06, 0, 0]))
        speeds.append(np.linalg.norm(_tip(ctrl) - prev) / 0.02)
    assert _tip(ctrl)[1] < start[1] - 0.005
    assert speeds[0] <= speeds[-1] + 1e-9   # never starts with a jump
    steady_small = speeds[-1]

    # Hand back to center -> stops within a few ticks
    for _ in range(5):
        ctrl.step(_hand([0, 0, 0]))
    stop = _tip(ctrl)
    ctrl.step(_hand([0, 0, 0]))
    assert np.allclose(_tip(ctrl), stop, atol=1e-9)

    # Farther from center -> faster (accelerated mapping), with a smooth ramp-up
    ramp = []
    for _ in range(40):
        prev = _tip(ctrl)
        ctrl.step(_hand([0.11, 0, 0]))
        ramp.append(np.linalg.norm(_tip(ctrl) - prev) / 0.02)
    fast = ramp[-1]
    assert ramp[1] < ramp[5] < ramp[9] <= fast + 1e-9
    assert fast > 2.0 * steady_small
    assert fast <= RATE_MAX_SPEED + 1e-6
    robot.disconnect()


def test_forward_and_up_axes():
    robot, ctrl = _ctrl()
    ctrl.step(_hand([0, 0, 0]))
    start = _tip(ctrl)
    for _ in range(30):
        ctrl.step(_hand([0, 0, 0.03]))   # hand toward camera -> robot forward (+x)
    assert _tip(ctrl)[0] > start[0] + 0.005
    mid = _tip(ctrl)
    for _ in range(10):
        ctrl.step(_hand([0, 0, 0]))
    for _ in range(30):
        ctrl.step(_hand([0, 0.07, 0]))   # hand up -> robot up (+z)
    assert _tip(ctrl)[2] > mid[2] + 0.005
    robot.disconnect()


def test_must_return_to_center_before_moving_and_fist_stops():
    robot, ctrl = _ctrl()
    start = _tip(ctrl)
    # Hand appears off-center -> arm waits
    for _ in range(20):
        info = ctrl.step(_hand([0.08, 0, 0]))
    assert np.allclose(_tip(ctrl), start, atol=1e-9)
    assert "RETURN HAND TO CENTER" in info["status"]

    # Visit center, then offset -> moves
    ctrl.step(_hand([0, 0, 0]))
    for _ in range(20):
        ctrl.step(_hand([0.08, 0, 0]))
    moving = _tip(ctrl)
    assert np.linalg.norm(moving - start) > 0.005

    # Fist -> immediate hold, and re-centering is required again afterwards
    ctrl.step(_hand([0.08, 0, 0], grab=1.0))
    held = _tip(ctrl)
    for _ in range(10):
        ctrl.step(_hand([0.08, 0, 0], grab=1.0))
    for _ in range(10):
        ctrl.step(_hand([0.08, 0, 0]))
    assert np.allclose(_tip(ctrl), held, atol=1e-9)
    robot.disconnect()


def test_precision_mode_slows_rate():
    robot, ctrl = _ctrl()
    ctrl.step(_hand([0, 0, 0]))
    for _ in range(40):
        prev = _tip(ctrl)
        ctrl.step(_hand([0.11, 0, 0]))
    normal = np.linalg.norm(_tip(ctrl) - prev)
    for _ in range(10):
        ctrl.step(_hand([0, 0, 0]))
    for _ in range(40):
        prev = _tip(ctrl)
        ctrl.step(_hand([0.11, 0, 0], mode="PRECISION"))
    precise = np.linalg.norm(_tip(ctrl) - prev)
    assert precise < 0.4 * normal
    robot.disconnect()


def test_axis_snapping_ignores_small_cross_axis_drift():
    robot, ctrl = _ctrl()
    ctrl.step(_hand([0, 0, 0]))
    start = _tip(ctrl)
    # Strong move right with a little unintended depth/height drift outside their zones
    for _ in range(40):
        ctrl.step(_hand([0.12, 0.04, 0.019]))
    d = _tip(ctrl) - start
    assert d[1] < -0.02                    # moved sideways (robot -y)
    assert abs(d[0]) < 1e-6 and abs(d[2]) < 1e-6   # no forward/up creep
    robot.disconnect()


def test_target_does_not_run_away_past_reach():
    robot, ctrl = _ctrl()
    ctrl.step(_hand([0, 0, 0]))
    # Push forward + down for a long time: the arm hits its reach limit
    for _ in range(300):
        ctrl.step(_hand([0, -0.13, 0.08]))
    gap = np.linalg.norm(_tip(ctrl) - ctrl.ik_solver.tip_pos())
    assert gap < 0.01, f"target ran {gap * 1000:.0f} mm ahead of the arm"

    # Reversing responds right away (no long dead delay while the target comes back)
    tip0 = ctrl.ik_solver.tip_pos()
    for _ in range(25):
        ctrl.step(_hand([0, 0.13, -0.08]))
    assert np.linalg.norm(ctrl.ik_solver.tip_pos() - tip0) > 0.02
    robot.disconnect()
