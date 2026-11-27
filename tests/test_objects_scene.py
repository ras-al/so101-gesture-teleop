"""Pick-and-place scene: objects load, can be reset, and can be grasped via teleop."""

import numpy as np

from so101_teleop.backends.base import HandState
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.config import OBJECTS_SCENE_XML, SCALE
from so101_teleop.teleop import TeleopController

OBJECTS = ["red_cube", "green_cube", "blue_cylinder", "yellow_block", "orange_ball"]


def _robot():
    robot = SimRobotBackend(scene_path=OBJECTS_SCENE_XML)
    robot.connect()
    return robot


def test_objects_rest_on_table_and_reset():
    robot = _robot()
    start = {o: robot.data.xpos[robot.model.body(o).id].copy() for o in OBJECTS}

    hold = {k: v for k, v in robot.get_observation().items()}
    for _ in range(50):  # 1 s of physics with the arm holding still
        robot.send_action(hold)
    for o in OBJECTS:
        p = robot.data.xpos[robot.model.body(o).id]
        assert np.linalg.norm(p - start[o]) < 0.005, f"{o} drifted/fell: {p}"

    # Knock one object away, then reset puts it back
    adr = robot.model.joint("red_cube").qposadr[0]
    robot.data.qpos[adr:adr + 3] = [0.0, 0.3, 0.2]
    robot.reset_objects()
    assert np.allclose(robot.data.xpos[robot.model.body("red_cube").id], start["red_cube"], atol=1e-6)
    robot.disconnect()


def _hand_for(robot_delta: np.ndarray) -> np.ndarray:
    """Hand displacement that moves the target by robot_delta (inverse of leap_to_robot)."""
    dx, dy, dz = robot_delta / SCALE
    return np.array([-dy, dz, dx])


def test_teleop_picks_up_cube():
    robot = _robot()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    hand0 = np.array([0.0, 0.2, 0.0])
    start_tip = ctrl.ik_data.mocap_pos[0].copy()
    cube_id = robot.model.body("red_cube").id
    cube0 = robot.data.xpos[cube_id].copy()

    def drive(goal, pinch, steps):
        for _ in range(steps):
            palm = hand0 + _hand_for(np.asarray(goal) - start_tip)
            # pitch -30 with WRIST_GAIN -1 -> 60 + 30 = 90 deg: gripper points straight down
            ctrl.step(HandState(palm=palm, pinch=pinch, pitch=-30.0, roll=0.0))

    ctrl.step(HandState(palm=hand0, pitch=-30.0))
    drive(cube0 + [0, 0, 0.08], 0.0, 120)   # above the cube, jaws open
    drive(cube0 + [0, 0, 0.0], 0.0, 120)    # descend around it
    drive(cube0 + [0, 0, 0.0], 1.0, 80)     # pinch -> close gripper
    drive(cube0 + [0, 0, 0.10], 1.0, 150)   # lift

    lifted = robot.data.xpos[cube_id][2] - cube0[2]
    assert lifted > 0.05, f"cube only lifted {lifted * 1000:.1f} mm"
    robot.disconnect()
