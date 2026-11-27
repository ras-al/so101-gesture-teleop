"""Move target ball with arrow keys, press Enter to glide arm smoothly."""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.config import ARM_JOINTS, CALIBRATION_ID, DEFAULT_PORT, real_to_sim, sim_to_real
from so101_teleop.ik import IKSolver, load_so101_model


def glide(robot, goal, seconds=2.0):
    start = robot.get_observation()
    steps = int(seconds / 0.02)
    for k in range(1, steps + 1):
        s = k / steps
        s = s * s * (3 - 2 * s)  # ease-in, ease-out
        action = {
            f"{j}.pos": start[f"{j}.pos"] + s * (goal[j] - start[f"{j}.pos"])
            for j in ARM_JOINTS
        }
        robot.send_action(action)
        time.sleep(0.02)


def main() -> None:
    parser = argparse.ArgumentParser(description="Goto IK Demo")
    parser.add_argument("--backend", choices=["sim", "real"], default="sim")
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--id", dest="calibration_id", default=CALIBRATION_ID)
    args = parser.parse_args()

    if args.backend == "sim":
        robot = SimRobotBackend()
    else:
        from so101_teleop.backends.real_robot import RealRobotBackend
        robot = RealRobotBackend(port=args.port, calibration_id=args.calibration_id)

    ik_model, ik_data = load_so101_model(add_mocap_target=True)
    solver = IKSolver(ik_model, ik_data, joint_names=ARM_JOINTS, tip_body_name="gripper")
    qadr = [ik_model.joint(j).qposadr[0] for j in ARM_JOINTS]

    robot.connect()
    robot.tune_servos()

    obs = robot.get_observation()
    for j, a in zip(ARM_JOINTS, qadr):
        ik_data.qpos[a] = real_to_sim(obs[f"{j}.pos"], j)
    mujoco.mj_forward(ik_model, ik_data)
    ik_data.mocap_pos[0] = ik_data.xpos[solver.tip_id].copy()

    step_m = 0.01
    nudge = np.zeros(3)
    go = [False]

    def key_callback(key: int) -> None:
        if key == 265:
            nudge[0] += step_m
        elif key == 264:
            nudge[0] -= step_m
        elif key == 263:
            nudge[1] += step_m
        elif key == 262:
            nudge[1] -= step_m
        elif key == 266:
            nudge[2] += step_m
        elif key == 267:
            nudge[2] -= step_m
        elif key == 257:
            go[0] = True  # Enter

    view_model = robot.model if isinstance(robot, SimRobotBackend) else ik_model
    view_data = robot.data if isinstance(robot, SimRobotBackend) else ik_data

    print("Arrow keys: move target; Enter: glide arm to target")
    try:
        with mujoco.viewer.launch_passive(view_model, view_data, key_callback=key_callback) as viewer:
            while viewer.is_running():
                ik_data.mocap_pos[0] += nudge
                nudge[:] = 0
                err = solver.solve(ik_data.mocap_pos[0].copy(), iters=10)
                if isinstance(robot, SimRobotBackend):
                    robot.set_mocap_target(ik_data.mocap_pos[0])
                print(f"IK error: {err * 1000:5.1f} mm   (Enter to go)", end="\r")
                if go[0]:
                    go[0] = False
                    goal = {j: sim_to_real(ik_data.qpos[a], j) for j, a in zip(ARM_JOINTS, qadr)}
                    print(f"\nGliding to target {np.round(ik_data.mocap_pos[0], 3)}...")
                    glide(robot, goal)
                viewer.sync()
                time.sleep(0.03)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()

