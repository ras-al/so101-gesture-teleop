"""Mirror real robot (with torque disabled) into MuJoCo sim for SIGN/OFFSET calibration."""

import argparse
import time
import numpy as np
import mujoco
import mujoco.viewer

from so101_teleop.config import ARM_JOINTS, CALIBRATION_ID, DEFAULT_PORT, real_to_sim
from so101_teleop.ik import load_so101_model
from so101_teleop.backends.sim_robot import SimRobotBackend


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirror real arm to MuJoCo digital twin")
    parser.add_argument("--backend", choices=["sim", "real"], default="sim")
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--id", dest="calibration_id", default=CALIBRATION_ID)
    args = parser.parse_args()

    if args.backend == "sim":
        robot = SimRobotBackend()
    else:
        from so101_teleop.backends.real_robot import RealRobotBackend
        robot = RealRobotBackend(port=args.port, calibration_id=args.calibration_id)

    model, data = load_so101_model(add_mocap_target=False)
    qadr = {j: model.joint(j).qposadr[0] for j in ARM_JOINTS}

    robot.connect()
    robot.set_torque(False)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                obs = robot.get_observation()
                line = []
                for j in ARM_JOINTS:
                    data.qpos[qadr[j]] = real_to_sim(obs[f"{j}.pos"], j)
                    line.append(f"{j}:{obs[f'{j}.pos']:6.1f}")
                mujoco.mj_forward(model, data)
                print("  ".join(line), end="\r")
                viewer.sync()
                time.sleep(0.03)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()

