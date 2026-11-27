"""Forward Kinematics test in MuJoCo (no hardware required)."""

import time

import mujoco
import mujoco.viewer

from so101_teleop.ik import load_so101_model


def main() -> None:
    model, data = load_so101_model(add_mocap_target=False)

    print("Joints:", [model.joint(i).name for i in range(model.njnt)])
    print("Bodies:", [model.body(i).name for i in range(model.nbody)])

    tip = model.body("gripper").id

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for _ in range(10):
                mujoco.mj_step(model, data)
            print("Tip xyz:", data.xpos[tip].round(3), end="\r")
            viewer.sync()
            time.sleep(0.02)


if __name__ == "__main__":
    main()

