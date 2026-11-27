"""Visualizes Forward Kinematics and Jacobian nudge trails."""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.config import ARM_JOINTS, CALIBRATION_ID, DEFAULT_PORT
from so101_teleop.ik import load_so101_model

TIP_OFFSET = np.array([0.0, 0.0, -0.10])  # in gripper frame

COLORS = {
    "shoulder_pan":  [1.0, 0.2, 0.2, 1],   # red
    "shoulder_lift": [1.0, 0.6, 0.1, 1],   # orange
    "elbow_flex":    [0.2, 0.8, 0.2, 1],   # green
    "wrist_flex":    [0.2, 0.5, 1.0, 1],   # blue
    "wrist_roll":    [0.8, 0.3, 1.0, 1],   # purple
}

POSES = [
    {"shoulder_pan": 0,   "shoulder_lift": 0,   "elbow_flex": 0,   "wrist_flex": 0},
    {"shoulder_pan": 30,  "shoulder_lift": -15, "elbow_flex": 20,  "wrist_flex": 10},
    {"shoulder_pan": -30, "shoulder_lift": 10,  "elbow_flex": -20, "wrist_flex": -15},
    {"shoulder_pan": 0,   "shoulder_lift": -25, "elbow_flex": 35,  "wrist_flex": 20},
]

AMP = {
    "shoulder_pan": 20,
    "shoulder_lift": 12,
    "elbow_flex": 15,
    "wrist_flex": 20,
    "wrist_roll": 40,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="FK & Jacobian Nudge Visualizer")
    parser.add_argument("--mode", choices=["fk", "nudge"], default="nudge")
    parser.add_argument("--backend", choices=["sim", "real"], default="sim")
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--id", dest="calibration_id", default=CALIBRATION_ID)
    args = parser.parse_args()

    if args.backend == "sim":
        robot = SimRobotBackend(kinematic_mode=True)
    else:
        from so101_teleop.backends.real_robot import RealRobotBackend
        robot = RealRobotBackend(port=args.port, calibration_id=args.calibration_id)

    model, data = load_so101_model(add_mocap_target=False)
    qadr = {j: model.joint(j).qposadr[0] for j in ARM_JOINTS}
    tip = model.body("gripper").id

    def tip_point():
        R = data.xmat[tip].reshape(3, 3)
        return data.xpos[tip] + R @ TIP_OFFSET

    robot.connect()
    robot.tune_servos()

    trail = []

    def sync(viewer, color=None):
        obs = robot.get_observation()
        for j in ARM_JOINTS:
            data.qpos[qadr[j]] = np.radians(obs[f"{j}.pos"])
        mujoco.mj_forward(model, data)
        p_tip = tip_point()
        scn = viewer.user_scn
        if color is not None:
            trail.append((p_tip.copy(), color))
        pts = trail[-(scn.maxgeom - 1):]
        for i, (p, c) in enumerate(pts):
            mujoco.mjv_initGeom(
                scn.geoms[i],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.004, 0, 0]),
                p,
                np.eye(3).flatten(),
                np.array(c, dtype=np.float32),
            )
        mujoco.mjv_initGeom(
            scn.geoms[len(pts)],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.008, 0, 0]),
            p_tip,
            np.eye(3).flatten(),
            np.array([1, 1, 0, 1], dtype=np.float32),
        )
        scn.ngeom = len(pts) + 1
        viewer.sync()
        return obs

    def glide(viewer, goal, seconds=2.0, color=None):
        start = robot.get_observation()
        steps = int(seconds / 0.02)
        for k in range(1, steps + 1):
            s = k / steps
            s = s * s * (3 - 2 * s)
            action = {}
            for j in ARM_JOINTS:
                a = start[f"{j}.pos"]
                b = goal.get(j, a)
                action[f"{j}.pos"] = a + s * (b - a)
            robot.send_action(action)
            sync(viewer, color)
            time.sleep(0.02)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            obs = sync(viewer)
            home = {j: obs[f"{j}.pos"] for j in ARM_JOINTS}
            time.sleep(1.0)

            if args.mode == "fk":
                for pose in POSES:
                    print("\nAngles in:", pose)
                    glide(viewer, pose, seconds=2.5, color=[1, 1, 1, 1])
                    time.sleep(1.0)
                    print("Hand ends up at (cm):", np.round(data.xpos[tip] * 100, 1))

            elif args.mode == "nudge":
                for j in ARM_JOINTS:
                    print(f"Nudging joint {j} (Jacobian column visualizer)...")
                    for _ in range(2):
                        glide(viewer, {j: home[j] + AMP[j]}, 0.8, COLORS[j])
                        glide(viewer, {j: home[j] - AMP[j]}, 1.2, COLORS[j])
                    glide(viewer, home, 0.8, COLORS[j])
                    time.sleep(0.5)

            glide(viewer, home, 2.0)
            print("\nAnimation finished. Viewer remains open.")
            while viewer.is_running():
                sync(viewer)
                time.sleep(0.03)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()

