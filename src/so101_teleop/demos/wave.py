"""Multi-joint coordinated wave animation (supports --backend sim or real)."""

import argparse
import math
import time

from so101_teleop.config import ALL_JOINTS, CALIBRATION_ID, DEFAULT_PORT
from so101_teleop.backends.sim_robot import SimRobotBackend


MOTION = {
    "shoulder_pan":  (30.0, 0.5, 0.0),
    "shoulder_lift": (10.0, 0.5, 0.5),
    "elbow_flex":    (20.0, 0.5, 1.0),
    "wrist_flex":    (25.0, 0.5, 1.5),
    "wrist_roll":    (40.0, 0.5, 2.0),
    "gripper":       (15.0, 1.0, 0.0),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-joint wave demo")
    parser.add_argument("--backend", choices=["sim", "real"], default="sim")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--id", dest="calibration_id", default=CALIBRATION_ID)
    args = parser.parse_args()

    if args.backend == "sim":
        robot = SimRobotBackend()
    else:
        from so101_teleop.backends.real_robot import RealRobotBackend
        robot = RealRobotBackend(port=args.port, calibration_id=args.calibration_id)

    robot.connect()
    robot.tune_servos()

    obs = robot.get_observation()
    home = {j: obs.get(f"{j}.pos", 0.0) for j in ALL_JOINTS}

    duration = args.duration
    t0 = time.time()
    try:
        while (t := time.time() - t0) < duration:
            ramp = min(1.0, t / 2.0, (duration - t) / 2.0)
            action = {}
            for j, (amp, speed, phase) in MOTION.items():
                offset = ramp * amp * math.sin(2.0 * math.pi * speed * t - phase)
                action[f"{j}.pos"] = home[j] + offset
            robot.send_action(action)
            time.sleep(0.02)
        robot.send_action({f"{j}.pos": home[j] for j in ALL_JOINTS})
        time.sleep(0.5)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()

