"""Drive robot joints via arrow keys in curses terminal (supports --backend sim or real)."""

import argparse
import curses
import time

from so101_teleop.config import CALIBRATION_ID, DEFAULT_PORT
from so101_teleop.backends.sim_robot import SimRobotBackend


def run_curses(stdscr, robot, step=3.0, lead=15.0):
    stdscr.nodelay(True)
    obs = robot.get_observation()
    target = {
        "shoulder_pan": obs.get("shoulder_pan.pos", 0.0),
        "wrist_flex": obs.get("wrist_flex.pos", 0.0),
    }

    while True:
        key = stdscr.getch()
        if key == curses.KEY_LEFT:
            target["shoulder_pan"] += step
        elif key == curses.KEY_RIGHT:
            target["shoulder_pan"] -= step
        elif key == curses.KEY_UP:
            target["wrist_flex"] += step
        elif key == curses.KEY_DOWN:
            target["wrist_flex"] -= step
        elif key == ord("q"):
            break

        obs = robot.get_observation()
        for j in target:
            actual = obs.get(f"{j}.pos", target[j])
            target[j] = max(actual - lead, min(actual + lead, target[j]))

        robot.send_action({f"{j}.pos": t for j, t in target.items()})

        stdscr.erase()
        stdscr.addstr(0, 0, "Arrows: Left/Right = base, Up/Down = wrist, q = quit")
        row = 2
        for j, t in target.items():
            actual = obs.get(f"{j}.pos", 0.0)
            stdscr.addstr(row, 0, f"{j:14s} target {t:7.1f}   actual {actual:7.1f}")
            row += 1
        stdscr.refresh()
        curses.napms(30)


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyboard joint control demo")
    parser.add_argument("--backend", choices=["sim", "real"], default="sim")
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
    try:
        curses.wrapper(lambda scr: run_curses(scr, robot))
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()

