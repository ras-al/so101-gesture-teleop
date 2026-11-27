"""Render the README demo: the teleop controller picks two objects into the bin.

Drives the real TeleopController (gripper-tip IK, tool pitch, gripper lock) with a
scripted hand trajectory in the pick-and-place scene and renders it offscreen.

    python scripts/render_demo.py                 # -> docs/demo.gif + docs/scene.png
    python scripts/render_demo.py --out my.gif --fps 20
"""

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from so101_teleop.backends.base import HandState
from so101_teleop.backends.sim_robot import SimRobotBackend
from so101_teleop.config import OBJECTS_SCENE_XML, SCALE
from so101_teleop.teleop import TeleopController

ROOT = Path(__file__).resolve().parent.parent
BIN_DROP = np.array([0.08, -0.22, 0.10])


def hand_offset(robot_delta: np.ndarray) -> np.ndarray:
    """Hand displacement that moves the gripper target by robot_delta (position mode)."""
    dx, dy, dz = robot_delta / SCALE
    return np.array([-dy, dz, dx])


def smoothstep(a: np.ndarray, b: np.ndarray, n: int):
    for i in range(1, n + 1):
        t = i / n
        yield a + (b - a) * (t * t * (3 - 2 * t))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    ap.add_argument("--still", default=str(ROOT / "docs" / "scene.png"))
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()

    from PIL import Image  # dev-only dependency

    robot = SimRobotBackend(scene_path=OBJECTS_SCENE_XML)
    robot.connect()
    ctrl = TeleopController(robot)
    ctrl.initialize()

    renderer = mujoco.Renderer(robot.model, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.17, -0.04, 0.05]
    cam.distance, cam.azimuth, cam.elevation = 0.72, 205.0, -32.0

    hand0 = np.array([0.0, 0.2, 0.0])
    start_tip = ctrl.ik_data.mocap_pos[0].copy()
    state = {"tip": start_tip.copy(), "pinch": 0.0, "tick": 0}
    frames = []
    every = max(1, round(50 / args.fps))

    def tick(caption: str) -> None:
        palm = hand0 + hand_offset(state["tip"] - start_tip)
        # pitch -30 with WRIST_GAIN -1 -> gripper points straight down (60 + 30 deg)
        ctrl.step(HandState(palm=palm, pinch=state["pinch"], pitch=-30.0, roll=0.0))
        state["tick"] += 1
        if state["tick"] % every == 0:
            renderer.update_scene(robot.data, cam)
            img = np.ascontiguousarray(renderer.render())
            cv2.rectangle(img, (0, 0), (args.width, 30), (20, 20, 20), -1)
            cv2.putText(img, caption, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(Image.fromarray(img))

    def move(goal, n: int, caption: str) -> None:
        for p in smoothstep(state["tip"].copy(), np.asarray(goal, float), n):
            state["tip"] = p
            tick(caption)

    def grip(pinch: float, n: int, caption: str) -> None:
        for p in np.linspace(state["pinch"], pinch, n):
            state["pinch"] = float(p)
            tick(caption)

    def hold(n: int, caption: str) -> None:
        for _ in range(n):
            tick(caption)

    ctrl.step(HandState(palm=hand0, pitch=-30.0))
    hold(25, "Hand tracking -> gripper-tip IK (MuJoCo)")
    for name, label in (("red_cube", "red cube"), ("blue_cylinder", "blue cylinder")):
        obj = robot.data.xpos[robot.model.body(name).id].copy()
        move(obj + [0, 0, 0.08], 70, f"Move above the {label}")
        hold(20, f"Move above the {label}")
        move(obj + [0, 0, 0.0], 45, "Lower around it")
        hold(35, "Lower around it")
        grip(1.0, 25, "Pinch -> close gripper")
        hold(20, "Pinch -> close gripper")
        move(obj + [0, 0, 0.11], 45, "Lift")
        move(BIN_DROP, 80, "Carry to the bin")
        hold(25, "Carry to the bin")
        grip(0.0, 20, "Release")
        hold(15, "Release")
        move(BIN_DROP + [0.0, 0.0, 0.04], 25, "Release")
    move(start_tip, 70, "Back to ready pose")
    hold(45, "Back to ready pose")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # One shared 64-colour palette keeps the GIF small and flicker-free
    ref = frames[len(frames) // 2].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    pal = [f.quantize(palette=ref, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 / args.fps),
                loop=0, optimize=True)
    for name in ("red_cube", "blue_cylinder"):
        p = robot.data.xpos[robot.model.body(name).id]
        print(f"  {name} final position {np.round(p, 3)}")
    print(f"wrote {out} ({len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB)")

    # Still image of the scene at the start pose
    robot2 = SimRobotBackend(scene_path=OBJECTS_SCENE_XML)
    robot2.connect()
    r2 = mujoco.Renderer(robot2.model, 480, 640)
    r2.update_scene(robot2.data, cam)
    Image.fromarray(r2.render()).save(args.still)
    print(f"wrote {args.still}")


if __name__ == "__main__":
    main()
