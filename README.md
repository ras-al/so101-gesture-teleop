# SO-101 Gesture Teleoperation

[![CI](https://github.com/ras-al/so101-gesture-teleop/actions/workflows/ci.yml/badge.svg)](https://github.com/ras-al/so101-gesture-teleop/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11-blue)
![MuJoCo](https://img.shields.io/badge/sim-MuJoCo%203-orange)
![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Control a 6-DOF robot arm with your bare hand and an ordinary webcam.**
MediaPipe tracks your hand. A joystick-style controller turns hand motion into gripper
motion. A custom inverse-kinematics solver drives the [SO-101](https://github.com/TheRobotStudio/SO-ARM100)
arm, and a MuJoCo physics simulation lets you pick up and place objects before touching real hardware.

<p align="center">
  <img src="docs/demo.gif" alt="SO-101 arm picking a cube and a cylinder into a bin in MuJoCo" width="480"><br>
  <em>The teleop controller picking two objects into a bin in the MuJoCo pick-and-place scene
  (scripted hand input, rendered by <a href="scripts/render_demo.py">scripts/render_demo.py</a>).</em>
</p>

---

## Highlights

- **Webcam hand tracking, no special hardware.** MediaPipe Hand Landmarker with a tuned
  1-Euro filter and a small backlash filter. Depth comes from apparent palm size, and
  gestures are debounced and fist detection has hysteresis so modes don't flicker.
- **Joystick-style control.** The calibrated hand position is the center. Move your hand
  away and the gripper moves that way, faster the farther you go, with acceleration-limited
  starts and stops. Return to center and it stops. A dead zone, axis snapping, and a
  "return to center before moving" safety interlock keep it controllable.
- **Gripper-tip IK with a held tool angle.** A damped-least-squares solver puts the point
  between the gripper fingers on target as the **primary task** and keeps the gripper's angle
  to the table in the **null space** as a secondary task. It handles joint limits by locking
  joints that hit a limit, backs off infeasible angles, and restarts from known-good postures
  under a 12 ms time budget.
- **Graspable physics.** The stock MJCF collides with convex hulls of whole STL parts, which
  fill the gap between the jaws. At load time, the two jaw hulls are replaced with box finger
  pads, so objects can actually be grasped (verified by an automated pick-and-lift test).
- **Pick-and-place test scene.** Cubes, a cylinder, a block, a ball, a drop-off bin, and a
  target pad, with one-key reset.
- **Same controller everywhere.** The MuJoCo simulation, a real SO-101 arm (via LeRobot),
  and a **ROS 2 Humble node** that publishes `JointTrajectory` / joint commands all share
  one `RobotBackend` interface.
- **Tested.** 70+ pytest tests cover the controller state machine, filters, IK regressions,
  the joystick dynamics, and an end-to-end physics grasp. Ruff lint and CI run on GitHub Actions.

## How it works

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe<br/>Hand Landmarker]
    B --> C[Hand features<br/>center · depth · pitch/roll · pinch · fist]
    C --> D[Filtering<br/>1-Euro · backlash · debounce]
    D --> E[TeleopController<br/>joystick / position · clutch · gripper lock · e-stop]
    E --> F[ToolIKSolver<br/>tip position + tool pitch]
    F --> G{RobotBackend}
    G --> H[MuJoCo sim]
    G --> I[Real SO-101<br/>LeRobot]
    E --> J[ROS 2 node<br/>JointTrajectory]
```

| Stage | File |
| --- | --- |
| Hand tracking, filtering, calibration, on-screen display | [`backends/webcam_hand.py`](src/so101_teleop/backends/webcam_hand.py) |
| Gesture classification | [`src/gesture_recognition/`](src/gesture_recognition) |
| Control modes, clutch, safety, joystick dynamics | [`teleop.py`](src/so101_teleop/teleop.py) |
| IK solvers, workspace limits, grasp geometry | [`ik.py`](src/so101_teleop/ik.py) |
| Simulation / hardware backends | [`backends/sim_robot.py`](src/so101_teleop/backends/sim_robot.py), [`backends/real_robot.py`](src/so101_teleop/backends/real_robot.py) |
| ROS 2 bridge | [`ros2/gesture_controller_node.py`](src/so101_teleop/ros2/gesture_controller_node.py) |
| Tunable parameters | [`config.py`](src/so101_teleop/config.py) |

## Quickstart

Requires Python 3.10+ on Linux (tested on Ubuntu 22.04) and, for webcam control, any USB/laptop camera.

```bash
git clone https://github.com/ras-al/so101-gesture-teleop.git
cd so101-gesture-teleop
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

so101-teleop                 # webcam + MuJoCo pick-and-place scene
so101-teleop --hand mock     # no camera: drive the hand with the keyboard
pytest                       # run the test suite
```

### Webcam controls

1. **Calibrate:** hold your hand still in front of the camera for 5 s. That spot becomes the center.
2. **Start:** show an open palm.
3. **Drive:** move your hand off center. A box and an arrow in the camera window show the center and your push.

| Hand action | Robot action |
| --- | --- |
| Move hand left / right / up / down | Gripper moves that way (farther = faster) |
| Move hand toward / away from the camera | Gripper moves forward / back |
| Hand back in the center box | Arm stops |
| Tilt fingers toward / away from the camera | Gripper points down / up (upright hand = 60° down) |
| Twist hand | Wrist roll |
| Pinch thumb + index | Close gripper (proportional) |
| Fist | Clutch: arm holds while closed |
| Thumbs down / thumbs up or OK | Pause / resume |
| V-sign | Save a waypoint |
| Crossed fingers | Return to the start pose |

With **two hands** visible, the right hand drives position and the left hand controls wrist
and gripper. Keys in the webcam window: **P** precision mode (25% speed), **R** reset
objects, **C** recalibrate, **Space** emergency stop, **Q** quit.

Prefer the arm to copy your hand displacement directly? Use `--control position`.

### Keyboard (mock hand)

Focus the MuJoCo window. **Arrows / PageUp / PageDown** move the hand, **I/K** tilt the
gripper, **J/L** roll, **U/O** open/close the gripper, **G** fist (clutch), **H** hide the hand,
**R** reset objects.

### Useful options

```bash
so101-teleop --scene empty                 # bare arm, no objects
so101-teleop --record session.csv          # log hand + arm data every 20 ms for tuning
so101-teleop --backend real --port /dev/ttyUSB0   # physical arm (see Hardware)
python scripts/render_demo.py              # re-render docs/demo.gif
```

## ROS 2 integration

```bash
source /opt/ros/humble/setup.bash
so101-gesture-ros2 --backend sim --hand webcam --rate 50
```

| Topic | Type | Direction |
| --- | --- | --- |
| `/so101/joint_trajectory_controller/joint_trajectory` | `trajectory_msgs/JointTrajectory` | publish |
| `/robot_arm/joint_commands` | `std_msgs/Float64MultiArray` | publish |
| `/robot_arm/teleop_status` | `std_msgs/String` (JSON telemetry) | publish |
| `/robot_arm/waypoints` | `std_msgs/String` | publish |
| `/joint_states` | `sensor_msgs/JointState` (1 s timeout → safe hold) | subscribe |
| `/robot_arm/emergency_stop` | `std_msgs/Bool` | subscribe |

The ROS 2 tests run automatically when `rclpy` is available and are skipped otherwise.

## Learning demos

| Command | What it shows |
| --- | --- |
| `so101-fk` | Joint sliders; live fingertip XYZ |
| `so101-ik` | Damped least-squares IK convergence |
| `so101-drag-ik` / `so101-goto-ik` | Keyboard-driven IK target, rate-limited / S-curve motion |
| `so101-visuals --mode nudge` | Per-joint fingertip trails (visualizes the Jacobian) |
| `so101-wave` | Coordinated multi-joint motion |
| `so101-mirror` | Mirror a real arm into the digital twin |

## Project layout

```
├── src/
│   ├── so101_teleop/        # teleop controller, IK, backends, ROS 2 node, demos
│   └── gesture_recognition/ # static/dynamic gesture classifier, landmark processing
├── models/
│   ├── so101/               # SO-101 MJCF + meshes, scene_objects.xml (pick-and-place)
│   └── hand_landmarker.task # MediaPipe hand model
├── tests/                   # pytest suite (controller, filters, IK, physics grasp, ROS 2)
├── scripts/render_demo.py   # offscreen renderer for the README GIF
└── docs/                    # demo media
```

## Hardware

The code drives a physical SO-101 follower arm (Feetech STS3215 servos) through
[LeRobot](https://github.com/huggingface/lerobot): `pip install -e ".[hardware]"`.

- **Power:** 7.4 V STS3215 servos need a 5 V 4 A+ supply, and 12 V servos need 12 V 5 A+. Never put 12 V on 7.4 V servos.
- **Calibration:** center the wrist-roll servo between its mechanical stops during LeRobot calibration.
- **Twin alignment:** run `so101-mirror --backend real --port /dev/ttyUSB0` and move the arm
  by hand. If a joint moves the wrong way, flip its `SIGN` in `config.py`.
- A Leap Motion controller is also supported (`--hand leap`, needs Ultraleap's `leapc-python-bindings`).

## Roadmap

- [ ] Bring-up and tuning on the physical SO-101
- [ ] Wrist-camera view and object-relative grasp assistance
- [ ] Record demonstrations in LeRobot dataset format for imitation learning

## Credits

- **Robot model:** SO-101 MJCF and meshes from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0).
- **Hand tracking model:** [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) (Apache-2.0).
- **Starting point:** the project began as a simulation-first port of
  [Jordaine777/so101-leap-teleop](https://github.com/Jordaine777/so101-leap-teleop) (Leap Motion
  teleop with a MuJoCo twin). The learning demos in `src/so101_teleop/demos/` are adapted from
  its scripts. The webcam pipeline, joystick control, tool-tip IK, grasp geometry, pick-and-place
  scene, gesture recognition, ROS 2 node, and test suite were built in this repository.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.

## License

MIT for this repository's own code (see [LICENSE](LICENSE)). Third-party files keep their
own licenses (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
