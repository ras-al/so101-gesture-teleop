# SO-101 Leap Motion Teleoperation & Digital Twin

A simulation-first implementation of [Jordaine777/so101-leap-teleop](https://github.com/Jordaine777/so101-leap-teleop.git) for the **SO-101 (SO-ARM100)** robotic arm.

This codebase enables full development, tuning, and testing in **MuJoCo simulation today**, while providing drop-in hardware backend abstractions for physical Feetech STS3215 servos (via LeRobot) and physical Leap Motion controllers (via Ultraleap) when ready.

---

## Workspace Structure

```
robotic_arm/
├── models/so101/               # Clean MuJoCo robot model (scene.xml, so101_new_calib.xml, STL assets)
├── src/so101_teleop/           # Modular Python package
│   ├── config.py               # Central limits, transforms, gains, and calibration offsets
│   ├── ik.py                   # 3-DOF wrist-split DLS Jacobian IK & spherical reach clamping
│   ├── teleop.py               # Main teleop state machine (clutch, fist pause, gripper lock)
│   ├── backends/
│   │   ├── base.py             # RobotBackend & HandInputSource interfaces
│   │   ├── sim_robot.py        # MuJoCo simulated robot arm (with physics or kinematic mode)
│   │   ├── real_robot.py       # Physical arm wrapper using LeRobot SOFollower
│   │   ├── mock_hand.py        # Keyboard/scripted hand input source for testing
│   │   └── leap_hand.py        # Physical Leap Motion tracker via Ultraleap SDK
│   └── demos/                  # Sim-capable ports of upstream tools
│       ├── fk_test.py          # Drag joint sliders, see tip XYZ
│       ├── ik_test.py          # Solves 5-DOF IK to red sphere target
│       ├── drag_ik.py          # Arrow keys move mocap target with rate-limited IK
│       ├── goto_ik.py          # Arrow keys move target; Enter glides arm via S-curve
│       ├── visuals.py          # Visualizes FK poses & Jacobian nudge trails per joint
│       ├── wave.py             # Coordinated multi-joint harmonic wave
│       ├── mirror.py           # Digital twin alignment (sign and offset calibration)
│       └── keyboardpan.py      # Terminal curses joint control
├── tests/                      # PyTest automated unit test suite
├── run_tests.sh                # Test runner script (bypasses system ROS plugin conflicts)
├── pyproject.toml              # Build config and CLI console scripts
└── .gitignore                  # Git ignore rules for venv, caches, and build artifacts
```

---

## 1. Quickstart: Running in Simulation (No Hardware Needed)

All dependencies (`mujoco`, `numpy`, `pytest`) are installed inside `.venv`.

### Run Automated Unit Tests
```bash
./run_tests.sh -v
```
Verifies:
- 3-DOF wrist IK convergence (`< 2 mm` error).
- Reach clamping (`R_MIN`, `R_MAX`, table floor `Z_MIN >= 0.05 m`).
- Relative clutch (zero arm jerk when hand enters frame).
- Fist gesture pause/resume state machine.
- Gripper lock and catch-up mechanism.
- `MAX_STEP = 3.0°/frame` velocity rate limiting.

### Launch Vision-Based Teleop with your Webcam
```bash
.venv/bin/so101-teleop --backend sim --hand webcam
```
This opens your webcam (device `/dev/video0`) with MediaPipe 3D hand tracking and the live MuJoCo simulation side-by-side.

#### 5-Second Base Neutral Calibration & Anti-Shiver Control
1. **5.0s Calibration Phase**: On startup, hold your hand resting in front of the camera. The on-screen progress bar fills from 0% to 100%, locking your neutral resting hand $(X_0, Y_0, Z_0)$ and span as the zero reference frame before movement is allowed. Press `'c'` anytime to recalibrate.
2. **Anti-Shiver Deadband (2.5 cm)**: Tremors inside 2.5 cm are filtered to zero displacement, eliminating hovering jitter.
3. **Intentional Force Curve ($u^{1.6}$)**: Movement outside the deadband applies a progressive power resistance curve ("strong force like real 3D"), preventing accidental twitches.
4. **Live Movement Banner**: A real-time HUD displays active direction (e.g. `--> MOVING RIGHT (X+) : 42 mm/s`) and mode badges.

#### 🎮 Decoupled Two-Hand Control (Automatic Multi-Hand Detection)
When both hands are visible to the webcam, the system automatically engages **Decoupled Two-Hand Control**:

| Hand | Role & HUD Wireframe | What It Controls |
| :--- | :--- | :--- |
| **Right Hand** | **Arm Translation ($X, Y, Z$)**<br/>*(Cyan wireframe with `RIGHT: POS (XYZ)` badge)* | • Steers end-effector $(X, Y, Z)$ through 3-DOF IK (`shoulder_pan`, `shoulder_lift`, `elbow_flex`).<br/>• **Fist**: Clutch / pause toggle (re-position hand comfortably). |
| **Left Hand** | **Wrist Orientation & Gripper**<br/>*(Orange wireframe with 2-jaw gripper claw)* | • **Tilt fingers up/down**: Bends `wrist_flex` pitch.<br/>• **Twist hand sideways**: Spins `wrist_roll` roll.<br/>• **Pinch (Thumb + Index)**: Precision proportional gripper pinch.<br/>• **Open Palm / Closed Fist**: Opens / closes the gripper claw. |

*(If only one hand is shown, the system automatically falls back to **1-Hand All-In-One** control where a single hand drives translation, wrist, and gripper simultaneously).*

#### ✋ Gesture Control Scheme & Mode State Machine

| Control Mode | Behavior & Activation |
| :--- | :--- |
| **`CALIBRATING`** | Active for first 5.0s. Robot holds resting home pose. |
| **`STANDBY`** | Holds position safely. Show **Open Palm** or **OK Sign** to activate. |
| **`NORMAL`** | Standard 1:1 sensitivity. Hand displacement drives end-effector XYZ. |
| **`PRECISION`** | Triggered by **Pinch**. Reduces speed to **25%** for fine millimeter positioning. |
| **`E-STOP`** | Software safety interlock (Spacebar/Esc). Holds arm; ordinary gestures cannot override. |

#### 🤖 Gesture-to-Robot Action Commands

| Gesture | Robot Action |
| :--- | :--- |
| **Move hand Right / Left** | Move end effector Right / Left |
| **Move hand Up / Down** | Move end effector Up / Down |
| **Move hand Toward / Away from Camera** | Move end effector Forward / Backward |
| **Tilt wrist Up / Down** | Pitch wrist flex |
| **Twist wrist Left / Right** | Roll wrist |
| **Open Palm** | Open gripper fully |
| **Closed Fist** | Close gripper fully |
| **Pinch (Thumb + Index)** | Precision mode (25% speed) & fine proportional pinch |
| **V-Sign (Peace)** | Save current 3D position & joint angles as Waypoint |
| **OK Sign / Thumbs Up** | Confirm / Activate from Standby / Resume |
| **Thumbs Down** | Pause / enter Standby |
| **Crossed Fingers** | Return to calibrated Home position |
| **Spacebar / ESC** | Independent Emergency Stop (Safety Interlock) |

---

## 2. ROS 2 Humble Integration (Digital Twin -> Hardware Bridge)

Run the ROS 2 gesture controller node:
```bash
.venv/bin/so101-gesture-ros2 --backend sim --hand webcam --rate 50.0
```

### ROS 2 Architecture
The node establishes a complete pipeline:
$$\text{Webcam} \longrightarrow \text{Vision Filter \& Calibration} \longrightarrow \text{MuJoCo Digital Twin IK} \longrightarrow \text{ROS 2 Topics} \longrightarrow \text{Hardware / Controllers}$$

- **Published Topics**:
  - `/so101/joint_trajectory_controller/joint_trajectory` (`trajectory_msgs/JointTrajectory`): For standard ROS 2 controllers & MoveIt 2.
  - `/robot_arm/joint_commands` (`std_msgs/Float64MultiArray`): Direct joint angles for micro-ROS or serial motor drivers.
  - `/robot_arm/teleop_status` (`std_msgs/String`): Broadcasts live JSON telemetry (mode, gesture, coordinates, IK error, actual joint states).
  - `/robot_arm/waypoints` (`std_msgs/String`): Broadcasts saved waypoint list.
- **Subscribed Topics**:
  - `/joint_states` (`sensor_msgs/JointState`): Real-time hardware feedback monitoring with timeout detection (>1.0s triggers safe hold).
  - `/robot_arm/emergency_stop` (`std_msgs/Bool`): External physical safety interlock.

---

## 3. Alternative: Mock Keyboard Hand (Without Camera)
```bash
.venv/bin/so101-teleop --backend sim --hand mock
```

#### Simulated Hand Controls (Focus the MuJoCo Viewer Window)
| Key | Action |
| --- | --- |
| **Arrow Up / Down** | Move hand forward / back (Leap $-Z$ / $+Z \to$ Robot $+X$ / $-X$) |
| **Arrow Left / Right** | Move hand left / right (Leap $-X$ / $+X \to$ Robot $+Y$ / $-Y$) |
| **Page Up / Page Down** | Move hand up / down (Leap $+Y$ / $-Y \to$ Robot $+Z$ / $-Z$) |
| **`I` / `K`** | Tilt wrist pitch up / down ($\pm 5^\circ$) |
| **`J` / `L`** | Roll wrist counter-clockwise / clockwise ($\pm 5^\circ$) |
| **`U` / `O`** | Open / close pinch (gripper) |
| **`G`** | Toggle fist (pause or resume teleoperation) |
| **`H`** | Toggle hand visibility (simulate pulling hand away from sensor) |

---

## 2. Interactive Learning Demos (All Sim-Ready)

| Command | Upstream Origin | What it Demonstrates |
| --- | --- | --- |
| `.venv/bin/so101-fk` | `fk_test.py` | Drag joint sliders in MuJoCo; prints live fingertip XYZ |
| `.venv/bin/so101-ik` | `ik_test.py` | Damped least-squares Jacobian IK error convergence |
| `.venv/bin/so101-drag-ik` | `drag_ik.py` | Arrow keys nudge target; arm follows within `MAX_STEP` |
| `.venv/bin/so101-goto-ik` | `goto_ik.py` | Place target with arrow keys; press **Enter** to glide with S-curve easing |
| `.venv/bin/so101-visuals --mode nudge` | `visuals.py` | Wiggles each joint and draws colored fingertip trails (visualizes the Jacobian) |
| `.venv/bin/so101-visuals --mode fk` | `visuals.py` | Steps through preset joint configurations |
| `.venv/bin/so101-wave` | `wave.py` | Coordinated multi-joint sine-wave motion |
| `.venv/bin/so101-mirror` | `mirror.py` | Syncs robot joint state to MuJoCo digital twin |

---

## 3. Teleoperation Architecture & Tuning

### Decoupled 3-DOF Wrist IK
Unlike naive 5-DOF IK which forces the wrist joints to sacrifice orientation to compensate for positional error, the IK here only solves for `[shoulder_pan, shoulder_lift, elbow_flex]` to position the `wrist` body:
$$\Delta q = J^T (J J^T + \lambda^2 I)^{-1} e$$
The wrist joints (`wrist_flex` and `wrist_roll`) copy hand tilt and roll directly with gains:
- `WRIST_GAIN = -1.0`
- `ROLL_GAIN = 1.0`

### Relative Clutch & Fist Pause
- When a hand appears, teleop does **not** jump to the absolute hand coordinate. It anchors relative to the arm's current position ($A_{\text{hand}}, A_{\text{target}}$).
- **Fist pause (`grab > 0.9`):** Freezes the arm. You can reposition your hand comfortably in the sensor volume, then make a fist again to resume seamlessly.

### Gripper Lock
- If you pull your hand away while grasping an object, the gripper stays clamped.
- When re-entering the frame, the gripper remains locked until your hand's pinch catches up to the gripper's current state (`target_grip <= grip + 2`), preventing accidental drops.

---

## 4. Hardware Bring-Up Guide (When Ready)

### A. SO-101 Follower Arm
1. **Power Supply:** Match the supply to your servos. **7.4V STS3215 (standard, cheapest): use a 5V 4A+ supply** (6-7.4V bench supply also OK). **12V STS3215 (high-torque): use 12V 5A+.** Never put 12V on 7.4V servos - it destroys them. USB alone only powers logic, not the servos. 3D-print files are in `hardware/SO-ARM100/STL/SO101/`.
2. **Wrist Roll Stop Avoidance:** The wrist roll joint has a physical bump. During LeRobot calibration, center the servo halfway between the mechanical stops so the $-180^\circ / +180^\circ$ wrap point falls inside the unreachable bump zone.
3. **Servo Tuning:** Ensure writes occur while torque is disabled:
   - Proportional gain: `P_Coefficient = 32` for all joints, `48` for shoulder lift, elbow flex, and wrist roll.
   - Torque limit: `Torque_Limit = 1000`, `Max_Torque_Limit = 1000` (arm), `700` (gentle grip).
4. **Digital Twin Alignment:**
   ```bash
   .venv/bin/so101-mirror --backend real --port /dev/ttyUSB0
   ```
   Move the arm by hand and verify simulation tracks direction. If a joint moves backwards, change `SIGN[j] = -1.0` in `src/so101_teleop/config.py`.

### B. Ultraleap / Leap Motion Controller
1. Install Ultraleap Gemini / Hyperion tracking service for Linux:
   [Ultraleap Software Guide](https://support.ultraleap.com/hc/en-us/articles/360005517598-What-software-should-I-use-if-I-am-on-a-Mac)
2. Install Python bindings into the environment:
   ```bash
   git clone https://github.com/ultraleap/leapc-python-bindings.git
   .venv/bin/pip install ./leapc-python-bindings
   ```
3. Run with full hardware:
   ```bash
   .venv/bin/so101-teleop --backend real --hand leap --port /dev/ttyUSB0
   ```
