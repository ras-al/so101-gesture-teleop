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

### Launch 2-Hand Vision Teleop with Touchless In-Air HUD
```bash
.venv/bin/so101-teleop --backend sim --hand webcam
```
Opens your webcam with an interactive sci-fi HUD overlaid on the video:

#### Two-Hand Control Layout
| Hand | Role | Action |
| --- | --- | --- |
| **Right Hand** | **3D Spatial Joystick** | Controls the arm's XYZ position and wrist pitch/roll smoothly without palm tremor. |
| **Left Hand** | **Gripper & In-Air Mouse** | Pinch index + thumb to close the gripper, or point with index finger to click screen buttons and drag sliders. |

#### In-Air Virtual Widgets (No Mouse Needed)
- **`[ ENGAGE / PAUSE ]` Button**: Hover or pinch over this button in the top right to freeze/resume robot movement.
- **`[ RESET HOME ]` Button**: Tap in the air to smoothly return the arm to its default home pose.
- **`[ SPEED ]` Slider**: Point and drag the left slider up/down to adjust sensitivity ($0.1\times$ precision to $1.0\times$ fast).
- **`[ GRIP % ]` Slider**: Drag to set exact gripper opening percentage ($0\%$ closed to $100\%$ open).

#### Safety Triggers
- **Left Hand Fist**: Instantly locks/pauses the robot arm (deadman safety switch).
- **Fall Back to 1 Hand**: If only one hand is in view, the system automatically switches to single-hand mode where your right hand handles both position and pinch.

### Alternative: Mock Keyboard Hand (Without Camera)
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
1. **Power Supply:** Use a 12V DC power supply rated for **at least 5A** (or bench supply). USB alone only powers logic, not STS3215 servos.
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
