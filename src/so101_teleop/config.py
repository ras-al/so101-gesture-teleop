"""Configuration constants and default parameters for SO-101 teleoperation."""

import os
from pathlib import Path

import numpy as np

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_models_scene = PROJECT_ROOT / "models" / "so101" / "scene.xml"
_legacy_scene = PROJECT_ROOT / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"
SCENE_XML = str(_models_scene if _models_scene.exists() else _legacy_scene)
# Same arm on a tabletop with graspable test objects and a drop-off bin
OBJECTS_SCENE_XML = str(PROJECT_ROOT / "models" / "so101" / "scene_objects.xml")

# Joint groups
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IK_JOINTS = ARM_JOINTS[:3]  # ["shoulder_pan", "shoulder_lift", "elbow_flex"]
ALL_JOINTS = ARM_JOINTS + ["gripper"]

# Alignment sign and offset between real robot degrees and MuJoCo simulation
SIGN = {j: 1.0 for j in ARM_JOINTS}
OFFSET = {j: 0.0 for j in ARM_JOINTS}

# Joint angle limits (degrees)
ROLL_LIM = (-164.0, 164.0)
FLEX_LIM = (-95.0, 95.0)

# Gripper range (0-100 or customized calibrated degrees)
GRIP_OPEN = 60.0
GRIP_CLOSED = 0.0

# Teleoperation dynamics
SCALE = 0.85         # Increased for wide, responsive desk workspace coverage
SMOOTH = 0.18        # Exponential smoothing factor (0..1)
MAX_STEP = 3.5       # Max degrees change per update frame sent to real/sim arm
WRIST_GAIN = -1.0    # tool pitch (deg, + = gripper tilts down) per deg of hand pitch
ROLL_GAIN = 1.0

# Tool-tip control: the hand drives the point between the gripper fingers, and hand
# pitch sets the gripper's angle to the floor (0 = horizontal, 90 = straight down).
TOOL_PITCH_NEUTRAL = 60.0          # gripper pitch while the hand is held upright
TOOL_PITCH_LIM = (-20.0, 90.0)

# Rate ("joystick") control: the calibrated hand position is the center. Holding the
# hand there keeps the arm still; moving it away drives the arm in that direction,
# faster the farther you go (speed ~ offset^EXPONENT), ramping up smoothly; returning
# to center stops it. Per hand axis (x = right, y = up, z = toward camera) in the
# webcam's palm units. Depth comes from apparent hand size and is ~3x less sensitive
# than sideways/vertical motion, hence the smaller numbers on z.
RATE_DEADZONE = (0.030, 0.030, 0.015)    # center zone: no motion (~3-4 cm of real hand travel)
RATE_FULLSCALE = (0.10, 0.10, 0.04)      # offset beyond the dead zone for full speed
RATE_MAX_SPEED = 0.10                    # m/s at full offset (PRECISION mode: x0.25)
# Axis snapping: an axis only moves if its push is at least this fraction of the
# strongest axis' push, so "move right" doesn't also creep forward/up from the
# small unintended drift on the other axes. Clear diagonals still work.
RATE_AXIS_SNAP = 0.5
RATE_EXPONENT = 2.0                      # >1: gentle near center, accelerates farther out
RATE_ACCEL = 0.6                         # m/s^2 speed-up limit (smooth start)
RATE_DECEL = 2.5                         # m/s^2 slow-down limit (quick, smooth stop)

# Ready pose the simulated arm starts in (grasp point ~20 cm out, 13 cm up, 60 deg down)
HOME_POSE_DEG = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -54.5,
    "elbow_flex": 38.1,
    "wrist_flex": 76.1,
    "wrist_roll": 0.0,
}

# Workspace boundaries (meters)
Z_MIN = 0.04         # Table safety floor above base (wrist-body IK)
TIP_Z_MIN = 0.012    # Lowest grasp-point height (just above the table)

# Servo tuning defaults (for real robot bringup)
DEFAULT_PORT = os.environ.get("SO101_PORT", "/dev/ttyUSB0")
CALIBRATION_ID = os.environ.get("SO101_CALIBRATION_ID", "my_follower_arm")
P_COEFF_DEFAULT = 32
P_COEFF_HEAVY = 48
MAX_TORQUE_LIMIT = 1000
TORQUE_LIMIT_GRIPPER = 700

# Coordinate transform:
# Hand: x right, y up, z forward toward camera -> Robot: x forward, y left, z up
def leap_to_robot(v: np.ndarray) -> np.ndarray:
    """Transform hand 3D displacement vector to robot coordinate frame."""
    return np.array([v[2], -v[0], v[1]])

def real_to_sim(deg: float, joint_name: str) -> float:
    """Convert real arm degrees to MuJoCo simulation radians."""
    return float(np.radians(SIGN[joint_name] * deg + OFFSET[joint_name]))

def sim_to_real(rad: float, joint_name: str) -> float:
    """Convert MuJoCo simulation radians to real arm degrees."""
    return float((np.degrees(rad) - OFFSET[joint_name]) / SIGN[joint_name])
