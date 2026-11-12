"""Configuration constants and default parameters for SO-101 teleoperation."""

import os
from pathlib import Path
import numpy as np

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_models_scene = PROJECT_ROOT / "models" / "so101" / "scene.xml"
_legacy_scene = PROJECT_ROOT / "SO-ARM100" / "Simulation" / "SO101" / "scene.xml"
SCENE_XML = str(_models_scene if _models_scene.exists() else _legacy_scene)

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
WRIST_GAIN = -1.0    # -1.0 = wrist bends opposite to leap pitch convention
ROLL_GAIN = 1.0

# Workspace boundaries (meters)
Z_MIN = 0.04         # Table safety floor above base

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
