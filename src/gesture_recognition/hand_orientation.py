"""Hand 3D orientation estimation (pitch, roll, yaw, and palm normal vector)."""

import numpy as np

from gesture_recognition.gesture_definitions import Handedness, HandOrientationData


def calculate_hand_orientation(landmarks: np.ndarray, handedness: Handedness) -> HandOrientationData:
    wrist = landmarks[0]
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    middle_tip = landmarks[12]
    pinky_mcp = landmarks[17]

    # Roll angle in image 2D plane (upright is 0 deg)
    dx = middle_mcp[0] - wrist[0]
    dy = -(middle_mcp[1] - wrist[1])
    roll_deg = float(np.degrees(np.arctan2(dx, dy)))

    # Pitch angle (finger flexion/pointing toward/away from camera)
    finger_vec = middle_tip - middle_mcp
    d_plane = float(np.linalg.norm(finger_vec[:2]))
    pitch_deg = float(np.degrees(np.arctan2(finger_vec[2], max(1e-4, d_plane))) * 1.5)
    pitch_deg = float(np.clip(pitch_deg, -90.0, 90.0))

    # Yaw angle (wrist rotation left/right in depth)
    knuckle_vec = pinky_mcp - index_mcp
    d_knuckle_xy = float(np.linalg.norm(knuckle_vec[:2]))
    dz_knuckle = knuckle_vec[2]
    yaw_deg = float(np.degrees(np.arctan2(dz_knuckle, max(1e-4, d_knuckle_xy))))
    yaw_deg = float(np.clip(yaw_deg, -90.0, 90.0))

    # 3D Palm normal vector via cross product
    v_long = middle_mcp - wrist
    v_trans = pinky_mcp - index_mcp
    if handedness == Handedness.LEFT:
        normal = np.cross(v_trans, v_long)
    else:
        normal = np.cross(v_long, v_trans)

    norm_len = float(np.linalg.norm(normal))
    if norm_len > 1e-6:
        normal = normal / norm_len
    else:
        normal = np.array([0.0, 0.0, 1.0])

    facing_camera = bool(normal[2] < 0.05)

    return HandOrientationData(
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        yaw_deg=yaw_deg,
        palm_normal=normal,
        facing_camera=facing_camera,
    )


class HandOrientationEstimator:
    @staticmethod
    def estimate(landmarks: np.ndarray, handedness: Handedness) -> HandOrientationData:
        return calculate_hand_orientation(landmarks, handedness)

