"""Lightweight camera transforms; the hand-eye calibration lives in hand_eye.json."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np


def rotation_from_quaternion(quaternion):
    x, y, z, w = np.asarray(quaternion, dtype=float) / np.linalg.norm(quaternion)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotation_from_euler(roll, pitch, yaw):
    """Extrinsic x-y-z, the convention of the arm's flange feedback."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


@lru_cache(maxsize=1)
def flange_to_camera():
    source = Path(__file__).resolve().parent / 'hand_eye.json'
    values = np.asarray(json.loads(source.read_text())['flange_to_camera'], dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError('invalid hand-eye calibration')
    transform = np.eye(4)
    transform[:3, 3] = values[:3]
    transform[:3, :3] = rotation_from_quaternion(values[3:])
    return transform


def flange_transform(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError('six finite flange pose values required')
    transform = np.eye(4)
    transform[:3, 3] = pose[:3]
    transform[:3, :3] = rotation_from_euler(*pose[3:])
    return transform


def flange_pose_error(before, after):
    a, b = flange_transform(before), flange_transform(after)
    relative = a[:3, :3].T @ b[:3, :3]
    angle = np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1))
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3])), float(angle)
