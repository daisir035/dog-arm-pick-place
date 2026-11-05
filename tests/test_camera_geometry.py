"""Camera math and the stored hand-eye calibration."""
import json
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from arm_only_camera import flange_pose_error, flange_to_camera, flange_transform

CALIBRATION = Path(__file__).resolve().parents[1] / 'server/hand_eye.json'


class CameraGeometryTests(unittest.TestCase):
    def test_transform_is_the_stored_calibration(self):
        values = json.loads(CALIBRATION.read_text())['flange_to_camera']
        transform = flange_to_camera()
        np.testing.assert_allclose(transform[:3, 3], values[:3])
        np.testing.assert_allclose(transform[:3, :3], Rotation.from_quat(values[3:]).as_matrix(), atol=1e-9)
        np.testing.assert_allclose(transform[3], [0, 0, 0, 1])

    def test_flange_pose_matches_the_arm_convention(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            pose = rng.uniform(-1, 1, 6)
            transform = flange_transform(pose)
            np.testing.assert_allclose(transform[:3, 3], pose[:3])
            np.testing.assert_allclose(transform[:3, :3], Rotation.from_euler('xyz', pose[3:]).as_matrix(), atol=1e-12)

    def test_identical_poses_have_no_error(self):
        pose = [.1, .2, .3, .4, .5, .6]
        np.testing.assert_allclose(flange_pose_error(pose, pose), (0, 0), atol=1e-7)


if __name__ == '__main__':
    unittest.main()
