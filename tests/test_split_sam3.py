"""Split SAM3 transport tests: lossless RGB, correlated masks, no hardware."""
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


class SplitSam3Tests(unittest.TestCase):
    def setUp(self):
        import arm_only_sam3_client as remote
        self.remote = remote
        self.images = []
        def infer(rgb, name):
            self.images.append(rgb.copy())
            if name == 'missing':
                raise RuntimeError('no confident target detected')
            if name == 'slow':
                time.sleep(.15)
            return rgb[:, :, 0] > 0, .9
        import arm_only_sam3_service as service
        self.server = service.make_server(0, lambda: None, infer)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = remote.RemoteSam3(f'http://127.0.0.1:{self.server.server_port}')

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def test_lossless_new_rgb_each_request_and_no_target_error(self):
        self.client.ready()
        for column in (3, 17):
            rgb = np.zeros((24, 32, 3), dtype=np.uint8)
            rgb[:, column:column + 8, 0] = 255
            mask, score = self.client.segment(rgb, 'red cube')
            np.testing.assert_array_equal(mask, rgb[:, :, 0] > 0)
            np.testing.assert_array_equal(self.images[-1], rgb)
            self.assertEqual(score, .9)
        with self.assertRaisesRegex(RuntimeError, 'no confident target'):
            self.client.segment(rgb, 'missing')
        np.testing.assert_array_equal(self.client.segment(rgb, 'red cube')[0], rgb[:, :, 0] > 0)

    def test_wrong_frame_target_shape_or_mask_are_rejected(self):
        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        for field, value in [('frame_id', 'old-frame'), ('name', 'other'), ('shape', [1, 1]),
                             ('mask', 'not base64'), ('score', float('nan'))]:
            def response(path, body=b'', headers=None, timeout=None):
                import base64
                result = dict(protocol=1, frame_id=headers['X-Frame-ID'], name='cube',
                    shape=[24, 32], mask=base64.b64encode(np.packbits(np.ones((24, 32), bool))).decode(), score=.9)
                result[field] = value
                return result
            with patch.object(self.client, '_request', side_effect=response):
                with self.assertRaises((RuntimeError, ValueError)):
                    self.client.segment(rgb, 'cube')

    def test_network_timeout_does_not_return_a_previous_mask(self):
        rgb = np.ones((24, 32, 3), dtype=np.uint8)
        self.client.segment(rgb, 'cube')
        self.client.timeout = .03
        with self.assertRaisesRegex(RuntimeError, 'SAM3 request failed'):
            self.client.segment(rgb, 'slow')

    def test_invalid_png_and_oversized_payload_are_rejected_before_inference(self):
        for body in (b'not an image', b'x' * (self.remote.MAX_IMAGE_BYTES + 1)):
            with self.assertRaises(RuntimeError):
                self.client._request('/segment', body, {'X-Frame-ID':'a' * 32, 'X-Target':'cube'})
        self.assertEqual(len(self.images), 0)

    def test_remote_capture_readiness_happens_before_arm_and_never_starts_local_model(self):
        import arm_only_perception as perception
        from types import SimpleNamespace
        events = []
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict('os.environ', DOG_PIPER_SAM3_URL=self.client.url), \
                patch.dict('sys.modules', pyrealsense2=SimpleNamespace()), \
                patch.object(self.remote.RemoteSam3, 'ready', side_effect=lambda: events.append('ready')), \
                patch.object(perception, 'read_arm', side_effect=RuntimeError('stop before CAN')):
            with self.assertRaisesRegex(RuntimeError, 'stop before CAN'):
                perception.capture_object('cube', Path(directory) / 'observation.npz')
        self.assertEqual(events, ['ready'])

    def test_camera_diagnostic_saves_no_executable_arm_geometry(self):
        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        rgb[:, :12, 0] = 255
        scene = dict(rgb=rgb, depth_m=np.full((24, 32), .5),
            intrinsics=np.array([100., 100., 16., 12.]), captured_at=time.time())
        sync = dict(delta_ms=.1, timestamp_domain='hardware_clock')
        with tempfile.TemporaryDirectory() as directory, \
                patch('arm_only_perception.capture_rgbd', return_value=(scene, sync)), \
                patch('arm_only_perception.read_arm', side_effect=AssertionError('CAN must not be opened')):
            output = Path(directory) / 'camera.npz'
            report = self.remote.camera_diagnostic(self.client, 'red cube', output)
            self.assertFalse(report['can_connected'])
            self.assertFalse(report['motion_ready'])
            with np.load(output, allow_pickle=False) as saved:
                self.assertFalse(bool(saved['motion_ready']))
                self.assertNotIn('T_camera', saved.files)
                self.assertNotIn('joints_rad', saved.files)
                np.testing.assert_array_equal(saved['mask'], rgb[:, :, 0] > 0)

    def test_failed_camera_segmentation_preserves_raw_observation(self):
        scene = dict(rgb=np.ones((24, 32, 3), dtype=np.uint8),
            depth_m=np.full((24, 32), .5), intrinsics=np.array([100., 100., 16., 12.]), captured_at=time.time())
        sync = dict(delta_ms=.1, timestamp_domain='hardware_clock')
        with tempfile.TemporaryDirectory() as directory, \
                patch('arm_only_perception.capture_rgbd', return_value=(scene, sync)):
            output = Path(directory) / 'camera.npz'
            with self.assertRaisesRegex(RuntimeError, 'no confident target'):
                self.remote.camera_diagnostic(self.client, 'missing', output)
            self.assertTrue(output.with_name('camera_raw.npz').is_file())
            self.assertTrue(output.with_suffix('.png').is_file())
            self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
