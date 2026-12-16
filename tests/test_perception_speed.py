"""Offline capture-ordering tests; no camera or CAN access."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch



class PerceptionSpeedTests(unittest.TestCase):
    def test_model_readiness_precedes_capture_and_depth_mode_skips_it(self):
        import arm_only_perception as perception
        for depth_only in (False, True):
            events = []
            def arm_feedback():
                events.append('arm')
                raise RuntimeError('stop before hardware access')
            with tempfile.TemporaryDirectory() as directory, \
                    patch.dict('sys.modules', pyrealsense2=SimpleNamespace()), \
                    patch('arm_only_sam3_client.RemoteSam3.ready', side_effect=lambda: events.append('model')), \
                    patch.object(perception, 'read_arm', side_effect=arm_feedback):
                with self.assertRaisesRegex(RuntimeError, 'stop before hardware'):
                    perception.capture_object('depth_table' if depth_only else 'cube',
                        Path(directory) / 'capture.npz', table_depth=depth_only)
            self.assertEqual(events, ['arm'] if depth_only else ['model', 'arm'])


if __name__ == '__main__':
    unittest.main()
