"""Response-time work: one process, warm camera, one SSH link. No hardware."""
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from scipy.spatial.transform import Rotation

import arm_console
import arm_only_camera as camera
import arm_only_perception as perception
import arm_only_workflow as workflow

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


class RotationTests(unittest.TestCase):
    def test_board_rotations_match_scipy(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            angles = rng.uniform(-3, 3, 3)
            np.testing.assert_allclose(camera.rotation_from_euler(*angles),
                                       Rotation.from_euler('xyz', angles).as_matrix(), atol=1e-12)
            quaternion = rng.normal(size=4)
            np.testing.assert_allclose(camera.rotation_from_quaternion(quaternion),
                                       Rotation.from_quat(quaternion).as_matrix(), atol=1e-12)

    def test_pose_error_matches_scipy(self):
        a, b = [.1, .2, .3, .1, .2, .3], [.1, .2, .31, .12, .2, .28]
        position, angle = camera.flange_pose_error(a, b)
        expected = (Rotation.from_euler('xyz', a[3:]).inv() * Rotation.from_euler('xyz', b[3:])).magnitude()
        self.assertAlmostEqual(angle, expected, places=9)
        self.assertAlmostEqual(position, .01, places=9)

    def test_board_path_does_not_import_scipy(self):
        code = ('import sys; sys.path.insert(0, %r); import arm_only_camera, arm_only_perception, arm_only_workflow, '
                'arm_only_grab; print("scipy" in sys.modules)' % str(HERE))
        pyagx = MagicMock
        result = subprocess.run([sys.executable, '-c', 'import sys, types; sys.modules["pyAgxArm"] = types.SimpleNamespace('
                                 'AgxArmFactory=None, create_agx_arm_config=None); ' + code],
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), 'False')


class ServiceTests(unittest.TestCase):
    def test_services_are_checked_before_motion_and_only_when_configured(self):
        with patch('arm_only_plan_client.ready') as ready, patch.dict('os.environ', clear=True):
            workflow.check_services(segmentation=True)
            ready.assert_not_called()
        remote = MagicMock()
        with patch('arm_only_plan_client.ready') as ready, patch('arm_only_sam3_client.RemoteSam3', remote), \
                patch.dict('os.environ', DOG_PIPER_PLAN_URL='http://127.0.0.1:8604', DOG_PIPER_SAM3_URL='http://127.0.0.1:8603'):
            workflow.check_services(segmentation=False)
            ready.assert_called_once()
            remote.assert_not_called()
            workflow.check_services(segmentation=True)
            remote.return_value.ready.assert_called_once()


class WarmCameraTests(unittest.TestCase):
    def tearDown(self):
        perception.warm_camera = None

    def fake_rs(self):
        frame = MagicMock()
        return SimpleNamespace(align=lambda stream: frame, stream=SimpleNamespace(color=1), frame=frame)

    def capture(self, warm):
        device = MagicMock()
        device.first_depth_sensor.return_value.get_depth_scale.return_value = .001
        color, depth = MagicMock(), MagicMock()
        color.get_data.return_value = np.zeros((4, 4, 3), dtype=np.uint8)
        depth.get_data.return_value = np.zeros((4, 4), dtype=np.uint16)
        color.profile.as_video_stream_profile.return_value.intrinsics = SimpleNamespace(fx=1, fy=1, ppx=1, ppy=1)
        pipeline = MagicMock()
        sync = dict(delta_ms=.1, timestamp_domain='x', rejected_pairs=0)
        perception.warm_camera = None
        if warm:
            perception.warm_camera = SimpleNamespace(take=lambda: (pipeline, device))
        stops = threading.Event()
        pipeline.stop.side_effect = stops.set
        with patch.dict(sys.modules, pyrealsense2=self.fake_rs()), patch.object(perception.time, 'sleep') as sleep, \
                patch.object(perception, 'start_streaming', return_value=(pipeline, device)) as opened, \
                patch.object(perception, 'wait_for_synced_rgbd', return_value=(color, depth, sync)) as wait:
            perception.capture_rgbd()
        self.assertTrue(stops.wait(1))
        return opened, wait, sleep

    def test_warm_camera_is_used_once_after_settling(self):
        opened, wait, sleep = self.capture(True)
        opened.assert_not_called()
        sleep.assert_called_once_with(perception.SETTLE_S)
        self.assertEqual(wait.call_args.kwargs, dict(warmup=4, consecutive=2))
        self.assertIsNone(perception.warm_camera)

    def test_cold_path_keeps_the_full_sync_requirement(self):
        opened, wait, sleep = self.capture(False)
        opened.assert_called_once()
        sleep.assert_not_called()
        self.assertEqual(wait.call_args.kwargs, {})

    def test_failed_warm_up_falls_back_to_a_cold_capture(self):
        warm = perception.WarmCamera.__new__(perception.WarmCamera)
        warm.done, warm.error = threading.Event(), RuntimeError('busy')
        warm.done.set()
        self.assertIsNone(warm.take())


class CameraRecoveryTests(unittest.TestCase):
    def tearDown(self):
        perception.warm_camera = None

    def device(self):
        device = MagicMock()
        device.get_info.return_value = '3.2'
        return device

    def pipeline(self, frame_error=None):
        pipeline = MagicMock()
        pipeline.wait_for_frames.side_effect = frame_error
        return pipeline

    def test_failed_start_releases_the_camera_and_names_the_hardware(self):
        silent = self.pipeline(RuntimeError("Frame didn't arrive"))
        with patch.object(perception, 'open_pipeline', return_value=(silent, self.device())):
            with self.assertRaisesRegex(RuntimeError, 'USB 3 cable'):
                perception.start_streaming()
        silent.stop.assert_called_once()

    def test_failed_warm_up_holds_no_camera_so_the_cold_path_can_open_it(self):
        with patch.object(perception, 'start_streaming', side_effect=RuntimeError('no frames')), patch('builtins.print'):
            warm = perception.WarmCamera()
            self.assertIsNone(warm.take())
        self.assertIsNone(warm.pipeline)

    def test_slow_warm_up_is_not_raced_by_a_second_open(self):
        warm = perception.WarmCamera.__new__(perception.WarmCamera)
        warm.done, warm.error = threading.Event(), None
        with patch.object(perception, 'WARM_WAIT_S', .01), self.assertRaisesRegex(RuntimeError, 'did not finish'):
            warm.take()

    def test_exit_stops_a_camera_that_was_never_used(self):
        warm = perception.WarmCamera.__new__(perception.WarmCamera)
        warm.done, warm.error, warm.pipeline, warm.device = threading.Event(), None, MagicMock(), None
        warm.done.set()
        perception.warm_camera = warm
        perception.release_camera()
        warm.pipeline.stop.assert_called_once()


class ConsoleLinkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.console = arm_console.Console('smalldog', directory.name)
        self.console.control_path = str(Path(directory.name) / 'link')

    def test_master_is_detached_from_job_pipes_and_carries_both_tunnels(self):
        process = MagicMock()
        process.poll.return_value = None
        Path(self.console.control_path).touch()
        with patch.object(arm_console.subprocess, 'Popen', return_value=process) as launch, \
                patch.object(arm_console.Path, 'unlink'):
            self.console.ensure_link()
            self.console.ensure_link()
        launch.assert_called_once()
        command, options = launch.call_args.args[0], launch.call_args.kwargs
        for stream in ('stdin', 'stdout', 'stderr'):
            self.assertEqual(options[stream], subprocess.DEVNULL)
        self.assertIn('-M', command)
        self.assertIn('127.0.0.1:8603:127.0.0.1:8603', command)
        self.assertIn('127.0.0.1:8604:127.0.0.1:8604', command)

    def test_jobs_share_the_link_but_can_fall_back(self):
        command = ' '.join(self.console.command('status', '', 'a' * 32))
        self.assertIn('ControlMaster=no', command)
        self.assertIn(f'ControlPath={self.console.control_path}', command)

    def test_services_start_only_what_is_not_serving(self):
        self.console.ensure_link = lambda: None
        with patch.object(self.console, 'listening', side_effect=lambda port: port == 8603), \
                patch.object(arm_console.subprocess, 'Popen') as launch:
            self.console.start_services()
        launch.assert_called_once()
        self.assertIn('arm_only_plan_server.py', launch.call_args.args[0][1])
        self.assertTrue(launch.call_args.kwargs['start_new_session'])

    def test_service_state_reports_progress_and_failure(self):
        running, dead = MagicMock(), MagicMock()
        running.poll.return_value, dead.poll.return_value = None, 1
        self.console.services = dict(sam3=running, planner=dead)
        log = self.console.runs / 'services'
        log.mkdir()
        (log / 'planner.log').write_text('line\nOSError: port busy\n')
        with patch.object(self.console, 'listening', return_value=False):
            state = self.console.service_state()
        self.assertEqual(state['sam3'], 'starting')
        self.assertEqual((state['planner'], state['planner_error']), ('failed', 'OSError: port busy'))



if __name__ == '__main__':
    unittest.main()
