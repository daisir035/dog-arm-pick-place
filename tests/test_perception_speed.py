"""Offline worker lifecycle and timing tests; no camera or CAN access."""
import json
import io
import multiprocessing as mp
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


class PerceptionSpeedTests(unittest.TestCase):
    def test_worker_reuses_model_but_not_masks_and_recovers_after_error(self):
        import arm_only_sam3 as worker
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            socket = directory / 'worker.sock'
            def infer(rgb, name):
                if name == 'missing':
                    raise RuntimeError('no confident target detected')
                return rgb[:, :, 0] > 0, .9
            process = mp.get_context('fork').Process(target=worker.serve,
                args=(socket, infer), kwargs={'idle_timeout':2.})
            process.start()
            try:
                for _ in range(100):
                    if socket.exists():
                        break
                    time.sleep(.01)
                pid = worker.request(socket, {'action':'status'})['pid']
                for index in (0, 1):
                    rgb = np.zeros((20, 20, 3), dtype=np.uint8)
                    rgb[:, index * 10:(index + 1) * 10, 0] = 255
                    capture = directory / f'{index}.npz'
                    np.savez(capture, rgb=rgb)
                    mask, score = worker.segment(capture, 'cube', socket_path=socket)
                    np.testing.assert_array_equal(mask, rgb[:, :, 0] > 0)
                    self.assertEqual(score, .9)
                    self.assertEqual(worker.request(socket, {'action':'status'})['pid'], pid)
                with self.assertRaisesRegex(RuntimeError, 'no confident target'):
                    worker.segment(capture, 'missing', socket_path=socket)
                invalid = directory / 'invalid.npz'
                np.savez(invalid, rgb=np.zeros((20, 20), dtype=np.uint8))
                with self.assertRaisesRegex(RuntimeError, 'HxWx3'):
                    worker.segment(invalid, 'cube', socket_path=socket)
                mask, _ = worker.segment(capture, 'cube', socket_path=socket)
                np.testing.assert_array_equal(mask, rgb[:, :, 0] > 0)
                worker.request(socket, {'action':'stop'})
                process.join(3)
                self.assertEqual(process.exitcode, 0)
                self.assertFalse(socket.exists())
            finally:
                if process.is_alive():
                    process.terminate()
                    process.join()

    def test_simultaneous_clients_start_only_one_worker(self):
        import arm_only_sam3 as worker
        processes = []
        def start(*args, **kwargs):
            process = mp.get_context('spawn').Process(target=worker.serve,
                args=(directory / 'worker.sock', None),
                kwargs={'idle_timeout':2.})
            processes.append(process)
            process.start()
            return SimpleNamespace(poll=lambda: process.exitcode,
                terminate=process.terminate, wait=process.join)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            try:
                with patch.object(worker, 'runtime_dir', return_value=directory), \
                        patch.object(worker.subprocess, 'Popen', side_effect=start), \
                        ThreadPoolExecutor(max_workers=2) as pool:
                    results = list(pool.map(lambda _: worker.ensure_ready(timeout=3.), range(2)))
                self.assertEqual(results[0], results[1])
                self.assertEqual(len(processes), 1)
                worker.request(results[0], {'action':'stop'})
            finally:
                for process in processes:
                    process.join(3)
                    if process.is_alive():
                        process.terminate()
                        process.join()

    def test_wrong_worker_identity_is_rejected(self):
        import arm_only_sam3 as worker
        with tempfile.TemporaryDirectory() as temp:
            endpoint = Path(temp) / 'worker.sock'
            process = mp.get_context('fork').Process(target=worker.serve,
                args=(endpoint, lambda rgb, name: None), kwargs={'idle_timeout':.3})
            process.start()
            try:
                for _ in range(100):
                    if endpoint.exists():
                        break
                    time.sleep(.01)
                with patch.object(worker, 'IDENTITY', dict(protocol=-1)):
                    with self.assertRaisesRegex(RuntimeError, 'another checkout'):
                        worker.request(endpoint, {'action':'stop'})
                self.assertEqual(worker.request(endpoint, {'action':'status'})['pid'], process.pid)
                worker.request(endpoint, {'action':'stop'})
            finally:
                process.join(3)
                if process.is_alive():
                    process.terminate()
                    process.join()

    def test_idle_worker_releases_socket(self):
        import arm_only_sam3 as worker
        with tempfile.TemporaryDirectory() as directory:
            socket = Path(directory) / 'worker.sock'
            process = mp.get_context('fork').Process(target=worker.serve,
                args=(socket, lambda rgb, name: None), kwargs={'idle_timeout':.1})
            process.start()
            process.join(3)
            self.assertEqual(process.exitcode, 0)
            self.assertFalse(socket.exists())

    def test_timing_records_failure_without_hiding_exception(self):
        from arm_only_timing import Timings
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'capture.npz'
            timing = Timings(output)
            with timing.stage('capture'):
                pass
            with self.assertRaisesRegex(ValueError, 'bad frame'):
                with timing.stage('segment'):
                    raise ValueError('bad frame')
            report = json.loads(output.with_name('capture_timing.json').read_text())
            self.assertGreaterEqual(report['stages_s']['capture'], 0)
            self.assertGreaterEqual(report['stages_s']['segment'], 0)
            self.assertEqual(report['last_failed_stage'], 'segment')

    def test_timings_leave_stdout_available_for_planner_json(self):
        from arm_only_timing import Timings
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as output:
            with Timings(Path(directory) / 'grab.json').stage('ik'):
                pass
            self.assertEqual(output.getvalue(), '')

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
