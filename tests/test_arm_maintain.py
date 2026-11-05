"""Console maintenance actions; arm and CAN are faked."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import arm_console
import arm_only_maintain as maintain


class CanResetTests(unittest.TestCase):
    def test_reset_cycles_the_configured_interface_at_the_arm_bitrate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'can1').mkdir()
            (root / 'can1/flags').write_text('0x41\n')
            real = Path
            calls = []

            def fake(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(returncode=0, stderr='')
            with patch.object(maintain, 'Path', lambda p: root if p == '/sys/class/net' else real(p)), \
                    patch.object(maintain.subprocess, 'run', side_effect=fake), patch.object(maintain.time, 'sleep'):
                maintain.can_reset('can1')
        self.assertEqual(calls, [['sudo', '-n', 'ip', 'link', 'set', 'can1', 'down'],
                                 ['sudo', '-n', 'ip', 'link', 'set', 'can1', 'up', 'type', 'can', 'bitrate', '1000000']])

    def test_missing_interface_says_what_to_check(self):
        with self.assertRaisesRegex(RuntimeError, 'USB-CAN'):
            maintain.can_reset('can9')

    def test_failed_ip_command_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'can1').mkdir()
            real = Path
            with patch.object(maintain, 'Path', lambda p: root if p == '/sys/class/net' else real(p)), \
                    patch.object(maintain.subprocess, 'run', return_value=SimpleNamespace(returncode=1, stderr='denied')):
                with self.assertRaisesRegex(RuntimeError, 'denied'):
                    maintain.can_reset('can1')


class HomeTests(unittest.TestCase):
    def test_stages_untwist_a_turned_arm_before_returning(self):
        current = np.deg2rad([-90, 60, -60, 0, 60, 0])
        stages = maintain.home_stages(current)
        self.assertEqual([name for name, _ in stages], ['untwist_j1', 'home'])
        self.assertEqual(stages[0][1][0], 0)
        np.testing.assert_allclose(stages[0][1][1:], current[1:])
        np.testing.assert_allclose(stages[1][1], np.zeros(6))

    def test_small_j1_goes_straight_home_and_zero_does_nothing(self):
        self.assertEqual([n for n, _ in maintain.home_stages(np.deg2rad([5, 30, -30, 0, 0, 0]))], ['home'])
        self.assertEqual(maintain.home_stages(np.zeros(6)), [])

    def test_home_never_touches_the_gripper_and_chains_from_measured_joints(self):
        robot = MagicMock()
        robot.get_joint_angles.return_value = SimpleNamespace(msg=list(np.deg2rad([-90, 60, -60, 0, 60, 0])))
        robot.get_joints_enable_status_list.return_value = [True] * 6
        measured = np.deg2rad([0, 60.2, -60, 0, 60, 0])
        with patch.object(maintain, 'open_arm', return_value=robot), patch.object(maintain, 'record_home'), \
                patch.object(maintain, 'follow_joint_segment', side_effect=[measured, np.zeros(6)]) as move:
            maintain.home()
        np.testing.assert_allclose(move.call_args_list[1].args[1], measured)
        robot.disable.assert_not_called()
        robot.disconnect.assert_called_once()
        self.assertFalse([c for c in robot.mock_calls if 'gripper' in str(c)])

    def test_interrupted_cycle_can_resume_from_zero_but_a_finished_one_is_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / 'latest_grab.json'
            with patch.object(maintain, 'STATE', state):
                maintain.record_home()  # No grasp recorded: nothing to do.
                self.assertFalse(state.exists())
                state.write_text(json.dumps(dict(status='place_observing', plan='x')))
                maintain.record_home()
                self.assertEqual(json.loads(state.read_text())['status'], 'home_holding')
                state.write_text(json.dumps(dict(status='released_home')))
                maintain.record_home()
                self.assertEqual(json.loads(state.read_text())['status'], 'released_home')

    def test_enable_times_out_with_guidance(self):
        robot = MagicMock()
        robot.get_joints_enable_status_list.return_value = [True] * 5 + [False]
        clock = iter(range(100))
        with patch.object(maintain.time, 'monotonic', lambda: next(clock)), patch.object(maintain.time, 'sleep'):
            with self.assertRaisesRegex(TimeoutError, 'emergency stop'):
                maintain.ensure_enabled(robot)


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.console = arm_console.Console('smalldog', directory.name)
        self.console.ensure_link = lambda: None

    def test_commands_reach_the_locked_wrapper(self):
        for action, verb in (('enable', 'enable'), ('can_reset', 'can-reset'), ('home', 'home')):
            command = self.console.command(action, '', 'a' * 32)
            self.assertIn(f'server/run_server.sh {verb}', command[-1])
            self.assertNotIn('--execute', command[-1])

    def test_arm_actions_need_the_operator_check_but_can_reset_does_not(self):
        for action in ('enable', 'home'):
            with self.assertRaisesRegex(ValueError, '现场确认'):
                self.console.start(action)
        with patch.object(self.console, '_run'), patch.object(self.console, 'maintain_history'):
            self.assertEqual(self.console.start('can_reset')['action'], 'can_reset')

    def test_home_is_not_killed_by_the_diagnostic_timeout(self):
        process = MagicMock()
        process.stdout.fileno.return_value = 0
        process.wait.return_value = 0
        process.poll.return_value = 0
        with patch.object(arm_console.subprocess, 'Popen', return_value=process), \
                patch.object(arm_console.os, 'read', return_value=b''), \
                patch.object(arm_console.threading, 'Timer') as timer, patch.object(self.console, 'maintain_history'):
            job = dict(id='b' * 32, action='home', name='', empty_run=False, logs=[], images={}, result={}, state='queued', phase='', error='')
            self.console._run(job)
            timer.assert_not_called()
            self.assertEqual(job['state'], 'completed')

    def test_failure_reports_the_cause_instead_of_the_wrapper_closing_line(self):
        process = MagicMock()
        process.stdout.fileno.return_value = 0
        process.wait.return_value = 1
        process.poll.return_value = 1
        output = [b'RuntimeError: no feasible grasp after 9/9 candidates\nWorkflow stopped at arm_only_grab.py\n', b'']
        with patch.object(arm_console.subprocess, 'Popen', return_value=process), \
                patch.object(arm_console.os, 'read', side_effect=output), \
                patch.object(self.console, 'maintain_history'):
            job = dict(id='c' * 32, action='check', name='', empty_run=False, logs=[], images={}, result={}, state='queued', phase='', error='')
            self.console._run(job)
        self.assertIn('no feasible grasp', job['error'])


if __name__ == '__main__':
    unittest.main()
