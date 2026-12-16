"""Independent observation route, planning and no-motion confirmation guards."""
import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import arm_console
import arm_only_switch as switch
import arm_only_switch_contract as contract
import arm_only_plan_switch as planner


class ObservationTests(unittest.TestCase):
    def test_observation_raises_the_elbow_and_camera_with_less_upward_tilt(self):
        from arm_model import load_model, DEFAULT_URDF, DEFAULT_POSES, PROFILES
        from arm_only_camera import flange_to_camera

        model, _, _ = load_model(DEFAULT_URDF, DEFAULT_POSES)
        # First field-tested pose: the far-wall rocker was clipped by the bottom border.
        previous = [90.05355, 54.50079, -69.26887, 4.02534, -53.03644, -11.35498]
        poses = []
        for degrees in (previous, contract.observation_profile()['joint_degrees']):
            model.update_cfg(dict(zip(PROFILES['joint_names'], np.deg2rad(degrees))))
            flange = model.get_transform('piper_flange_link', 'piper_base_link')
            camera = flange @ flange_to_camera()
            elbow = model.get_transform('piper_link3', 'piper_base_link')[:3, 3]
            poses.append((flange.copy(), camera.copy(), elbow.copy()))
        old_flange, old_camera, old_elbow = poses[0]
        flange, camera, elbow = poses[1]
        self.assertGreater(elbow[2] - old_elbow[2], .02)
        self.assertGreater(camera[2, 3] - old_camera[2, 3], .10)
        self.assertLess(np.rad2deg(np.arcsin(flange[2, 2])), np.rad2deg(np.arcsin(old_flange[2, 2])) - 15.)
        self.assertTrue(25. <= np.rad2deg(np.arcsin(camera[2, 2])) <= 35.)
        # Recorded aiming references with a 10 cm panel envelope, not press coordinates.
        points = np.array([np.array(center) + [dx, 0., dz]
            for center in ([.03, .317, .913], [.087, .466, .913])
            for dx in (-.05, .05) for dz in (-.05, .05)])
        optical = (points - camera[:3, 3]) @ camera[:3, :3]
        pixels = optical[:, :2] / optical[:, 2, None] * [604.16, 604.09] + [325.93, 247.63]
        self.assertTrue(np.all(optical[:, 2] > .16))
        self.assertTrue(np.all(pixels >= [30., 30.]) and np.all(pixels <= [610., 450.]))

    def test_new_connection_waits_for_all_enable_feedback_without_enabling(self):
        robot, effector = MagicMock(), MagicMock()
        robot.init_effector.return_value = effector
        robot.get_joint_angles.return_value = SimpleNamespace(msg=[0.] * 6, timestamp=time.time())
        robot.get_flange_pose.return_value = SimpleNamespace(msg=[0.] * 6, timestamp=time.time())
        effector.get_gripper_status.return_value = SimpleNamespace(
            msg=SimpleNamespace(value=.08, force=0.), timestamp=time.time())
        robot.get_joints_enable_status_list.side_effect = [[False, True, True, False, False, False], [True] * 6]
        sdk = SimpleNamespace(AgxArmFactory=SimpleNamespace(create_arm=lambda _: robot), create_agx_arm_config=lambda **_: None)
        with patch.dict('sys.modules', pyAgxArm=sdk), patch('arm_only_observe.wait_feedback'), \
                patch.object(switch.time, 'sleep') as sleep:
            self.assertEqual(switch.connect_arm(require_closed=False), (robot, effector))
        self.assertEqual(robot.get_joints_enable_status_list.call_count, 2)
        sleep.assert_called_once_with(.02)
        robot.enable.assert_not_called()
        robot.disconnect.assert_not_called()

    def test_disabled_connection_times_out_and_disconnects_without_enabling(self):
        robot, effector = MagicMock(), MagicMock()
        robot.init_effector.return_value = effector
        robot.get_joints_enable_status_list.return_value = [True] * 5 + [False]
        sdk = SimpleNamespace(AgxArmFactory=SimpleNamespace(create_arm=lambda _: robot), create_agx_arm_config=lambda **_: None)
        with patch.dict('sys.modules', pyAgxArm=sdk), patch('arm_only_observe.wait_feedback'), \
                patch.object(switch.time, 'monotonic', side_effect=[0., 2.]):
            with self.assertRaisesRegex(RuntimeError, 'all six joints already enabled'):
                switch.connect_arm(require_closed=False)
        robot.enable.assert_not_called()
        robot.move_j.assert_not_called()
        robot.disconnect.assert_called_once()

    def test_console_observation_is_separate_and_requires_ack(self):
        with tempfile.TemporaryDirectory() as directory:
            console=arm_console.Console('smalldog',directory)
            command=console.command('switch_observe','','a'*32)
            self.assertIn('switch-observe',command[-1])
            self.assertNotIn('--part',command[-1])
            with self.assertRaisesRegex(ValueError,'现场确认'):
                console.start('switch_observe')

    def test_plan_checks_two_stages_and_rejects_wrong_start_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            directory=Path(directory)
            capture=directory/'feedback.npz'
            np.savez(capture,joints_rad=np.zeros(6),gripper_width_m=.08,captured_at=time.time())
            plan=planner.plan_observation(capture,directory/'plan.json')
            self.assertEqual([p['name'] for p in plan['stages']],['raise','turn_j1'])
            self.assertEqual(plan['stages'][0]['joints_rad'][0],0.)
            self.assertGreater(plan['stages'][1]['joints_rad'][0],np.pi / 3)
            contract.validate_observation_plan(plan)
            bad=copy.deepcopy(plan)
            bad['stages'][-1]['joints_rad'][1]+=.2
            with self.assertRaises(ValueError): contract.validate_observation_plan(bad)
            with self.assertRaises(ValueError):
                contract.validate_observation_plan(dict(plan, collision_checks=[]))
            with self.assertRaises(RuntimeError):
                contract.validate_observation_plan(dict(plan,captured_at=time.time()-121))
            np.savez(capture,joints_rad=np.ones(6)*.2,gripper_width_m=.08,captured_at=time.time())
            with self.assertRaisesRegex(RuntimeError,'zero'):
                planner.plan_observation(capture,directory/'plan.json')

    def test_observation_cancel_and_unchanged_pose_send_no_motion(self):
        settings=contract.observation_profile()
        target=np.deg2rad(settings['joint_degrees'])
        for answer,current in [('CANCEL',np.zeros(6)),('OBSERVE',target)]:
            robot,effector=MagicMock(),MagicMock()
            robot.get_joint_angles.side_effect=lambda:SimpleNamespace(msg=current.copy(),timestamp=time.time())
            effector.get_gripper_status.side_effect=lambda:SimpleNamespace(msg=SimpleNamespace(value=.08,force=0.),timestamp=time.time())
            def request(kind,capture,output):
                self.assertEqual(kind,'switch_observe')
                planner.plan_observation(capture,output)
            with tempfile.TemporaryDirectory() as directory, \
                    patch.object(switch,'connect_arm',return_value=(robot,effector)), \
                    patch.object(switch,'request_plan',request), patch('builtins.input',return_value=answer), \
                    patch.object(switch,'capture_rgbd',side_effect=RuntimeError('no camera')), \
                    patch.object(switch,'follow_joint_segment') as move:
                switch.run_observation(Path(directory))
                move.assert_not_called()
                robot.move_j.assert_not_called()
                robot.enable.assert_not_called()
                robot.disconnect.assert_called_once()

    def test_confirmed_motion_preserves_gripper_and_uses_checked_stages(self):
        robot, effector = MagicMock(), MagicMock()
        current = np.zeros(6)
        robot.get_joint_angles.side_effect = lambda: SimpleNamespace(msg=current.copy(), timestamp=time.time())
        robot.get_flange_pose.side_effect = lambda: SimpleNamespace(msg=[0.] * 6, timestamp=time.time())
        robot.get_joints_enable_status_list.return_value = [True] * 6
        effector.get_gripper_status.side_effect = lambda: SimpleNamespace(msg=SimpleNamespace(value=.08, force=0.), timestamp=time.time())
        moved = []

        def request(kind, capture, output):
            planner.plan_observation(capture, output)

        def confirm(_):
            self.assertEqual(moved, [])
            robot.set_speed_percent.assert_not_called()
            return 'OBSERVE'

        def follow(arm, start, target, *, timeout, monitor):
            np.testing.assert_allclose(start, current)
            monitor()
            current[:] = target
            monitor()
            moved.append(current.copy())
            return current.copy()

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(switch, 'connect_arm', return_value=(robot, effector)), \
                patch.object(switch, 'request_plan', request), patch('builtins.input', confirm), \
                patch.object(switch, 'capture_rgbd', side_effect=RuntimeError('no camera')), \
                patch.object(switch, 'follow_joint_segment', follow):
            switch.run_observation(Path(directory))
        self.assertEqual(len(moved), 2)
        self.assertEqual(moved[0][0], 0.)
        np.testing.assert_allclose(moved[1], np.deg2rad(contract.observation_profile()['joint_degrees']))
        robot.enable.assert_not_called()
        robot.set_speed_percent.assert_called_once_with(5)

    def test_observation_rejects_held_or_stale_gripper(self):
        effector = MagicMock()
        for force, timestamp in [(1., time.time()), (0., time.time() - 1)]:
            effector.get_gripper_status.return_value = SimpleNamespace(
                msg=SimpleNamespace(value=.04, force=force), timestamp=timestamp)
            with self.assertRaises(RuntimeError): switch.check_observation_gripper(effector)

    def test_observation_confirmation_cannot_confirm_a_press(self):
        with tempfile.TemporaryDirectory() as directory:
            console=arm_console.Console('smalldog',directory)
            job=dict(id='b'*32,action='switch_observe',state='running',logs=[],images={})
            console.active=job
            console.jobs.append(job)
            event=dict(type='switch_observe_confirmation',remaining_s=60.,target_degrees=[0]*6)
            with patch.object(console,'_sync_artifacts'):
                console.consume(job,'OPENCLAW_EVENT '+json.dumps(event))
            self.assertEqual(job['state'],'awaiting_confirmation')
            console.process=MagicMock()
            with self.assertRaises(ValueError): console.confirm(job['id'],'PRESS')
            console.confirm(job['id'],'OBSERVE')
            console.process.stdin.write.assert_called_once_with(b'OBSERVE\n')

    def test_observation_planning_dispatch_and_display_use_the_same_path(self):
        from arm_only_plan_server import run_plan
        from arm_only_plan_protocol import frame
        from arm_console_trajectory import build_trajectory
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / 'feedback.npz'
            np.savez(capture, joints_rad=np.zeros(6), gripper_width_m=.08, captured_at=time.time())
            response = run_plan(frame(dict(kind='switch_observe', age_s=0.), capture.read_bytes()))
        plan = response
        view = build_trajectory('switch_observe', {}, plan, source='current')
        self.assertFalse(view['execution_ready'])
        self.assertEqual([f['phase'] for f in view['keyframes']], ['start', 'raise', 'turn_j1'])
        self.assertEqual(view['keyframes'][-1]['joints_rad'], plan['stages'][-1]['joints_rad'])
