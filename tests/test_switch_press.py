"""Rocker geometry, planning link and execution guards; never use hardware."""
import copy
import json
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import numpy as np

from arm_only_switch_contract import load_settings, validate_switch_plan
from arm_only_plan_switch import switch_geometry


def rocker():
    # Optical x -> base Y, optical y -> -Z, optical z -> -X.
    transform = np.array([[0., 0., -1., .9], [1., 0., 0., 0.],
                          [0., -1., 0., .3], [0., 0., 0., 1.]])
    depth = np.full((240, 320), .5)
    mask = np.zeros(depth.shape, bool)
    mask[70:170, 130:190] = True
    depth[mask] -= .008
    return dict(depth_m=depth, mask=mask, intrinsics=np.array([600., 600., 160., 120.]),
                T_camera=transform, joints_rad=np.zeros(6), object_name='light switch rocker',
                captured_at=time.time(), score=.95)


class GeometryTests(unittest.TestCase):
    def test_upper_and_lower_follow_gravity_and_avoid_pivot(self):
        upper, lower = [switch_geometry(rocker(), part, .008) for part in ('upper', 'lower')]
        self.assertGreater(upper['point'][2], .31)
        self.assertLess(lower['point'][2], .29)
        np.testing.assert_allclose(upper['normal'], [1., 0., 0.], atol=1e-6)
        self.assertGreater(upper['radius'], .008)
        self.assertGreater(lower['radius'], .008)

    def test_camera_roll_does_not_swap_upper_and_lower(self):
        scene = rocker()
        scene['depth_m'] = np.rot90(scene['depth_m'], 2).copy()
        scene['mask'] = np.rot90(scene['mask'], 2).copy()
        scene['T_camera'][:3, :2] *= -1
        scene['intrinsics'][2:] = [159., 119.]
        target = switch_geometry(scene, 'upper', .008)
        self.assertGreater(target['point'][2], .31)

    def test_invalid_part_missing_depth_and_multiple_rockers_fail(self):
        with self.assertRaises(ValueError):
            switch_geometry(rocker(), 'middle', .008)
        scene = rocker()
        scene['depth_m'][scene['mask']] = 0
        with self.assertRaisesRegex(RuntimeError, 'depth'):
            switch_geometry(scene, 'upper', .008)
        scene = rocker()
        scene['mask'][20:45, 20:45] = True
        with self.assertRaisesRegex(RuntimeError, 'single'):
            switch_geometry(scene, 'upper', .008)

    def test_small_half_or_truncated_target_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'contact'):
            switch_geometry(rocker(), 'upper', .025)
        scene = rocker()
        scene['mask'][:80, 150:170] = True
        with self.assertRaisesRegex(RuntimeError, 'truncated'):
            switch_geometry(scene, 'upper', .008)

    def test_unknown_depth_inside_the_contact_footprint_is_not_filled_in(self):
        scene = rocker()
        scene['depth_m'][91:98, 156:164] = 0
        with self.assertRaisesRegex(RuntimeError, 'unknown depth'):
            switch_geometry(scene, 'upper', .008)

    def test_raised_edge_inside_the_pad_footprint_is_not_ignored(self):
        scene = rocker()
        yy, xx = np.indices(scene['mask'].shape)
        distance = np.hypot(xx-160, yy-94) * .492 / 600
        ring = scene['mask'] & (distance > .007) & (distance < .009)
        scene['depth_m'][ring] -= .020
        with self.assertRaisesRegex(RuntimeError, 'contact footprint depth'):
            switch_geometry(scene, 'upper', .008)

    def test_the_other_half_protrusions_remain_collision_obstacles(self):
        scene = rocker()
        scene['depth_m'][140:155, 145:175] -= .020
        geometry = switch_geometry(scene, 'upper', .008)
        self.assertGreater(len(geometry['clutter']), 20)
        self.assertGreater(np.max((geometry['clutter'] - geometry['point']) @ geometry['normal']), .015)


class SettingsTests(unittest.TestCase):
    def test_defaults_are_preview_only(self):
        settings = load_settings()
        self.assertFalse(settings['calibrated'])
        with self.assertRaisesRegex(RuntimeError, 'calibrat'):
            load_settings(execute=True)

    def test_invalid_calibration_or_oversized_stroke_is_rejected(self):
        for changes in ({'press_depth_m': .02}, {'tool_tip_flange_m': [0, 0, float('nan')]},
                        {'calibrated': 'yes'}, {'contact_radius_m': 0}):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'settings.json'
                path.write_text(json.dumps(dict(load_settings(), **changes)))
                with self.assertRaises(ValueError):
                    load_settings(path)


class PlanningTests(unittest.TestCase):
    def test_high_target_uses_tilt_without_changing_contact_height(self):
        from arm_only_plan_switch import plan_capture
        scene = rocker()
        scene['T_camera'] = np.array([[0., 0., 1., -.20], [-1., 0., 0., 0.],
                                     [0., -1., 0., .73], [0., 0., 0., 1.]])
        scene['joints_rad'] = np.deg2rad([.6, 71, -127, -1, 31, -89])
        # Synthetic contact pad offset; the tilted leading pad is not the jaw centerline.
        settings = dict(load_settings(), tool_tip_flange_m=[0, .004, .1455], contact_radius_m=.012)
        with tempfile.TemporaryDirectory() as directory:
            capture, output = Path(directory) / 'switch.npz', Path(directory) / 'switch.json'
            np.savez_compressed(capture, **scene)
            plan = plan_capture(capture, output, part='upper', settings=settings)
            validate_switch_plan(plan, settings, 'upper')
            timing = json.loads((Path(directory) / 'switch_timing.json').read_text())
            self.assertIsNone(timing['last_failed_stage'])
            self.assertGreater(plan['tool_tilt_degrees'], 0)
            path = np.asarray(plan['press_tip_path_base_m'])
            self.assertGreater(path[0, 2], .74)
            np.testing.assert_allclose(path[:, 2], path[0, 2], atol=1e-10)
            np.testing.assert_allclose(plan['press_flange_start_pose'][3:], plan['press_flange_end_pose'][3:])
            self.assertAlmostEqual(plan['press_flange_start_pose'][2], plan['press_flange_end_pose'][2])

    def test_tilted_wall_still_gets_horizontal_contact_and_valid_cartesian_endpoints(self):
        from arm_only_plan_switch import plan_capture
        from arm_only_switch import validate_cartesian_endpoints
        from scipy.spatial.transform import Rotation
        scene = rocker()
        transform = np.array([[0., 0., 1., -.06], [-1., 0., 0., 0.],
                              [0., -1., 0., .42], [0., 0., 0., 1.]])
        rotation = Rotation.from_euler('y', 5, degrees=True).as_matrix()
        transform[:3, :3] = rotation @ transform[:3, :3]
        # Rotate the scene about the target height instead of around the origin.
        transform[:3, 3] = rotation @ (transform[:3, 3] - [0, 0, .42]) + [0, 0, .42]
        scene['T_camera'] = transform
        scene['joints_rad'] = np.deg2rad([0, 60, -60, 0, 0, 0])
        settings = load_settings()
        with tempfile.TemporaryDirectory() as directory:
            capture, output = Path(directory) / 'switch.npz', Path(directory) / 'switch.json'
            np.savez_compressed(capture, **scene)
            plan = plan_capture(capture, output, part='upper', settings=settings)
            self.assertGreater(abs(plan['normal_base'][2]), .05)
            np.testing.assert_allclose(np.asarray(plan['press_tip_path_base_m'])[:, 2], plan['press_point_base_m'][2])
            validate_switch_plan(plan, settings, 'upper')
            validate_cartesian_endpoints(plan, settings)
            bad = copy.deepcopy(plan)
            for key in ('press_flange_start_pose', 'press_flange_end_pose'):
                bad[key][0] += .01
            with self.assertRaisesRegex(ValueError, 'calibrated contact point'):
                validate_cartesian_endpoints(bad, settings)
            bad = copy.deepcopy(plan)
            bad['press_flange_end_pose'][2] += .005
            with self.assertRaisesRegex(ValueError, 'horizontally'):
                validate_switch_plan(bad, settings, 'upper')

    def test_real_planner_checks_both_directions_and_binds_the_selected_half(self):
        from arm_only_plan_switch import plan_capture
        scene = rocker()
        scene['T_camera'] = np.array([[0., 0., 1., -.06], [-1., 0., 0., 0.],
                                     [0., -1., 0., .42], [0., 0., 0., 1.]])
        scene['joints_rad'] = np.deg2rad([0, 60, -60, 0, 0, 0])
        with tempfile.TemporaryDirectory() as directory:
            capture, output = Path(directory) / 'switch.npz', Path(directory) / 'switch.json'
            np.savez_compressed(capture, **scene)
            settings = load_settings()
            plan = plan_capture(capture, output, part='upper', settings=settings)
            validate_switch_plan(plan, settings, 'upper')
            self.assertEqual([c['phase'] for c in plan['collision_checks']],
                             ['approach', 'press', 'retreat', 'return_observation'])
            self.assertFalse(plan['execution_ready'])
            self.assertGreater(plan['press_point_base_m'][2], .43)
            from arm_model import DEFAULT_URDF, DEFAULT_POSES, PROFILES, load_model
            from arm_only_plan_core import ArmChain
            model, _, _ = load_model(DEFAULT_URDF, DEFAULT_POSES)
            chain = ArmChain(model, PROFILES['joint_names'])
            for q, target in zip(plan['press_path_joints_rad'], plan['press_tip_path_base_m']):
                flange = chain.forward(q)
                tip = flange[:3, 3] + flange[:3, :3] @ settings['tool_tip_flange_m']
                self.assertLess(np.linalg.norm(tip - target), .0003)
            from arm_console_trajectory import build_trajectory
            view = build_trajectory('switch', {}, plan, source='current')
            self.assertEqual(view['keyframes'][0]['joints_rad'], scene['joints_rad'].tolist())
            self.assertEqual(view['keyframes'][-1]['joints_rad'], scene['joints_rad'].tolist())
            self.assertEqual(view['geometry']['part'], 'upper')
            self.assertTrue(any(f['phase'] == 'switch_press' for f in view['keyframes']))
            for changes, error in [({'part': 'lower'}, 'selected part'),
                                   ({'captured_at': time.time() - 121}, 'expired'),
                                   ({'settings': dict(settings, calibrated=True)}, 'calibration'),
                                   ({'collision_checks': []}, 'incomplete')]:
                with self.assertRaisesRegex((ValueError, RuntimeError), error):
                    validate_switch_plan(dict(plan, **changes), settings, 'upper')
            bad = copy.deepcopy(plan)
            bad['press_tip_path_base_m'][-1][0] += .02
            with self.assertRaises(ValueError):
                validate_switch_plan(bad, settings, 'upper')


class WorkflowTests(unittest.TestCase):
    def test_fresh_preview_and_cancel_have_no_motion_side_effects(self):
        import arm_only_switch as switch
        from arm_only_plan_switch import plan_capture
        from unittest.mock import MagicMock

        def capture(name, path):
            scene = rocker()
            scene['object_name'] = name
            scene['T_camera'] = np.array([[0., 0., 1., -.06], [-1., 0., 0., 0.],
                                         [0., -1., 0., .42], [0., 0., 0., 1.]])
            scene['joints_rad'] = np.deg2rad([0, 60, -60, 0, 0, 0])
            np.savez_compressed(path, **scene)

        def plan(kind, capture, output, *, part, switch_settings):
            self.assertEqual(kind, 'switch')
            plan_capture(capture, output, part=part, settings=switch_settings)

        for execute in (False, True):
            robot = MagicMock()
            settings = dict(load_settings(), calibrated=execute)
            with tempfile.TemporaryDirectory() as directory, \
                    patch.object(switch, 'warm_up_camera'), patch.object(switch, 'capture_object', capture), \
                    patch.object(switch, 'request_plan', plan), patch.object(switch, 'load_settings', return_value=settings), \
                    patch.object(switch, 'connect_arm', return_value=(robot, MagicMock())), \
                    patch('builtins.input', return_value='CANCEL'), \
                    patch.object(switch, 'execute_plan', side_effect=AssertionError('must not execute')):
                directory = Path(directory)
                switch.run_switch('lower', directory, execute=execute)
                self.assertTrue((directory / 'switch.json').is_file())
                self.assertFalse(robot.move_j.called)
                if not execute:
                    result = json.loads((directory / 'result.json').read_text())
                    self.assertEqual(result['status'], 'preview_only')
                    self.assertFalse(result['hardware_motion'])

    def test_uncalibrated_execution_fails_before_capture_or_motion(self):
        import arm_only_switch as switch
        with tempfile.TemporaryDirectory() as directory, patch.object(switch, 'capture_object') as capture:
            with self.assertRaisesRegex(RuntimeError, 'calibrat'):
                switch.run_switch('upper', Path(directory), execute=True)
            capture.assert_not_called()

    def test_open_or_held_jaws_cannot_be_used_as_a_press_tool(self):
        from arm_only_switch import check_closed_empty
        effector = SimpleNamespace(get_gripper_status=lambda: SimpleNamespace(
            msg=SimpleNamespace(value=.03, force=2.)))
        with self.assertRaisesRegex(RuntimeError, 'closed empty'):
            check_closed_empty(effector)

    def test_contact_feedback_outside_selected_patch_or_depth_aborts(self):
        from arm_only_switch import check_tip
        settings = load_settings()
        plan = dict(press_point_base_m=[.4, 0, .3], normal_base=[-1., 0, 0], safe_radius_m=.01)
        # Tool z points +X, tip offset transforms from flange along +X.
        pose = [.4 - .1455, 0, .3, 0, np.pi / 2, 0]
        check_tip(pose, plan, settings)
        for offset in ([.01, 0, 0], [0, .03, 0]):
            bad = np.array(pose)
            bad[:3] += offset
            with self.assertRaisesRegex(RuntimeError, 'contact'):
                check_tip(bad, plan, settings)

    def test_dry_run_is_driver_free_and_requires_part(self):
        import os
        import subprocess
        import sys
        root = Path(__file__).resolve().parent.parent
        result = subprocess.run([sys.executable, str(root / 'server/arm_only_workflow.py'),
            'switch', '--part', 'lower'], capture_output=True, text=True, env=os.environ, check=True)
        data = json.loads(result.stdout)
        self.assertEqual(data['part'], 'lower')
        self.assertFalse(data['hardware_connected'])


class FeedbackTests(unittest.TestCase):
    def test_linear_contact_uses_one_fixed_orientation_cartesian_target(self):
        from arm_only_switch import follow_linear_segment
        from unittest.mock import MagicMock
        start = [.25, 0, .7, 0, .6, 0]
        target = [.29, 0, .7, 0, .6, 0]
        pose = list(start)
        robot = MagicMock()
        robot.get_flange_pose.side_effect = lambda: SimpleNamespace(msg=list(pose), timestamp=time.time())
        robot.get_joint_angles.side_effect = lambda: SimpleNamespace(msg=[.2] * 6, timestamp=time.time())
        robot.move_l.side_effect = lambda p: pose.__setitem__(slice(None), p)
        with patch('arm_only_switch.time.sleep'):
            follow_linear_segment(robot, start, target, monitor=lambda: None)
        self.assertTrue(robot.move_l.called)
        self.assertTrue(all(call.args[0] == target for call in robot.move_l.call_args_list))
        self.assertFalse(robot.move_j.called)

    def test_linear_contact_guard_holds_measured_joints_on_vertical_drift(self):
        from arm_only_switch import follow_linear_segment
        from unittest.mock import MagicMock
        start, target = [.25, 0, .7, 0, .6, 0], [.29, 0, .7, 0, .6, 0]
        pose = list(start)
        robot = MagicMock()
        robot.get_flange_pose.side_effect = lambda: SimpleNamespace(msg=list(pose), timestamp=time.time())
        robot.get_joint_angles.return_value = SimpleNamespace(msg=[.2] * 6, timestamp=time.time())
        robot.move_l.side_effect = lambda p: pose.__setitem__(2, .72)
        def monitor():
            if pose[2] > .701:
                raise RuntimeError('horizontal contact line')
        with patch('arm_only_switch.time.sleep'), self.assertRaisesRegex(RuntimeError, 'horizontal contact line'):
            follow_linear_segment(robot, start, target, monitor=monitor)
        self.assertEqual(robot.move_l.call_count, 1)
        self.assertEqual(robot.move_j.call_args.args[0], [.2] * 6)

    def test_linear_guard_can_hold_last_valid_joints_when_joint_feedback_stales(self):
        from arm_only_switch import follow_linear_segment
        from unittest.mock import MagicMock
        start, target = [.25, 0, .7, 0, .6, 0], [.29, 0, .7, 0, .6, 0]
        robot = MagicMock()
        robot.get_flange_pose.side_effect = lambda: SimpleNamespace(msg=list(start), timestamp=time.time())
        fresh = SimpleNamespace(msg=[.2] * 6, timestamp=time.time())
        stale = SimpleNamespace(msg=[.9] * 6, timestamp=time.time() - 1.)
        robot.get_joint_angles.side_effect = [fresh, fresh, stale, stale]
        with patch('arm_only_switch.time.sleep'), self.assertRaisesRegex(RuntimeError, 'stale joint'):
            follow_linear_segment(robot, start, target, monitor=lambda: None, timeout=.05)
        self.assertEqual(robot.move_l.call_count, 1)
        self.assertEqual(robot.move_j.call_args.args[0], [.2] * 6)

    def test_frozen_feedback_is_rejected_even_when_other_can_packets_are_healthy(self):
        from arm_only_switch import fresh_feedback
        feedback = SimpleNamespace(msg=[0.] * 6, timestamp=100., hz=100.)
        with patch('arm_only_switch.time.time', return_value=100.1):
            self.assertIs(fresh_feedback(feedback, 'flange'), feedback)
        with patch('arm_only_switch.time.time', return_value=100.3):
            with self.assertRaisesRegex(RuntimeError, 'stale flange'):
                fresh_feedback(feedback, 'flange')
        for timestamp in (float('nan'), 0., 101.):
            feedback.timestamp = timestamp
            with patch('arm_only_switch.time.time', return_value=100.1), self.assertRaises(RuntimeError):
                fresh_feedback(feedback, 'flange')

    def test_monitor_failure_overrides_the_outstanding_motion_target(self):
        from arm_only_observe import follow_joint_segment
        from unittest.mock import MagicMock
        robot = MagicMock()
        robot.get_joint_angles.return_value = SimpleNamespace(msg=[0.] * 6)
        with patch('arm_only_observe.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'contact guard'):
                follow_joint_segment(robot, [0.] * 6, [.1] * 6,
                    monitor=lambda: (_ for _ in ()).throw(RuntimeError('contact guard')),
                    tolerance_degrees=.05)
        self.assertEqual(robot.move_j.call_args.args[0], [0.] * 6)



if __name__ == '__main__':
    unittest.main()
