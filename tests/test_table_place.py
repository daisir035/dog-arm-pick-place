"""Observed-table placement tests; no hardware is connected or commanded."""
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import arm_only_workflow as workflow
import numpy as np
from arm_only_plan_grasp import scene_points
from arm_only_plan_place import plan_capture, release_points, table_plane

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GRASP = dict(grasp_joints_rad=[-1.375777550995816, 2.0344083770268186, -1.318203368889954,
                  -6.595188975460969e-08, .9418577915155516, .051980576128961856],
             object_top_base_m=[.07294269150247437, -.36927520329592667, .004303431916187317],
             object_extent_base_m=[.04, .04, .035], expected_width_m=.035,
             gripper_open_m=.06, grip_min_width_m=.016, grip_max_width_m=.055)


def tabletop(z=-.03):
    depth = np.full((240, 320), .5)
    transform = np.diag([1., -1., -1., 1.])
    transform[:3, 3] = [.02, .35, z + .5]
    profile = json.loads((ROOT / 'shared/observation_poses.json').read_text())
    return dict(depth_m=depth, mask=np.ones(depth.shape, dtype=bool),
                rgb=np.zeros((*depth.shape, 3), dtype=np.uint8),
                intrinsics=np.array([600., 600., 160., 120.]), T_camera=transform,
                object_name='depth_table', captured_at=time.time(),
                joints_rad=np.deg2rad(profile['place']['joint_degrees']))


class TablePlaceTests(unittest.TestCase):
    def plane_points(self, scene):
        points, valid, _ = scene_points(scene)
        inliers, centroid, normal = table_plane(points, valid)
        return points, valid, inliers, centroid, normal

    def test_height_is_measured_above_or_below_base(self):
        for z in (-.12, .08):
            points, valid, inliers, centroid, normal = self.plane_points(tabletop(z))
            self.assertAlmostEqual(float(centroid[2]), z, places=5)
            self.assertAlmostEqual(float(release_points(points, valid, inliers, centroid, normal)[0, 2]), z, places=5)

    def test_obstacle_ranks_a_release_point_last_without_rejecting_it(self):
        scene = tabletop()
        clear = release_points(*self.plane_points(scene))
        obstacle = scene['depth_m'].copy()
        obstacle[100:140, 150:175] = .4
        scene['depth_m'] = obstacle
        points, valid, inliers, centroid, normal = self.plane_points(scene)
        ranked = release_points(points, valid, inliers, centroid, normal)
        self.assertGreater(len(ranked), 0)
        self.assertFalse(np.array_equal(ranked[0], clear[0]))

    def test_missing_table_fails(self):
        scene = tabletop()
        scene['depth_m'][:] = 0
        with self.assertRaisesRegex(RuntimeError, 'insufficient'):
            table_plane(*scene_points(scene)[:2])

    def test_long_object_has_no_size_limit_and_keeps_clearance(self):
        long_object = dict(GRASP, object_extent_base_m=[.30, .04, .035])
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            np.savez_compressed(directory / 'table.npz', **tabletop())
            (directory / 'grab.json').write_text(json.dumps(long_object))
            plan = plan_capture(directory / 'table.npz', directory / 'grab.json', directory / 'place.json')
            self.assertEqual(plan['object_extent_base_m'], long_object['object_extent_base_m'])
            self.assertEqual(plan['release_bottom_clearance_m'], .04)

    def test_full_offline_placement_planner(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            capture, grasp, output = [directory / name for name in ['table.npz', 'grab.json', 'place.json']]
            np.savez_compressed(capture, **tabletop())
            grasp.write_text(json.dumps(GRASP))
            plan = plan_capture(capture, grasp, output)
            self.assertAlmostEqual(plan['table_top_base_z_m'], -.03, places=5)
            self.assertEqual(len(plan['collision_checks']), 4)
            self.assertNotIn('preplace_joints_rad', plan)
            self.assertAlmostEqual(plan['gripper_open_m'], .07)
            normal = np.asarray(plan['table_analysis']['plane']['normal'])
            center = np.asarray(plan['release_object_center_base_m'])
            rotation = np.asarray(plan['release_object_rotation'])
            half_height = np.abs(normal @ rotation) @ (np.asarray(GRASP['object_extent_base_m']) / 2)
            distance = normal @ (center - plan['support_point_base_m']) - half_height
            self.assertAlmostEqual(distance, .04, places=6)
            self.assertIn(plan['release_tilt_degrees'], [0, 15, 30, 45, 60, 75])

    def test_high_table_can_use_tilt_without_losing_object_clearance(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            scene = tabletop(.135)
            scene['T_camera'][1, 3] = .57
            capture, grasp, output = [directory / name for name in ['table.npz', 'grab.json', 'place.json']]
            np.savez_compressed(capture, **scene)
            grasp.write_text(json.dumps(GRASP))
            plan = plan_capture(capture, grasp, output)
            self.assertGreater(plan['release_tilt_degrees'], 0)
            normal = np.asarray(plan['table_analysis']['plane']['normal'])
            center = np.asarray(plan['release_object_center_base_m'])
            rotation = np.asarray(plan['release_object_rotation'])
            half = np.asarray(GRASP['object_extent_base_m']) / 2
            corners = np.array([[x, y, z] for x in [-half[0], half[0]]
                                for y in [-half[1], half[1]] for z in [-half[2], half[2]]])
            world = corners @ rotation.T + center
            heights = (world - plan['support_point_base_m']) @ normal
            self.assertAlmostEqual(float(heights.min()), .04, places=6)

    def test_cancel_and_perception_failure_never_start_release(self):
        for perception_fails in [False, True]:
            with tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                grasp = directory / 'grab.json'
                grasp.write_text(json.dumps(GRASP))
                state_path = directory / 'latest_grab.json'
                state_path.write_text(json.dumps(dict(plan=str(grasp))))
                calls = []

                def fake_plan(kind, capture, output, **options):
                    Path(output).write_text(json.dumps(dict(
                        mode='arm_only_observed_table_place', source='fresh_depth_table_rgbd',
                        captured_at=time.time(), table_top_base_z_m=-.03,
                        place_point_base_m=[.02, .35, .04],
                        observation_joints_rad=[0] * 6,
                        release_joints_rad=[0] * 6,
                        collision_checks=[dict(phase=name) for name in
                            ['observe_release', 'released_retreat', 'untwist', 'home']])))

                with patch.object(workflow, 'RUNS', directory), \
                     patch.object(workflow, 'carry_transition') as transition, \
                     patch.object(workflow, 'request_plan', side_effect=fake_plan), \
                     patch('arm_only_place.place', side_effect=lambda *a, **k: calls.append('arm_only_place.py')), \
                     patch('arm_only_perception.warm_up_camera'), \
                     patch('arm_only_perception.capture_object',
                           side_effect=RuntimeError('no frames') if perception_fails else None) as capture, \
                     patch('builtins.input', return_value='CANCEL') as prompt, \
                     patch.object(sys, 'argv', ['workflow', 'place', '--execute']):
                    if perception_fails:
                        with self.assertRaisesRegex(RuntimeError, 'no frames'):
                            workflow.main()
                        prompt.assert_not_called()
                        # Through the imported module, the one holding the warm camera.
                        self.assertEqual(capture.call_args.args[0], 'depth_table')
                        self.assertIs(capture.call_args.kwargs['table_depth'], True)
                    else:
                        workflow.main()
                        prompt.assert_called_once()
                    self.assertEqual([name for name, _ in transition.call_args.args[1]], ['place_observation'])
                self.assertNotIn('arm_only_place.py', calls)

    def test_place_needs_a_recorded_object_size_but_no_completion_status(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            with patch.object(workflow, 'RUNS', directory), \
                 patch.object(workflow, 'carry_transition') as transition, \
                 patch('arm_only_perception.warm_up_camera'), \
                 patch('arm_only_perception.capture_object', side_effect=RuntimeError('capture checkpoint')), \
                 patch.object(sys, 'argv', ['workflow', 'place', '--execute']):
                with self.assertRaisesRegex(RuntimeError, 'object size'):
                    workflow.main()
                transition.assert_not_called()
                (directory / 'grab.json').write_text(json.dumps(GRASP))
                (directory / 'latest_grab.json').write_text(json.dumps(dict(plan=str(directory / 'grab.json'))))
                with self.assertRaisesRegex(RuntimeError, 'capture checkpoint'):
                    workflow.main()
                np.testing.assert_allclose(transition.call_args.args[0], np.zeros(6))

    def test_workflow_previews_table_capture_and_confirmation(self):
        result = subprocess.run([sys.executable, str(ROOT / 'server/arm_only_workflow.py'), 'place'],
                                capture_output=True, text=True, check=True)
        preview = json.loads(result.stdout)
        self.assertFalse(preview['hardware_connected'])
        self.assertLess(preview['phases'].index('depth_support_plane'), preview['phases'].index('confirm_PLACE'))
        self.assertLess(preview['phases'].index('confirm_PLACE'), preview['phases'].index('release'))


if __name__ == '__main__':
    unittest.main()
