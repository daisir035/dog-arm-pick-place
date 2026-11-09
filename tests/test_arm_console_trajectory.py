"""Display trajectory contracts; no hardware or renderer required."""
import json
from pathlib import Path
import unittest

from arm_console_trajectory import build_trajectory, sample_trajectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROFILE = json.loads((ROOT / 'shared/observation_poses.json').read_text())


def plan(action):
    result = dict(source='fresh_named_sam3_rgbd' if action == 'grab' else 'fresh_depth_table_rgbd',
        observation_joints_rad=[-.5, .6, -.7, 0, .8, 0], gripper_open_m=.07,
        object_extent_base_m=[.03]*3, table_top_base_z_m=.1)
    if action == 'grab':
        result.update(grasp_joints_rad=[-.4, .8, -.9, 0, 1., 0], expected_width_m=.03,
            object_top_base_m=[.1, -.3, .13])
    else:
        result.update(release_joints_rad=[.4, .8, -.9, 0, 1., 0],
            release_object_center_base_m=[.1, .3, .17], place_point_base_m=[.1,.3,.2],
            support_point_base_m=[.1,.3,.1], release_object_rotation=[[1,0,0],[0,1,0],[0,0,1]])
    return result


class TrajectoryTests(unittest.TestCase):
    def test_place_goes_to_observation_in_one_move(self):
        phases = [s['phase'] for s in build_trajectory('place', PROFILE, plan('place'), source='historical')['keyframes']]
        self.assertNotIn('raise_arm', phases)
        self.assertLess(phases.index('observe'), phases.index('release'))
        self.assertIn('raise_arm', [s['phase'] for s in build_trajectory('grab', PROFILE)['keyframes']])

    def test_workflow_preview_does_not_invent_a_target_segment(self):
        view = build_trajectory('grab', PROFILE)
        phases = [s['phase'] for s in view['keyframes']]
        self.assertIn('await_plan', phases)
        self.assertNotIn('grasp', phases)
        self.assertEqual(view['source'], 'workflow')
        self.assertFalse(view['execution_ready'])

    def test_grab_plan_opens_closes_and_returns_directly_to_observation(self):
        data = build_trajectory('grab', PROFILE, plan('grab'), source='historical')
        frames = {s['phase']:s for s in data['keyframes']}
        self.assertNotIn('pregrasp', frames)
        self.assertEqual(frames['grasp']['joints_rad'], plan('grab')['grasp_joints_rad'])
        self.assertLess(frames['close']['gripper_m'], frames['grasp']['gripper_m'])
        self.assertTrue(frames['retract']['carrying'])
        self.assertEqual(data['keyframes'][-1]['joints_rad'], [0]*6)
        self.assertEqual(data['source'], 'historical')

    def test_place_release_opens_before_return_and_retains_release_geometry(self):
        data = build_trajectory('place', PROFILE, plan('place'), source='current', job_id='a'*32)
        frames = {s['phase']:s for s in data['keyframes']}
        self.assertTrue(frames['release']['carrying'])
        self.assertFalse(frames['open']['carrying'])
        self.assertGreater(frames['open']['gripper_m'], frames['release']['gripper_m'])
        self.assertEqual(data['geometry']['release_object_center_base_m'], [.1,.3,.17])
        self.assertEqual(data['job_id'], 'a'*32)

    def test_invalid_or_wrong_action_plan_is_rejected(self):
        for bad in ({**plan('grab'), 'grasp_joints_rad':[0]*5},
                    {**plan('grab'), 'grasp_joints_rad':[float('nan')]*6}, plan('place')):
            with self.assertRaises(ValueError):
                build_trajectory('grab', PROFILE, bad, source='current')

    def test_empty_placement_labels_object_as_virtual_envelope(self):
        data = build_trajectory('place', PROFILE, plan('place'), source='current', empty_run=True)
        self.assertIn('空爪演练', data['title'])
        self.assertIn('虚拟包络', data['notice'])
        self.assertTrue(data['empty_run'])
        with self.assertRaisesRegex(ValueError, 'rotation'):
            build_trajectory('place', PROFILE, {**plan('place'), 'release_object_rotation':[[0]*3]*3})

    def test_sample_clamps_and_never_interpolates_discrete_carry_before_close(self):
        data = build_trajectory('grab', PROFILE, plan('grab'), source='historical')
        last = sample_trajectory(data, 1e6)
        self.assertEqual(last['joints_rad'], [0]*6)
        self.assertTrue(last['carrying'])
        self.assertFalse(sample_trajectory(data, -1)['carrying'])
        with self.assertRaises(ValueError):
            sample_trajectory(data, float('nan'))


if __name__ == '__main__':
    unittest.main()
