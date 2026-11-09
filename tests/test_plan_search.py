"""Candidate search, collision world and PC planning link; no hardware involved."""
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

import arm_only_plan_client as client
import arm_only_plan_protocol as protocol
import arm_only_camera as camera
from arm_only_plan_core import ArmChain, World, collision_model, cuboid_mesh, joint_path
from arm_only_plan_grasp import (MAX_GRIP_WIDTH, estimate_geometry, grasp_candidates, grip_slices,
                                 plan_capture, search_grasps, target_columns, visible_clutter)
from arm_only_timing import Timings
from arm_model import DEFAULT_POSES, DEFAULT_URDF, PROFILES, load_model

OBSERVATION = np.deg2rad(PROFILES['grab']['joint_degrees'])


def overhead(mask_slice, *, height=.035, shift=(0., -.40), table_z=-.18, tilt_degrees=0.):
    """Camera straight above an object; every pixel measured on a plane."""
    rows, cols = 480, 640
    distance = .45
    depth = np.full((rows, cols), distance)
    mask = np.zeros((rows, cols), dtype=bool)
    mask[mask_slice] = True
    depth[mask] = distance - height
    transform = np.diag([1., -1., -1., 1.])
    transform[:3, 3] = [shift[0], shift[1], table_z + distance]
    if tilt_degrees:
        transform[:3, :3] = Rotation.from_euler('x', tilt_degrees, degrees=True).as_matrix() @ transform[:3, :3]
    return dict(depth_m=depth, mask=mask, intrinsics=np.array([600., 600., 320., 240.]), T_camera=transform,
                joints_rad=OBSERVATION, object_name='thing', captured_at=100., score=.9)


def pixels(metres):
    return int(round(metres * 600 / .415))


def centered(length, width):
    half_l, half_w = pixels(length) // 2, pixels(width) // 2
    return slice(240 - half_w, 240 + half_w), slice(320 - half_l, 320 + half_l)


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model, _, _ = load_model(DEFAULT_URDF, DEFAULT_POSES)
        cls.chain = ArmChain(model, PROFILES['joint_names'])
        cls.model, cls.names = model, PROFILES['joint_names']
        cls.context = collision_model(DEFAULT_URDF)
        cls.collision = cls.context.__enter__()
        cls.session = SimpleNamespace(chain=cls.chain, collision=cls.collision)

    @classmethod
    def tearDownClass(cls):
        cls.context.__exit__(None, None, None)

    def plan(self, scene):
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / 'observation.npz'
            np.savez_compressed(capture, **scene)
            return plan_capture(capture, Path(directory) / 'grab.json', session=self.session)


class KinematicsTests(Fixture):
    def test_chain_matches_full_urdf(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            q = rng.uniform(self.chain.lower, self.chain.upper)
            self.model.update_cfg(dict(zip(self.names, q)))
            np.testing.assert_allclose(self.chain.forward(q),
                self.model.get_transform('piper_flange_link', 'piper_base_link'), atol=1e-9)

    def test_solver_reaches_a_known_pose_within_limits(self):
        target = self.chain.forward(np.deg2rad([-85., 120., -80., 5., 40., 20.]))
        q = self.chain.solve(target[:3, :3], target[:3, 3], [OBSERVATION])
        self.assertIsNotNone(q)
        np.testing.assert_allclose(self.chain.forward(q)[:3, 3], target[:3, 3], atol=.002)
        self.assertTrue(np.all(q >= self.chain.lower) and np.all(q <= self.chain.upper))

    def test_unreachable_pose_returns_none(self):
        self.assertIsNone(self.chain.solve(np.eye(3), np.array([3., 0., 0.]), [OBSERVATION]))


class RealPathTests(Fixture):
    def test_path_reproduces_how_native_movej_really_moves(self):
        # Measured on the arm: every joint at one speed, short moves stop first.
        start, end = np.deg2rad([90, 68, -88, 0, 68, 0]), np.deg2rad([88, 70, -82, 0, 47, 1])
        path = joint_path(start, end, 2.)
        np.testing.assert_allclose(path[0], start)
        np.testing.assert_allclose(path[-1], end)
        halfway = path[len(path) // 2]
        self.assertAlmostEqual(halfway[1], end[1], places=6)  # J2 arrived long ago.
        self.assertAlmostEqual(halfway[2], end[2], places=6)
        self.assertLess(abs(halfway[4] - (start[4] + end[4]) / 2), np.deg2rad(2))

    def test_path_predicts_the_deviation_measured_on_the_arm(self):
        # Segment a2a37cd3 logged max_reference_deviation=3.47-3.69 degrees.
        start = np.deg2rad([89.9, 68.1, -88.4, 0.0, 67.8, 0.0])
        end = np.deg2rad([88.5, 70.3, -82.5, -0.9, 47.2, 1.0])
        delta = end - start
        deviation = 0.
        for q in joint_path(start, end, .2):
            u = np.clip((q - start) @ delta / (delta @ delta), 0, 1)
            deviation = max(deviation, np.max(np.abs(q - (start + u * delta))))
        self.assertAlmostEqual(np.rad2deg(deviation), 3.6, delta=.3)

    def test_the_drop_seen_on_the_arm_is_detected(self):
        from arm_only_plan_place import MAX_DIP, path_dip
        start = np.deg2rad([89.9, 68.1, -88.4, 0.0, 67.8, 0.0])
        end = np.deg2rad([88.5, 70.3, -82.5, -0.9, 47.2, 1.0])
        self.assertAlmostEqual(path_dip(self.chain, joint_path(start, end, 2.)), .045, delta=.005)
        self.assertGreater(path_dip(self.chain, joint_path(start, end, 2.)), MAX_DIP)

    def test_new_place_observation_descends_to_every_table_height(self):
        from arm_only_plan_place import MAX_DIP, path_dip
        observation = np.deg2rad(PROFILES['place']['joint_degrees'])
        camera_height = (self.chain.forward(observation) @ camera.flange_to_camera())[2, 3]
        self.assertGreater(camera_height, .55)
        for joints in ([88., 70., -89., 0., 47., 1.], [88., 90., -90., 0., 60., 0.]):
            self.assertLessEqual(path_dip(self.chain, joint_path(observation, np.deg2rad(joints), 2.)), MAX_DIP)


class GeometryTests(Fixture):
    def test_rotated_square_object_is_gripped_across_its_faces(self):
        # The original failure: a yawed cube got a base-aligned box the jaws hit.
        scene = overhead((slice(0), slice(0)))
        y, x = np.indices(scene['mask'].shape)
        angle = np.deg2rad(37)
        u = (x - 320) * np.cos(angle) + (y - 240) * np.sin(angle)
        v = -(x - 320) * np.sin(angle) + (y - 240) * np.cos(angle)
        half = pixels(.04) / 2
        scene['mask'] = (np.abs(u) < half) & (np.abs(v) < half)
        scene['depth_m'][scene['mask']] = .45 - .035
        geometry = estimate_geometry(scene)
        self.assertAlmostEqual(geometry['width'], .04, delta=.004)
        folded = np.rad2deg(geometry['yaw']) % 90
        self.assertLess(min(abs(folded - 37), abs(folded - 53)), 4)
        plan = self.plan(scene)
        self.assertLessEqual(plan['grasp_tilt_degrees'], 20)

    def test_tilted_table_does_not_make_object_taller_or_the_table_clutter(self):
        scene = overhead(centered(.20, .04), tilt_degrees=3.5)
        geometry = estimate_geometry(scene)
        self.assertLess(np.rad2deg(np.arccos(geometry['normal'][2])), 5)
        self.assertAlmostEqual(geometry['height'], .035, delta=.006)
        self.assertIsNone(visible_clutter(geometry))

    def test_length_is_unlimited_and_only_the_grip_width_counts(self):
        plan = self.plan(overhead(centered(.36, .03)))
        self.assertGreater(plan['object_extent_base_m'][0], .34)
        self.assertLess(plan['expected_width_m'], .04)

    def test_hammer_is_held_across_the_handle_not_the_wide_head(self):
        rows, cols = centered(.30, .03)
        scene = overhead((rows, cols))
        head = (slice(240 - pixels(.10) // 2, 240 + pixels(.10) // 2), slice(cols.start, cols.start + pixels(.04)))
        scene['mask'][head] = True
        scene['depth_m'][scene['mask']] = .45 - .035
        geometry = estimate_geometry(scene)
        self.assertGreater(geometry['width'], MAX_GRIP_WIDTH)
        self.assertTrue(any(s['width'] < .04 for s in grip_slices(geometry)))
        self.assertLess(self.plan(scene)['expected_width_m'], .04)

    def test_object_wider_than_the_gripper_everywhere_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'gripper opening'):
            grasp_candidates(estimate_geometry(overhead(centered(.12, .11))))

    def test_candidates_prefer_upright_centre_grips_and_include_tilts(self):
        geometry = estimate_geometry(overhead(centered(.20, .04)))
        candidates = grasp_candidates(geometry)
        self.assertEqual(candidates[0]['tilt'], 0)
        self.assertEqual(candidates[0]['offset'], 0)
        self.assertEqual(max(c['tilt'] for c in candidates), 60)
        self.assertGreater(len(candidates), 100)

    def test_tall_object_is_not_limited_by_the_old_height_cap(self):
        geometry = estimate_geometry(overhead(centered(.05, .05), height=.15))
        self.assertAlmostEqual(geometry['height'], .15, delta=.006)


class SearchTests(Fixture):
    def world(self, geometry, clutter=None):
        client_id, arm = self.collision
        world = World(client_id, arm, geometry['center_base'], geometry['normal'], clutter=clutter,
                      target=target_columns(geometry))
        world.carry_box(geometry['extents'])
        self.addCleanup(world.close)
        return world

    def test_jaws_closed_over_the_object_are_detected(self):
        geometry = estimate_geometry(overhead(centered(.05, .05)))
        solved, _ = search_grasps(self.chain, self.world(geometry), OBSERVATION, geometry, Timings('/dev/null/x'))
        with self.assertRaisesRegex(RuntimeError, 'arm hits target'):
            self.world(geometry).check('narrow', solved['joints'], .005)

    def test_object_beyond_vertical_reach_gets_a_tilted_grasp(self):
        near = estimate_geometry(overhead(centered(.05, .03), shift=(0., -.48)))
        far = estimate_geometry(overhead(centered(.05, .03), shift=(0., -.64)))
        solved, _ = search_grasps(self.chain, self.world(near), OBSERVATION, near, Timings('/dev/null/x'))
        self.assertEqual(solved['tilt'], 0)
        solved, summary = search_grasps(self.chain, self.world(far), OBSERVATION, far, Timings('/dev/null/x'))
        self.assertGreater(solved['tilt'], 0)
        self.assertGreater(summary['rejected']['unreachable'], 0)

    def test_nothing_feasible_reports_counts_and_reasons(self):
        geometry = estimate_geometry(overhead(centered(.05, .03)))
        center = geometry['center_base']
        clutter = cuboid_mesh([center + [-.2, -.2, .02]], [center + [.2, .2, .03]])
        with self.assertRaisesRegex(RuntimeError, 'no feasible grasp after .*clutter'):
            search_grasps(self.chain, self.world(geometry, clutter), OBSERVATION, geometry, Timings('/dev/null/x'))


class LinkTests(Fixture):
    def setUp(self):
        from arm_only_plan_server import make_server
        self.server = make_server(0, self.session)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.shutdown)
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def test_framing_round_trip_and_rejection(self):
        meta, payload = protocol.unframe(protocol.frame(dict(kind='grasp'), b'abc'))
        self.assertEqual((meta, payload), (dict(kind='grasp'), b'abc'))
        for bad in (b'', b'\x00\x00', b'\xff\xff\xff\xffabc'):
            with self.assertRaises(ValueError):
                protocol.unframe(bad)

    def test_only_loopback_is_accepted(self):
        with self.assertRaisesRegex(ValueError, 'loopback'):
            client.request('http://192.168.1.5:8604', '/ready')

    def test_unreachable_planner_names_the_fix(self):
        with self.assertRaisesRegex(RuntimeError, 'tunnel'):
            client.ready('http://127.0.0.1:9')

    def test_remote_grasp_writes_a_plan_bound_to_this_capture(self):
        scene = overhead(centered(.20, .04))
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, DOG_PIPER_PLAN_URL=self.url):
            directory = Path(directory)
            np.savez_compressed(directory / 'observation.npz', **scene)
            client.ready()
            client.plan('grasp', directory / 'observation.npz', directory / 'grab.json')
            plan = json.loads((directory / 'grab.json').read_text())
            self.assertEqual(plan['planned_on'], 'pc')
            self.assertEqual(plan['capture_path'], str((directory / 'observation.npz').resolve()))
            self.assertEqual(plan['captured_at'], 100.)
            self.assertIn('round_trip_s', json.loads((directory / 'grab_timing.json').read_text()))

    def test_remote_plan_for_another_capture_is_refused(self):
        scene = overhead(centered(.20, .04))
        reply = dict(protocol=client.PROTOCOL, plan=dict(source='fresh_named_sam3_rgbd', captured_at=1.))
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, DOG_PIPER_PLAN_URL=self.url), \
                patch.object(client, 'request', return_value=reply):
            directory = Path(directory)
            np.savez_compressed(directory / 'observation.npz', **scene)
            with self.assertRaisesRegex(RuntimeError, 'another observation'):
                client.plan('grasp', directory / 'observation.npz', directory / 'grab.json')
            self.assertFalse((directory / 'grab.json').exists())

    def test_planning_failure_reaches_the_board_as_its_reason(self):
        scene = overhead(centered(.12, .11))
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, DOG_PIPER_PLAN_URL=self.url):
            directory = Path(directory)
            np.savez_compressed(directory / 'observation.npz', **scene)
            with self.assertRaisesRegex(RuntimeError, 'gripper opening'):
                client.plan('grasp', directory / 'observation.npz', directory / 'grab.json')

    def test_place_does_not_trust_the_pc_clock(self):
        import arm_only_plan_server as server
        from test_table_place import GRASP, tabletop
        scene = dict(tabletop(), captured_at=time.time() + 3600.)  # PC clock an hour behind.
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, DOG_PIPER_PLAN_URL=self.url), \
                patch.object(client.time, 'time', return_value=scene['captured_at'] + 1.):
            directory = Path(directory)
            np.savez_compressed(directory / 'table.npz', **scene)
            (directory / 'grab.json').write_text(json.dumps(GRASP))
            client.plan('place', directory / 'table.npz', directory / 'place.json', grasp_plan=directory / 'grab.json')
            self.assertEqual(json.loads((directory / 'place.json').read_text())['planned_on'], 'pc')

    def test_remote_switch_plan_preserves_part_and_board_calibration(self):
        from test_switch_press import rocker
        from arm_only_switch_contract import load_settings, validate_switch_plan
        scene = rocker()
        scene['T_camera'] = np.array([[0., 0., 1., -.06], [-1., 0., 0., 0.],
                                     [0., -1., 0., .42], [0., 0., 0., 1.]])
        scene['joints_rad'] = np.deg2rad([0, 60, -60, 0, 0, 0])
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, DOG_PIPER_PLAN_URL=self.url):
            directory = Path(directory)
            capture, output = directory / 'switch.npz', directory / 'switch.json'
            np.savez_compressed(capture, **scene)
            settings = load_settings()
            client.plan('switch', capture, output, part='lower', switch_settings=settings)
            plan = json.loads(output.read_text())
            validate_switch_plan(plan, settings, 'lower')
            self.assertLess(plan['press_point_base_m'][2], .41)
            with patch.object(client, 'request', return_value=dict(protocol=protocol.PROTOCOL, plan=dict(plan, part='upper'))):
                output.unlink()
                with self.assertRaisesRegex(ValueError, 'selected part'):
                    client.plan('switch', capture, output, part='lower', switch_settings=settings)
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
