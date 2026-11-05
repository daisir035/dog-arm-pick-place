"""Offline named-grasp regressions. No test enables or moves physical hardware."""

import json
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from arm_only_perception import validate_name
from arm_only_sam3 import select_detection
from arm_only_plan_grasp import estimate_geometry, grasp_candidates
from arm_only_grab import fresh_plan, validate_fresh_plan
from arm_only_observe import follow_joint_segment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def synthetic_scene(shift=0.0):
    height, width = 240, 320
    depth = np.full((height, width), .5)
    mask = np.zeros_like(depth, dtype=bool)
    mask[100:140, 140:180] = True
    depth[mask] = .465
    transform = np.diag([1., -1., -1., 1.])
    transform[:3, 3] = [shift, -.35, .5]
    return dict(depth_m=depth, mask=mask, rgb=np.full((height, width, 3), [0, 0, 255], dtype=np.uint8),
                intrinsics=np.array([600., 600., 160., 120.]), T_camera=transform)


class NamedGraspTests(unittest.TestCase):
    def test_rgbd_capture_skips_bad_pair_even_after_warmup(self):
        from arm_only_perception import wait_for_synced_rgbd

        class Frame:
            def __init__(self, stamp, domain="global_time"):
                self.stamp, self.domain = stamp, domain

            def get_timestamp(self):
                return self.stamp

            def get_frame_timestamp_domain(self):
                return self.domain

        class Frames:
            def __init__(self, stamp, delta, domains=("global_time", "global_time")):
                self.color = Frame(stamp, domains[0])
                self.depth = Frame(stamp + delta, domains[1])

            def get_color_frame(self):
                return self.color

            def get_depth_frame(self):
                return self.depth

        class Pipeline:
            def __init__(self):
                self.index = 0

            def wait_for_frames(self, timeout_ms):
                self.index += 1
                # This is the original failure seam: the twelfth pair is bad.
                return Frames(self.index * 33., 180. if self.index <= 12 else .02)

        pipeline = Pipeline()
        align = SimpleNamespace(process=lambda frame: frame)
        _, _, info = wait_for_synced_rgbd(pipeline, align)
        self.assertGreaterEqual(pipeline.index, 15)
        self.assertLess(info["delta_ms"], 40)

    def test_rgbd_incompatible_domains_persistent_skew_or_repeated_frames_do_not_pass(self):
        from arm_only_perception import wait_for_synced_rgbd

        for domains, delta in ((("hardware_clock", "global_time"), .01),
                               (("global_time", "global_time"), 180.),
                               (("global_time", "global_time"), .01)):
            color = SimpleNamespace(get_timestamp=lambda: 100., get_frame_timestamp_domain=lambda: domains[0])
            depth = SimpleNamespace(get_timestamp=lambda: 100. + delta, get_frame_timestamp_domain=lambda: domains[1])
            frames = SimpleNamespace(get_color_frame=lambda: color, get_depth_frame=lambda: depth)
            pipeline = SimpleNamespace(wait_for_frames=lambda timeout_ms: frames)
            with patch("arm_only_perception.time.monotonic", side_effect=np.arange(0., 20., .1)):
                with self.assertRaisesRegex(RuntimeError, "RGB-D synchronization timeout"):
                    wait_for_synced_rgbd(pipeline, SimpleNamespace(process=lambda frame: frame), timeout=1.)

    def test_prompt_required_and_preserved(self):
        self.assertEqual(validate_name(" blue block "), "blue block")
        with self.assertRaises(ValueError):
            validate_name("  ")

    def test_no_target_or_multiple_targets_are_rejected(self):
        masks = np.ones((2, 1, 20, 20), dtype=bool)
        for scores in ([], [.2], [.9, .8]):
            with self.assertRaises(RuntimeError):
                select_detection(masks[:len(scores)], scores)
        mask, score = select_detection(masks[:1], [.9])
        self.assertEqual(mask.shape, (20, 20))
        self.assertAlmostEqual(score, .9)

    def test_geometry_uses_current_depth_and_mask_not_red_color(self):
        first = estimate_geometry(synthetic_scene())
        second = estimate_geometry(synthetic_scene(.08))
        self.assertAlmostEqual(first["height"], .035, places=5)
        self.assertAlmostEqual(first["table_z"], 0, places=5)
        self.assertAlmostEqual(second["center_xy"][0] - first["center_xy"][0], .08, places=5)
        self.assertTrue(.025 < first["width"] < .035)

    def test_invalid_target_depth_cannot_make_a_plan(self):
        scene = synthetic_scene()
        scene["depth_m"][scene["mask"]] = 0
        with self.assertRaisesRegex(RuntimeError, "depth"):
            estimate_geometry(scene)

    def test_missing_support_is_rejected(self):
        scene = synthetic_scene()
        scene["depth_m"][~scene["mask"]] = 0
        with self.assertRaisesRegex(RuntimeError, "support"):
            estimate_geometry(scene)

    def test_oversized_object_is_rejected(self):
        scene = synthetic_scene()
        scene["intrinsics"][:2] = 100
        with self.assertRaisesRegex(RuntimeError, "gripper opening"):
            grasp_candidates(estimate_geometry(scene))

    def test_new_grasp_cannot_reuse_stale_or_wrong_named_plan(self):
        plan = dict(source="fresh_named_sam3_rgbd", object_name="blue block", captured_at=100,
                    collision_checks=[dict(phase="pregrasp")])
        validate_fresh_plan(plan, "blue block", now=110)
        for name, now in (("red cube", 110), ("blue block", 131), ("blue block", 99)):
            with self.assertRaises(RuntimeError):
                validate_fresh_plan(plan, name, now=now)
        with self.assertRaises(RuntimeError):
            validate_fresh_plan(dict(plan, source="old_fixed_plan"), "blue block", now=110)

    def test_capture_and_planner_receive_prompt_before_plan_is_read(self):
        with tempfile.TemporaryDirectory() as directory, patch("arm_only_grab.capture_object") as capture, \
                patch("arm_only_grab.request_plan") as plan:
            output = fresh_plan("blue block", Path(directory))
            self.assertEqual(output.name, "grab.json")
            self.assertEqual(capture.call_args.args[0], "blue block")
            self.assertEqual(plan.call_args.args[:2], ("grasp", capture.call_args.args[1]))

    def test_cli_requires_object_before_connecting(self):
        for arguments in (("grab",), ("grab", "--object", " ")):
            result = subprocess.run([sys.executable, str(ROOT / "server/arm_only_workflow.py"), *arguments], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("requires --object", result.stderr)
        result = subprocess.run([sys.executable, str(ROOT / "server/arm_only_workflow.py"), "grab", "--object", "blue block"],
                                capture_output=True, text=True, check=True)
        preview = json.loads(result.stdout)
        self.assertEqual(preview["object"], "blue block")
        self.assertFalse(preview["hardware_connected"])
        self.assertIn("SAM3_named_object", preview["phases"])

    def test_native_joint_motion_keeps_one_endpoint_instead_of_stop_and_go(self):
        class FakeArm:
            def __init__(self):
                self.q = np.zeros(6)
                self.sent = []
                self.auto_mode = True
                self.mode_calls = []

            def is_ok(self):
                return True

            def get_joint_angles(self):
                return SimpleNamespace(msg=self.q.copy())

            def move_j(self, q):
                self.q = np.asarray(q)
                self.sent.append(self.q.copy())

            def get_auto_set_motion_mode_enabled(self):
                return self.auto_mode

            def set_auto_set_motion_mode_enabled(self, value):
                self.auto_mode = value

            def set_motion_mode(self, mode):
                self.mode_calls.append(mode)

        arm = FakeArm()
        target = np.deg2rad([90, -30, 0, 0, 20, 0])
        with patch("arm_only_observe.time.sleep"):
            follow_joint_segment(arm, np.zeros(6), target)
        np.testing.assert_allclose(arm.q, target)
        self.assertLessEqual(len(arm.sent), 4)
        for command in arm.sent:
            np.testing.assert_allclose(command, target)
        self.assertEqual(arm.mode_calls, ["j"])
        self.assertTrue(arm.auto_mode)
        with self.assertRaisesRegex(RuntimeError, "start"):
            follow_joint_segment(arm, np.zeros(6), target)

    def test_native_joint_motion_accepts_non_linear_joint_progress(self):
        target = np.deg2rad([30, 20, 0, 0, 0, 0])
        actual = np.deg2rad([3, 4, 0, 0, 0, 0])
        arm = SimpleNamespace(
            is_ok=lambda: True,
            get_joint_angles=Mock(side_effect=[SimpleNamespace(msg=q) for q in
                [np.zeros(6), actual, target, target, target]]),
            move_j=Mock(), get_auto_set_motion_mode_enabled=lambda: True,
            set_auto_set_motion_mode_enabled=Mock(), set_motion_mode=Mock())
        with patch("arm_only_observe.time.sleep"):
            result = follow_joint_segment(arm, np.zeros(6), target)
        np.testing.assert_allclose(result, target)
        for command in arm.move_j.call_args_list:
            np.testing.assert_allclose(command.args[0], target)
        self.assertEqual(arm.set_auto_set_motion_mode_enabled.call_args.args, (True,))

    def test_native_joint_motion_holds_on_timeout(self):
        arm = SimpleNamespace(
            is_ok=lambda: True, get_joint_angles=lambda: SimpleNamespace(msg=np.zeros(6)),
            move_j=Mock(), get_auto_set_motion_mode_enabled=lambda: True,
            set_auto_set_motion_mode_enabled=Mock(), set_motion_mode=Mock())
        with patch("arm_only_observe.time.sleep"), patch("arm_only_observe.time.monotonic", side_effect=[0., 2.]):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                follow_joint_segment(arm, np.zeros(6), np.deg2rad([30, 0, 0, 0, 0, 0]), timeout=1.)
        np.testing.assert_allclose(arm.move_j.call_args.args[0], np.zeros(6))

    def test_full_offline_planner_generates_new_named_object_path(self):
        scene = synthetic_scene(.02)
        scene["T_camera"][2, 3] = .469
        profile = json.loads((ROOT / "shared/observation_poses.json").read_text())
        scene.update(joints_rad=np.deg2rad(profile["grab"]["joint_degrees"]),
                     object_name="blue block", captured_at=100.0, score=.9)
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / "observation.npz"
            output = Path(directory) / "grab.json"
            np.savez_compressed(capture, **scene)
            result = subprocess.run([sys.executable, str(ROOT / "control/arm_only_plan_grasp.py"),
                                     "--capture", str(capture), "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(output.read_text())
            self.assertEqual(plan["object_name"], "blue block")
            self.assertAlmostEqual(plan["object_top_base_m"][0], .02, delta=.002)
            self.assertEqual([c["phase"] for c in plan["collision_checks"]],
                             ["approach", "retract", "untwist", "home"])
            self.assertNotIn("pregrasp_joints_rad", plan)
            scene["depth_m"][70:170, 100:138] = .36
            scene["depth_m"][70:170, 182:220] = .36
            scene["depth_m"][70:98, 138:182] = .36
            scene["depth_m"][142:170, 138:182] = .36
            np.savez_compressed(capture, **scene)
            output.unlink()
            uncluttered = subprocess.run([sys.executable, str(ROOT / "control/arm_only_plan_grasp.py"),
                                          "--capture", str(capture), "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(uncluttered.returncode, 0, uncluttered.stderr)
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
