"""Arm connection and joint motion shared by every board-side action; never commands the dog."""

import json
import os
import time
from pathlib import Path

import numpy as np


PROFILE = Path(__file__).resolve().parents[1] / "shared/observation_poses.json"
HOME = [0.0] * 6
CAN_CHANNEL = os.environ.get("DOG_PIPER_CAN", "can0")
# Travel speed for observe, grab, place and home moves; switch presses keep their own 5%.
SPEED = int(os.environ.get("DOG_PIPER_SPEED", "50"))


# Joints and flange pose each arrive as three CAN frames; until all have been
# seen, the SDK fills the missing values with zeros instead of returning None.
FEEDBACK_FRAMES = ("joint_12", "joint_34", "joint_56", "end_pose_xy", "end_pose_zrx", "end_pose_ryrz")


def feedback_complete(robot, effector=None):
    parser = getattr(robot, "_parser", None)
    return (robot.get_joint_angles() is not None and robot.get_flange_pose() is not None
            and (parser is None or all(getattr(parser, name, None) is not None for name in FEEDBACK_FRAMES))
            and (effector is None or effector.get_gripper_status() is not None))


def wait_feedback(robot, effector=None, timeout=1.5):
    """Return once every joint and flange frame has arrived; False on timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if feedback_complete(robot, effector):
            return True
        time.sleep(.01)
    return False


def open_arm(*, gripper=False):
    """Connect and wait for feedback; returns (robot, effector or None)."""
    from pyAgxArm import AgxArmFactory, create_agx_arm_config

    robot = AgxArmFactory.create_arm(create_agx_arm_config(
        robot="piper", comm="can", channel=CAN_CHANNEL, bitrate=1000000, auto_connect=True))
    effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER) if gripper else None
    robot.connect(start_read_thread=True)
    if not wait_feedback(robot, effector) or not robot.is_ok():
        robot.disconnect()
        raise RuntimeError("no arm feedback; check power, CAN wiring and the interface state")
    return robot, effector


def enable_all(robot, timeout=5.):
    """Enable every joint; returns whether anything had to be enabled."""
    def enabled():
        status = list(robot.get_joints_enable_status_list())
        return len(status) == 6 and all(status)

    if enabled():
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        robot.enable(joint_index=255)
        if enabled():
            return True
        time.sleep(.05)
    raise TimeoutError("arm joints did not enable; check the emergency stop and power")


def waypoints(current, target):
    current = np.asarray(current, dtype=float)
    target = np.asarray(target, dtype=float)
    raised = target.copy()
    raised[0] = 0.0
    stages = []
    if abs(current[0]) > np.deg2rad(15):
        untwisted = current.copy()
        untwisted[0] = 0.0
        stages.append(("untwist_j1", untwisted.tolist()))
    stages.extend((("home", HOME), ("raise", raised.tolist()), ("turn_j1", target.tolist())))
    return stages


def follow_joint_segment(robot, start, target, timeout=40.0, *, tolerance_degrees=.5, monitor=None):
    """Use native smooth MoveJ; record reference deviation for diagnostics only.

    Native joint progress need not follow the sampled straight joint line.
    Communication, start agreement and timeout remain checked.
    """
    start, target = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
    actual = robot.get_joint_angles()
    if actual is None or np.max(np.abs(np.asarray(actual.msg) - start)) > np.deg2rad(.5):
        raise RuntimeError("actual joints do not match the checked segment start")
    begun = time.monotonic()
    deadline = begun + timeout
    delta = target - start
    length_squared = float(delta @ delta)
    stable = 0
    maximum_deviation = 0.0
    last_actual = np.asarray(actual.msg, dtype=float)
    automatic_mode = robot.get_auto_set_motion_mode_enabled()
    try:
        robot.set_motion_mode("j")
        robot.set_auto_set_motion_mode_enabled(False)
        time.sleep(.05)
        while stable < 3:
            if time.monotonic() >= deadline or not robot.is_ok():
                raise RuntimeError("native MoveJ timed out or lost arm communication")
            if monitor is not None:
                monitor()
            # Refresh one unchanged endpoint, as in the successful real-arm run.
            robot.move_j(target.tolist())
            feedback = robot.get_joint_angles()
            if feedback is None:
                raise RuntimeError("missing joint feedback during native MoveJ")
            measured = np.asarray(feedback.msg, dtype=float)
            last_actual = measured
            progress = float(np.clip((measured - start) @ delta / length_squared, 0, 1)) if length_squared > 1e-12 else 0.0
            maximum_deviation = max(maximum_deviation, float(np.max(np.abs(measured - (start + progress * delta)))))
            error = float(np.max(np.abs(measured - target)))
            stable = stable + 1 if error <= np.deg2rad(tolerance_degrees) else 0
            time.sleep(.1)
        print(f"MoveJ complete: {time.monotonic() - begun:.2f}s, max_reference_deviation={np.rad2deg(maximum_deviation):.3f}deg", flush=True)
        return last_actual.tolist()
    except BaseException:
        # Override the outstanding destination with measured joints, without
        # opening the gripper, resetting the controller or disabling support.
        try:
            if robot.is_ok():
                robot.move_j(last_actual.tolist())
        except Exception:
            pass
        raise
    finally:
        robot.set_auto_set_motion_mode_enabled(automatic_mode)


def move_to_observation(side):
    """Move from wherever the arm is to the grab or place observation pose."""
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    target = np.deg2rad(profile[side]["joint_degrees"]).tolist()
    robot, _ = open_arm()
    try:
        current = np.asarray(robot.get_joint_angles().msg, dtype=float)
        print("initial_deg", np.rad2deg(current).round(2).tolist(), flush=True)
        enable_all(robot)
        robot.set_speed_percent(SPEED)
        for name, joints in waypoints(current, target):
            print("move", name, np.rad2deg(joints).round(2).tolist(), flush=True)
            current = follow_joint_segment(robot, current, joints, timeout=30)
            print("reached", name, np.rad2deg(current).round(2).tolist(), flush=True)
        print("observation_reached", side, flush=True)
    finally:
        robot.disconnect()
