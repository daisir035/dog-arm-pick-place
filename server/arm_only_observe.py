"""Move PiPER to one side observation pose, without commanding the dog.

The operator must confirm the complete arm sweep is clear before --execute.
This command stops at observation; grasp and place are separate operations.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


PROFILE = Path(__file__).resolve().parents[1] / "shared/observation_poses.json"
HOME = [0.0] * 6
CAN_CHANNEL = os.environ.get("DOG_PIPER_CAN", "can0")


def wait_feedback(robot, effector=None, timeout=1.5):
    """Return as soon as the read thread has data; callers still validate the values."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (robot.get_joint_angles() is not None and robot.get_flange_pose() is not None
                and (effector is None or effector.get_gripper_status() is not None)):
            return
        time.sleep(.01)


def waypoints(current, target):
    current = np.asarray(current, dtype=float)
    target = np.asarray(target, dtype=float)
    if current.shape != (6,) or target.shape != (6,) or not np.isfinite(current).all() or not np.isfinite(target).all():
        raise ValueError("six finite joint angles required")
    raised = target.copy()
    raised[0] = 0.0
    stages = []
    if abs(current[0]) > np.deg2rad(15):
        untwisted = current.copy()
        untwisted[0] = 0.0
        stages.append(("untwist_j1", untwisted.tolist()))
    stages.extend((("home", HOME), ("raise", raised.tolist()), ("turn_j1", target.tolist())))
    return stages


def wait_for_joints(robot, target, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # PiPER position targets need a continuing command stream.
        robot.move_j(list(target))
        feedback = robot.get_joint_angles()
        if feedback is not None:
            actual = np.asarray(feedback.msg, dtype=float)
            if actual.shape == (6,) and np.isfinite(actual).all() and np.max(np.abs(actual - target)) < np.deg2rad(.5):
                return actual.tolist()
        time.sleep(0.1)
    feedback = robot.get_joint_angles()
    actual = feedback.msg if feedback is not None else None
    raise TimeoutError(f"joint target not reached: target={target}, actual={actual}")


def follow_joint_segment(robot, start, target, timeout=40.0, *, tolerance_degrees=.5, monitor=None):
    """Use native smooth MoveJ; record reference deviation for diagnostics only.

    Native joint progress need not follow the sampled straight joint line.
    Communication, finite feedback, start agreement and timeout remain checked.
    """
    start, target = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
    if not np.isfinite(tolerance_degrees) or not 0 < tolerance_degrees <= .5:
        raise ValueError('joint tolerance must be between zero and .5 degrees')
    if start.shape != (6,) or target.shape != (6,) or not np.isfinite([start, target]).all():
        raise ValueError("six finite start and target joints required")
    actual = robot.get_joint_angles()
    if (actual is None or not np.isfinite(np.asarray(actual.msg)).all()
            or np.max(np.abs(np.asarray(actual.msg) - start)) > np.deg2rad(.5)):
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
            # Configure the mode once instead of resending it on every refresh.
            robot.move_j(target.tolist())
            feedback = robot.get_joint_angles()
            if feedback is None:
                raise RuntimeError("missing joint feedback during native MoveJ")
            measured = np.asarray(feedback.msg, dtype=float)
            if measured.shape != (6,) or not np.isfinite(measured).all():
                raise RuntimeError("invalid joint feedback during native MoveJ")
            last_actual = measured
            progress = float(np.clip((measured - start) @ delta / length_squared, 0, 1)) if length_squared > 1e-12 else 0.0
            deviation = float(np.max(np.abs(measured - (start + progress * delta))))
            maximum_deviation = max(maximum_deviation, deviation)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("side", choices=("grab", "place"))
    parser.add_argument("--execute", action="store_true", help="enable and move the real arm")
    parser.add_argument("--carry", action="store_true", help="require held-object gripper feedback throughout place transition")
    args = parser.parse_args()
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    target = np.deg2rad(profile[args.side]["joint_degrees"]).tolist()
    if not args.execute:
        print(json.dumps({"side": args.side, "target_deg": profile[args.side]["joint_degrees"],
                          "phases": [name for name, _ in waypoints(HOME, target)], "hardware_connected": False}))
        return

    from pyAgxArm import AgxArmFactory, create_agx_arm_config

    cfg = create_agx_arm_config(robot="piper", comm="can", channel=CAN_CHANNEL, bitrate=1000000, auto_connect=True)
    robot = AgxArmFactory.create_arm(cfg)
    effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER) if args.carry else None
    try:
        robot.connect(start_read_thread=True)
        time.sleep(0.5)
        if not robot.is_ok():
            raise RuntimeError("arm communication unavailable")
        feedback = robot.get_joint_angles()
        if feedback is None:
            raise RuntimeError("missing initial joint feedback")
        current = np.asarray(feedback.msg, dtype=float)
        if args.carry:
            if args.side != "place":
                raise ValueError("--carry is only valid for place transition")
            grab = np.deg2rad(profile["grab"]["joint_degrees"])
            if np.max(np.abs(current - grab)) > np.deg2rad(3):
                raise RuntimeError("arm is not at grab observation pose")
            status = effector.get_gripper_status()
            if status is None or not (.015 < status.msg.value < .05 and abs(status.msg.force) >= .2):
                raise RuntimeError("held cube not confirmed")
        stages = waypoints(current, target)
        print("initial_deg", np.rad2deg(current).round(2).tolist(), flush=True)
        for _ in range(100):
            if robot.enable(joint_index=255):
                break
            time.sleep(0.05)
        else:
            raise TimeoutError("arm enable failed")
        robot.set_speed_percent(10)
        for name, joints in stages:
            print("move", name, np.rad2deg(joints).round(2).tolist(), flush=True)
            actual = wait_for_joints(robot, joints)
            print("reached", name, np.rad2deg(actual).round(2).tolist(), flush=True)
            if args.carry:
                status = effector.get_gripper_status()
                width, force = status.msg.value, status.msg.force
                print("carry_feedback", name, width, force, flush=True)
                if not (.015 < width < .05 and abs(force) >= .2):
                    raise RuntimeError(f"held cube lost during {name}")
        print("observation_reached", args.side, flush=True)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
