"""Execute an operator-confirmed fresh observed-table placement plan."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from arm_only_observe import CAN_CHANNEL
from pyAgxArm import AgxArmFactory, create_agx_arm_config

from arm_only_observe import follow_joint_segment, wait_feedback
from arm_only_plan_client import validate_place_plan


def held_object(effector, limits=(.003, .095), *, empty_run=False):
    state = effector.get_gripper_status()
    if state is None:
        raise RuntimeError("missing gripper feedback")
    width, force = float(state.msg.value), float(state.msg.force)
    if not np.isfinite([width, force]).all() or not -.002 <= width <= .10:
        raise RuntimeError("invalid gripper feedback")
    width = max(0., width)
    if empty_run:
        if .003 < width < .095 and abs(force) >= .2:
            raise RuntimeError("empty-run requested but gripper may hold an object")
        return width, force
    if not (limits[0] < width < limits[1] and abs(force) >= .2):
        raise RuntimeError(f"held object not confirmed: {width:.4f}m, {force:.3f}N")
    return width, force


def open_gripper(effector, width=.06):
    effector.move_gripper_m(value=width, force=2.0)
    return width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--empty-run", action="store_true", help="explicit empty-gripper rehearsal")
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    validate_place_plan(plan, max_age=600. if args.empty_run else 120.)
    observe = np.asarray(plan["observation_joints_rad"], dtype=float)
    release = np.asarray(plan["release_joints_rad"], dtype=float)
    if any(q.shape != (6,) or not np.isfinite(q).all() for q in (observe, release)):
        raise ValueError("invalid joint plan")
    if not args.execute:
        print(json.dumps({"phases": ["verify_grip", "release_point", "open", "observation", "untwist_j1", "home"],
                          "release_deg": np.rad2deg(release).round(2).tolist(),
                          "place_point_base_m": plan["place_point_base_m"]}))
        return

    robot = AgxArmFactory.create_arm(create_agx_arm_config(
        robot="piper", comm="can", channel=CAN_CHANNEL, bitrate=1000000, auto_connect=True))
    effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
    try:
        robot.connect(start_read_thread=True)
        wait_feedback(robot, effector)
        if not robot.is_ok() or not effector.is_ok():
            raise RuntimeError("arm or gripper communication unavailable")
        feedback = robot.get_joint_angles()
        if feedback is None or np.max(np.abs(np.asarray(feedback.msg) - observe)) > np.deg2rad(.5):
            raise RuntimeError("arm is not at planned place observation pose")
        if args.empty_run and not all(robot.get_joints_enable_status_list()):
            for _ in range(100):
                if robot.enable(joint_index=255):
                    break
                time.sleep(0.05)
            else:
                raise TimeoutError("arm enable failed")
            if not all(robot.get_joints_enable_status_list()):
                raise RuntimeError("arm joints are not enabled")
        validate_place_plan(plan, max_age=600. if args.empty_run else 120.)
        limits = (plan.get("grip_min_width_m", .003), plan.get("grip_max_width_m", .095))
        print("initial_grip", held_object(effector, limits, empty_run=args.empty_run), flush=True)
        robot.set_speed_percent(10)
        print("move release_point", flush=True)
        actual = follow_joint_segment(robot, observe, release, timeout=40)
        print("reached release_point", np.rad2deg(actual).round(2).tolist(), flush=True)
        width, force = held_object(effector, limits, empty_run=args.empty_run)
        print("grip_at_release", width, force, flush=True)
        # Never strand a held object at the release pose over an opening margin.
        opening = plan["gripper_open_m"] if args.empty_run else min(.095, max(plan["gripper_open_m"], width + .015))
        print("open_at_release", open_gripper(effector, opening), flush=True)
        time.sleep(1.5)
        print("move observation", flush=True)
        follow_joint_segment(robot, release, observe, timeout=40)
        print("reached observation", flush=True)
        untwisted = observe.copy()
        untwisted[0] = 0.0
        print("move untwist_j1", flush=True)
        follow_joint_segment(robot, observe, untwisted, timeout=40)
        print("reached untwist_j1", flush=True)
        print("move home", flush=True)
        follow_joint_segment(robot, untwisted, np.zeros(6), timeout=40)
        print("reached home; release commanded, physical table support not sensed", flush=True)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
