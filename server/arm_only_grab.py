"""Recognize a named object and replan every grasp, without dog commands."""

import argparse
import json
import time
import uuid
from pathlib import Path

import numpy as np
from arm_only_observe import CAN_CHANNEL
from pyAgxArm import AgxArmFactory, create_agx_arm_config

from arm_only_observe import follow_joint_segment, wait_feedback
from arm_only_perception import capture_object, validate_name
from arm_only_plan_client import plan as request_plan


RUNS = Path(__file__).resolve().parents[1] / "runs"


def fresh_plan(object_name, run_dir):
    object_name = validate_name(object_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    capture, plan = run_dir / "observation.npz", run_dir / "grab.json"
    capture_object(object_name, capture)
    request_plan("grasp", capture, plan)
    return plan


def validate_fresh_plan(plan, object_name, now=None):
    now = time.time() if now is None else now
    if plan.get("source") != "fresh_named_sam3_rgbd" or plan.get("object_name") != object_name:
        raise RuntimeError("plan was not generated for this named-object observation")
    age = now - float(plan.get("captured_at", 0))
    if not 0 <= age <= 30:
        raise RuntimeError(f"observation age {age:.1f}s exceeds the 30s execution window; observe again")
    if not plan.get("collision_checks"):
        raise RuntimeError("plan has no path checks")


def gripper_width(effector):
    feedback = effector.get_gripper_status()
    if feedback is None:
        raise RuntimeError("missing gripper feedback")
    return float(feedback.msg.value), float(feedback.msg.force)


def wait_open(effector, width=.06):
    if not np.isfinite(width) or not .01 <= width <= .095:
        raise ValueError("invalid gripper opening")
    effector.move_gripper_m(value=width, force=2.0)


def close_on_object(effector, plan):
    deadline = time.monotonic() + 8
    stable_since = None
    previous = None
    while time.monotonic() < deadline:
        effector.move_gripper_m(value=0.0, force=plan["gripper_force_N"])
        width, force = gripper_width(effector)
        held = (plan["grip_min_width_m"] < width < plan["grip_max_width_m"] and abs(force) >= .2)
        if held and previous is not None and abs(width - previous) < .001:
            stable_since = time.monotonic() if stable_since is None else stable_since
            if time.monotonic() - stable_since >= .5:
                return width, force
        else:
            stable_since = None
        previous = width
        time.sleep(.1)
    raise RuntimeError(f"object grip not confirmed: width={width:.4f}m force={force:.3f}N")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object", help="SAM3 target name, for example 'red cube'")
    parser.add_argument("--plan", type=Path, help="only for resuming a grip at the original grasp pose")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume-after-close", action="store_true",
                        help="continue only lift/retract after a verified grip at grasp pose")
    args = parser.parse_args()
    if args.resume_after_close:
        if args.plan is None:
            parser.error("--resume-after-close requires --plan from that interrupted grasp")
    else:
        if not args.object or not args.object.strip():
            parser.error("--object is required for every new grasp")
        if args.plan is not None:
            parser.error("a new grasp must use fresh SAM3 localization; --plan is only for recovery")
        args.object = validate_name(args.object)
    if not args.execute:
        print(json.dumps({"object": args.object, "phases": ["fresh_RGB_D", "SAM3_named_object", "new_IK_and_collision_checks",
                          "open", "grasp", "close", "retract"], "hardware_connected": False}))
        return
    if not args.resume_after_close:
        run_dir = args.run_dir or RUNS / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
        args.plan = fresh_plan(args.object, run_dir)
    plan = json.loads(args.plan.read_text())
    if not args.resume_after_close:
        validate_fresh_plan(plan, args.object)
    targets = {name: np.asarray(plan[f"{name}_joints_rad"], dtype=float)
               for name in ("observation", "grasp")}
    if any(q.shape != (6,) or not np.isfinite(q).all() for q in targets.values()):
        raise ValueError("invalid joint plan")
    robot = AgxArmFactory.create_arm(create_agx_arm_config(
        robot="piper", comm="can", channel=CAN_CHANNEL, bitrate=1000000, auto_connect=True))
    effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
    try:
        robot.connect(start_read_thread=True)
        wait_feedback(robot, effector)
        if not robot.is_ok() or not effector.is_ok():
            raise RuntimeError("arm or gripper communication unavailable")
        joints = robot.get_joint_angles()
        flange = robot.get_flange_pose()
        if joints is None or flange is None:
            raise RuntimeError("missing arm feedback")
        robot.set_speed_percent(10)
        if args.resume_after_close:
            if np.max(np.abs(np.asarray(joints.msg) - targets["grasp"])) > np.deg2rad(.5):
                raise RuntimeError("arm moved away from planned grasp pose")
            width, force = gripper_width(effector)
            if not (plan["grip_min_width_m"] < width < plan["grip_max_width_m"] and abs(force) >= .2):
                raise RuntimeError("grip not confirmed at resume")
            print("resume_grip_feedback", width, force, flush=True)
        else:
            width, force = gripper_width(effector)
            if .003 < width < .095 and abs(force) >= .2:
                raise RuntimeError("gripper may already hold an object; do not begin a new grasp")
            if np.max(np.abs(np.asarray(joints.msg) - targets["observation"])) > np.deg2rad(.5):
                raise RuntimeError("arm moved away from planned observation pose")
            validate_fresh_plan(plan, args.object)
            wait_open(effector, plan["gripper_open_m"])
            print("gripper_open", gripper_width(effector), flush=True)
            print("move grasp", flush=True)
            actual = follow_joint_segment(robot, targets["observation"], targets["grasp"], timeout=40)
            print("reached grasp", np.rad2deg(actual).round(2).tolist(), flush=True)
            width, force = close_on_object(effector, plan)
            print("grip_feedback", width, force, flush=True)
        print("move retract", flush=True)
        follow_joint_segment(robot, targets["grasp"], targets["observation"], timeout=40)
        width, force = gripper_width(effector)
        if not (plan["grip_min_width_m"] < width < plan["grip_max_width_m"] and abs(force) >= .2):
            raise RuntimeError("object retention lost during retraction")
        print("grab_retracted_to_observation", flush=True)
        (args.plan.parent / "result.json").write_text(json.dumps({"object_name": plan["object_name"],
            "status": "retracted_holding", "plan": str(args.plan.resolve()), "width_m": width, "force_N": force}, indent=2))
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
