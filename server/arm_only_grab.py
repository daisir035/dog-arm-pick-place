"""Recognize a named object, plan a fresh grasp and pick it up, without dog commands."""

import json
import time

import numpy as np

from arm_only_observe import follow_joint_segment, open_arm, SPEED
from arm_only_perception import capture_object, validate_name
from arm_only_plan_client import plan as request_plan

CLOSE_S = 1.5


def fresh_plan(object_name, run_dir):
    object_name = validate_name(object_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    capture, plan = run_dir / "observation.npz", run_dir / "grab.json"
    capture_object(object_name, capture)
    request_plan("grasp", capture, plan)
    return plan


def gripper_feedback(effector):
    feedback = effector.get_gripper_status()
    return (None, None) if feedback is None else (float(feedback.msg.value), float(feedback.msg.force))


def close_on_object(effector, force_N):
    """Close until the set force holds with the jaws stopped, or CLOSE_S passes.

    Only ends the wait early; an empty close still continues the workflow.
    """
    deadline = time.monotonic() + CLOSE_S
    previous, settled = None, 0
    while time.monotonic() < deadline:
        effector.move_gripper_m(value=0.0, force=force_N)  # Re-sent like the former grip-confirmation loop.
        time.sleep(.05)
        width, force = gripper_feedback(effector)
        stopped = width is not None and previous is not None and abs(width - previous) < .0005
        settled = settled + 1 if stopped and abs(force) >= .8 * force_N else 0
        if settled >= 2:
            return
        previous = width


def grab(object_name, run_dir):
    """Observe, plan, grasp and return to the observation pose; returns the plan."""
    plan_path = fresh_plan(object_name, run_dir)
    plan = json.loads(plan_path.read_text())
    observation, grasp = (np.asarray(plan[f"{name}_joints_rad"], dtype=float) for name in ("observation", "grasp"))
    robot, effector = open_arm(gripper=True)
    try:
        if np.max(np.abs(np.asarray(robot.get_joint_angles().msg) - observation)) > np.deg2rad(.5):
            raise RuntimeError("arm moved away from planned observation pose")
        robot.set_speed_percent(SPEED)
        effector.move_gripper_m(value=plan["gripper_open_m"], force=2.0)
        print("gripper_open", gripper_feedback(effector), flush=True)
        print("move grasp", flush=True)
        actual = follow_joint_segment(robot, observation, grasp, timeout=40)
        print("reached grasp", np.rad2deg(actual).round(2).tolist(), flush=True)
        close_on_object(effector, plan["gripper_force_N"])
        print("grip_feedback", *gripper_feedback(effector), flush=True)
        print("move retract", flush=True)
        follow_joint_segment(robot, grasp, observation, timeout=40)
        width, force = gripper_feedback(effector)
        print("grab_retracted_to_observation", flush=True)
        (plan_path.parent / "result.json").write_text(json.dumps({"object_name": plan["object_name"],
            "status": "retracted", "plan": str(plan_path.resolve()), "width_m": width, "force_N": force}, indent=2))
    finally:
        robot.disconnect()
    return plan
