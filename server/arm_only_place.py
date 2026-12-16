"""Execute an operator-confirmed fresh observed-table placement plan."""

import time

import numpy as np

from arm_only_observe import enable_all, follow_joint_segment, open_arm, SPEED


def place(plan, *, empty_run=False):
    """Release over the planned point, then return through observation to zero."""
    observe = np.asarray(plan["observation_joints_rad"], dtype=float)
    release = np.asarray(plan["release_joints_rad"], dtype=float)
    robot, effector = open_arm(gripper=True)
    try:
        if np.max(np.abs(np.asarray(robot.get_joint_angles().msg) - observe)) > np.deg2rad(.5):
            raise RuntimeError("arm is not at planned place observation pose")
        if empty_run:
            enable_all(robot)
        robot.set_speed_percent(SPEED)
        untwisted = observe.copy()
        untwisted[0] = 0.0
        print("move release_point", flush=True)
        follow_joint_segment(robot, observe, release, timeout=40)
        effector.move_gripper_m(value=plan["gripper_open_m"], force=2.0)
        print("open_at_release", plan["gripper_open_m"], flush=True)
        time.sleep(1.5)
        for name, start, target in (("observation", release, observe), ("untwist_j1", observe, untwisted),
                                    ("home", untwisted, np.zeros(6))):
            print("move", name, flush=True)
            follow_joint_segment(robot, start, target, timeout=40)
        print("reached home; release commanded, physical table support not sensed", flush=True)
    finally:
        robot.disconnect()
