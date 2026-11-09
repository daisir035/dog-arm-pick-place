"""Fresh named-object grasp and separately confirmed observed-table placement."""

import argparse
import json
import os
import runpy
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from arm_only_observe import CAN_CHANNEL

from arm_only_observe import follow_joint_segment, wait_feedback
from arm_only_plan_client import plan as request_plan, validate_place_plan


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


def run(script, *arguments):
    """Run one stage in this process; a new interpreter costs the board seconds."""
    path = str(HERE / script)
    previous, sys.argv = sys.argv, [path, *map(str, arguments)]
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as error:
        if error.code in (None, 0):
            return
        if isinstance(error.code, str):
            print(error.code, file=sys.stderr, flush=True)
        raise subprocess.CalledProcessError(error.code if isinstance(error.code, int) else 1, [sys.executable, path]) from None
    finally:
        sys.argv = previous


def check_services(*, segmentation):
    """Fail before any motion if the PC or its tunnel is unavailable."""
    from arm_only_plan_client import ready
    if os.environ.get("DOG_PIPER_PLAN_URL"):
        ready()
    url = os.environ.get("DOG_PIPER_SAM3_URL")
    if segmentation and url:
        from arm_only_sam3_client import RemoteSam3
        RemoteSam3(url).ready()


def carry_transition(start, stages, grip_limits=(.003, .095), *, empty_run=False):
    from pyAgxArm import AgxArmFactory, create_agx_arm_config

    robot = AgxArmFactory.create_arm(create_agx_arm_config(
        robot="piper", comm="can", channel=CAN_CHANNEL, bitrate=1000000, auto_connect=True))
    effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)

    def check_grip():
        from arm_only_place import held_object
        width, force = held_object(effector, grip_limits, empty_run=empty_run)
        print("empty_run_feedback" if empty_run else "carry_feedback", width, force, flush=True)

    try:
        robot.connect(start_read_thread=True)
        wait_feedback(robot, effector)
        feedback = robot.get_joint_angles()
        if not robot.is_ok() or feedback is None:
            raise RuntimeError("arm feedback unavailable")
        actual_start = np.asarray(feedback.msg)
        start_mismatch = np.max(np.abs(actual_start - start)) > np.deg2rad(.5)
        if start_mismatch and not empty_run:
            raise RuntimeError("arm is not at the expected workflow start pose")
        if empty_run and not all(robot.get_joints_enable_status_list()):
            for _ in range(100):
                if robot.enable(joint_index=255):
                    break
                time.sleep(0.05)
            else:
                raise TimeoutError("arm enable failed")
            if not all(robot.get_joints_enable_status_list()):
                raise RuntimeError("arm joints are not enabled")
        check_grip()
        robot.set_speed_percent(10)
        if start_mismatch:
            print("EMPTY_RUN: return to workflow start from measured joints", flush=True)
            follow_joint_segment(robot, actual_start, start, timeout=40)
            check_grip()
        for name, target in stages:
            print("move", name, flush=True)
            follow_joint_segment(robot, start, target, timeout=40)
            check_grip()
            print("reached", name, flush=True)
            start = target
    finally:
        robot.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("grab", "place", "switch"))
    parser.add_argument("--part", choices=("upper", "lower"), help="switch only: select rocker half")
    parser.add_argument("--plan-only", action="store_true", help="switch only: fresh observation and planning without motion")
    parser.add_argument("--object", help="required for grab; SAM3 name such as 'red cube'")
    parser.add_argument("--run-dir", type=Path, help="save this grasp observation, plan and result here")
    parser.add_argument("--empty-run", action="store_true", help="place only: rehearse without an object")
    parser.add_argument("--execute", action="store_true", help="command real hardware")
    args = parser.parse_args()
    if args.action == 'switch':
        if args.part is None or args.object is not None or args.empty_run or (args.plan_only and args.execute):
            parser.error('switch requires --part upper/lower; --object, --empty-run and plan-only execution are invalid')
        if not args.execute and not args.plan_only:
            print(json.dumps(dict(action='switch', part=args.part, hardware_connected=False,
                phases=['current_pose', 'fresh_RGB_D', 'SAM3_rocker', 'switch_plan', 'confirm_PRESS',
                        'approach', 'press_once', 'retreat', 'current_pose', 'after_image'])))
            return
        from arm_only_switch import run_switch
        check_services(segmentation=True)
        run_dir = args.run_dir or RUNS / (time.strftime('%Y%m%d_%H%M%S') + '_switch_' + uuid.uuid4().hex[:8])
        run_switch(args.part, run_dir, execute=args.execute)
        return
    if args.part is not None or args.plan_only:
        parser.error('--part and --plan-only are switch arguments')
    if args.empty_run and args.action != "place":
        parser.error("--empty-run is only supported for place")
    if args.action == "grab" and (not args.object or not args.object.strip()):
        parser.error("grab requires --object, for example --object 'red cube'")
    if args.action == "place" and args.object is not None:
        parser.error("--object is a grab argument; place uses the held object's recorded state")
    if args.object:
        args.object = args.object.strip()
    if not args.execute:
        phases = (["home", "raise", "grab_observation", "fresh_RGB_D", "SAM3_named_object", "grasp_search", "grasp",
                   "grab_observation", "untwist_j1", "home_holding"] if args.action == "grab" else
                  ["verify_home_and_grip", "place_observation", "fresh_RGB_D", "depth_support_plane",
                   "release_search", "confirm_PLACE", "release", "place_observation",
                   "untwist_j1", "home"])
        print(json.dumps({"action": args.action, "object": args.object, "phases": phases,
                          "sam3_backend": ("remote" if os.environ.get("DOG_PIPER_SAM3_URL") else "local") if args.action == "grab" else "depth_only",
                          "empty_run": args.empty_run, "hardware_connected": False}, ensure_ascii=False, indent=2))
        return

    home = np.zeros(6)
    from arm_only_perception import capture_object, warm_up_camera
    check_services(segmentation=args.action == "grab")
    warm_up_camera()
    if args.action == "grab":
        # A new grasp must not begin by opening a gripper that already holds a cube.
        from pyAgxArm import AgxArmFactory, create_agx_arm_config
        robot = AgxArmFactory.create_arm(create_agx_arm_config(
            robot="piper", comm="can", channel=CAN_CHANNEL, bitrate=1000000, auto_connect=True))
        effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        try:
            robot.connect(start_read_thread=True)
            wait_feedback(robot, effector)
            state = effector.get_gripper_status()
            if state is None:
                raise RuntimeError("missing gripper feedback")
            if .003 < state.msg.value < .095 and abs(state.msg.force) >= .2:
                raise RuntimeError("gripper may already hold an object; complete placement first")
        finally:
            robot.disconnect()
        run("arm_only_observe.py", "grab", "--execute")
        run_dir = (args.run_dir or RUNS / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])).resolve()
        run("arm_only_grab.py", "--object", args.object, "--run-dir", run_dir, "--execute")
        grab = json.loads((run_dir / "grab.json").read_text())
        observe = np.asarray(grab["observation_joints_rad"])
        untwisted = observe.copy()
        untwisted[0] = 0
        carry_transition(observe, [("untwist_j1", untwisted), ("home", home)],
                         (grab["grip_min_width_m"], grab["grip_max_width_m"]))
        RUNS.mkdir(parents=True, exist_ok=True)
        (RUNS / "latest_grab.json").write_text(json.dumps({"object_name": args.object,
            "status": "home_holding", "plan": str(run_dir / "grab.json")}, ensure_ascii=False, indent=2))
        print("GRAB_COMPLETE_HOME_HOLDING: run place separately after confirming the table", flush=True)
    else:
        state_path = RUNS / "latest_grab.json"
        if not state_path.is_file():
            raise RuntimeError("automatic placement needs the latest successful grasp and object dimensions")
        state = json.loads(state_path.read_text())
        if state.get("status") not in ("home_holding", "released_home", "place_observing"):
            raise RuntimeError("previous motion is incomplete; inspect actual pose before retrying placement")
        grasp_path = Path(state["plan"])
        grasp = json.loads(grasp_path.read_text())
        limits = (grasp["grip_min_width_m"], grasp["grip_max_width_m"])
        profile = json.loads((HERE.parent / "shared/observation_poses.json").read_text())
        observe = np.deg2rad(profile["place"]["joint_degrees"])
        transition_options = {"empty_run": True} if args.empty_run else {}
        if args.empty_run:
            print("EMPTY_RUN: no object; rehearsing placement with recorded object geometry", flush=True)
        if state["status"] in ("home_holding", "released_home"):
            # Completion is not a permanent lock. Verify the real home pose,
            # enabled joints and retained object before starting another cycle.
            # Failed preflight must not turn a completed cycle into interrupted.
            carry_transition(home, [], limits, **transition_options)
            state["status"] = "place_transition"
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
            carry_transition(home, [("place_observation", observe)], limits, **transition_options)
            state["status"] = "place_observing"
            state["place_observation_joints_rad"] = observe.tolist()
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        else:
            # A cancelled or failed perception can retry without moving again.
            previous = np.asarray(state.get("place_observation_joints_rad", observe), dtype=float)
            stages = [] if np.allclose(previous, observe, atol=1e-6) else [("adjust_place_observation", observe)]
            carry_transition(previous, stages, limits, **transition_options)
            state["place_observation_joints_rad"] = observe.tolist()
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        run_dir = (args.run_dir or RUNS / (time.strftime("%Y%m%d_%H%M%S") + "_place_" + uuid.uuid4().hex[:8])).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        capture = run_dir / "table_observation.npz"
        place_path = run_dir / "place.json"
        # Not run(): that would execute a second copy of the module, which cannot
        # see the warm camera this process already holds open.
        capture_object("depth_table", capture, table_depth=True)
        request_plan("place", capture, place_path, grasp_plan=grasp_path, empty_run=args.empty_run)
        place = json.loads(place_path.read_text())
        validate_place_plan(place, max_age=600. if args.empty_run else 120.)
        point = np.round(place["place_point_base_m"], 4).tolist()
        table_height = place["table_top_base_z_m"]
        from arm_only_events import emit
        emit('place_confirmation', point=point, table_height=table_height,
             tilt_degrees=place.get('release_tilt_degrees', 0),
             remaining_s=max(0., (600. if args.empty_run else 120.) - (time.time() - float(place['captured_at']))),
             expires_at=float(place['captured_at']) + (600. if args.empty_run else 120.))
        answer = input(f"本次识别桌面高度 z={table_height:.4f} m，TCP 落点 {point} m，"
                       f"夹爪倾斜 {place.get('release_tilt_degrees', 0):.0f}°，物体最低角点距支撑平面约 4 cm。"
                       "确认目标桌面正确、范围清空并允许松爪。输入 PLACE 开始放置：")
        if answer.strip() != "PLACE":
            print("放置已取消；保持夹持，机械臂停在放置观察位。")
            return
        validate_place_plan(place, max_age=600. if args.empty_run else 120.)
        state["status"] = "placing"
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        extra = ["--empty-run"] if args.empty_run else []
        run("arm_only_place.py", "--plan", place_path, "--execute", *extra)
        if state_path.is_file():
            state["status"] = "released_home"
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"Workflow stopped at {Path(error.cmd[1]).name}; later actions were not started.", file=sys.stderr)
        raise SystemExit(error.returncode if error.returncode > 0 else 1) from None
