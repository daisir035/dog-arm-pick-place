"""Fresh named-object grasp and separately confirmed observed-table placement."""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np

from arm_only_observe import enable_all, follow_joint_segment, open_arm, SPEED
from arm_only_plan_client import plan as request_plan


HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


def check_services(*, segmentation):
    """Fail before any motion if the PC or its tunnel is unavailable."""
    from arm_only_plan_client import ready
    if os.environ.get("DOG_PIPER_PLAN_URL"):
        ready()
    url = os.environ.get("DOG_PIPER_SAM3_URL")
    if segmentation and url:
        from arm_only_sam3_client import RemoteSam3
        RemoteSam3(url).ready()


def carry_transition(start, stages, *, empty_run=False):
    """Follow `stages` from `start`; nothing to do when already at the last target."""
    robot, _ = open_arm()
    try:
        actual = np.asarray(robot.get_joint_angles().msg, dtype=float)
        if stages and np.max(np.abs(actual - stages[-1][1])) <= np.deg2rad(.5):
            print("already at", stages[-1][0], flush=True)
            return
        if empty_run:
            enable_all(robot)
        robot.set_speed_percent(SPEED)
        if np.max(np.abs(actual - start)) > np.deg2rad(.5):
            if not empty_run:
                raise RuntimeError("arm is not at the expected workflow start pose")
            print("EMPTY_RUN: return to workflow start from measured joints", flush=True)
            follow_joint_segment(robot, actual, start, timeout=40)
        for name, target in stages:
            print("move", name, flush=True)
            follow_joint_segment(robot, start, target, timeout=40)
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
        parser.error("--object is a grab argument; place uses the held object's recorded size")
    if args.object:
        args.object = args.object.strip()
    if not args.execute:
        phases = (["home", "raise", "grab_observation", "fresh_RGB_D", "SAM3_named_object", "grasp_search", "grasp",
                   "grab_observation", "untwist_j1", "home"] if args.action == "grab" else
                  ["place_observation", "fresh_RGB_D", "depth_support_plane",
                   "release_search", "confirm_PLACE", "release", "place_observation",
                   "untwist_j1", "home"])
        print(json.dumps({"action": args.action, "object": args.object, "phases": phases,
                          "sam3_backend": "remote" if args.action == "grab" else "depth_only",
                          "empty_run": args.empty_run, "hardware_connected": False}, ensure_ascii=False, indent=2))
        return

    home = np.zeros(6)
    from arm_only_perception import capture_object, warm_up_camera
    check_services(segmentation=args.action == "grab")
    warm_up_camera()
    state_path = RUNS / "latest_grab.json"
    if args.action == "grab":
        from arm_only_grab import grab as pick
        from arm_only_observe import move_to_observation
        move_to_observation("grab")
        run_dir = (args.run_dir or RUNS / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])).resolve()
        grab = pick(args.object, run_dir)
        observe = np.asarray(grab["observation_joints_rad"])
        untwisted = observe.copy()
        untwisted[0] = 0
        carry_transition(observe, [("untwist_j1", untwisted), ("home", home)])
        RUNS.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"object_name": args.object, "plan": str(run_dir / "grab.json")},
                                         ensure_ascii=False, indent=2))
        print("GRAB_COMPLETE_HOME: run place separately after confirming the table", flush=True)
        return

    # The planner needs the held object's measured size and its pose in the jaws.
    if not state_path.is_file():
        raise RuntimeError("placement needs the object size measured by a grasp; no grasp has been recorded")
    grasp_path = Path(json.loads(state_path.read_text())["plan"])
    profile = json.loads((HERE.parent / "shared/observation_poses.json").read_text())
    observe = np.deg2rad(profile["place"]["joint_degrees"])
    if args.empty_run:
        print("EMPTY_RUN: no object; rehearsing placement with recorded object geometry", flush=True)
    carry_transition(home, [("place_observation", observe)], empty_run=args.empty_run)
    run_dir = (args.run_dir or RUNS / (time.strftime("%Y%m%d_%H%M%S") + "_place_" + uuid.uuid4().hex[:8])).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    capture = run_dir / "table_observation.npz"
    place_path = run_dir / "place.json"
    capture_object("depth_table", capture, table_depth=True)
    request_plan("place", capture, place_path, grasp_plan=grasp_path, empty_run=args.empty_run)
    place = json.loads(place_path.read_text())
    lifetime = 600. if args.empty_run else 120.
    point = np.round(place["place_point_base_m"], 4).tolist()
    table_height = place["table_top_base_z_m"]
    from arm_only_events import emit
    emit('place_confirmation', point=point, table_height=table_height,
         tilt_degrees=place.get('release_tilt_degrees', 0),
         remaining_s=max(0., lifetime - (time.time() - float(place['captured_at']))),
         expires_at=float(place['captured_at']) + lifetime)
    answer = input(f"本次识别桌面高度 z={table_height:.4f} m，TCP 落点 {point} m，"
                   f"夹爪倾斜 {place.get('release_tilt_degrees', 0):.0f}°，物体最低角点距支撑平面约 4 cm。"
                   "确认目标桌面正确、范围清空并允许松爪。输入 PLACE 开始放置：")
    if answer.strip() != "PLACE":
        print("放置已取消；保持夹持，机械臂停在放置观察位。")
        return
    from arm_only_place import place as release
    release(place, empty_run=args.empty_run)


if __name__ == "__main__":
    main()
