"""Observe one rocker, preview and optionally execute one confirmed short press."""
import json
import time
from pathlib import Path

import numpy as np

from arm_only_camera import flange_transform
from arm_only_events import emit
from arm_only_observe import CAN_CHANNEL, follow_joint_segment, wait_feedback
from arm_only_perception import capture_object, capture_rgbd, warm_up_camera
from arm_only_plan_client import plan as request_plan
from arm_only_switch_contract import MAX_AGE, load_settings, validate_switch_plan


def fresh_feedback(feedback, name):
    if feedback is None:
        raise RuntimeError(f'missing {name} feedback for switch contact guard')
    age = time.time() - float(getattr(feedback, 'timestamp', 0.))
    if not np.isfinite(age) or not 0 <= age <= .25:
        raise RuntimeError(f'stale {name} feedback for switch contact guard')
    return feedback


def check_closed_empty(effector):
    feedback = effector.get_gripper_status()
    if feedback is None:
        raise RuntimeError('switch needs closed empty jaws; missing gripper feedback')
    values = np.array([feedback.msg.value, feedback.msg.force], dtype=float)
    if not np.isfinite(values).all() or not -.002 <= values[0] <= .002:
        raise RuntimeError('switch needs closed empty jaws; place any held object and close the empty gripper first')
    fresh_feedback(feedback, 'gripper')


def check_tip(flange_pose, plan, settings):
    transform = flange_transform(flange_pose)
    tip = transform[:3, 3] + transform[:3, :3] @ settings['tool_tip_flange_m']
    offset = tip - plan['press_point_base_m']
    normal = np.asarray(plan['normal_base'])
    depth = float(offset @ normal)
    lateral = np.linalg.norm(offset - normal * depth)
    if depth < -settings['press_depth_m'] - .002 or (depth < .012 and lateral > plan['safe_radius_m']):
        raise RuntimeError('switch contact guard: tip left selected region or exceeded press depth')
    return tip


def connect_arm():
    from pyAgxArm import AgxArmFactory, create_agx_arm_config
    robot = AgxArmFactory.create_arm(create_agx_arm_config(
        robot='piper', comm='can', channel=CAN_CHANNEL, bitrate=1000000, auto_connect=True))
    try:
        effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        robot.connect(start_read_thread=True)
        wait_feedback(robot, effector)
        if not robot.is_ok() or not effector.is_ok():
            raise RuntimeError('switch arm or gripper feedback unavailable')
        enabled = robot.get_joints_enable_status_list()
        if len(enabled) != 6 or not all(enabled):
            raise RuntimeError('switch requires all six joints already enabled')
        fresh_feedback(robot.get_joint_angles(), 'joint')
        fresh_feedback(robot.get_flange_pose(), 'flange')
        check_closed_empty(effector)
        return robot, effector
    except BaseException:
        robot.disconnect()
        raise


def execute_plan(plan, settings, part):
    validate_switch_plan(plan, settings, part, execute=True)
    robot, effector = connect_arm()
    try:
        def monitor():
            enabled = robot.get_joints_enable_status_list()
            if not effector.is_ok() or len(enabled) != 6 or not all(enabled):
                raise RuntimeError('switch lost enabled arm/gripper feedback')
            check_closed_empty(effector)
            fresh_feedback(robot.get_joint_angles(), 'joint')
            flange = fresh_feedback(robot.get_flange_pose(), 'flange')
            return check_tip(flange.msg, plan, settings)

        current = np.asarray(plan['observation_joints_rad'])
        # Keep the observation time and start-pose guard before the first command.
        validate_switch_plan(plan, settings, part, execute=True)
        robot.set_speed_percent(5)
        path = plan['press_path_joints_rad']
        stages = [('switch_approach', path[0], None)]
        stages += [('switch_press', q, p) for q, p in zip(path[1:], plan['press_tip_path_base_m'][1:])]
        stages += [('switch_retreat', q, None) for q in path[-2::-1]]
        stages += [('switch_observation', plan['observation_joints_rad'], None)]
        for phase, target, expected in stages:
            print('move', phase, flush=True)
            if phase == 'switch_press':
                validate_switch_plan(plan, settings, part, execute=True)
            current = follow_joint_segment(robot, current, target, timeout=20.,
                tolerance_degrees=.05, monitor=monitor)
            if phase == 'switch_press':
                if np.linalg.norm(monitor() - expected) > .002:
                    # The completed segment is already holding its measured endpoint.
                    raise RuntimeError('switch contact guard: tip did not reach the planned press step')
    finally:
        robot.disconnect()


def run_switch(part, run_dir, *, execute=False):
    settings = load_settings(execute=execute)
    if part not in ('upper', 'lower'):
        raise ValueError('switch part must be upper or lower')
    if execute:
        robot, _ = connect_arm()
        robot.disconnect()
    warm_up_camera()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    capture, output = run_dir / 'observation.npz', run_dir / 'switch.json'
    capture_object('light switch rocker', capture)
    request_plan('switch', capture, output, part=part, switch_settings=settings)
    plan = json.loads(output.read_text())
    validate_switch_plan(plan, settings, part, execute=execute)
    if not execute:
        result = dict(status='preview_only', part=part, hardware_motion=False,
                      calibrated=settings['calibrated'], light_state='unverified')
    else:
        remaining = max(0., MAX_AGE - (time.time() - plan['captured_at']))
        emit('switch_confirmation', part=part, point=plan['press_point_base_m'],
             press_depth_m=settings['press_depth_m'], remaining_s=remaining)
        answer = input(f"按压{'上' if part == 'upper' else '下'}半部，行程 {settings['press_depth_m'] * 1000:.1f} mm。"
                       '核对区域、末端与现场后输入 PRESS；其他输入取消：')
        if answer.strip() != 'PRESS':
            print('SWITCH_CANCELLED: no arm motion commanded', flush=True)
            return
        # A changed calibration invalidates the displayed plan.
        settings = load_settings(execute=True)
        execute_plan(plan, settings, part)
        from PIL import Image
        try:
            scene, _ = capture_rgbd()
            Image.fromarray(scene['rgb']).save(run_dir / 'after.png')
        except RuntimeError as error:
            print(f'After-press image unavailable: {error}', flush=True)
        result = dict(status='pressed_returned_to_observation', part=part,
                      light_state='unverified', message='已完成按压并撤回；灯状态未确认')
    (run_dir / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    emit('result', result=result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
