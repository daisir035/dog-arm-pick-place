"""Observe one rocker, preview and optionally execute one confirmed short press."""
import json
import time
from pathlib import Path

import numpy as np

from arm_only_camera import flange_transform, flange_pose_error
from arm_only_events import emit
from arm_only_observe import follow_joint_segment, open_arm
from arm_only_perception import capture_object, capture_rgbd, warm_up_camera
from arm_only_plan_client import plan as request_plan
from arm_only_switch_contract import MAX_AGE, load_settings, validate_observation_plan, validate_switch_plan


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


def check_tip(flange_pose, plan, settings, *, contact=False):
    transform = flange_transform(flange_pose)
    tip = transform[:3, 3] + transform[:3, :3] @ settings['tool_tip_flange_m']
    offset = tip - plan['press_point_base_m']
    normal = np.asarray(plan['normal_base'])
    depth = float(offset @ normal)
    lateral = np.linalg.norm(offset - normal * depth)
    if depth < -settings['press_depth_m'] - .002 or (depth < .012 and lateral > plan['safe_radius_m']):
        raise RuntimeError('switch contact guard: tip left selected region or exceeded press depth')
    if contact:
        direction = np.asarray(plan['press_direction_base'])
        travel = float(offset @ direction)
        deviation = np.linalg.norm(offset - direction * travel)
        if (deviation > min(.002, plan['safe_radius_m']) or travel < -settings['standoff_m'] - .002
                or travel > settings['press_depth_m'] + .002):
            raise RuntimeError('switch contact guard: tip left horizontal contact line')
    return tip


def validate_cartesian_endpoints(plan, settings):
    for key, point in [('press_flange_start_pose', plan['press_tip_path_base_m'][0]),
                       ('press_flange_end_pose', plan['press_tip_path_base_m'][-1])]:
        flange = flange_transform(plan[key])
        actual = flange[:3, 3] + flange[:3, :3] @ settings['tool_tip_flange_m']
        if np.linalg.norm(actual - point) > 1e-6:
            raise ValueError('switch Cartesian endpoint does not match the calibrated contact point')
        angle = np.deg2rad(plan['tool_tilt_degrees'])
        axis = np.asarray(plan['press_direction_base']) * np.cos(angle) + [0., 0., np.sin(angle)]
        if np.linalg.norm(flange[:3, 2] - axis) > 1e-6:
            raise ValueError('switch Cartesian orientation does not match the selected tilt')


def follow_linear_segment(robot, start, target, *, monitor, timeout=20.):
    """Keep flange orientation fixed: its calibrated contact point follows the same line."""
    start, target = np.asarray(start, dtype=float), np.asarray(target, dtype=float)
    if abs(start[2] - target[2]) > 1e-8 or not np.allclose(start[3:], target[3:], atol=1e-8):
        raise ValueError('contact MoveL requires horizontal endpoints with fixed orientation')
    feedback = fresh_feedback(robot.get_flange_pose(), 'flange')
    error, angle = flange_pose_error(start, feedback.msg)
    if error > .002 or angle > .01:
        raise RuntimeError('actual flange does not match the checked contact start')
    last_joints = np.asarray(fresh_feedback(robot.get_joint_angles(), 'joint').msg, dtype=float)
    automatic = robot.get_auto_set_motion_mode_enabled()
    deadline, stable = time.monotonic() + timeout, 0
    try:
        robot.set_motion_mode('l')
        robot.set_auto_set_motion_mode_enabled(False)
        while stable < 3:
            if time.monotonic() > deadline or not robot.is_ok():
                raise RuntimeError('switch MoveL timed out or lost communication')
            last_joints = np.asarray(fresh_feedback(robot.get_joint_angles(), 'joint').msg, dtype=float)
            monitor()
            feedback = fresh_feedback(robot.get_flange_pose(), 'flange')
            error, angle = flange_pose_error(target, feedback.msg)
            if angle > .01:
                raise RuntimeError('switch MoveL changed the fixed contact orientation')
            robot.move_l(target.tolist())
            stable = stable + 1 if error <= .0005 else 0
            time.sleep(.05)
        monitor()
    except BaseException:
        # Switching to J mode is necessary: an outstanding MoveL must be replaced.
        try:
            try:
                last_joints = np.asarray(fresh_feedback(robot.get_joint_angles(), 'joint').msg, dtype=float)
            except (RuntimeError, ValueError, TypeError):
                pass
            if robot.is_ok():
                robot.set_motion_mode('j')
                robot.move_j(last_joints.tolist())
        except Exception:
            pass
        raise
    finally:
        robot.set_auto_set_motion_mode_enabled(automatic)


def check_observation_gripper(effector):
    feedback = fresh_feedback(effector.get_gripper_status(), 'gripper')
    width, force = float(feedback.msg.value), float(feedback.msg.force)
    if not np.isfinite([width, force]).all() or not -.002 <= width <= .085 or abs(force) > .2:
        raise RuntimeError('switch observation needs an empty gripper; place the held object first')
    return max(0., width)


def connect_arm(*, require_closed=True):
    robot, effector = open_arm(gripper=True)
    try:
        if not effector.is_ok():
            raise RuntimeError('switch arm or gripper feedback unavailable')
        # Enable/status CAN frames can arrive after joint and gripper feedback.
        deadline = time.monotonic() + 1.
        while True:
            if not robot.is_ok() or not effector.is_ok():
                raise RuntimeError('switch arm or gripper feedback unavailable')
            enabled = robot.get_joints_enable_status_list()
            if len(enabled) == 6 and all(enabled):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('switch requires all six joints already enabled')
            time.sleep(.02)
        fresh_feedback(robot.get_joint_angles(), 'joint')
        fresh_feedback(robot.get_flange_pose(), 'flange')
        if require_closed:
            check_closed_empty(effector)
        else:
            check_observation_gripper(effector)
        return robot, effector
    except BaseException:
        robot.disconnect()
        raise


def execute_plan(plan, settings, part):
    validate_switch_plan(plan, settings, part, execute=True)
    validate_cartesian_endpoints(plan, settings)
    robot, effector = connect_arm()
    try:
        path = np.asarray(plan['press_path_joints_rad'])
        tip_path = np.asarray(plan['press_tip_path_base_m'])
        direction = np.asarray(plan['press_direction_base'])
        distances = (tip_path - plan['press_point_base_m']) @ direction

        def monitor(*, contact=False):
            enabled = robot.get_joints_enable_status_list()
            if not effector.is_ok() or len(enabled) != 6 or not all(enabled):
                raise RuntimeError('switch lost enabled arm/gripper feedback')
            check_closed_empty(effector)
            joints = fresh_feedback(robot.get_joint_angles(), 'joint')
            flange = fresh_feedback(robot.get_flange_pose(), 'flange')
            tip = check_tip(flange.msg, plan, settings, contact=contact)
            if contact:
                travel = (tip - plan['press_point_base_m']) @ direction
                expected = [np.interp(travel, distances, path[:, i]) for i in range(6)]
                actual = np.asarray(joints.msg, dtype=float)
                if np.max(np.abs(actual - expected)) > np.deg2rad(.5):
                    raise RuntimeError('switch MoveL left the checked IK branch')
            return tip

        current = np.asarray(plan['observation_joints_rad'])
        robot.set_speed_percent(5)
        print('move switch_approach', flush=True)
        follow_joint_segment(robot, current, path[0], timeout=20., tolerance_degrees=.05, monitor=monitor)
        start, end = plan['press_flange_start_pose'], plan['press_flange_end_pose']
        print('move switch_press', flush=True)
        follow_linear_segment(robot, start, end, monitor=lambda: monitor(contact=True))
        print('move switch_retreat', flush=True)
        follow_linear_segment(robot, end, start, monitor=lambda: monitor(contact=True))
        print('move switch_observation', flush=True)
        actual = fresh_feedback(robot.get_joint_angles(), 'joint')
        follow_joint_segment(robot, actual.msg, plan['observation_joints_rad'], timeout=20.,
                             tolerance_degrees=.05, monitor=monitor)
    finally:
        robot.disconnect()


def run_observation(run_dir):
    """A separate, confirmed camera-positioning action; never enable or close the gripper."""
    from arm_only_switch_contract import observation_profile
    robot, effector = connect_arm(require_closed=False)
    try:
        current = np.asarray(fresh_feedback(robot.get_joint_angles(), 'joint').msg, dtype=float)
        width = check_observation_gripper(effector)
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        capture, output = run_dir / 'observe_feedback.npz', run_dir / 'observe.json'
        np.savez(capture, joints_rad=current, gripper_width_m=width, captured_at=time.time())
        request_plan('switch_observe', capture, output)
        plan = json.loads(output.read_text())
        if plan['stages']:
            emit('switch_observe_confirmation', target_degrees=observation_profile()['joint_degrees'],
                 remaining_s=max(0., MAX_AGE - (time.time() - plan['captured_at'])))
            answer = input('确认基座距右墙约 30 cm、机身稳定、空爪且抬臂转轴空间清空；输入 OBSERVE 才运动：')
            if answer.strip() != 'OBSERVE':
                emit('result', result=dict(status='cancelled', hardware_motion=False))
                print('SWITCH_OBSERVE_CANCELLED: no arm motion commanded', flush=True)
                return
            validate_observation_plan(plan)

            def monitor():
                enabled = robot.get_joints_enable_status_list()
                if not robot.is_ok() or not effector.is_ok() or len(enabled) != 6 or not all(enabled):
                    raise RuntimeError('switch observation lost enabled arm/gripper feedback')
                fresh_feedback(robot.get_joint_angles(), 'joint')
                fresh_feedback(robot.get_flange_pose(), 'flange')
                if abs(check_observation_gripper(effector) - width) > .003:
                    raise RuntimeError('switch observation gripper state changed')

            monitor()
            robot.set_speed_percent(5)
            for stage in plan['stages']:
                print('move switch_observe_' + stage['name'], flush=True)
                current = np.asarray(follow_joint_segment(robot, current, stage['joints_rad'], timeout=40., monitor=monitor))
    finally:
        robot.disconnect()
    from PIL import Image
    try:
        scene, _ = capture_rgbd()
        Image.fromarray(scene['rgb']).save(run_dir / 'observation.png')
    except RuntimeError as error:
        print(f'Observation-position image unavailable: {error}', flush=True)
    emit('result', result=dict(status='switch_observation_reached', hardware_motion=bool(plan['stages']),
        message='已到开关观察位；请核对目标是否完整入镜，再点击识别并预览。'))


def run_switch(part, run_dir, *, execute=False):
    settings = load_settings(execute=execute)
    if execute:
        robot, _ = connect_arm()
        robot.disconnect()
    warm_up_camera()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    capture, output = run_dir / 'observation.npz', run_dir / 'switch.json'
    capture_object('dark gray switch', capture)
    request_plan('switch', capture, output, part=part, switch_settings=settings)
    plan = json.loads(output.read_text())
    if not execute:
        result = dict(status='preview_only', part=part, hardware_motion=False,
                      calibrated=settings['calibrated'], light_state='unverified')
    else:
        remaining = max(0., MAX_AGE - (time.time() - plan['captured_at']))
        emit('switch_confirmation', part=part, point=plan['press_point_base_m'],
             press_depth_m=settings['press_depth_m'], tool_tilt_degrees=plan['tool_tilt_degrees'], remaining_s=remaining)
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


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Plan, confirm OBSERVE, then raise and turn toward the switch')
    parser.add_argument('--run-dir', type=Path, required=True)
    run_observation(parser.parse_args().run_dir)
