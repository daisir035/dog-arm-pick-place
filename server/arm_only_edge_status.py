"""Read-only edge device/feedback status; never enables or commands motion."""
import json
import math
import os
import time
from pathlib import Path


def status():
    channel = os.environ.get('DOG_PIPER_CAN', 'can1')
    if not channel or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in channel):
        raise ValueError('invalid CAN channel')
    interface = Path('/sys/class/net') / channel
    can = dict(channel=channel, present=interface.is_dir(), up=False)
    if can['present']:
        can['up'] = bool(int((interface / 'flags').read_text().strip(), 16) & 1)
    result = dict(checked_at=time.time(), can=can, cameras=[], arm=dict(ready=False, connected=False))
    try:
        import pyrealsense2 as rs
        result['cameras'] = [dict(name=d.get_info(rs.camera_info.name),
            usb=d.get_info(rs.camera_info.usb_type_descriptor)) for d in rs.context().query_devices()]
    except Exception as error:
        result['camera_error'] = str(error)
    if not can['up']:
        result['arm']['reason'] = '机械臂 CAN 接口未就绪'
        return result
    robot = None
    try:
        from arm_only_observe import wait_feedback
        from pyAgxArm import AgxArmFactory, create_agx_arm_config
        robot = AgxArmFactory.create_arm(create_agx_arm_config(robot='piper', comm='can',
            channel=channel, bitrate=1000000, auto_connect=True))
        effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
        robot.connect(start_read_thread=True)
        wait_feedback(robot, effector)
        first = robot.get_joint_angles()
        time.sleep(.1)
        joints, flange = robot.get_joint_angles(), robot.get_flange_pose()
        if not robot.is_ok() or first is None or joints is None or flange is None:
            raise RuntimeError('没有收到完整机械臂反馈')
        q, pose = list(joints.msg), list(flange.msg)
        initial = list(first.msg)
        if len(q) != 6 or len(pose) != 6 or len(initial) != 6 or not all(math.isfinite(x) for x in q + pose + initial):
            raise RuntimeError('机械臂反馈无效')
        enabled = list(robot.get_joints_enable_status_list())
        stable = max(abs(a - b) for a, b in zip(initial, q)) <= math.radians(.5)
        grip = effector.get_gripper_status()
        if grip is not None and not all(math.isfinite(x) for x in [grip.msg.value, grip.msg.force]):
            grip = None
        result['arm'] = dict(connected=True, ready=len(enabled) == 6 and all(enabled) and stable and grip is not None,
            enabled=enabled, stable=stable, joints_deg=[math.degrees(x) for x in q], flange_pose=pose,
            gripper=None if grip is None else dict(width_m=float(grip.msg.value), force_N=float(grip.msg.force)))
        if not result['arm']['ready']:
            result['arm']['reason'] = '检查关节使能、停稳状态和夹爪反馈'
    except Exception as error:
        result['arm']['reason'] = str(error)
    finally:
        if robot is not None:
            robot.disconnect()
    return result


if __name__ == '__main__':
    from arm_only_events import emit
    result = status()
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    emit('status', status=result)
