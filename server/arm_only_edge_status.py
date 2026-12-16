"""Read-only edge device/feedback status; never enables or commands motion."""
import json
import math
import time
from pathlib import Path


def status():
    from arm_only_observe import CAN_CHANNEL as channel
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
        from arm_only_observe import open_arm
        robot, effector = open_arm(gripper=True)
        q, pose = list(robot.get_joint_angles().msg), list(robot.get_flange_pose().msg)
        # Per-joint enable reports trickle in for ~0.1 s after connecting.
        deadline = time.monotonic() + .5
        while not all(enabled := list(robot.get_joints_enable_status_list())) and time.monotonic() < deadline:
            time.sleep(.05)
        grip = effector.get_gripper_status()
        result['arm'] = dict(connected=True, ready=len(enabled) == 6 and all(enabled) and grip is not None,
            enabled=enabled, joints_deg=[math.degrees(x) for x in q], flange_pose=pose,
            gripper=None if grip is None else dict(width_m=float(grip.msg.value), force_N=float(grip.msg.force)))
        if not result['arm']['ready']:
            result['arm']['reason'] = '检查关节使能和夹爪反馈'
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
