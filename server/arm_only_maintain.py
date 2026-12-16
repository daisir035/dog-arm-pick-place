"""Operator maintenance from the console: reset the CAN link, enable, return to zero.

None of these open the gripper or disable the joints. Only `home` moves the arm.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from arm_only_observe import CAN_CHANNEL, enable_all, follow_joint_segment, open_arm, SPEED

BITRATE = 1000000


def can_reset(channel=CAN_CHANNEL):
    interface = Path('/sys/class/net') / channel
    if not interface.is_dir():
        raise RuntimeError(f'{channel} does not exist; check the USB-CAN adapter')
    for arguments in (['down'], ['up', 'type', 'can', 'bitrate', str(BITRATE)]):
        result = subprocess.run(['sudo', '-n', 'ip', 'link', 'set', channel, *arguments],
                                capture_output=True, text=True, timeout=10)
        if result.returncode:
            raise RuntimeError(f'ip link set {channel} {arguments[0]} failed: {result.stderr.strip()}')
    time.sleep(.2)
    if not int((interface / 'flags').read_text().strip(), 16) & 1:
        raise RuntimeError(f'{channel} did not come up')
    print(f'{channel} reset at {BITRATE} bit/s', flush=True)


def enable():
    robot, _ = open_arm()
    try:
        print('arm enabled' if enable_all(robot) else 'arm was already enabled', flush=True)
    finally:
        robot.disconnect()


def home_stages(current):
    current = np.asarray(current, dtype=float)
    stages = []
    if abs(current[0]) > np.deg2rad(15):
        untwisted = current.copy()
        untwisted[0] = 0.
        stages.append(('untwist_j1', untwisted))
    if np.max(np.abs(current)) > np.deg2rad(.5):
        stages.append(('home', np.zeros(6)))
    return stages


def home():
    robot, _ = open_arm()
    try:
        enable_all(robot)
        current = np.asarray(robot.get_joint_angles().msg, dtype=float)
        robot.set_speed_percent(SPEED)
        start = current
        for name, target in home_stages(current):
            print('move', name, flush=True)
            start = np.asarray(follow_joint_segment(robot, start, target, timeout=40), dtype=float)
            print('reached', name, flush=True)
        print('arm at zero', flush=True)
    finally:
        robot.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('can-reset', 'enable', 'home'))
    args = parser.parse_args()
    {'can-reset':can_reset, 'enable':enable, 'home':home}[args.action]()
    from arm_only_edge_status import status
    from arm_only_events import emit
    emit('status', status=status())


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, TimeoutError, OSError) as error:
        print(f'RuntimeError: {error}', file=sys.stderr, flush=True)
        raise SystemExit(1) from None
