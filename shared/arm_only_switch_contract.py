"""Switch settings and plan guards shared by PC and board; no drivers."""
import json
import time
from pathlib import Path

import numpy as np

SETTINGS = Path(__file__).with_name('switch_press.json')
SOURCE = 'fresh_sam3_switch_rgbd'
MAX_AGE = 120.
PHASES = ['approach', 'press', 'retreat', 'return_observation']


def finite_vector(value, length, name):
    value = np.asarray(value, dtype=float)
    if value.shape != (length,) or not np.isfinite(value).all():
        raise ValueError(f'invalid switch {name}')
    return value


def validate_settings(settings, *, execute=False):
    if type(settings.get('calibrated')) is not bool:
        raise ValueError('switch calibrated must be boolean')
    tip = finite_vector(settings['tool_tip_flange_m'], 3, 'tool tip')
    if np.linalg.norm(tip[:2]) > .03 or not .08 <= tip[2] <= .20:
        raise ValueError('switch tool tip must match the closed gripper')
    for key, low, high in [('contact_radius_m', .003, .02), ('press_depth_m', .001, .005),
                           ('standoff_m', .025, .08)]:
        value = float(settings[key])
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f'invalid switch {key}')
    if execute and settings['calibrated'] is not True:
        raise RuntimeError('switch contact is not calibrated; validate shared/switch_press.json before execution')
    return settings


def load_settings(path=SETTINGS, *, execute=False):
    return validate_settings(json.loads(Path(path).read_text()), execute=execute)


def observation_profile():
    profile = json.loads(SETTINGS.with_name('observation_poses.json').read_text())['switch']
    finite_vector(profile['joint_degrees'], 6, 'observation target')
    distance = float(profile['wall_distance_m'])
    if not np.isfinite(distance) or not .15 <= distance <= 1.:
        raise ValueError('invalid switch observation wall distance')
    return profile


def observation_stages(start, profile):
    start = finite_vector(start, 6, 'observation start')
    target = np.deg2rad(finite_vector(profile['joint_degrees'], 6, 'observation target'))
    if np.max(np.abs(start - target)) <= np.deg2rad(.5):
        return []
    if np.max(np.abs(start)) > np.deg2rad(.5):
        raise RuntimeError('switch observation requires the measured zero pose; inspect and recover before retrying')
    raised = target.copy()
    raised[0] = 0.
    return [dict(name='raise', joints_rad=raised.tolist()), dict(name='turn_j1', joints_rad=target.tolist())]


def validate_observation_plan(plan, *, now=None):
    profile = observation_profile()
    if (plan.get('source') != 'fresh_switch_observe_feedback' or plan.get('mode') != 'arm_only_switch_observe'
            or plan.get('profile') != profile):
        raise ValueError('switch observation plan does not match board configuration')
    age = (time.time() if now is None else now) - float(plan['captured_at'])
    if not np.isfinite(age) or not 0 <= age <= MAX_AGE:
        raise RuntimeError('switch observation plan expired; read fresh feedback')
    expected = observation_stages(plan['start_joints_rad'], profile)
    stages = plan.get('stages', [])
    if len(stages) != len(expected):
        raise ValueError('invalid switch observation stages')
    for actual, wanted in zip(stages, expected):
        if (actual.get('name') != wanted['name'] or not np.allclose(
                finite_vector(actual['joints_rad'], 6, 'observation stage'), wanted['joints_rad'], atol=1e-8, rtol=0)):
            raise ValueError('switch observation path differs from the configured target')
    width = float(plan['gripper_width_m'])
    if not np.isfinite(width) or not 0 <= width <= .085:
        raise ValueError('invalid switch observation gripper width')
    checks = plan.get('collision_checks', [])
    if [c['phase'] for c in checks] != [s['name'] for s in stages] or any(c.get('samples', 0) < 2 for c in checks):
        raise ValueError('switch observation collision checks are incomplete')
    return plan


def validate_switch_plan(plan, settings, part, *, now=None, execute=False):
    validate_settings(settings, execute=execute)
    if part not in ('upper', 'lower') or plan.get('part') != part:
        raise ValueError('switch plan does not match the selected part')
    if plan.get('source') != SOURCE or plan.get('mode') != 'arm_only_switch_press':
        raise ValueError('switch requires a fresh RGB-D plan')
    age = (time.time() if now is None else now) - float(plan['captured_at'])
    if not np.isfinite(age) or not 0 <= age <= MAX_AGE:
        raise RuntimeError('switch observation expired; observe again')
    if plan.get('settings') != settings:
        raise ValueError('switch plan calibration differs from board settings')
    for name in ('observation_joints_rad', 'approach_joints_rad'):
        q = finite_vector(plan[name], 6, name)
        if np.any(np.abs(q) > 2 * np.pi):
            raise ValueError('invalid switch joint range')
    point = finite_vector(plan['press_point_base_m'], 3, 'press point')
    normal = finite_vector(plan['normal_base'], 3, 'normal')
    if abs(np.linalg.norm(normal) - 1.) > .001 or abs(normal[2]) > .35:
        raise ValueError('invalid switch wall normal')
    direction = finite_vector(plan['press_direction_base'], 3, 'press direction')
    if (abs(np.linalg.norm(direction) - 1.) > .001 or abs(direction[2]) > 1e-6
            or direction @ normal > -.93):
        raise ValueError('switch contact direction must be horizontal and into the wall')
    tilt = float(plan['tool_tilt_degrees'])
    if not np.isfinite(tilt) or not 0 <= tilt <= 75 or plan.get('contact_motion') != 'linear_fixed_orientation':
        raise ValueError('invalid switch contact motion or tilt')
    start = finite_vector(plan['press_flange_start_pose'], 6, 'flange start')
    end = finite_vector(plan['press_flange_end_pose'], 6, 'flange end')
    if np.any(np.abs(start[[3, 5]]) > np.pi) or abs(start[4]) > np.pi / 2:
        raise ValueError('invalid switch Cartesian Euler angles')
    if (not np.allclose(start[3:], end[3:], atol=1e-8) or abs(start[2] - end[2]) > 1e-8
            or not np.allclose(end[:3] - start[:3], direction * (settings['standoff_m'] + settings['press_depth_m']), atol=1e-7)):
        raise ValueError('switch Cartesian path must keep orientation and move horizontally')
    up = finite_vector(plan['up_base'], 3, 'up direction')
    if abs(np.linalg.norm(up) - 1.) > .001 or abs(up @ normal) > .001 or up[2] < .9:
        raise ValueError('invalid switch up direction')
    radius = float(plan['safe_radius_m'])
    if not np.isfinite(radius) or not 0 < radius <= .1:
        raise ValueError('invalid switch contact region')
    paths = plan['press_path_joints_rad'], plan['press_tip_path_base_m']
    if not 2 <= len(paths[0]) <= 128 or len(paths[0]) != len(paths[1]):
        raise ValueError('invalid switch press path')
    previous = None
    for q, position in zip(*paths):
        q = finite_vector(q, 6, 'press joints')
        position = finite_vector(position, 3, 'press tip')
        offset = position - point
        depth = float(offset @ direction)
        if (abs(q).max() > 2 * np.pi or np.linalg.norm(offset - depth * direction) > 1e-6
                or not -settings['standoff_m'] - 1e-6 <= depth <= settings['press_depth_m'] + 1e-6):
            raise ValueError('switch press path leaves the bounded contact line')
        if previous is not None and not 0 < depth - previous <= .0011:
            raise ValueError('switch press path must advance in small steps')
        previous = depth
    if abs((np.asarray(paths[1][0]) - point) @ direction + settings['standoff_m']) > 1e-6:
        raise ValueError('switch press path must start at standoff')
    if abs(previous - settings['press_depth_m']) > 1e-6:
        raise ValueError('switch press path must end at the configured depth')
    if not np.allclose(paths[0][0], plan['approach_joints_rad'], atol=1e-9):
        raise ValueError('switch approach does not match press start')
    checks = plan.get('collision_checks', [])
    if [c['phase'] for c in checks] != PHASES or any(c.get('samples', 0) < 2 for c in checks):
        raise ValueError('switch trajectory checks are incomplete')
    return plan
