"""Display-only workflow keyframes, deliberately independent of robot drivers."""
import math

LABELS = dict(home='起始零位', raise_arm='保持 J1，先抬臂', observe='转到观察位',
    perceive='采集与识别', await_plan='目标动作等待现场规划',
    grasp='直接接近目标', close='闭爪', retract='带物返回观察位',
    release='到释放位', open='松爪',
    untwist='J1 返回正前方', finish='回零位')


def vector(value, size, name):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f'{name}: expected {size} finite values')
    result = [float(x) for x in value]
    if not all(math.isfinite(x) for x in result):
        raise ValueError(f'{name}: nonfinite values')
    return result


def matrix(value, name):
    rows = [vector(row, 3, name) for row in value]
    if len(rows) != 3 or any(abs(sum(a*b for a,b in zip(rows[i], rows[j])) - (i == j)) > .01
                             for i in range(3) for j in range(3)):
        raise ValueError(f'invalid {name}')
    determinant = sum(rows[0][i] * (rows[1][(i+1)%3]*rows[2][(i+2)%3]
        - rows[1][(i+2)%3]*rows[2][(i+1)%3]) for i in range(3))
    if determinant < .99:
        raise ValueError(f'invalid {name} handedness')
    return rows


def build_trajectory(action, profile, plan=None, *, source='workflow', job_id=None, empty_run=False):
    if action not in {'grab', 'place'} or source not in {'workflow', 'historical', 'current'}:
        raise ValueError('invalid trajectory source or action')
    if plan is None and source == 'historical':
        raise ValueError('historical replay requires a saved plan')
    opening, held = .06, .03
    observation = [math.radians(x) for x in vector(profile[action]['joint_degrees'], 6, 'profile')]
    geometry = {}
    if plan is not None:
        expected = 'fresh_named_sam3_rgbd' if action == 'grab' else 'fresh_depth_table_rgbd'
        if plan.get('source') != expected:
            raise ValueError('plan does not match selected action')
        observation = vector(plan['observation_joints_rad'], 6, 'observation')
        opening = float(plan['gripper_open_m'])
        held = float(plan.get('expected_width_m', (plan.get('grip_min_width_m', .015) + plan.get('grip_max_width_m', .045)) / 2))
        if not 0 < held < opening <= .1:
            raise ValueError('invalid display gripper widths')
        keys = ('object_top_base_m', 'object_center_base_m', 'object_extent_base_m', 'support_point_base_m',
                'place_point_base_m', 'release_object_center_base_m')
        geometry = {k:vector(plan[k], 3, k) for k in keys if k in plan}
        extents = geometry['object_extent_base_m']
        if not all(0 < x <= 1 for x in extents):
            raise ValueError('invalid object envelope')
        geometry['table_top_base_z_m'] = float(plan['table_top_base_z_m'])
        if not math.isfinite(geometry['table_top_base_z_m']):
            raise ValueError('invalid table height')
        if action == 'place':
            geometry['release_object_rotation'] = matrix(plan['release_object_rotation'], 'release rotation')
        elif 'object_rotation_base' in plan:
            geometry['object_rotation_base'] = matrix(plan['object_rotation_base'], 'object rotation')
        captured = float(plan.get('captured_at', 0))
        if not math.isfinite(captured):
            raise ValueError('invalid capture timestamp')
        geometry['captured_at'] = captured
    frames = []
    carrying = action == 'place' and plan is not None
    grip = held if carrying else opening
    def add(phase, q, duration=2., *, kind='reference'):
        q = vector(q, 6, phase)
        if any(abs(x) > 2 * math.pi for x in q):
            raise ValueError('invalid display joint range')
        frames.append(dict(phase=phase, label=LABELS[phase], joints_rad=q,
            gripper_m=grip, carrying=carrying, duration_s=duration, kind=kind))
    home = [0.] * 6
    raised = [0., *observation[1:]]
    add('home', home, 0.)
    if action == 'grab':
        add('raise_arm', raised)
    add('observe', observation)
    add('perceive', observation, 1.)
    if plan is None:
        add('await_plan', observation, 2.)
    elif action == 'grab':
        target = plan['grasp_joints_rad']
        add('grasp', target, kind='planned')
        grip, carrying = held, True
        add('close', target, 1., kind='planned')
        add('retract', observation, kind='planned')
    else:
        target = plan['release_joints_rad']
        add('release', target, kind='planned')
        grip, carrying = opening, False
        add('open', target, 1., kind='planned')
        add('retract', observation, kind='planned')
    add('untwist', raised)
    add('finish', home)
    side = '抓取' if action == 'grab' else '放置'
    prefix = {'workflow':'流程参考', 'historical':'历史规划回放', 'current':'本轮规划' if plan else '本轮流程 · 等待目标规划'}[source]
    if empty_run:
        prefix += ' / 空爪演练'
    return dict(action=action, source=source, job_id=job_id, title=f'{side} · {prefix}',
        notice=('空爪演练：物体为校验用虚拟包络。' if empty_run else '') +
            ('历史数据，仅供回放。' if source == 'historical' else '') +
            ('目标段来自规划，观察段为流程参考。' if plan else '仅显示观察与返回动作，目标段等待现场规划。') +
            '关节插值回放，非实测轨迹；机身为固定参考姿态。',
        execution_ready=False, empty_run=empty_run, keyframes=frames, geometry=geometry,
        duration_s=sum(f['duration_s'] for f in frames))


def sample_trajectory(data, time_s):
    if not math.isfinite(time_s):
        raise ValueError('display time must be finite')
    remaining = max(0., time_s)
    previous = data['keyframes'][0]
    for current in data['keyframes'][1:]:
        duration = current['duration_s']
        if remaining < duration:
            u = remaining / duration
            u = u * u * (3 - 2 * u)
            return dict(current,
                joints_rad=[a + u * (b - a) for a, b in zip(previous['joints_rad'], current['joints_rad'])],
                gripper_m=previous['gripper_m'] + u * (current['gripper_m'] - previous['gripper_m']),
                carrying=previous['carrying'])
        remaining -= duration
        previous = current
    return dict(previous)
