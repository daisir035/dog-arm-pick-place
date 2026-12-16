"""Display-only workflow keyframes, deliberately independent of robot drivers."""
import math

LABELS = dict(home='起始零位', raise_arm='保持 J1，先抬臂', observe='转到观察位',
    perceive='采集与识别', await_plan='目标动作等待现场规划',
    grasp='直接接近目标', close='闭爪', retract='带物返回观察位',
    release='到释放位', open='松爪',
    untwist='J1 返回正前方', finish='回零位')


def vector(value):
    return [float(x) for x in value]


def build_trajectory(action, profile, plan=None, *, source='workflow', job_id=None, empty_run=False):
    if action == 'switch_observe':
        frames = []
        if plan is not None:
            start, stages = plan['start_joints_rad'], plan['stages']
        else:
            start, stages = [0.] * 6, []
        frames.append(dict(phase='start', label='本次实测起点' if plan else '等待读取起点',
            joints_rad=start, gripper_m=plan['gripper_width_m'] if plan else .08,
            carrying=False, duration_s=0., kind='planned'))
        for stage in stages:
            frames.append(dict(phase=stage['name'], label='先抬臂' if stage['name'] == 'raise' else '转向右侧开关',
                joints_rad=stage['joints_rad'], gripper_m=plan['gripper_width_m'],
                carrying=False, duration_s=4., kind='planned'))
        if len(frames) == 1:
            frames.append(dict(frames[0], duration_s=1.))
        return dict(action=action, source=source, job_id=job_id, title='到开关观察位 · 等待 OBSERVE 确认',
            notice='按右墙距基座 30 cm 的模型检查；桌架、完整机身和未知障碍需现场确认。回放不是实测轨迹。',
            execution_ready=False, empty_run=False, keyframes=frames, geometry={},
            duration_s=sum(f['duration_s'] for f in frames))
    if action == 'switch':
        return switch_trajectory(plan, source=source, job_id=job_id)
    if plan is None and source == 'historical':
        raise ValueError('historical replay requires a saved plan')
    opening, held = .06, .03
    observation = [math.radians(x) for x in profile[action]['joint_degrees']]
    geometry = {}
    if plan is not None:
        expected = 'fresh_named_sam3_rgbd' if action == 'grab' else 'fresh_depth_table_rgbd'
        if plan.get('source') != expected:
            raise ValueError('plan does not match selected action')
        observation = vector(plan['observation_joints_rad'])
        opening = float(plan['gripper_open_m'])
        held = float(plan.get('expected_width_m', (plan.get('grip_min_width_m', .015) + plan.get('grip_max_width_m', .045)) / 2))
        keys = ('object_top_base_m', 'object_center_base_m', 'object_extent_base_m', 'support_point_base_m',
                'place_point_base_m', 'release_object_center_base_m')
        geometry = {k:vector(plan[k]) for k in keys if k in plan}
        geometry['table_top_base_z_m'] = float(plan['table_top_base_z_m'])
        for key in ('release_object_rotation', 'object_rotation_base'):
            if key in plan:
                geometry[key] = plan[key]
        geometry['captured_at'] = float(plan.get('captured_at', 0))
    frames = []
    carrying = action == 'place' and plan is not None
    grip = held if carrying else opening
    def add(phase, q, duration=2., *, kind='reference'):
        frames.append(dict(phase=phase, label=LABELS[phase], joints_rad=vector(q),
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


def switch_trajectory(plan, *, source, job_id):
    frames, geometry = [], {}
    def add(phase, q, label, duration=1.):
        frames.append(dict(phase=phase, label=label, joints_rad=vector(q),
            gripper_m=0., carrying=False, duration_s=duration, kind='planned'))
    if plan is None:
        if source == 'historical':
            raise ValueError('switch replay requires a saved plan')
        add('await_plan', [0.] * 6, '等待读取当前姿态与开关规划', 0.)
        add('await_plan', [0.] * 6, '等待读取当前姿态与开关规划', 1.)
    else:
        observe, path = plan['observation_joints_rad'], plan['press_path_joints_rad']
        add('observe', observe, '本次实际观察位', 0.)
        add('switch_approach', path[0], '接近所选开关区域', 3.)
        for q in path[1:]:
            add('switch_press', q, '水平按压' + ('上半部' if plan['part'] == 'upper' else '下半部'), .25)
        for q in path[-2::-1]:
            add('switch_retreat', q, '水平撤离开关', .25)
        add('switch_observation', observe, '返回本次观察位', 3.)
        geometry = {key:plan[key] for key in ('press_point_base_m', 'normal_base', 'up_base', 'part', 'settings',
                                             'safe_radius_m', 'press_direction_base', 'tool_tilt_degrees')}
    half = ('上半部' if plan['part'] == 'upper' else '下半部') if plan else '等待选区规划'
    return dict(action='switch', source=source, job_id=job_id, title=f'开关按压 · {half}',
        notice=('历史规划，仅供回放。' if source == 'historical' else '') +
            ('未标定，仅供预览。' if plan and not plan['settings']['calibrated'] else '') +
            (f"末端上仰 {plan['tool_tilt_degrees']:.0f}°，接触点保持高度水平进退。" if plan else '') +
            '按一次后撤回本次观察位；不预设上下对应亮灭。回放不表示实机或灯状态已验证。' +
            ('当前姿态尚未读取，模型为占位示意。' if plan is None else ''),
        execution_ready=False, empty_run=False, keyframes=frames, geometry=geometry,
        duration_s=sum(f['duration_s'] for f in frames))


def sample_trajectory(data, time_s):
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
