"""Fresh upright rocker localization and bounded closed-finger press planning."""
import json
from contextlib import nullcontext
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.spatial.transform import Rotation

from arm_only_plan_core import ArmChain, World, collision_model, cuboid_mesh, joint_path
from arm_only_plan_grasp import scene_points
from arm_only_switch_contract import SOURCE, MAX_AGE, PHASES, finite_vector, validate_settings
from arm_only_timing import Timings


def switch_geometry(scene, part, contact_radius):
    if part not in ('upper', 'lower'):
        raise ValueError('switch part must be upper or lower')
    points, valid, mask = scene_points(scene)
    transform = np.asarray(scene['T_camera'])
    if (not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-4)
            or np.linalg.det(transform[:3, :3]) < .999):
        raise ValueError('invalid rigid camera transform')
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise RuntimeError('switch target is truncated by the image border')
    _, components = label(mask)
    if components != 1:
        raise RuntimeError('a single complete rocker is required')
    border = binary_dilation(mask, iterations=35) & ~binary_dilation(mask, iterations=8) & valid
    wall = points[border]
    if len(wall) < 200:
        raise RuntimeError('insufficient wall depth around switch')
    wall = wall[::max(1, len(wall) // 5000)]
    center = np.median(wall, axis=0)
    for _ in range(3):
        normal = np.linalg.svd(wall - center, full_matrices=False)[2][-1]
        residual = np.abs((wall - center) @ normal)
        inliers = residual < .003
        if inliers.sum() < .8 * len(wall):
            raise RuntimeError('wall depth is not a clear plane')
        center = wall[inliers].mean(axis=0)
    camera = np.asarray(scene['T_camera'])[:3, 3]
    if normal @ (camera - center) < 0:
        normal = -normal
    if abs(normal[2]) > .35:
        raise RuntimeError('switch must be on a near-vertical wall')
    up = np.array([0., 0., 1.]) - normal * normal[2]
    up /= np.linalg.norm(up)
    right = np.cross(up, normal)
    surface = points[mask & valid]
    coordinates = (surface - center) @ np.column_stack([right, up])
    low, high = np.quantile(coordinates, [.01, .99], axis=0)
    width, height = high - low
    if not .02 <= width <= .15 or not .03 <= height <= .20:
        raise RuntimeError('switch contact region has unsupported dimensions')
    middle = (low[1] + high[1]) / 2
    v = low[1] + (.75 if part == 'upper' else .25) * height
    u = (low[0] + high[0]) / 2
    radius = min(width / 2, height / 4) - contact_radius - .002
    if radius <= .001:
        raise RuntimeError('switch half is too small for the contact footprint')
    distance = np.linalg.norm(coordinates - [u, v], axis=1)
    selected = surface[distance < min(.006, radius)]
    if len(selected) < 12:
        raise RuntimeError('insufficient local contact depth')
    point = np.median(selected, axis=0)
    if np.ptp(selected @ normal) > .004:
        raise RuntimeError('contact depth is uneven')
    # Check the entire pad footprint, including unknown/missing mask pixels.
    # Project even missing-depth rays onto the contact plane, so a hole cannot
    # disappear from the footprint merely because its measured depth is zero.
    fy_index, fx_index = np.indices(mask.shape)
    fx, fy, cx, cy = scene['intrinsics']
    rays = np.stack([(fx_index-cx)/fx, (fy_index-cy)/fy, np.ones(mask.shape)], axis=-1) @ transform[:3, :3].T
    denominator = rays @ normal
    distance_to_plane = np.divide((point-camera) @ normal, denominator,
                                 out=np.full(mask.shape, np.nan), where=np.abs(denominator) > 1e-6)
    plane = camera + rays * distance_to_plane[..., None]
    all_uv = (plane - center) @ np.column_stack([right, up])
    patch = np.linalg.norm(all_uv - [u, v], axis=-1) <= contact_radius + .002
    if patch.sum() < 20 or np.any(patch & (~valid | ~mask)):
        raise RuntimeError('contact footprint crosses unknown depth or rocker edge')
    footprint_depth = (points[patch] - point) @ normal
    if np.ptp(footprint_depth) > .004 or np.max(np.abs(footprint_depth)) > .003:
        raise RuntimeError('contact footprint depth is uneven; pad would hit raised material')
    if (point - center) @ normal < .002:
        raise RuntimeError('rocker does not protrude from the wall')
    # All visible off-plane obstacles remain collision obstacles, including the other half.
    protruding = valid & ~patch & (((points - point) @ normal) > .003)
    clutter = points[protruding][::4]
    return dict(point=point, normal=normal, up=up, right=right, radius=radius,
                wall_point=center, clutter=clutter, middle=middle)


def check_path(world, start, end, geometry, settings, *, contact=False):
    count = 0
    point, normal = geometry['point'], geometry['normal']
    for q in joint_path(start, end, .3):
        world.check('switch', q, 0., finger_margin=-(settings['press_depth_m'] + .001) if contact else .003)
        # Only the finger contact patch may enter the conservative rocker plane.
        for hit in world.p.getClosestPoints(world.arm, world.table, .003, physicsClientId=world.client):
            if hit[3] not in (8, 9):
                continue
            offset = np.asarray(hit[5]) - point
            lateral = np.linalg.norm(offset - normal * (offset @ normal))
            if lateral > geometry['radius'] + settings['contact_radius_m']:
                raise RuntimeError('finger contact is outside the selected switch half')
        count += 1
    return count


def plan_capture(capture, output, *, part, settings, session=None, age_s=0.):
    validate_settings(settings)
    if not np.isfinite(age_s) or not 0 <= age_s <= MAX_AGE:
        raise RuntimeError('switch observation expired')
    with np.load(capture, allow_pickle=False) as scene:
        geometry = switch_geometry(scene, part, settings['contact_radius_m'])
        observation = finite_vector(scene['joints_rad'], 6, 'observation')
        captured_at = float(scene['captured_at'])
        name = str(scene['object_name'])
    from arm_model import DEFAULT_URDF, DEFAULT_POSES, PROFILES, load_model
    timing = Timings(output)
    if session is None:
        model, _, _ = load_model(DEFAULT_URDF, DEFAULT_POSES)
        chain = ArmChain(model, PROFILES['joint_names'])
    else:
        chain = session.chain
    tip = np.asarray(settings['tool_tip_flange_m'])
    point, normal, up = geometry['point'], geometry['normal'], geometry['up']
    direction = -normal.copy()
    direction[2] = 0.
    direction /= np.linalg.norm(direction)
    offsets = np.linspace(-settings['standoff_m'], settings['press_depth_m'],
                          int(np.ceil((settings['standoff_m'] + settings['press_depth_m']) / .001)) + 1)
    targets = [point + direction * offset for offset in offsets]
    context = collision_model(DEFAULT_URDF) if session is None else nullcontext(session.collision)
    reasons = Counter()
    solved = None
    with context as (client, arm):
        clutter = geometry['clutter']
        mesh = cuboid_mesh(clutter - .004, clutter + .004) if len(clutter) else None
        world = World(client, arm, point, normal, table_half=(1., 1.), clutter=mesh)
        try:
            for tilt in (0, 15, 30, 45, 60, 75):
                angle = np.deg2rad(tilt)
                tool_z = direction * np.cos(angle) + np.array([0., 0., 1.]) * np.sin(angle)
                rotation = np.column_stack([geometry['right'], np.cross(tool_z, geometry['right']), tool_z])
                joints = []
                try:
                    with timing.stage('switch_ik'):
                        for target in targets:
                            q = chain.solve(rotation, target - rotation @ tip,
                                [joints[-1] if joints else observation, observation], iterations=150,
                                position_tolerance=.0001, angle_tolerance=.001)
                            if q is None:
                                raise RuntimeError('unreachable')
                            actual = chain.forward(q)
                            if np.linalg.norm(actual[:3, 3] + actual[:3, :3] @ tip - target) > .0003:
                                raise RuntimeError('IK contact error exceeds tolerance')
                            joints.append(q)
                    with timing.stage('switch_collision_checks'):
                        counts = [check_path(world, observation, joints[0], geometry, settings)]
                        for path in (joints, joints[::-1]):
                            counts.append(sum(check_path(world, a, b, geometry, settings, contact=True)
                                              for a, b in zip(path, path[1:])))
                        counts.append(check_path(world, joints[0], observation, geometry, settings))
                    solved = tilt, rotation, joints, counts
                    break
                except RuntimeError as error:
                    reasons[str(error)] += 1
        finally:
            world.close()
    if solved is None:
        raise RuntimeError(f'no feasible tilted switch press: {dict(reasons)}')
    timing.last_failed_stage = None
    timing.flush()
    tilt, rotation, joints, counts = solved
    rpy = Rotation.from_matrix(rotation).as_euler('xyz').tolist()
    plan = dict(mode='arm_only_switch_press', source=SOURCE, part=part, object_name=name,
        captured_at=captured_at, settings=settings, observation_joints_rad=observation.tolist(),
        approach_joints_rad=joints[0].tolist(), press_path_joints_rad=[q.tolist() for q in joints],
        press_tip_path_base_m=[p.tolist() for p in targets], press_point_base_m=point.tolist(),
        normal_base=normal.tolist(), up_base=up.tolist(), safe_radius_m=geometry['radius'],
        press_direction_base=direction.tolist(), tool_tilt_degrees=tilt, contact_motion='linear_fixed_orientation',
        press_flange_start_pose=[*(targets[0] - rotation @ tip), *rpy],
        press_flange_end_pose=[*(targets[-1] - rotation @ tip), *rpy],
        collision_checks=[dict(phase=phase, samples=count) for phase, count in zip(PHASES, counts)],
        execution_ready=settings['calibrated'], light_state='unverified')
    Path(output).write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False))
    return plan
