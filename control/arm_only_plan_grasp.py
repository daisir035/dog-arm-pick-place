"""Plan a fresh parallel-jaw grasp from a named SAM3 RGB-D observation.

Candidates vary the grip slice along the object, the closing axis and the
approach tilt, so vertical poses and short objects are preferences rather than
limits. The gripper opening is the only size limit. The operator still
establishes clearance for the fixed observation sweep.
"""

import argparse
from collections import Counter
from contextlib import nullcontext
from arm_only_timing import Timings
import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial.transform import Rotation

from arm_only_plan_core import ArmChain, TCP_OFFSET, World, collision_model, cuboid_mesh, joint_path, plane_rotation

MAX_OPENING = .07  # Measured jaw travel; the SDK accepts more but the gripper stops here.
OPENING_MARGIN = .004
MAX_GRIP_WIDTH = MAX_OPENING - OPENING_MARGIN
FINGER_TIP_BEYOND_TCP = .0097
TILTS_DEGREES = (0, 10, 20, 30, 40, 50, 60)
PLAN_BUDGET_S = 20.


MAX_TABLE_TILT_DEGREES = 10.


def scene_points(scene):
    depth = np.asarray(scene["depth_m"], dtype=float)
    mask = np.asarray(scene["mask"], dtype=bool)
    intr = np.asarray(scene["intrinsics"], dtype=float)
    transform = np.asarray(scene["T_camera"], dtype=float)
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError("mask and aligned depth shapes must match")
    if intr.shape != (4,) or not np.isfinite(intr).all() or np.any(intr[:2] <= 0):
        raise ValueError("invalid camera intrinsics")
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("invalid camera transform")
    valid = np.isfinite(depth) & (depth > .05) & (depth < 1.5)
    if mask.sum() < 100 or (mask & valid).sum() < max(100, .7 * mask.sum()):
        raise RuntimeError("target has insufficient valid depth")
    y, x = np.indices(depth.shape)
    fx, fy, cx, cy = intr
    camera = np.stack(((x - cx) * depth / fx, (y - cy) * depth / fy,
                       depth, np.ones_like(depth)), axis=-1)
    return (camera @ transform.T)[..., :3], valid, mask


def fit_support(candidates, center_xy):
    """Largest near-horizontal plane; tolerate a slightly tilted table or calibration."""
    rng = np.random.default_rng(42)
    sampled = candidates[rng.choice(len(candidates), min(6000, len(candidates)), replace=False)]
    best = None
    for _ in range(160):
        a, b, c = sampled[rng.choice(len(sampled), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal /= length
        if abs(normal[2]) < np.cos(np.deg2rad(MAX_TABLE_TILT_DEGREES)):
            continue
        inliers = np.abs((sampled - a) @ normal) < .004
        if best is None or inliers.sum() > best.sum():
            best = inliers
    if best is None:
        raise RuntimeError("no horizontal support plane candidate")
    support = sampled[best]
    centroid = support.mean(axis=0)
    normal = np.linalg.svd(support - centroid, full_matrices=False)[2][-1]
    normal = normal if normal[2] > 0 else -normal
    if normal[2] < np.cos(np.deg2rad(MAX_TABLE_TILT_DEGREES)):
        raise RuntimeError("table tilt exceeds supported range")
    return centroid, normal, len(support)


def footprint(xy):
    """Minimum-area rectangle: PCA is undefined for square objects like a cube."""
    angles = np.deg2rad(np.arange(0, 90, 2))
    u = xy[:, 0, None] * np.cos(angles) + xy[:, 1, None] * np.sin(angles)
    v = -xy[:, 0, None] * np.sin(angles) + xy[:, 1, None] * np.cos(angles)
    span = lambda values: np.quantile(values, .99, axis=0) - np.quantile(values, .01, axis=0)
    u_span, v_span = span(u), span(v)
    best = int(np.argmin(u_span * v_span))
    major, minor, yaw = u_span[best], v_span[best], float(angles[best])
    if minor > major:
        major, minor, yaw = minor, major, yaw + np.pi / 2
    return yaw, float(major), float(minor)


def estimate_geometry(scene):
    points, valid, mask = scene_points(scene)
    object_points = points[mask & valid]
    rough_top = float(np.quantile(object_points[:, 2], .85))
    rough_xy = np.median(object_points[:, :2], axis=0)
    y, x = np.where(mask)
    yy, xx = np.indices(mask.shape)
    border = ((xx >= x.min() - 70) & (xx <= x.max() + 70)
              & (yy >= y.min() - 70) & (yy <= y.max() + 70)
              & ~binary_dilation(mask, iterations=4) & valid)
    candidates = points[border]
    candidates = candidates[(candidates[:, 2] < rough_top - .004) & (candidates[:, 2] > rough_top - .40)]
    if len(candidates) < 200:
        raise RuntimeError("no observed support plane around target")
    # Fit support separately from the SAM mask; object dimensions are measured anew.
    centroid, normal, support_points = fit_support(candidates, rough_xy)
    above = (object_points - centroid) @ normal
    keep = above > -.004
    object_points, above = object_points[keep], np.maximum(above[keep], 0.)
    if len(object_points) < 100:
        raise RuntimeError("target lies below the fitted support plane")
    height = float(np.quantile(above, .95))
    if height < .005:
        raise RuntimeError(f"object height {height:.3f}m is too flat for a parallel-jaw grasp")
    # Measure in the plane frame so a tilted table never skews the footprint.
    frame = plane_rotation(normal).as_matrix()
    flat = (object_points - centroid) @ frame[:, :2]
    yaw, major, minor = footprint(flat)
    axes = Rotation.from_euler("z", yaw).as_matrix()[:2, :2]
    local = flat @ axes
    center_local = (np.quantile(local, .99, axis=0) + np.quantile(local, .01, axis=0)) / 2
    center_flat = axes @ center_local
    rotation = frame @ Rotation.from_euler("z", yaw).as_matrix()
    center_base = centroid + frame[:, :2] @ center_flat
    return dict(center_xy=center_base[:2], top_z=float(center_base[2] + height / normal[2]),
                table_z=float(center_base[2]), height=height, yaw=yaw, width=minor,
                extents=np.array([major + .006, minor + .006, height]), normal=normal, rotation=rotation,
                frame=frame, center_base=center_base, object_local=local - center_local, object_above=above,
                plane_centroid=centroid, plane_points=support_points, points=points, valid=valid, mask=mask)


def grip_slices(geometry):
    """Cross-sections that fit the jaws, nearest the object's middle first.

    A long tool is held across its handle even when its head is wider than the
    gripper; only the slice under the fingers has to fit.
    """
    local, above = geometry["object_local"], geometry["object_above"]
    for along, across, turn in ((0, 1, 0.), (1, 0, np.pi / 2)):
        half = max(0., (geometry["extents"][along] - .006) / 2 - .008)
        offsets = np.arange(-int(half / .02), int(half / .02) + 1) * .02
        for offset in sorted(offsets, key=abs)[:11]:
            chosen = np.abs(local[:, along] - offset) < .012
            if chosen.sum() < 30:
                continue
            low, high = np.quantile(local[chosen, across], [.02, .98])
            width = float(high - low)
            if not .004 <= width <= MAX_GRIP_WIDTH:
                continue
            middle = np.zeros(2)
            middle[along], middle[across] = offset, (low + high) / 2
            yield dict(middle=middle, width=width, turn=turn, offset=float(offset),
                       top=float(np.quantile(above[chosen], .92)))


def grasp_candidates(geometry):
    frame, height_axis = geometry["rotation"], geometry["normal"]
    choices = []
    for grip in grip_slices(geometry):
        major_axis = frame @ Rotation.from_euler("z", grip["turn"]).as_matrix()[:, 0]
        closing_axis = np.cross(height_axis, major_axis)
        # Grip as deep as the table allows: a shallow hold lets long objects swing.
        tip_height = max(.007, grip["top"] - .022)
        point = (geometry["center_base"] + frame[:, 0] * grip["middle"][0] + frame[:, 1] * grip["middle"][1]
                 + height_axis * (tip_height + FINGER_TIP_BEYOND_TCP))
        for flip in (0., np.pi):
            top_down = (Rotation.from_rotvec(height_axis * (grip["turn"] + flip)).as_matrix()
                        @ frame @ Rotation.from_euler("x", np.pi).as_matrix())
            for tilt in TILTS_DEGREES:
                for sign in ((1,) if tilt == 0 else (1, -1)):
                    # Pitching along the object keeps both jaws at the same height.
                    # Rolling drops one jaw, so it is only tried for small angles.
                    axes = [(closing_axis, "pitch")] + ([(major_axis, "roll")] if 0 < tilt <= 30 else [])
                    for axis, kind in axes:
                        rotation = Rotation.from_rotvec(axis * sign * np.deg2rad(tilt)).as_matrix() @ top_down
                        cost = tilt + 300 * abs(grip["offset"]) + (15 if kind == "roll" else 0) + 10 * (grip["turn"] != 0)
                        choices.append((cost, len(choices), dict(rotation=rotation, tcp=point, width=grip["width"],
                            tilt=float(tilt), kind=kind, offset=grip["offset"])))
    if not choices:
        raise RuntimeError(f"no cross-section of the {geometry['extents'][:2].round(3).tolist()}m object "
                           f"fits the {MAX_GRIP_WIDTH:.3f}m gripper opening")
    return [choice[2] for choice in sorted(choices, key=lambda item: item[:2])]


def target_columns(geometry, cell=.003):
    """Height columns from the table to the measured surface, for jaw clearance only.

    Fine cells: a coarse grid rounds every edge outward, which alone can rule out
    an object that really fits the jaws. A lone pixel is edge noise, not object.
    """
    local, above = geometry["object_local"], geometry["object_above"]
    cells = np.floor(local / cell).astype(int)
    unique, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    tops = np.zeros(len(unique))
    np.maximum.at(tops, inverse.reshape(-1), above)
    unique, tops = unique[counts >= 2], tops[counts >= 2]
    lower = np.c_[unique * cell, np.zeros(len(unique))]
    upper = np.c_[(unique + 1) * cell, np.maximum(tops, .002)]
    return (*cuboid_mesh(lower, upper), geometry["center_base"], geometry["rotation"])


def visible_clutter(geometry, cell=.012):
    points = geometry["points"][geometry["valid"] & ~binary_dilation(geometry["mask"], iterations=5)]
    relative = points - geometry["center_base"]
    local = relative @ geometry["rotation"]
    half = geometry["extents"][:2] / 2
    # RGB/depth edge misalignment can leave target side pixels outside its mask.
    inside = (np.abs(local[:, :2]) <= half + .010).all(axis=1) & (local[:, 2] <= geometry["height"] + .006)
    near = (np.abs(local[:, :2]) < half + .14).all(axis=1) & (local[:, 2] > .010) & (local[:, 2] < geometry["height"] + .14)
    voxels, counts = np.unique(np.floor(points[near & ~inside] / cell).astype(int), axis=0, return_counts=True)
    voxels = voxels[counts >= 2]  # A lone flying pixel is depth noise, not an obstacle.
    if not len(voxels):
        return None
    return cuboid_mesh(voxels * cell + .002, (voxels + 1) * cell - .002)


def check_grasp(world, observation, grasp, candidate, geometry, opening):
    """Cheapest and likeliest failures first, so rejected candidates cost little."""
    half_open = opening / 2
    world.check("grasp", grasp, half_open)
    for q in reversed(joint_path(observation, grasp, 1.5)):
        world.check("approach", q, half_open)
    position, flange = world.pose(grasp, half_open)
    carried = (flange.T @ (geometry["center_base"] + geometry["normal"] * geometry["height"] / 2 - position),
               flange.T @ geometry["rotation"])
    half_held = candidate["width"] / 2
    untwisted = observation.copy()
    untwisted[0] = 0
    phases = (("retract", grasp, observation, 1.5), ("untwist", observation, untwisted, 3.),
              ("home", untwisted, np.zeros(6), 3.))
    checks = []
    for name, start, end, step in phases:
        path = joint_path(start, end, step)
        for q in path:
            world.check(name, q, half_held, carried=carried)
        checks.append(dict(phase=name, samples=len(path)))
    return [dict(phase="approach", samples=len(joint_path(observation, grasp, 1.5)))] + checks


def search_grasps(chain, world, observation, geometry, timing, budget_s=PLAN_BUDGET_S):
    candidates = grasp_candidates(geometry)
    deadline = time.monotonic() + budget_s
    reasons = Counter()
    solved = previous = None
    tried = 0
    for candidate in candidates:
        if time.monotonic() > deadline:
            reasons["time budget"] += 1
            break
        tried += 1
        flange_position = candidate["tcp"] - candidate["rotation"] @ np.array([0, 0, TCP_OFFSET])
        started = time.perf_counter()
        seeds = [observation] if previous is None else [previous, observation]
        grasp = chain.solve(candidate["rotation"], flange_position, seeds)
        timing.add("grasp_ik", time.perf_counter() - started)
        if grasp is None:
            reasons["unreachable"] += 1
            continue
        previous = grasp
        opening = float(min(MAX_OPENING, candidate["width"] + .025))
        started = time.perf_counter()
        try:
            checks = check_grasp(world, observation, grasp, candidate, geometry, opening)
        except RuntimeError as error:
            reasons[str(error)] += 1
            continue
        finally:
            timing.add("grasp_collision_checks", time.perf_counter() - started)
        solved = dict(candidate, joints=grasp, opening=opening, checks=checks)
        break
    summary = dict(candidates=len(candidates), tried=tried, rejected=dict(reasons.most_common()))
    if solved is None:
        raise RuntimeError(f"no feasible grasp after {tried}/{len(candidates)} candidates: "
                           f"{reasons.most_common(4)}")
    return solved, summary


def plan_capture(capture, output, *, session=None):
    from arm_model import DEFAULT_URDF, DEFAULT_POSES, PROFILES, load_model

    timing = Timings(output)
    with np.load(capture, allow_pickle=False) as scene:
        with timing.stage("grasp_geometry"):
            geometry = estimate_geometry(scene)
        observation = np.asarray(scene["joints_rad"], dtype=float)
        if observation.shape != (6,) or not np.isfinite(observation).all():
            raise ValueError("invalid observed joints")
        if np.max(np.abs(observation - np.deg2rad(PROFILES["grab"]["joint_degrees"]))) > np.deg2rad(3):
            raise RuntimeError("capture was not made at the grab observation pose")
        if session is None:
            with timing.stage("model_load"):
                model, _, _ = load_model(DEFAULT_URDF, DEFAULT_POSES)
                chain = ArmChain(model, PROFILES["joint_names"])
        else:
            chain = session.chain
        context = collision_model(DEFAULT_URDF) if session is None else nullcontext(session.collision)
        with context as (client, arm):
            world = World(client, arm, geometry["center_base"], geometry["normal"],
                          target=target_columns(geometry))
            try:
                world.carry_box(geometry["extents"])
                solved, summary = search_grasps(chain, world, observation, geometry, timing)
            finally:
                world.close()
                timing.flush()
        width, opening = solved["width"], solved["opening"]
        plan = dict(source="fresh_named_sam3_rgbd", object_name=str(scene["object_name"]),
            score=float(scene["score"]), captured_at=float(scene["captured_at"]), capture_path=str(Path(capture).resolve()),
            object_top_base_m=(geometry["center_base"] + geometry["normal"] * geometry["height"]).tolist(),
            object_center_base_m=(geometry["center_base"] + geometry["normal"] * geometry["height"] / 2).tolist(),
            object_extent_base_m=geometry["extents"].tolist(), object_rotation_base=geometry["rotation"].tolist(),
            grasp_tcp_base_m=solved["tcp"].tolist(), grasp_tilt_degrees=solved["tilt"], grasp_tilt_kind=solved["kind"],
            grasp_offset_m=solved["offset"], grasp_search=summary, expected_width_m=width,
            grip_min_width_m=max(.003, width * .45), grip_max_width_m=min(opening - .004, width * 1.4 + .005),
            table_top_base_z_m=geometry["table_z"], observation_joints_rad=observation.tolist(),
            grasp_joints_rad=solved["joints"].tolist(),
            gripper_open_m=opening, gripper_force_N=2., collision_checks=solved["checks"])
    Path(output).write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    from arm_only_events import emit
    emit('plan', action='grab', plan=plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan_capture(args.capture, args.output)


if __name__ == "__main__":
    main()
