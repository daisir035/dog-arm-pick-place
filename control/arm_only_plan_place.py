"""Plan arm-only placement: any reachable release above a freshly observed table.

The only requirements are that the arm clears the depth-measured plane and that
the held object's lowest corner stops a fixed distance above it. Free-space
analysis only ranks release points; the operator confirms the target with PLACE.
"""

import argparse
from collections import Counter
from contextlib import nullcontext
from arm_only_timing import Timings
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from arm_only_plan_core import ArmChain, TCP_OFFSET, World, collision_model, joint_path
from arm_only_plan_grasp import scene_points

RELEASE_CLEARANCE = .04
CARRY_CLEARANCE = .02   # Held object to table on the way to the release pose.
MAX_DIP = .01           # How far the arm may sink below the release height en route.
TILTS_DEGREES = (0, 15, 30, 45, 60, 75)
MAX_TABLE_TILT_DEGREES = 10.
MAX_OPENING = .07
PREFERRED_XY = np.array([.02, .35])
PLAN_BUDGET_S = 15.


def table_plane(points, valid):
    """Largest near-horizontal plane on the placement side; depth geometry only."""
    region = (valid & (np.abs(points[..., 0]) < .35)
              & (points[..., 1] > .15) & (points[..., 1] < .65)
              & (points[..., 2] > -.35) & (points[..., 2] < .35))
    cloud = points[region]
    if len(cloud) < 300:
        raise RuntimeError("insufficient depth on the placement side; move the support into view/reach")
    rng = np.random.default_rng(0)
    sample = cloud[rng.choice(len(cloud), min(6000, len(cloud)), replace=False)]
    best, best_count = None, 0
    for _ in range(200):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-10:
            continue
        normal /= length
        if abs(normal[2]) < np.cos(np.deg2rad(MAX_TABLE_TILT_DEGREES)):
            continue
        count = int((np.abs((sample - a) @ normal) <= .006).sum())
        if count > best_count:
            best, best_count = (a, normal), count
    if best is None or best_count < 150:
        raise RuntimeError("no near-horizontal depth support plane in view")
    inliers = cloud[np.abs((cloud - best[0]) @ best[1]) <= .006]
    centroid = inliers.mean(axis=0)
    normal = np.linalg.svd(inliers[:: max(1, len(inliers) // 6000)] - centroid, full_matrices=False)[2][-1]
    normal = normal if normal[2] > 0 else -normal
    return inliers, centroid, normal


def release_points(points, valid, inliers, centroid, normal, cell=.03, limit=40):
    """Observed table cells, away from its edge; a cell under an obstacle is tried last."""
    cells, counts = np.unique(np.floor(inliers[:, :2] / cell).astype(int), axis=0, return_counts=True)
    occupied = {tuple(c) for c, n in zip(cells, counts) if n >= 6}
    if not occupied:
        raise RuntimeError("support plane has no densely observed area")
    inner = [c for c in occupied if all((c[0] + a, c[1] + b) in occupied for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))]
    above = points[valid]
    height = (above - centroid) @ normal
    obstacles = {tuple(c) for c in np.unique(np.floor(above[(height > .015) & (height < .35), :2] / cell).astype(int), axis=0)}
    ranked = []
    for c in inner or occupied:
        xy = (np.array(c) + .5) * cell
        blocked = any((c[0] + a, c[1] + b) in obstacles for a in (-1, 0, 1) for b in (-1, 0, 1))
        ranked.append((blocked, float(np.linalg.norm(xy - PREFERRED_XY)), tuple(xy)))
    ranked.sort()
    result = []
    for _, _, xy in ranked[:limit]:
        z = centroid[2] - normal[:2] @ (np.array(xy) - centroid[:2]) / normal[2]
        result.append(np.r_[xy, z])
    return np.array(result)


def held_transform(chain, grasp):
    """Object pose in the flange frame at the moment the jaws closed."""
    q = np.asarray(grasp["grasp_joints_rad"], dtype=float)
    extents = np.asarray(grasp["object_extent_base_m"], dtype=float)
    if "object_center_base_m" in grasp:
        center = np.asarray(grasp["object_center_base_m"], dtype=float)
    else:  # Plans saved before oriented object envelopes.
        center = np.asarray(grasp["object_top_base_m"], dtype=float) - [0, 0, extents[2] / 2]
    rotation = np.asarray(grasp.get("object_rotation_base", np.eye(3)), dtype=float)
    if q.shape != (6,) or center.shape != (3,) or rotation.shape != (3, 3) or not np.isfinite(np.r_[q, center]).all():
        raise ValueError("original grasp transform is missing or invalid")
    flange = chain.forward(q)
    return flange[:3, :3].T @ (center - flange[:3, 3]), flange[:3, :3].T @ rotation


def release_poses(chain, observation, point, normal, extents, attachment):
    """Reachable release poses over one table point, most upright first."""
    offset, relative = attachment
    radial = float(np.arctan2(point[1], point[0]))
    seeds = [observation]
    for tilt in TILTS_DEGREES:
        for yaw in (radial,) if tilt == 0 else (radial, radial + np.pi):
            rotation = Rotation.from_euler("xyz", [np.pi, np.deg2rad(tilt), yaw]).as_matrix()
            object_rotation = rotation @ relative
            half_height = float(np.abs(normal @ object_rotation) @ (extents / 2))
            center = point + normal * (half_height + RELEASE_CLEARANCE)
            joints = chain.solve(rotation, center - rotation @ offset, seeds)
            if joints is None:
                continue
            seeds = [joints, observation]
            tcp = center - rotation @ offset + rotation @ np.array([0, 0, TCP_OFFSET])
            yield joints, dict(object_center=center, object_rotation=object_rotation,
                               tilt_degrees=float(tilt), tcp=tcp)


def path_dip(chain, path):
    """How far the tool sinks below where this path ends; the operator sees this as a drop."""
    heights = [(chain.forward(q) @ [0, 0, TCP_OFFSET, 1])[2] for q in path]
    return float(heights[-1] - min(heights))


def check_release(world, chain, observation, release, carried, held, opening):
    approach = joint_path(observation, release, 2.)
    if path_dip(chain, approach) > MAX_DIP:
        raise RuntimeError("observe_release: arm would dip below the release height")
    untwisted = observation.copy()
    untwisted[0] = 0
    phases = (("observe_release", observation, release, 2., True), ("released_retreat", release, observation, 2., False),
              ("untwist", observation, untwisted, 4., False), ("home", untwisted, np.zeros(6), 4., False))
    checks = []
    for name, start, end, step, carrying in phases:
        path = joint_path(start, end, step)
        for q in reversed(path) if name == "observe_release" else path:
            world.check(name, q, held / 2 if carrying else opening / 2, carried=carried if carrying else None,
                        carried_clearance=CARRY_CLEARANCE if carrying else None)
        checks.append(dict(phase=name, samples=len(path)))
    return checks


def plan_capture(capture, grasp_path, output, *, empty_run=False, session=None, age_s=None):
    from arm_model import DEFAULT_URDF, DEFAULT_POSES, PROFILES, load_model

    timing = Timings(output)
    grasp = json.loads(Path(grasp_path).read_text())
    extents = np.asarray(grasp["object_extent_base_m"], dtype=float)
    if extents.shape != (3,) or not np.isfinite(extents).all() or np.any(extents <= 0):
        raise ValueError("recorded object size is invalid")
    with np.load(capture, allow_pickle=False) as scene:
        if str(scene["object_name"]) != "depth_table":
            raise ValueError("placement requires a fresh depth-table observation")
        # The planner may run on another machine; its clock is not the capture clock.
        age = time.time() - float(scene["captured_at"]) if age_s is None else float(age_s)
        if not np.isfinite(age) or not 0 <= age <= 60:
            raise RuntimeError("table observation is stale; capture again")
        observation = np.asarray(scene["joints_rad"], dtype=float)
        expected = np.deg2rad(PROFILES["place"]["joint_degrees"])
        if observation.shape != (6,) or not np.isfinite(observation).all() or np.max(np.abs(observation - expected)) > np.deg2rad(3):
            raise RuntimeError("table capture is not at the place observation pose")
        with timing.stage("table_support_candidates"):
            points, valid, _ = scene_points(scene)
            inliers, centroid, normal = table_plane(points, valid)
            candidates = release_points(points, valid, inliers, centroid, normal)
        if session is None:
            with timing.stage("model_load"):
                model, _, _ = load_model(DEFAULT_URDF, DEFAULT_POSES)
                chain = ArmChain(model, PROFILES["joint_names"])
        else:
            chain = session.chain
        attachment = held_transform(chain, grasp)
        opening = min(MAX_OPENING, max(float(grasp["gripper_open_m"]), float(grasp["grip_max_width_m"]) + .015))
        held = float(grasp["expected_width_m"])
        reasons, reachable = Counter(), 0
        deadline = time.monotonic() + PLAN_BUDGET_S
        context = collision_model(DEFAULT_URDF) if session is None else nullcontext(session.collision)
        solved = None
        with context as (client, arm):
            # Only the measured table: it may stand higher than the arm's own base.
            low, high = inliers[:, :2].min(axis=0) - .03, inliers[:, :2].max(axis=0) + .03
            middle = (low + high) / 2
            table_center = np.r_[middle, centroid[2] - normal[:2] @ (middle - centroid[:2]) / normal[2]]
            world = World(client, arm, table_center, normal, table_half=(high - low) / 2)
            try:
                world.carry_box(extents)
                for point in candidates:
                    poses = release_poses(chain, observation, point, normal, extents, attachment)
                    while solved is None and time.monotonic() < deadline:
                        started = time.perf_counter()
                        pair = next(poses, None)
                        timing.add("place_ik", time.perf_counter() - started)
                        if pair is None:
                            break
                        release, pose = pair
                        reachable += 1
                        started = time.perf_counter()
                        try:
                            checks = check_release(world, chain, observation, release, attachment, held, opening)
                            solved = point, release, pose, checks
                        except RuntimeError as error:
                            reasons[str(error)] += 1
                        finally:
                            timing.add("place_collision_checks", time.perf_counter() - started)
                    if solved is not None:
                        break
            finally:
                world.close()
                timing.flush()
        if solved is None:
            bounds = np.round([candidates.min(axis=0), candidates.max(axis=0)], 3).tolist()
            raise RuntimeError(f"table found: {len(candidates)} release points, xyz bounds={bounds} m; "
                               f"{reachable} reachable poses, none passed: {reasons.most_common(3) or 'arm cannot reach above the table'}")
        point, release, pose, checks = solved
        plan = dict(mode="arm_only_observed_table_place", source="fresh_depth_table_rgbd", empty_run=empty_run,
            captured_at=float(scene["captured_at"]), capture_path=str(Path(capture).resolve()),
            grasp_plan=str(Path(grasp_path).resolve()),
            table_analysis=dict(plane=dict(point=centroid.tolist(), normal=normal.tolist()), inlier_points=len(inliers),
                                release_points=len(candidates), reachable_poses=reachable),
            table_top_base_z_m=float(point[2]), support_point_base_m=point.tolist(),
            place_point_base_m=pose["tcp"].tolist(), release_tilt_degrees=pose["tilt_degrees"],
            release_object_center_base_m=pose["object_center"].tolist(),
            release_object_rotation=pose["object_rotation"].tolist(),
            object_extent_base_m=extents.tolist(), release_bottom_clearance_m=RELEASE_CLEARANCE,
            observation_joints_rad=observation.tolist(), release_joints_rad=release.tolist(),
            gripper_open_m=opening, grip_min_width_m=grasp["grip_min_width_m"], grip_max_width_m=grasp["grip_max_width_m"],
            collision_checks=checks)
    Path(output).write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False))
    from arm_only_events import emit
    emit('plan', action='place', plan=plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--grasp-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--empty-run", action="store_true")
    args = parser.parse_args()
    plan_capture(args.capture, args.grasp_plan, args.output, empty_run=args.empty_run)


if __name__ == "__main__":
    main()
