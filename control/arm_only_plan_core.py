"""Lightweight kinematics and a reusable collision world shared by both planners."""
from contextlib import contextmanager
from functools import lru_cache
import tempfile
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

BASE_LINK, FLANGE_LINK = "piper_base_link", "piper_flange_link"
TCP_OFFSET = .1358
FINGERS = (8, 9)


class ArmChain:
    """Six-joint FK/IK about 100x faster than walking the whole URDF scene graph."""

    def __init__(self, model, names):
        by_child = {joint.child: joint for joint in model.robot.joints}
        steps, link = [], FLANGE_LINK
        while link != BASE_LINK:
            joint = by_child[link]
            index = names.index(joint.name) if joint.name in names else None
            steps.append((np.array(joint.origin if joint.origin is not None else np.eye(4), dtype=float),
                          index, None if index is None else np.array(joint.axis, dtype=float)))
            link = joint.parent
        self.steps = steps[::-1]
        self.lower = np.array([model.joint_map[n].limit.lower for n in names]) + np.deg2rad(1)
        self.upper = np.array([model.joint_map[n].limit.upper for n in names]) - np.deg2rad(1)

    def forward(self, q, jacobian=False):
        transform = np.eye(4)
        origins, axes = [], []
        for origin, index, axis in self.steps:
            transform = transform @ origin
            if index is None:
                continue
            world_axis = transform[:3, :3] @ axis
            origins.append(transform[:3, 3].copy())
            axes.append(world_axis)
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * q[index]).as_matrix()
            transform = transform @ rotation
        if not jacobian:
            return transform
        end = transform[:3, 3]
        linear = [np.cross(a, end - o) for a, o in zip(axes, origins)]
        return transform, np.vstack((np.array(linear).T, np.array(axes).T))

    def solve(self, rotation, position, seeds, *, iterations=60, position_tolerance=.001, angle_tolerance=.01):
        """Damped least squares; returns limit-respecting joints or None."""
        for seed in seeds:
            q = np.clip(seed, self.lower, self.upper)
            for _ in range(iterations):
                actual, jacobian = self.forward(q, jacobian=True)
                error = np.r_[position - actual[:3, 3],
                              Rotation.from_matrix(rotation @ actual[:3, :3].T).as_rotvec()]
                if np.linalg.norm(error[:3]) <= position_tolerance and np.linalg.norm(error[3:]) <= angle_tolerance:
                    return q
                step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-3 * np.eye(6), error)
                q = np.clip(q + np.clip(step, -.25, .25), self.lower, self.upper)
        return None


@contextmanager
def collision_model(urdf_path):
    """Own a private physics connection and reuse only its immutable arm model."""
    import pybullet as p

    root = ET.parse(urdf_path).getroot()
    for child in list(root):
        if child.tag == "link" and (not child.get("name", "").startswith("piper_") or child.get("name") == "piper_gripper_link"):
            root.remove(child)
        if child.tag == "joint" and (not child.get("name", "").startswith("piper_") or child.get("name") in ("piper_mount_joint", "piper_gripper")):
            root.remove(child)
    for mesh in root.findall(".//mesh"):
        mesh.set("filename", str((urdf_path.parent / mesh.get("filename")).resolve()))
    client = p.connect(p.DIRECT)
    try:
        with tempfile.NamedTemporaryFile(suffix=".urdf") as handle:
            ET.ElementTree(root).write(handle.name)
            arm = p.loadURDF(handle.name, useFixedBase=True,
                flags=p.URDF_USE_SELF_COLLISION | p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT,
                physicsClientId=client)
        yield client, arm
    finally:
        p.disconnect(client)


@lru_cache(maxsize=1)
def default_session():
    """Arm model and collision world, loaded once per process and reused by every plan."""
    from arm_model import DEFAULT_POSES, DEFAULT_URDF, PROFILES, load_model

    model, _, _ = load_model(DEFAULT_URDF, DEFAULT_POSES)
    context = collision_model(DEFAULT_URDF)
    return SimpleNamespace(chain=ArmChain(model, PROFILES['joint_names']), collision=context.__enter__(), context=context)


def ransac_plane(points, *, threshold, iterations, seed, max_tilt_degrees=10.):
    """Best near-horizontal plane through a sample; returns (sample, (point, normal) or None, inlier count)."""
    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), min(6000, len(points)), replace=False)]
    best, best_count = None, 0
    for _ in range(iterations):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-10:
            continue
        normal /= length
        if abs(normal[2]) < np.cos(np.deg2rad(max_tilt_degrees)):
            continue
        count = int((np.abs((sample - a) @ normal) <= threshold).sum())
        if count > best_count:
            best, best_count = (a, normal), count
    return sample, best, best_count


def cuboid_mesh(lower, upper):
    """Merge axis-aligned cuboids so a query costs one BVH lookup, not one per cuboid."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    corners = np.stack([lower, lower, lower, lower, upper, upper, upper, upper], axis=1)
    corners[:, 1, 0] = upper[:, 0]; corners[:, 2, 0:2] = upper[:, 0:2]; corners[:, 3, 1] = upper[:, 1]
    corners[:, 4, 0:2] = lower[:, 0:2]; corners[:, 5, 1] = lower[:, 1]; corners[:, 7, 0] = lower[:, 0]
    offsets = np.arange(len(lower)) * 8
    indices = (faces[None] + offsets[:, None, None]).reshape(-1)
    return corners.reshape(-1, 3), indices


class World:
    """Static table, optional clutter and target for one observation, shared by candidates."""

    def __init__(self, client, arm, table_point, normal, *, table_half=(.4, .3), clutter=None, target=None):
        import pybullet as p
        self.p, self.client, self.arm, self.bodies = p, client, arm, []
        self.normal = np.asarray(normal, dtype=float)
        self.table_rotation = plane_rotation(self.normal)
        self.table = self._body(p.createCollisionShape(p.GEOM_BOX, halfExtents=[*table_half, .02], physicsClientId=client),
            np.asarray(table_point) - self.normal * .02, self.table_rotation.as_quat())
        self.clutter = self._mesh(*clutter) if clutter is not None else None
        self.target = None
        if target is not None:
            vertices, indices, origin, rotation = target
            self.target = self._mesh(vertices, indices, origin, Rotation.from_matrix(rotation).as_quat())
        self.carried = None

    def _body(self, shape, position=(0, 0, 0), orientation=(0, 0, 0, 1)):
        body = self.p.createMultiBody(0, shape, basePosition=list(position), baseOrientation=list(orientation),
                                      physicsClientId=self.client)
        self.bodies.append(body)
        return body

    def _mesh(self, vertices, indices, position=(0, 0, 0), orientation=(0, 0, 0, 1)):
        p = self.p
        shape = p.createCollisionShape(p.GEOM_MESH, vertices=np.asarray(vertices).tolist(),
            indices=np.asarray(indices).tolist(), flags=p.GEOM_FORCE_CONCAVE_TRIMESH, physicsClientId=self.client)
        return self._body(shape, position, orientation)

    def carry_box(self, extents):
        if self.carried is not None:
            self.p.removeBody(self.carried, physicsClientId=self.client)
            self.bodies.remove(self.carried)
        self.carried = self._body(self.p.createCollisionShape(self.p.GEOM_BOX,
            halfExtents=(np.asarray(extents, dtype=float) / 2).tolist(), physicsClientId=self.client))

    def close(self):
        for body in self.bodies:
            self.p.removeBody(body, physicsClientId=self.client)
        self.bodies = []

    def pose(self, q, half_width):
        p, client, arm = self.p, self.client, self.arm
        for index, value in enumerate(q):
            p.resetJointState(arm, index, float(value), physicsClientId=client)
        p.resetJointState(arm, 8, half_width, physicsClientId=client)
        p.resetJointState(arm, 9, -half_width, physicsClientId=client)
        link = p.getLinkState(arm, 6, computeForwardKinematics=True, physicsClientId=client)
        return np.asarray(link[4]), Rotation.from_quat(link[5]).as_matrix()

    def check(self, name, q, half_width, *, carried=None, table_margin=.008, finger_margin=.003,
              carried_tolerance=.012, carried_clearance=None):
        """Raise on a collision. `carried` is (offset, rotation) relative to the flange."""
        p, client, arm = self.p, self.client, self.arm
        position, rotation = self.pose(q, half_width)
        p.performCollisionDetection(physicsClientId=client)
        for contact in p.getClosestPoints(arm, self.table, .03, physicsClientId=client):
            margin = finger_margin if contact[3] in FINGERS else table_margin
            if contact[3] >= 0 and contact[8] < margin:
                raise RuntimeError(f"{name}: arm/table clearance")
        if any(c[8] < -.002 for c in p.getContactPoints(arm, arm, physicsClientId=client)):
            raise RuntimeError(f"{name}: arm self collision")
        if self.clutter is not None and p.getClosestPoints(arm, self.clutter, .003, physicsClientId=client):
            raise RuntimeError(f"{name}: arm intersects visible clutter")
        if carried is None:
            if self.target is not None and any(c[8] < -.001 for c in
                    p.getClosestPoints(arm, self.target, 0, physicsClientId=client)):
                raise RuntimeError(f"{name}: arm hits target")
            return
        offset, relative = carried
        p.resetBasePositionAndOrientation(self.carried, position + rotation @ offset,
            Rotation.from_matrix(rotation @ relative).as_quat(), physicsClientId=client)
        if any(c[3] not in FINGERS and c[8] < -.003 for c in p.getClosestPoints(arm, self.carried, 0, physicsClientId=client)):
            raise RuntimeError(f"{name}: carried object hits arm")
        if any(c[8] < -carried_tolerance for c in p.getClosestPoints(self.carried, self.table, 0, physicsClientId=client)):
            raise RuntimeError(f"{name}: carried object hits support")
        if carried_clearance is not None and p.getClosestPoints(self.carried, self.table, carried_clearance, physicsClientId=client):
            raise RuntimeError(f"{name}: carried object too close to support")


def plane_rotation(normal):
    axis = np.cross([0., 0., 1.], normal)
    if np.linalg.norm(axis) < 1e-10:
        return Rotation.identity()
    return Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.arccos(np.clip(normal[2], -1, 1)))


def joint_path(start, end, step_degrees):
    """The path native MoveJ really takes, not a straight line in joint space.

    Every joint runs at the same angular speed and stops when it arrives, so
    short moves finish first. This reproduced the measured deviation of 14 real
    segments to 0.26 degrees; a straight line misses dips of several centimetres.
    """
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    delta = end - start
    travel = float(np.max(np.abs(delta)))
    count = max(4, int(np.ceil(travel / np.deg2rad(step_degrees))) + 1)
    return [start + np.sign(delta) * np.minimum(np.abs(delta), t) for t in np.linspace(0, travel, count)]
