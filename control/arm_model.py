"""Load the dog-and-arm URDF used by the planner and the 3D viewer."""
from __future__ import annotations

import io
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from yourdfpy import URDF

HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'assets/dog_piper'
DEFAULT_URDF = Path(os.environ.get('DOG_PIPER_URDF', str(ASSETS / 'urdf/dog_piper.urdf')))
DEFAULT_POSES = Path(os.environ.get('DOG_PIPER_POSES', str(ASSETS / 'base.yaml')))
PROFILES = json.loads((HERE.parent / 'shared/observation_poses.json').read_text())


def load_model(urdf_path: Path, pose_path: Path):
    tree = ET.parse(urdf_path)
    # The floating world root is positioned by the viewer, not an actuated DOF.
    # Change only the in-memory copy; preserve the user's source URDF.
    for joint in tree.findall('joint'):
        if joint.get('type') == 'floating':
            joint.set('type', 'fixed')
    model = URDF.load(io.BytesIO(ET.tostring(tree.getroot())),
                      mesh_dir=str(urdf_path.parent), load_collision_meshes=False)
    # BaseLoader preserves the zero-prefixed robot ID (YAML 1.1 treats it as octal).
    data = yaml.load(pose_path.read_text(), Loader=yaml.BaseLoader)
    settings = data['0315']
    names = settings['joint_names']
    return model, *(dict(zip(names, map(float, settings[key]))) for key in ('lie_down_pos', 'default_dof_pos'))


def floor_height(model: URDF) -> float:
    """Ground full visual geometry using cached per-mesh convex hull vertices."""
    if not hasattr(model, '_demo_hulls'):
        model._demo_hulls = {}
        for name, mesh in model.scene.geometry.items():
            # Convex hull vertices preserve extrema under any rigid transform.
            try:
                with np.errstate(divide='ignore', invalid='ignore'):
                    vertices = mesh.convex_hull.vertices
            except Exception:
                vertices = mesh.vertices
            model._demo_hulls[name] = vertices
    lowest = np.inf
    for node in model.scene.graph.nodes_geometry:
        matrix, geometry = model.scene.graph[node]
        points = model._demo_hulls[geometry]
        lowest = min(lowest, float(np.min(points @ matrix[2, :3] + matrix[2, 3])))
    if not np.isfinite(lowest):
        raise ValueError('No finite visual geometry bounds')
    return -lowest
