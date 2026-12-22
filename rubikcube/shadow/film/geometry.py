"""Perspective fit in millimetres and render-only sticker geometry."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..scene import FACES, NORMALS

# Azimuth, elevation and roll in radians, wrist pixel, px/mm and depth in mm.
CAMERA = np.array(
    [
        0.600233897,
        0.157572787,
        -0.017801278,
        811.195250068,
        561.34055249,
        4.019727862,
        1081.953746091,
    ]
)
WRIST = np.array([0.0, 6.0, 112.0])


def extrinsics(c):
    a, e, roll, u, v, scale, dist = c
    f = scale * dist
    out = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0])
    axes = Rotation.from_rotvec([0, 0, roll]).as_matrix() @ np.array(
        [right, np.cross(out, right), out]
    )
    eye = WRIST + np.array([(960 - u) / scale, (v - 540) / scale, dist]) @ axes
    return f, eye, axes


def projection(c):
    f, eye, axes = extrinsics(c)
    view = np.eye(4)
    view[:3, :3], view[:3, 3] = axes, -axes @ eye * 0.001
    near, far = 0.04, 4.0
    return (
        np.array(
            [
                [f / 960, 0, 0, 0],
                [0, f / 540, 0, 0],
                [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
                [0, 0, -1, 0],
            ]
        )
        @ view
    )


def _unit(vector):
    return vector / np.linalg.norm(vector)


def _decal(half, thickness, normal):
    u = np.eye(3)[(np.argmax(abs(normal)) + 1) % 3]
    v = np.cross(normal, u)
    # Round the printed corners within the bounds of the original flat visual sticker.
    radius = 0.16 * half
    edge = []
    for sx, sy, angle in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for t in np.deg2rad(np.linspace(angle, angle + 90, 9)):
            edge.append(
                (sx * (half - radius) + radius * np.cos(t)) * u
                + (sy * (half - radius) + radius * np.sin(t)) * v
            )
    points = np.stack(
        [np.zeros_like(edge), edge, np.roll(edge, -1, axis=0)], axis=1
    ).reshape(-1, 3)
    return points + normal * thickness, np.broadcast_to(normal, points.shape)


def _triangles(model):
    triangles = []
    for geom in range(model.ngeom):
        name = model.geom(geom).name
        if name.endswith("_shell"):
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
            faces = model.mesh_face[start : start + count]
            xyz = model.mesh_vert[model.mesh_vertadr[mesh] + faces]
            norms = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
            norms /= np.maximum(1e-12, np.linalg.norm(norms, axis=1, keepdims=True))
            xyz, normals, material = xyz.reshape(-1, 3), np.repeat(norms, 3, axis=0), 4
        elif "_sticker_" in name:
            face = FACES.index(name[-1])
            size = model.geom_size[geom]
            xyz, normals = _decal(size.max(), size.min(), NORMALS[face])
            material = 5 + face
        else:
            continue
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        rot = rotation.reshape(3, 3)
        xyz = xyz @ rot.T + model.geom_pos[geom]
        attrs = np.broadcast_to([model.geom_bodyid[geom], material, 1], (len(xyz), 3))
        triangles.append(np.column_stack((xyz, normals @ rot.T, attrs)))
    return np.vstack(triangles).astype("f4")
