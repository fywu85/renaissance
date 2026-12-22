"""Rendering-only hardware for the articulated Shadow E3M5, in millimetres.

All moving pieces follow measured MuJoCo body frames. The cable looms are
interpolated between anchors on the wrist and knuckles. No rendering
geometry is installed in the physics scene.
"""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .geometry import _triangles, _unit


def _axes(axis):
    z = _unit(np.array(axis, float))
    y = _unit(np.cross(z, np.eye(3)[np.argmin(abs(z))]))
    return np.column_stack((np.cross(y, z), y, z))


def _unit_rows(a):
    return a / np.maximum(1e-12, np.linalg.norm(a, axis=-1, keepdims=True))


@lru_cache(None)
def _sides(rows, count):
    lower = np.arange(count * (rows - 1))
    side = np.roll(lower.reshape(-1, count), -1, axis=1).ravel()
    return np.stack(
        (lower, side, side + count, lower, side + count, lower + count), axis=1
    ).ravel()


class Parts:
    def __init__(self):
        self.pieces = []
        self.body = 0

    def geometry(self, xyz, normals, faces, material, *, ambient=None):
        v = np.empty((xyz.size // 3, 9), dtype=np.float32)
        v[:, :3] = xyz.reshape(-1, 3) * 0.001
        v[:, 3:6] = np.broadcast_to(normals, xyz.shape).reshape(-1, 3)
        v[:, 6:] = [self.body, material, 1.0]
        if ambient is not None:
            v[:, 8] = ambient.ravel()
        self.pieces.append(v[np.ravel(faces)])

    def loft(self, sections, mat, *, caps=True, normals=None):
        """Connect successive closed profiles with matching sample counts."""
        rows, count = sections.shape[:2]
        if normals is None:
            tangent = _unit_rows(
                np.roll(sections, -1, axis=1) - np.roll(sections, 1, axis=1)
            )
            length = _unit_rows(np.gradient(sections, axis=0))
            normals = _unit_rows(np.cross(tangent, length))
        self.geometry(sections, normals, _sides(rows, count), mat)
        if caps:
            for ring, sign in [(sections[0], -1), (sections[-1], 1)]:
                center = ring.mean(axis=0)
                n = _unit(np.cross(ring[0] - center, ring[1] - center)) * sign
                self.geometry(
                    np.vstack((ring, center)),
                    np.tile(n, (count + 1, 1)),
                    np.stack(
                        (
                            np.arange(count),
                            (np.arange(count) + 1) % count,
                            np.full(count, count),
                        ),
                        axis=1,
                    ),
                    mat,
                )

    def tube(self, points, radius, mat, *, sides=10, samples=0):
        path = np.array(points, dtype=float)
        if samples:
            t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            path = CubicSpline(t, path, bc_type="natural")(
                np.linspace(0.0, t[-1], samples)
            )
        if len(path) == 2:
            basis = _axes(path[1] - path[0])
            x, y = basis[:, 0], basis[:, 1]
        else:
            direction = _unit_rows(np.gradient(path, axis=0))
            side = np.eye(3)[np.abs(direction).max(axis=0).argmin()]
            y = _unit_rows(np.cross(direction, side))
            x = np.cross(y, direction)
        a = np.arange(sides)[:, None] * (2 * np.pi / sides)
        normals = np.expand_dims(x, -2) * np.cos(a) + np.expand_dims(y, -2) * np.sin(a)
        self.loft(path[:, None] + normals * radius, mat, normals=normals)

    def pin(self, center, axis, radius, length, mat, sides=24):
        delta = np.array(axis) * length * 0.5
        self.tube([center - delta, center + delta], radius, mat, sides=sides)

    def box(self, center, half, mat, r=1.0, rot=None):
        """Rounded rectangular housing with continuous flat-to-fillet normals."""
        if rot is None:
            rot = np.eye(3)
        h = np.array(half)
        r = min(r, h.min() * 0.99)
        angles = np.deg2rad(
            (np.arange(4)[:, None] * 90 + np.linspace(0, 90, 5)).ravel()
        )
        around = np.stack((np.cos(angles), np.sin(angles)), axis=1)
        corners = np.repeat([[1, 1], [-1, 1], [-1, -1], [1, -1]], 5, axis=0)
        tilt = np.deg2rad([-89, -60, -30, 0, 0, 30, 60, 89])[:, None, None]
        n = np.concatenate(
            (around * np.cos(tilt), np.ones((1, 20, 1)) * np.sin(tilt)), axis=2
        )
        xyz = n * r
        xyz[:, :, :2] += corners * (h[:2] - r)
        xyz[:, :, 2:] += (h[2] - r) * np.sign(
            tilt + np.linspace(-1e-6, 1e-6, 8)[:, None, None]
        )
        self.loft(xyz @ rot.T + center, mat, normals=n @ rot.T)

    def turn(self, center, axis, profile, mat, sides=40):
        """Turn a profile of (axial position, radius) samples around a pin."""
        frame = _axes(axis)
        t = (np.arange(sides) * 2 * np.pi / sides)[None, :]
        heights, radii = np.array(profile).T[:, :, None]
        v = np.stack(
            (
                radii * np.cos(t),
                radii * np.sin(t),
                np.broadcast_to(heights, (len(heights), sides)),
            ),
            axis=2,
        )
        self.loft(v @ frame.T + center, mat)

    def sheath(self, profile, mat, power=0.75, sides=44):
        """Rounded extrusion along the length of a phalanx."""
        t = np.arange(sides) * 2 * np.pi / sides
        xy = np.stack([np.cos(t), np.sin(t)], axis=1)
        xy = np.sign(xy) * np.abs(xy) ** power
        v = np.stack(
            [
                np.column_stack((xy * [rx, ry] + [0, cy], np.full(sides, z)))
                for z, rx, ry, cy in profile
            ]
        )
        self.loft(v, mat)

    def bolt(self, point, axis, radius=1.7, *, socket=0.44):
        self.turn(
            point,
            axis,
            [
                (-0.36, radius),
                (0.12, radius),
                (0.28, 0.94 * radius),
                (0.31, 0.85 * radius),
            ],
            2,
            24,
        )
        self.pin(
            point + np.array(axis) * 0.36, axis, radius * socket, 0.16, 23, sides=6
        )

    def finish(self):
        return np.concatenate(self.pieces)


def _oem_mesh(parts, model, geom, material):
    mesh = model.geom_dataid[geom]
    start = model.mesh_faceadr[mesh]
    faces = slice(start, start + model.mesh_facenum[mesh])
    xyz = model.mesh_vert[model.mesh_vertadr[mesh] + model.mesh_face[faces]]
    normals = model.mesh_normal[
        model.mesh_normaladr[mesh] + model.mesh_facenormal[faces]
    ]
    rot = Rotation.from_quat(np.roll(model.geom_quat[geom], -1)).as_matrix()
    xyz = (xyz @ rot.T + model.geom_pos[geom]) * 1000
    normals = _unit_rows(normals @ rot.T)
    if model.body(model.geom_bodyid[geom]).name == "rh_thdistal":
        # Shorter rounded fingertip in the recording. Only the outer visual
        # shell changes. The OEM joint pivot and physical pad stay in place.
        xyz[..., 2] -= np.maximum(xyz[..., 2] - 19, 0) * 0.26
    if model.body(model.geom_bodyid[geom]).name == "rh_rfmiddle":
        xyz[..., 1] += 2.8 * np.clip((xyz[..., 1] + 3) * 0.1, 0, 1)
    if model.body(model.geom_bodyid[geom]).name == "rh_wrist":
        # The lower cheek clears the dark fixed housing at the bearing.
        # Only the comparison shell changes. The joint, indicator and
        # polished guide above the pivot retain their OEM frames.
        y = xyz[..., 1]
        y -= 0.84 * np.maximum(0.0, y - 2.0)
        normals[..., 1] *= np.where(y > 2.0, 1.0 / 0.16, 1.0)
        normals = _unit_rows(normals)
    if model.body(model.geom_bodyid[geom]).name == "rh_palm":
        # Taper the underside to the polished edge of the recorded palm.
        x, y, z = xyz.transpose(2, 0, 1)
        lip = np.clip((x - 22) / 9, 0, 1) * np.clip((90 - z) / 37, 0, 1)
        y -= lip * np.maximum(y - 6.0, 0) * 0.51
        # The cast aluminium wrist meets the rounded palm cover. The signed
        # distance is interpolated over the actual mesh, including its rim.
        material = 40
        # The centre of the end cap is offset from the palm's joint
        # origin. Fit the near arc in the moving cover's own YZ plane.
        edge = -3.55 + 0.475 * y + 0.0303 * y**2
        seam = z - np.minimum(edge, 0.0) + np.maximum(0.0, 35 - x) * 2.4
    parts.geometry(xyz, normals, np.arange(xyz.shape[0] * 3), material)
    if material == 40:
        parts.pieces[-1][:, 8] = seam.ravel()


def _tip(parts, thumb):
    # Moulded cap, side seams and sensor backing.
    h = 9.0 if thumb else 7.0
    depth = 27.91 if thumb else 26.0
    width = 6.4 if thumb else 4.25
    parts.box([0, h - 0.95, 15.8], [width, 1.5, 10.5], 1, 1.4)
    for side in (-1, 1):
        parts.tube(
            [
                [side * width, h - 0.85, 5],
                [side * width, h - 0.15, 14],
                [side * width, h - 0.41, 23],
            ],
            0.26,
            23,
            samples=9,
        )
    if thumb:
        # The visible pivot is a cylindrical sleeve around the distal hinge.
        # A narrow bronze washer separates the two cheeks of the barrel.
        pivot = np.array([0, 0, 2.45])
        parts.turn(
            pivot,
            [1, 0, 0],
            [
                (-5.95, 8.45),
                (-5.52, 9.56),
                (-5.14, 9.82),
                (4.46, 9.82),
                (4.92, 9.52),
                (5.2, 8.45),
            ],
            43,
            56,
        )
        parts.pin(pivot + [-1.12, 0, 0], [1, 0, 0], 9.86, 0.58, 17, sides=56)
        parts.bolt(np.array([-0.69, h + 0.61, 12.66]), [0, 1, 0], 1.78, socket=0.31)
    else:
        parts.bolt(np.array([0, h + 0.61, 13.3]), [0, 1, 0], 1.27)
    axis = np.array([0, 0.928, 0.373])
    p = np.array([-1.62 if thumb else 0, h - 0.4, depth])
    r = 5.8 if thumb else 3.67
    parts.turn(p, axis, [(-2.4, r * 0.90), (-0.9, r), (0.24, r), (0.43, r * 0.92)], 1)
    # A smoked translucent cover surrounds the emitter. Shade the whole
    # window consistently, including regions saturated in the reference.
    parts.turn(p, axis, [(0.4, r * 0.84), (0.50, r * 0.83), (0.52, 2.05)], 42)
    parts.pin(p + 0.59 * axis, axis, 1.49, 0.22, 42)
    # The emitter sits behind a recessed, directional indicator window.
    for radius, offset, mat in [(1.05, 0.92, 16), (0.45, 0.99, 24)]:
        first = len(parts.pieces)
        parts.pin(p + offset * axis, axis, radius, 0.09, mat)
        for surface in parts.pieces[first:]:
            surface[:, 3:6] = axis
    if not thumb:
        # Rolled backing plate over the sharp edge of the stock tip housing.
        parts.sheath(
            [
                (24.7, 4.46, 1.82, 4.27),
                (29.0, 4.29, 2.5, 4.29),
                (31.3, 3.64, 2.24, 4.37),
                (32.0, 3.09, 2.06, 4.25),
                (32.67, 2.13, 1.61, 4.17),
                (33.12, 0.74, 0.48, 4.08),
            ],
            1,
            0.91,
            20,
        )

    # Rubber skin extends from the distal pad onto its two flanks.
    r = 8.64 if thumb else 8.5
    h = 8.18 if thumb else 7.48
    z = 30.9 if thumb else 33.05
    t = np.linspace(np.pi * 0.99, 2 * np.pi + 0.02, 37)

    def ring(at, scale):
        offset = -1.15 * (at / z) ** 2 if thumb else 0.0
        return np.column_stack(
            (
                r * scale * np.cos(t) + offset,
                h * scale * np.sin(t) - 0.32,
                np.full(len(t), at),
            )
        )

    sections = np.stack(
        [
            ring(at, scale)
            for at, scale in [
                (6.1, 0.92),
                (7.1, 1.0),
                (11.0, 1.02),
                (z - 9, 1.01),
                (z - 6, 0.94),
                (z - 4, 0.83),
                (z - 2, 0.65),
                (z - 0.7, 0.38),
                (z, 0.1),
            ]
        ]
    )
    sections = np.concatenate(
        [sections, sections[:, ::-1, :] * [0.92, 0.90, 1]], axis=1
    )
    parts.loft(sections, 3)
    parts.pin([0, 0, 0], [1, 0, 0], 6.45, 0.48, 17)


def _moving_parts(model):
    # Use the XML transforms, including the knuckle offsets and mesh-centering
    # rotations, without attaching any display geoms to the controller's plant.
    import mujoco

    from ..scene import HAND_DIR

    visual = mujoco.MjModel.from_xml_path(str(HAND_DIR / "right_hand.xml"))
    p = Parts()
    for g in np.flatnonzero(visual.geom_group == 2):
        name = visual.body(visual.geom_bodyid[g]).name
        if name == "rh_forearm":
            # The filmed motor cover and cable hub differ from the stock housing.
            continue
        p.body = model.body(name).id
        _oem_mesh(p, visual, g, 2 if name == "rh_wrist" else 1)
        if name.endswith("distal"):
            _tip(p, name == "rh_thdistal")
        if name.endswith(("middle", "distal", "knuckle")):
            for side in (-1, 1):
                axis = np.array([side, 0, 0])
                x = 10.4 if "th" in name else 9.25
                p.pin(axis * x, axis, 2.25, 0.37, 23)
                p.bolt(axis * (x + 0.22), axis, 1.58 if "knuckle" not in name else 1.26)
        if name.startswith(("rh_ff", "rh_mf", "rh_rf", "rh_lf")) and name.endswith(
            ("proximal", "middle")
        ):
            proximal = name.endswith("proximal")
            z1, z2 = (11.0, 38.0) if proximal else (6.0, 20.0)
            r = 9.95 if proximal else 9.04
            p.sheath(
                [
                    (z1, r - 0.5, 8.4, -0.86),
                    (z1 + 0.48, r, 8.75, -0.86),
                    (z2 - 0.5, r - 0.15, 8.77, -0.87),
                    (z2, r - 0.5, 8.35, -0.87),
                ],
                22,
                0.71,
            )
            for sign in (-1, 1):
                p.tube(
                    [[sign * (r - 0.4), 0.55, z1], [sign * (r - 0.4), 0.55, z2]],
                    0.21,
                    1,
                )
        if name == "rh_palm":
            # Polished underside and the larger pulley behind the thumb.
            p.box([3, 10.9, 33], [26, 0.64, 30], 2, 0.58)
            p.box([41.12, 9.05, 36], [1.12, 0.84, 22.7], 38, 0.49)
            for z in (13.0, 33.0, 50.0):
                p.pin([42.55, 9.03, z], [1, 0, 0], 0.69, 0.54, 11, sides=12)
            # The far-side cable pulley sits above the flexion axis. Its
            # white cheek and narrow metal rim emerge behind the thumb.
            p.pin([-21, -6.25, -1.15], [1, 0, 0], 15.8, 5.0, 38, sides=56)
            p.pin([-18.65, -6.25, -1.15], [1, 0, 0], 16.15, 1.0, 2, sides=56)
            p.pin([-17.40, -6.25, -1.15], [1, 0, 0], 15.42, 1.5, 38, sides=56)
            for z in (5, 36, 77):
                for x in [-14.0, 10.0]:
                    p.pin([x, -12.07, z], [0, 1, 0], 1.79, 0.3, 23)
                    p.bolt(np.array([x, -12.28, z]), [0, -1, 0], 1.22)
        if name == "rh_wrist":
            # The slotted guide turns with the yoke. Both rails meet the
            # bearing at the front and disappear inside the rear bracket.
            guide = np.array(
                [
                    [28, -10, -10],
                    [33, -8.6, -5],
                    [36, -7.1, 3],
                    [38.5, -6.3, 14],
                    [40, -5.4, 23.7],
                ]
            )
            p.tube(guide, 1.79, 2, samples=20)
            p.tube(guide + [0, 2.52, 0], 1.06, 11, samples=20)
            p.tube(guide + [1.46, 1.58, 0], 0.35, 19, samples=20)
            # The small red indicator travels with the bright metal yoke.
            p.pin([30.6, -9.4, 19.1], [1, 0, 0], 1.63, 1.2, 12, sides=16)
            p.pin([31.3, -9.4, 19.1], [1, 0, 0], 1.11, 0.36, 41, sides=16)
            for x, sign in [(-31, -1), (36, 1)]:
                p.pin([x, 0, 34], [1, 0, 0], 10.9, 1.3, 1, 44)
                p.bolt(np.array([x + sign * 0.55, 0, 34]), [sign, 0, 0], 3.2)
    return p.finish()


def _housing(p):
    # A swept, eight-sided flange blends into the circular rear cover.
    t = np.arange(96) * (np.pi / 48)
    circle = np.stack([np.cos(t), np.zeros_like(t), np.sin(t)], axis=1)
    octagon = (
        circle
        / np.maximum(np.max(abs(circle), axis=1), np.sum(abs(circle), axis=1) / 1.43)[
            :, None
        ]
    )

    def bottom(x):
        # The lower run of cable anchors is inset relative to the painted
        # octagon. The plate is shallower on this side to clear the loom.
        return 48.3 + 0.06 * x

    def profile(y, radius, shape):
        ring = (circle * (1 - shape) + octagon * shape) * radius + [0, y, 108]
        lip = np.clip((y + 25) / 9, 0, 1)
        ring[:, 2] += lip * np.maximum(0.0, bottom(ring[:, 0]) - ring[:, 2])
        return ring

    p.pin([0, -165, 108], [0, 1, 0], 65, 8, 15, 96)
    p.loft(
        np.stack(
            [
                profile(*v)
                for v in [
                    (-164, 66, 0),
                    (-162, 66.8, 0),
                    (-157, 67.8, 0),
                    (-124, 67.3, 0),
                    (-79, 66, 0.23),
                    (-56, 65.8, 0.74),
                    (-52, 65.8, 0.85),
                    (-51, 65.4, 0.88),
                    (-50, 65.8, 0.88),
                    (-44, 66.2, 0.95),
                    (-41, 67.2, 1),
                    (-38, 67.2, 1),
                    (-36, 67, 1),
                    (-21, 67, 1),
                    (-17, 67, 1),
                    (-16, 66, 1),
                ]
            ]
        ),
        14,
    )
    # The back side of the face plate has a rounded rim outside the cable hub.
    p.loft(
        np.stack(
            [profile(-16.1, 66, 0.89), profile(-14, 65.6, 0.67), profile(-11, 64, 0.55)]
        ),
        1,
    )
    p.loft(np.stack([profile(-12.45, 63, 1), profile(-12, 62, 1)]), 23)
    # Rounded shoulders on the far side of the outer mounting plate.
    edge = np.array(
        [
            [-28, 165],
            [-35, 163],
            [-42, 160],
            [-48, 157],
            [-55, 151],
            [-61, 145],
            [-66, 137],
            [-69, 130],
            [-69, 76],
            [-67, 70],
            [-62, 63],
            [-55, 56],
            [-44, 50],
            [-34, 48],
            [-22, 47],
        ]
    )
    p.loft(
        np.stack(
            [
                np.column_stack((edge[:, 0], np.full(len(edge), y), edge[:, 1]))
                for y in (-14, -10)
            ]
        ),
        1,
    )
    # Cable terminations around the four flat parts of the face plate.
    for i in range(4):
        rot = Rotation.from_euler("y", i * np.pi / 2).as_matrix()
        for j in range(-4, 5):
            end = np.array([0, -11.9, 108]) + rot @ [63, 0, 6.0 * j]
            if i == 1:
                end[2] = bottom(end[0]) + 2.1
            hub = np.array([0, -4, 108]) + rot @ [18, 0, 2.2 * j]
            p.pin(end, [0, 1, 0], 2.3, 2, 1)
            p.tube([end, hub], 0.43, 17)
            p.tube([0.55 * end + 0.45 * hub, hub], 0.77, 12)
        screw = np.array([0, -11.9, 108]) + rot @ [41, 0, 41]
        p.pin(screw, [0, 1, 0], 4, 2, 1)
        p.bolt(screw + [0, 1, 0], [0, 1, 0])
    # Side vent grid, perimeter screws and the case split.
    for a in np.arange(-18, 19, 3.1):
        for b in np.arange(-18, 19, 3.1):
            if 7 < np.hypot(a, b) < 18:
                p.pin(
                    [69.4 - 0.0072 * a * a, -122 + b, 112 + a],
                    [1, 0, 0],
                    0.54,
                    1.1,
                    12,
                    8,
                )
    for ang in [0.61, 1.1, -0.61, -1.1]:
        n = [np.cos(ang), 0, np.sin(ang)]
        for y in [-151, -65]:
            p.pin(np.array([0, y, 108]) + np.array(n) * 68.5, n, 1.4, 1.0, 13)
    p.tube(
        [
            [46, -154, 160],
            [47, -101, 159],
            [49, -61, 159],
            [48, -41, 157],
            [48, -16, 157],
        ],
        0.19,
        17,
    )
    for direction in [-1, 1]:
        z = 112 + direction * 24
        p.pin([0, 5, z], [0, 0, 1], 13, 12, 1)
        p.box([0, -4, z], [22, 12, 7], 1, 4)
        p.box([0, -2, z + direction * 6], [16, 7, 3], 13, 2)
        for side in [-1, 1]:
            p.tube(
                [
                    [side * 33, -11, z + direction * 10],
                    [side * 17, 2, z],
                    [side * 12, 9, z],
                ],
                6.4,
                1,
                sides=24,
            )
        p.bolt(np.array([11, 6, z + direction * 6]), [1, 0, 0], 3.2)
    p.box(_unproject(671, 435, 897), [3, 3, 3], 11, 1.1)
    p.pin(_unproject(671, 435, 893), [1, 0, 0], 1.26, 0.63, 16)
    p.pin(_unproject(671, 435, 892), [1, 0, 0], 0.46, 0.24, 24)
    for sign in [1, -1]:
        p.box([19, 5, 112 + sign * 23], [13, 22, 7.2], 1, 3)
        p.box([32, -7, 112 + sign * 28], [7, 10, 9], 1, 3.2)
        p.pin([16, 18, 112 + sign * 23], [0, 1, 0], 6, 14, 1)
        p.bolt(np.array([16, 25, 112 + sign * 23]), [0, 1, 0], 2.2)
        p.pin([23, 6, 112 + sign * 9], [0, 0, 1], 9.3, 13, 2)
    p.pin([22, 6, 112], [0, 0, 1], 11, 4, 2)
    p.pin([24, 6, 112], [0, 0, 1], 11.35, 1, 1)
    p.tube(
        [[30, -10, 140], [30, -3, 140], [25, 8, 134], [21, 24, 134]], 5.3, 1, samples=16
    )
    p.tube([[40, -7, 149], [43, 2, 133], [38, 9, 124]], 1.3, 1, samples=15)


def _unproject(x, y, depth):
    """World-space hardware anchors with a measured pixel and estimated depth."""
    from .geometry import CAMERA, extrinsics

    f, eye, axes = extrinsics(CAMERA)
    return eye + np.array([(x - 960) / f, (540 - y) / f, -1]) @ axes * (
        depth * CAMERA[-1] / 923.12
    )


def _lower_indicator():
    """Pilot mounted on the fixed lower bracket, with the same mesh in both states."""
    p = Parts()
    p.body = -1
    # The opening frame shows the ivory bezel and the unlit lens.
    center = np.array([-11.1, 20.0, 74.4])
    frame = Rotation.from_euler("zy", [-43, -16], degrees=True).as_matrix()
    frame = frame @ Rotation.from_euler("y", -16, degrees=True).as_matrix()
    axis = frame[:, 1]
    p.box(center - axis * 6.4, [3.35, 6.7, 4.1], 1, 0.95, frame)
    p.box(center, [2.47, 0.64, 3.1], 38, 0.66, frame)
    p.pin(center + axis * 0.65, axis, 1.41, 0.16, 16)
    p.pin(center + axis * 0.77, axis, 0.66, 0.16, 24)
    lit = p.finish()
    lamp = np.isin(lit[:, 7], (16, 24))
    dark = lit.copy()
    dark[lit[:, 7] == 16, 7] = 38
    dark[lit[:, 7] == 24, 7] = 17
    # Two illuminated frames in three at 59.94 fps. Integrate the
    # emission over a cycle to avoid strobing at the replay frame rate.
    lit[lamp, 8] = 2.4 * (2.0 / 3.0)
    return dark, lit


def _lab(p):
    # Two slotted uprights and a cross member bolted to the support panel.
    from .geometry import CAMERA, extrinsics

    _, _, axes = extrinsics(CAMERA)
    rail = axes.T
    for u, depth in [(895, 1450), (1426, 1290)]:
        center = _unproject(u, 540, depth)
        post = Rotation.from_rotvec(axes[2] * 0.013).as_matrix() @ rail
        p.box(center, [26, 420, 15], 28, 2, post)
        for x, dx in [(-10, 3), (7, 5), (14, 3)]:
            p.box(center + post @ [x, 0, 15], [dx, 420, 1], 28, 0.8, post)
    # At 27.5 s the wrist uncovers the full lower rail.
    lower = Rotation.from_rotvec(axes[2] * 0.147).as_matrix() @ rail
    bar = _unproject(1162, 480, 1255)
    p.box(bar, [95, 18.6, 11], 29, 1.5, lower)
    p.box(bar + lower @ [0, 15.2, 10.9], [94, 2.5, 1.1], 30, 0.9, lower)
    p.box(bar + lower @ [0, -2, 11], [95, 3, 1], 31, 0.9, lower)
    beam = Rotation.from_rotvec(axes[2] * 0.096).as_matrix() @ rail
    center = _unproject(650, 230, 1200)
    p.box(center, [257, 19, 14], 26, 1.6, beam)
    p.box(center + beam @ [0, 0, 14], [257, 3, 1], 27, 0.5, beam)
    p.box(_unproject(1466, 27, 1150), [30, 29, 14], 1, 2, rail)
    p.pin(_unproject(1472, 37, 1135), axes[2], 2.6, 1, 23)
    wood = Rotation.from_rotvec(axes[2] * 0.077).as_matrix() @ rail
    p.box(_unproject(185, 507, 1105), [149, 86, 11], 15, 3, wood)
    p.box(_unproject(105, 794, 1104), [115, 4.5, 12], 1, 1.4, wood)
    p.box(_unproject(65, 833, 1090), [13, 10.5, 6], 1, 3, wood)
    p.pin(_unproject(61, 872, 1090), axes[1], 5, 22, 1)
    for radius, path in [
        (
            2.55,
            [
                (60, 864),
                (67, 947),
                (145, 1022),
                (213, 1017),
                (281, 924),
                (293, 834),
                (286, 752),
            ],
        ),
        (
            2.13,
            [
                (171, 1012),
                (190, 1061),
                (246, 1051),
                (280, 1010),
                (307, 913),
                (315, 748),
            ],
        ),
    ]:
        p.tube([_unproject(x, y, 1090) for x, y in path], radius, 1, samples=44)
    p.tube(
        [_unproject(x, y, 1080) for x, y in [(144, 796), (150, 837), (171, 1004)]],
        4.2,
        2,
    )
    p.box(_unproject(960, 540, 1900), [750, 550, 10], 25, 2.0, rail)


def _polished_shells(vertices):
    """Roll the highlight over the moulded edge, leaving contact geometry intact.

    Split each planar face into a flat center and a narrow rim with shared
    normals. Work on the complete polygon so the triangulation diagonals
    never show through a moving reflection.
    """
    shell = vertices[vertices[:, 7] == 4]
    for body in np.unique(shell[:, 6]):
        group = shell[shell[:, 6] == body]
        points, inverse = np.unique(group[:, :3], axis=0, return_inverse=True)
        normals, flat = np.unique(group[:, 3:6].round(4), axis=0, return_inverse=True)
        adjacent = np.zeros((len(points), len(normals)))
        adjacent[inverse, flat] = 1
        smooth = _unit_rows(adjacent @ normals)
        for i, n in enumerate(normals):
            ids = np.flatnonzero(adjacent[:, i])
            center = points[ids].mean(0)
            local = points[ids] - center
            u, v = _axes(n)[:, :2].T
            ids = ids[np.argsort(np.arctan2(local @ v, local @ u))]
            outer = points[ids]
            edge = _unit_rows(np.roll(outer, -1, axis=0) - outer)
            inset = np.cross(n, edge)
            inner = outer + 0.00034 * (inset + np.roll(inset, 1, axis=0))
            # One triangle fan inside and two triangles per side of the rim.
            count = len(ids)
            ij = np.arange(count)
            k = np.roll(ij, -1)
            faces = np.stack(
                (
                    ij,
                    k,
                    k + count,
                    ij,
                    k + count,
                    ij + count,
                    ij + count,
                    k + count,
                    np.full(count, count * 2),
                ),
                axis=1,
            )
            xyz = np.vstack((outer, inner, center))
            dirs = np.vstack((smooth[ids], np.tile(n, (count + 1, 1))))
            attrs = np.broadcast_to([body, 4, 1], (len(xyz), 3))
            yield np.column_stack((xyz, dirs, attrs))[faces.ravel()].astype(np.float32)


class ShadowGeometry:
    def __init__(self, model, lab):
        self.model = model
        self.lab = lab
        parts = Parts()
        _housing(parts)
        if lab:
            import mujoco

            from ..release import HAND as OPENING_JOINTS
            from .wiring import Harness

            rest = mujoco.MjData(model)
            rest.qpos[: len(OPENING_JOINTS)] = OPENING_JOINTS
            mujoco.mj_kinematics(model, rest)
            _lab(parts)
            self.harness = Harness(model, rest)
            self.indicator = _lower_indicator()
        self.static = parts.finish()
        cube = _triangles(model)
        vertices = np.vstack(
            (_moving_parts(model), cube[cube[:, 7] > 4], *_polished_shells(cube))
        )
        self.bodies = []
        for i in np.unique(vertices[:, 6]).astype(int):
            local = vertices[vertices[:, 6] == i]
            self.bodies.append((i, local))

    def vertices(self, data, *, running=False):
        parts = [self.static]
        for i, local in self.bodies:
            rot = data.xmat[i].reshape(3, 3).astype("f4")
            world = local.copy()
            world[:, :3] = local[:, :3] @ rot.T + data.xpos[i].astype("f4")
            world[:, 3:6] = local[:, 3:6] @ rot.T
            parts.append(world)
        if self.lab:
            parts.append(self.indicator[int(running)])
            loom = Parts()
            self.harness.build(loom, data)
            parts.append(loom.finish())
        return np.vstack(parts)
