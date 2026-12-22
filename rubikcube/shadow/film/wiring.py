"""Display-only Shadow wiring. Curves are fitted in 3D, in millimetres.

The opening footage gives a rest path. The motor housing supports the braid,
a hanging return loop and a flexible taped joint. Ten leads share a connector
under the hand. No cable applies force to the simulated mechanism.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .geometry import _unit


def _lead(points, depths):
    """Survey points in the calibration frame and their optical depths in mm."""
    from .geometry import CAMERA, extrinsics

    f, eye, axes = extrinsics(CAMERA)
    screen = np.array(points)
    rays = np.column_stack(
        ((screen[:, 0] - 960) / f, (540 - screen[:, 1]) / f, -np.ones(len(screen)))
    )
    return eye + rays @ axes * np.asarray(depths)[..., None]


def _unit_rows(values):
    return values / np.maximum(1e-10, np.linalg.norm(values, axis=-1, keepdims=True))


def _sample(path, count):
    knots = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return CubicSpline(knots, path, bc_type="natural")(
        np.linspace(0.0, knots[-1], count)
    )


def _length(path):
    return np.linalg.norm(np.diff(path, axis=0), axis=1).sum()


def _bend(path, start, end, guide=None, *, bow=None):
    """Preserve the free length of a wire when its attachments move."""
    chord = path[-1] - path[0]
    target = end - start
    a, b = _unit(chord), _unit(target)
    hinge = np.cross(a, b)
    angle = np.arctan2(np.linalg.norm(hinge), np.dot(a, b))
    rotation = Rotation.from_rotvec(
        hinge * (angle / max(np.linalg.norm(hinge), 1.0e-9))
    )
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    t = (arc / arc[-1])[:, None]
    straight = start + t * target
    bend = rotation.apply(path - path[0] - t * chord)

    if bow is not None:
        bend += bow

    def shape(amount):
        trial = straight + amount * bend
        if guide is not None:
            # Guide the last few mm out of a thumb-mounted ferrule. Include
            # its deflection in the length solve instead of stretching the tip.
            axis, gap = guide
            u = arc[-1] - arc
            weight = np.clip((40.0 - u) / 11.0, 0, 1)
            weight = weight * weight * (3.0 - 2.0 * weight)
            lift = gap * np.minimum(1.0, u / 6.0) * np.clip((35.0 - u) / 10.0, 0, 1)
            delta = np.maximum(0.0, lift - (trial - end) @ axis) * weight
            trial += delta[:, None] * axis
        return trial

    lo, hi = 0.0, 3.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if _length(shape(mid)) < arc[-1]:
            lo = mid
        else:
            hi = mid
    return shape(0.5 * (lo + hi))


class _Rocker:
    """Rotation of the short twin lead about its feedthrough at the motor."""

    def __init__(self, hinge, axes, angle):
        self.hinge = hinge
        self.rotation = Rotation.from_rotvec(angle * axes[:, 2]).as_matrix()

    def apply(self, points):
        return self.hinge + (points - self.hinge) @ self.rotation.T


class _Braid:
    """Two families of flattened yarns, indexed by distance along the resting sleeve."""

    def __init__(self, arc):
        # Derive pitch and width from the repeated glints on the exposed bend.
        # Material coordinates, crossovers and variation stay on each yarn.
        run = np.linspace(0.0, arc[-1], 417)
        self.radius = np.interp(
            run,
            arc,
            [
                1.07,
                1.08,
                1.39,
                1.23,
                1.24,
                1.27,
                1.92,
                3.02,
                3.29,
                3.45,
                3.29,
                2.50,
                1.98,
                1.85,
                1.96,
                2.21,
            ],
        )
        # The loose section spreads flat over the conductors. Its end
        # narrows and turns edge-on as it enters the palm.
        self.depth_ratio = np.interp(
            run,
            arc,
            [
                1.0,
                1.0,
                0.88,
                0.88,
                0.93,
                0.94,
                0.88,
                0.80,
                0.80,
                0.83,
                0.82,
                0.68,
                0.64,
                0.69,
                0.8,
                0.86,
            ],
        )
        self.lay = np.interp(
            run,
            arc,
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.08,
                0.19,
                0.23,
                0.51,
                0.83,
                0.88,
                0.80,
                0.65,
                0.86,
                0.85,
                0.93,
                1.0,
            ],
        )
        count = 8
        k = np.arange(2 * count)[:, None, None]
        sign = np.where(k < count, 1, -1)
        across = np.linspace(-1, 1, 7)[None, None, :]
        s = run[None, :, None]
        spin = 0.273 * s + 0.027 * np.sin(0.29 * s) + 0.013 * np.cos(0.56 * s)
        offset = 0.82 * np.pi / count * across
        jitter = 0.033 * np.sin(0.67 * s + 13.43 * k) + 0.012 * np.cos(
            1.64 * s - 1.37 * k
        )
        phase = sign * spin + 2 * np.pi / count * k + offset + jitter
        # Offset across each bundle so the crest follows the opposing yarn.
        # At a crossing one centre rides high and the opposing one dips below.
        lift = sign * np.cos(count * (spin + 0.5 * sign * offset))
        crown = 0.052 * (1 - across**2) - 0.067 * across**6
        bump = 0.018 * np.sin(2.04 * s + 5.6 * k) + 0.011 * np.cos(4.59 * s + k)
        # A quarter millimetre between the high and low bundle centres
        # before flattening. Half of that displacement goes to each yarn.
        r = self.radius[None, :, None] + 0.125 * lift + crown + bump
        self.u = (np.cos(phase) * r)[..., None]
        self.v = (np.sin(phase) * r * self.depth_ratio[None, :, None])[..., None]
        # Raised filaments have slightly different gloss, fixed to the yarn.
        self.finish = (
            1.0
            + 0.1 * np.cos(7.6 * s + 7.91 * k)
            + 0.29 * np.sin(11 * across + k)
            + 0.12 * np.cos(1.4 * s + 4.03 * k)
            + 0.15 * np.sin(0.44 * s + 1.56 * k)
            + 0.11 * np.cos(0.16 * s + 3.2 * k)
        ) * (1.0 - 0.43 * across**4)
        # Changes in tension through the turns make isolated crossings
        # more reflective than others. This varies with material distance.
        self.finish *= 1.0 + 0.17 * np.sin(0.62 * s + 4.2 * k + 1.5 * across)
        # Approximate the wall's diffuse bounce onto the exposed lower bend.
        self.finish *= np.interp(
            s,
            arc,
            [
                1.0,
                1.0,
                1.0,
                1.0,
                1.03,
                1.14,
                1.40,
                1.57,
                1.19,
                1.06,
                1.0,
                0.95,
                1.16,
                1.29,
                1.0,
                1.0,
            ],
        )
        # Keep the first edge of both triangles along the yarn so the
        # renderer can determine the direction of the fibres at a hit.
        ij = np.arange(r.size).reshape(r.shape)[:, :-1, :-1]
        n = r.shape[-1]
        self.faces = np.stack(
            (ij + 1, ij + 1 + n, ij, ij + n, ij, ij + 1 + n), axis=-1
        ).ravel()

    def build(self, parts, sleeve, anchor):
        spine = _sample(sleeve, len(self.radius))
        tangent = _unit_rows(np.gradient(spine, axis=0))
        side = _unit_rows(np.cross(tangent, anchor))
        front = np.cross(side, tangent)
        # Parallel transport the initial frame around the bend to avoid
        # winding the material around the sleeve when its tangent changes.
        twist = np.arctan2(
            (side[1:] * front[:-1]).sum(1), (side[1:] * side[:-1]).sum(1)
        )
        roll = np.r_[0.0, np.cumsum(twist)] + self.lay
        c, s = np.cos(roll[:, None]), np.sin(roll[:, None])
        u, v = c * side - s * front, s * side + c * front
        # The dark core follows the same section as the woven surface.
        a = np.arange(18)[:, None] * (np.pi / 9.0)
        section = u[:, None] * np.cos(a) + v[:, None] * (
            self.depth_ratio[:, None, None] * np.sin(a)
        )
        parts.loft(
            spine[::4, None] + (self.radius[::4] - 0.21)[:, None, None] * section[::4],
            35,
        )
        points = spine[:, None] + self.u * u[:, None] + self.v * v[:, None]
        normals = _unit_rows(
            np.cross(np.gradient(points, axis=2), np.gradient(points, axis=1))
        )
        parts.geometry(points, normals, self.faces, 36, ambient=self.finish)


def _returns(parts, loom, data, rocker):
    """Build the cable run from the motor to the wrist and ribbon."""
    axes = loom.axes
    root = rocker.apply(loom.clamp)
    for sign in [-1, 1]:
        lead = _lead(
            [(821, 713), (872, 735), (912, 746), (941, 760), (956, 779), (965, 805)],
            [1123, 1100, 1080, 1061, 1051, 1046],
        )
        lead += np.array([0, 1, 1, 0.7, 0.45, 0.18])[:, None] * sign * axes[:, 1]
        parts.tube(rocker.apply(lead), 0.64, 1, samples=35)
    parts.tube(
        rocker.apply(_lead([(939, 756), (953, 773), (965, 804)], [1060, 1052, 1046])),
        1.37,
        19,
        samples=14,
    )
    # The casing holds the first few millimetres. The braided sleeve
    # continues past the tape branch and up into the palm.
    branch = loom.span[0]
    sleeve = loom.sleeve(data)
    loom.weave.build(parts, sleeve, axes[:, 2])
    parts.pin(sleeve[1], _unit(sleeve[2] - sleeve[0]), 1.87, 3.3, 1, sides=20)
    # One fold encircles both the braid and the short strain relief.
    parts.pin(
        _lead([(702, 828)], 1061)[0],
        _unit(axes @ [0.9, -0.4, 0]),
        2.15,
        3.64,
        19,
        sides=16,
    )
    parts.pin(branch, axes[:, 0], 2.0, 3.3, 19, sides=16)
    span = loom.lower_loop(rocker)
    for j in [-1, 1]:
        loop = _lead(
            [(711, 835), (722, 841), (729, 852), (739, 864)], [1061, 1061, 1059, 1065]
        )
        loop[1:-1] += j * axes[:, 0] * 1.54
        parts.tube(
            _bend(loop, branch + 0.32 * (sleeve[5] - branch), span[3]),
            0.41,
            1,
            samples=14,
        )
    for j in range(6):
        f = j - 2.5
        # The upper pair spans the bend while the rest bunch together
        # beneath it. They twist into the taped section as one bundle.
        separate = (
            np.array([0.1, 0.23, 0.57, 0.76, 0.52, 0.57, 0.66, 0.71, 0.69, 0.46, 0.20])
            * f
        )
        separate += 0.28 * np.sin(np.arange(len(span)) * 1.64 + j)
        if j >= 4:
            separate[5:9] += [0.55, 0.62, 0.29, -0.15]
        line = span + separate[:, None] * axes[:, 1] + 0.47 * f * axes[:, 2]
        parts.tube(line, 0.55 if j < 4 else 0.39, 39, samples=44, sides=8)
    loose = _lead(
        [(699, 833), (726, 853), (786, 867), (809, 873), (821, 899), (850, 918)],
        [1061, 1061, 1057, 1052, 1057, 1056],
    )
    parts.tube(
        _bend(loose, branch, 0.56 * span[6] + 0.44 * span[7]), 0.35, 1, samples=24
    )
    # The return conductors are bound along the bottom of the U. The
    # flattened jacket has one shiny edge and splits before the loose loop.
    jacket = _sample(span[4:], 45)
    arc = np.linspace(0, 1, len(jacket))
    width = np.interp(
        arc, [0, 0.16, 0.27, 0.43, 0.72, 1], [0.55, 1.09, 1.81, 2.18, 2.38, 1.45]
    )
    across = _unit_rows(np.cross(np.gradient(jacket, axis=0), axes[:, 2]))
    a = np.linspace(0, 2 * np.pi, 18, endpoint=False)
    section = (
        np.cos(a)[None, :, None] * (width[:, None] * across)[:, None]
        + np.sin(a)[None, :, None] * 1.38 * axes[:, 2]
    )
    parts.loft(jacket[:, None] + section, 39)
    edge = jacket + 0.73 * width[:, None] * across + 1.03 * axes[:, 2]
    parts.tube(edge[7:-3], 0.32, 37, sides=8)
    axes = rocker.rotation @ axes
    # Soft tape runs along the cable, with a short tab at its lower edge.
    parts.tube(
        [
            root + axes @ h
            for h in [(2, -3, 0), (0.2, -6, 0.4), (-5, -12, 1), (-8, -15, 1)]
        ],
        1.75,
        19,
        samples=11,
    )
    parts.tube(
        [
            root + axes @ h
            for h in [(3, -3, 0), (-0.6, -7, 0.3), (-2, -12, 0), (-3, -17, 0.5)]
        ],
        0.81,
        19,
        samples=13,
    )
    frame = axes @ Rotation.from_euler("z", -0.31).as_matrix()
    parts.box(
        root + axes @ [2, 3, -0.5],
        [2.5, 6.3, 2.6],
        19,
        1.75,
        axes @ Rotation.from_euler("z", -0.6).as_matrix(),
    )
    # Uneven overlapping folds taper from the broad clamp to the wire bundle.
    a = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    tape = []
    for y, x, radius, twist in [
        (-6.5, -0.1, 2.2, 0.1),
        (-4.2, 0, 2.91, -0.05),
        (-2.6, -0.3, 3.05, 0.03),
        (1.8, -0.4, 3.54, -0.19),
        (4.6, 0.12, 4.17, -0.15),
        (6.5, 1.2, 4.35, -0.03),
    ]:
        circle = np.column_stack(
            (
                radius * np.cos(a),
                twist * radius * np.cos(a),
                2.54 * np.sin(a) + 0.22 * np.sin(4 * a + y),
            )
        )
        tape.append(root + (circle + [x, y, 0]) @ frame.T)
    parts.loft(np.asarray(tape), 39)
    parts.tube(np.asarray(tape)[1:, 4], 0.23, 37, sides=7)
    parts.tube(np.asarray(tape)[:, 7], 0.32, 39, sides=8)
    parts.box(root - frame[:, 1] * 3.85, [3.66, 0.80, 2.45], 1, 0.72, frame)
    parts.box(
        root + axes @ [3.8, -4.5, 0],
        [2.05, 0.59, 0.32],
        19,
        0.26,
        axes @ Rotation.from_euler("z", -0.32).as_matrix(),
    )


def _ribbon(parts, curve):
    """A flattened multi-conductor cable, creased at the strain relief."""
    from .geometry import CAMERA, extrinsics

    knots = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    spline = CubicSpline(knots, curve, bc_type="natural")
    t = np.linspace(0.0, knots[-1], 54)
    center = spline(t)
    tangent = _unit_rows(spline(t, 1))
    transverse = _unit_rows(np.cross(tangent, extrinsics(CAMERA)[2][2]))
    normal = np.cross(transverse, tangent)
    # The broad face twists edge-on at the left clamp and flattens out
    # at the connector. The winding stays fixed to the material.
    angle = np.deg2rad(
        np.interp(
            t / knots[-1],
            [0.0, 0.11, 0.23, 0.30, 0.45, 0.59, 0.67, 0.81, 0.89, 1.0],
            [85, 80, 62, 38, 25, 16, 11, -5, -32, -52],
        )
    )[:, None]
    across = np.cos(angle) * transverse + np.sin(angle) * normal
    up = np.cross(across, tangent)
    # The folded sleeve is almost flat. Conductors are only distinct near
    # the crease and the edge of the heat shrink.
    s = t / knots[-1]
    # The black strain relief turns with the first centimetre of ribbon.
    # A fixed tail here would detach when the wrist pitches down.
    edge = center[:12] - up[:12] * 0.74
    parts.tube(edge, np.linspace(1.50, 0.65, len(edge))[:, None, None], 35, sides=12)
    # A folded-back edge leaves a little daylight above the taped joint.
    loop = np.sin(np.linspace(0, np.pi, len(edge)))[:, None]
    parts.tube(edge + 3.15 * loop * up[: len(edge)], 0.63, 35, sides=10)
    profile = np.array(
        [
            [-3.7, -0.52],
            [3.7, -0.52],
            [4.0, -0.3],
            [4.0, 0.32],
            [3.7, 0.55],
            [-3.7, 0.55],
            [-4.0, 0.32],
            [-4.0, -0.3],
        ]
    )
    # Only the two angled creases expose the ridges of the conductors.
    # Between them the black backing is flush with the folded jacket.
    # A diagonal bend puts the conductors under uneven compression.
    # Let the two edges of the jacket meet the crease at different times.
    along = s[:, None] + 0.0015 * profile[None, :, 0]
    depth = np.interp(
        along,
        [0, 0.46, 0.54, 0.566, 0.63, 0.763, 0.82, 0.836, 0.88, 1.0],
        [1.0, 1.0, 0.43, 0.41, 0.96, 0.96, 0.46, 0.46, 1.0, 1.0],
    )
    section = (
        across[:, None] * profile[None, :, 0, None]
        + up[:, None] * depth[..., None] * profile[None, :, 1, None]
    )
    parts.loft(center[:, None] + section, 35)
    parts.tube(center + 3.57 * across, 0.45, 19, sides=7)
    for j in range(10):
        path = center + (j - 4.5) * 0.754 * across
        parts.tube(path, 0.348, 37, sides=8)
    fold = center[-11] + section[-11]
    parts.tube(np.vstack((fold, fold[0])), 0.14, 1, sides=8)


def _crimp(parts, black, red, setback):
    """Wrap a short black collar around both leads, measured from the fitting."""
    points = []
    for wire in (black, red):
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(wire, axis=0), axis=1))]
        points.append(
            np.array([np.interp(distance[-1] - setback, distance, q) for q in wire.T])
        )
    center = 0.5 * (points[0] + points[1])
    along = _unit(black[-1] - center)
    separation = points[1] - points[0]
    normal = np.cross(along, separation)
    if np.linalg.norm(normal) < 1.0e-6:
        normal = np.cross(along, np.eye(3)[np.argmin(abs(along))])
    normal = _unit(normal)
    frame = np.stack([np.cross(normal, along), normal, along], axis=1)
    half_width = 0.48 + 0.5 * abs(separation @ frame[:, 0])
    parts.box(center, [half_width, 0.64, 0.99], 1, 0.36, frame)


# Exit points on the knuckles, in the corresponding OEM link frames.
# The thumb pair leaves the side of the middle joint, independent of the
# rotation of the fingertip. The other four pairs run under the knuckles.
FITTINGS = (
    ("thmiddle", (10.25, 0.05, 24.8)),
    ("ffknuckle", (2.7, 13.4, 4.5)),
    ("mfknuckle", (-2.1, 13.4, 5.4)),
    ("rfknuckle", (-3.8, 12.2, 8.0)),
    ("lfknuckle", (-3.0, 11.5, 8.0)),
)


class Harness:
    """Rest-shape approximation of a suspended loom. All lengths are in mm."""

    def __init__(self, model, rest):
        from .geometry import CAMERA, extrinsics

        self.axes = extrinsics(CAMERA)[2].T
        self.links = [model.body("rh_" + name).id for name, _ in FITTINGS]
        self.exits = np.array([xyz for _, xyz in FITTINGS])
        self.reference = self.anchors(rest)
        self.wrist = model.body("rh_wrist").id
        # The short black return turns with the yoke. Both ends enter
        # the same casting, behind the back plate and the bearing cheek.
        self.return_path = _sample(
            np.array(
                [
                    [-10.0, 8.8, 8.9],
                    [-10.1, 13.3, 10.4],
                    [-12.1, 18.7, 15.8],
                    [-14.6, 24.7, 19.9],
                    [-14.0, 27.2, 24.8],
                    [-12.15, 27.6, 31.25],
                    [-13.95, 26.05, 35.1],
                    [-19.9, 21.7, 38.9],
                    [-25.7, 14.8, 35.2],
                    [-26.0, 9.6, 34.0],
                ]
            ),
            48,
        )
        self.palm = model.body("rh_palm").id
        self.rest_rotation = rest.xmat[self.palm].reshape(3, 3).copy()
        self.hinge, self.clamp = _lead([(821, 713), (963, 824)], [1123, 1046])
        self.feed = _lead(
            [(645, 822), (653, 829), (665, 828), (679, 824)],
            [1089, 1077, 1070, 1066],
        )
        # The sleeve passes in front of the lower yoke and tucks into
        # the plate on the palm. At the middle of the bend the bracket
        # is ~1055 mm from the lens. Routing behind it also bakes the
        # photographed sleeve onto the stationary casting.
        self.braid = _lead(
            [
                (699, 833),
                (736, 837),
                (762, 833),
                (784, 814),
                (799, 777),
                (809, 731),
                (825, 680),
                (843, 650),
                (865, 634),
                (895, 629),
                (925, 646),
                (945, 644),
            ],
            [1061, 1061, 1060, 1057, 1047, 1037, 1033, 1034, 1038, 1041, 1044, 1046],
        )
        rest_path = np.vstack((self.feed, self.braid))
        self.braid_arc = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(rest_path, axis=0), axis=1))
        ]
        self.weave = _Braid(self.braid_arc)
        self.outlet = self.rest_rotation.T @ (
            self.braid[-1] - rest.xpos[self.palm] * 1000
        )
        self.span = _lead(
            [
                (699, 833),
                (694, 840),
                (706, 851),
                (739, 864),
                (768, 881),
                (803, 892),
                (835, 914),
                (869, 917),
                (902, 906),
                (938, 875),
                (962, 840),
            ],
            [1061, 1057, 1056, 1065, 1063, 1057, 1055, 1050, 1052, 1047, 1046],
        )
        self.ribbon = _lead(
            [
                (965, 805),
                (980, 794),
                (1004, 788),
                (1028, 789),
                (1052, 794),
                (1079, 806),
                (1103, 818),
                (1129, 820),
                (1148, 836),
                (1153, 862),
            ],
            # The ribbon folds away and then back toward the lens. A nearly
            # planar route pulls the index lead taut in deep wrist flexion.
            [1046, 1050, 1053, 1047, 1039, 1035, 1041, 1039, 1035, 1028],
        )
        self.ribbon = _sample(self.ribbon, 65)
        self.socket = self.ribbon[-1]
        self.starts = np.array(
            [
                [-2.45, -1.9, 0],
                [1.8, 2.5, 0],
                [2.7, 1.1, 0],
                [3.2, -0.5, 0],
                [2.7, -1.95, 0],
            ]
        )
        self.routes = []
        # Black and red paths include the bend in the thumb leads below the
        # thumb hinge and the free loop below the near side of the ribbon.
        routes = (
            (
                [
                    (1120, 895),
                    (1083, 912),
                    (1040, 913),
                    (993, 890),
                    (941, 847),
                    (914, 803),
                    (898, 780),
                    (915, 725),
                    (939, 644),
                    (945, 572),
                    (946, 560),
                ],
                [
                    (1121, 875),
                    (1081, 885),
                    (1033, 875),
                    (964, 846),
                    (929, 830),
                    (904, 795),
                    (902, 770),
                    (910, 708),
                    (933, 623),
                    (927, 566),
                    (928, 556),
                ],
                [1010, 994, 986, 982, 980, 980, 976, 963, 950, 959, 963],
            ),
            (
                [(1179, 838), (1209, 826), (1239, 807), (1245, 786)],
                [(1190, 841), (1211, 838), (1239, 824), (1246, 786)],
                [1022, 1014, 1017, 1011],
            ),
            (
                [(1182, 836), (1220, 815), (1262, 788), (1306, 765)],
                [(1188, 831), (1220, 817), (1282, 804), (1306, 765)],
                [1032, 1035, 1029, 1031],
            ),
            (
                [(1193, 834), (1251, 828), (1305, 830), (1346, 807), (1355, 774)],
                [(1187, 850), (1243, 831), (1293, 818), (1343, 807), (1357, 772)],
                [1034, 1036, 1040, 1045, 1050],
            ),
            (
                [(1186, 858), (1211, 854), (1253, 831), (1299, 802), (1314, 760)],
                [(1184, 857), (1215, 853), (1252, 829), (1296, 798), (1318, 744)],
                [1042, 1048, 1057, 1067, 1074],
            ),
        )
        for i, (black, red, depths) in enumerate(routes):
            pair = []
            port = self.socket + self.axes @ self.starts[i]
            for path, side in ((black, -1), (red, 1)):
                waypoints = _lead(path, np.array(depths) - side * 0.55)
                pair.append(
                    _sample(
                        np.vstack((port, waypoints, self.reference[i])),
                        80 if i == 0 else 44,
                    )
                )
            self.routes.append(pair)
        self.radii = np.array(
            [_length(self.ribbon)]
            + [min(_length(p) for p in pair) for pair in self.routes]
        )

    def anchors(self, data):
        rotations = data.xmat[self.links].reshape(-1, 3, 3)
        return data.xpos[self.links] * 1000 + np.einsum(
            "ijk,ik->ij", rotations, self.exits
        )

    def displacement(self, data):
        """Hand motion at the four knuckle feedthroughs, in millimetres."""
        return np.mean(self.anchors(data)[1:] - self.reference[1:], axis=0)

    def rocker(self, data):
        # The junction is suspended between the paired motor leads and
        # the ribbon. It follows part of the lift before the loop tightens.
        rise = self.displacement(data) @ self.axes[:, 1]
        return _Rocker(self.hinge, self.axes, 0.19 * np.tanh(rise / 30.0))

    def lower_loop(self, rocker):
        return _bend(self.span, self.span[0], rocker.apply(self.span[-1]))

    def sleeve(self, data):
        # The service loop unwinds below the casting as the back of the
        # palm rises. Guide its middle, then solve for constant free length
        # between the casing clamp and the outlet on the moving palm.
        rot = data.xmat[self.palm].reshape(3, 3)
        end = data.xpos[self.palm] * 1000 + rot @ self.outlet
        rise = self.displacement(data) @ self.axes[:, 1]
        fraction = np.array(
            [0.0, 0.75, 1.0, 0.96, 0.70, 0.4, 0.22, 0.09, 0.04, 0.0, 0.0, 0.0]
        )
        bow = -9.0 * np.tanh(rise / 27.0) * fraction[:, None] * self.axes[:, 1]
        # The free loop rolls out toward the lens as the plate pulls
        # sideways. Most of the sideways motion stays near the plate.
        # In the other direction the loop first takes up slack.
        travel = (end - self.braid[-1]) @ self.axes[:, 0]
        extension = max(0.0, travel)
        lag = 0.95 * extension + 0.30 * min(0.0, travel + 9.0)
        lateral = np.array(
            [0.0, 0.02, -0.08, -0.08, 0.5, 1.48, 2.00, 1.81, 1.08, 0.24, 0.03, 0.0]
        )
        forward = np.array(
            [0.0, 0.0, 0.05, 0.14, 0.53, 0.75, 0.88, 0.55, 0.12, 0.02, 0.0, 0.0]
        )
        bow -= 0.93 * lag * lateral[:, None] * self.axes[:, 0]
        bow += 1.88 * extension * forward[:, None] * self.axes[:, 2]
        # The plate draws the arch up over the bearing. When the wrist
        # returns, the slack in the short end keeps it clear of the lip.
        slack = min(max(0.0, -travel), 9.0)
        lift = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.03, 0.05, 0.24, 0.53, 0.62, 0.48, 0.22, 0.0]
        )
        bow += (0.76 * slack + 1.75 * extension) * lift[:, None] * self.axes[:, 1]
        free = _bend(self.braid, self.braid[0], end, bow=bow)
        return np.vstack((self.feed, free))

    def placement(self, data, rocker=None):
        # The small junction board follows the fingers within the slack of
        # the ribbon and leads. Project the placement onto their length limits.
        tips = self.anchors(data)
        delta = data.xmat[self.palm].reshape(3, 3) @ self.rest_rotation.T
        board = (
            Rotation.from_rotvec(
                0.65 * Rotation.from_matrix(delta).as_rotvec()
            ).as_matrix()
            @ self.axes
        )
        offset = self.starts @ board.T
        if rocker is None:
            rocker = self.rocker(data)
        mounting = np.vstack((rocker.apply(self.ribbon[0]), tips - offset))
        center = self.socket + 0.72 * np.mean(tips[1:] - self.reference[1:], axis=0)
        for _ in range(55):
            residual = mounting - center
            distance = np.linalg.norm(residual, axis=1)
            correction = np.maximum(
                0.0, 0.999 - 0.99 * self.radii / np.maximum(1.0e-6, distance)
            )
            if correction.max() < 1.0e-5:
                break
            center += np.sum(residual * correction[:, None], axis=0) / np.count_nonzero(
                correction
            )
        return tips, center, board

    def layout(self, data, rocker=None):
        if rocker is None:
            rocker = self.rocker(data)
        tips, center, board = self.placement(data, rocker)
        ribbon = _bend(self.ribbon, rocker.apply(self.ribbon[0]), center)
        paths = []
        for i, pair in enumerate(self.routes):
            port = center + board @ self.starts[i]
            axis = data.xmat[self.links[i]].reshape(3, 3)[:, 0]
            paths.append(
                [
                    _bend(
                        path, port, tips[i], (axis, 3.1 - 0.44 * j) if i == 0 else None
                    )
                    for j, path in enumerate(pair)
                ]
            )
        return ribbon, paths, board

    def wrist_loop(self, data):
        rot = data.xmat[self.wrist].reshape(3, 3)
        return data.xpos[self.wrist] * 1000 + self.return_path @ rot.T

    def build(self, parts, data):
        parts.body = -1
        loop = self.wrist_loop(data)
        parts.tube(loop, 0.58, 39)
        for sleeve in (loop[:4], loop[-4:]):
            parts.tube(sleeve, 1.04, 19)
        rocker = self.rocker(data)
        _returns(parts, self, data, rocker)
        ribbon, paths, board = self.layout(data, rocker)
        _ribbon(parts, ribbon)
        # A small blue connector protrudes from a dark heat-shrink sleeve.
        hub = ribbon[-1]
        rot = board @ Rotation.from_euler("z", 0.56).as_matrix()
        parts.box(hub - 1.37 * rot[:, 1], [4.2, 3.75, 1.38], 19, 0.8, rot)
        parts.box(hub + 1.02 * rot[:, 2], [4.4, 0.72, 1.00], 32, 0.36, rot)
        parts.box(hub - rot[:, 1] * 3.81, [3.23, 1.61, 1.65], 1, 0.59, rot)
        # Black tape wraps the back of the socket, with a folded end
        # obscuring part of the blue insulator.
        parts.box(
            hub + rot @ [-1.50, -1.4, 1.63],
            [1.98, 2.03, 0.49],
            1,
            0.34,
            rot @ Rotation.from_euler("z", 0.31).as_matrix(),
        )
        parts.box(
            hub + rot @ [3.35, -0.15, 1.13],
            [1.25, 2.2, 0.78],
            19,
            0.49,
            rot @ Rotation.from_euler("z", -0.36).as_matrix(),
        )
        # The heat-shrink lip comes over the top of the board. Small folds
        # project past either side of the blue insulator.
        cap = np.array(
            [
                [-4.2, 0.38, 1.45],
                [-3.2, 1.65, 1.93],
                [0.1, 1.49, 2.09],
                [2.5, 1.44, 1.82],
                [4.2, 0.94, 1.13],
            ]
        )
        parts.tube(hub + cap @ rot.T, 1.02, 35, samples=14)
        parts.tube(hub + (cap + [0.0, 0.86, -0.61]) @ rot.T, 1.06, 19, samples=14)
        parts.box(
            hub + rot @ [-3.38, 2.0, 0.55],
            [1.12, 1.5, 0.58],
            35,
            0.44,
            rot @ Rotation.from_euler("z", -0.3).as_matrix(),
        )
        parts.box(
            hub + rot @ [-1.1, 0.14, 2.05],
            [1.52, 1.65, 0.33],
            35,
            0.30,
            rot @ Rotation.from_euler("z", -0.39).as_matrix(),
        )
        for j in range(-2, 3):
            parts.pin(
                hub + rot @ [1.23 * j, -4.39, 1.42], rot[:, 1], 0.47, 2.42, 1, sides=8
            )
        for i, (black, red) in enumerate(paths):
            for mat, radius, path in [
                (33, 0.190, black),
                (34, 0.293 if i == 0 else 0.218, red),
            ]:
                parts.tube(path, radius, mat, sides=8)
                # Black ferrules cover only the first few mm of each lead.
                distance = np.r_[
                    0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))
                ]
                length = (
                    (11.3 if mat == 33 else 1.7) if not i else 14.5 + (i % 3) * 1.55
                )
                arc = np.linspace(0, length, 12)
                guard = np.column_stack([np.interp(arc, distance, q) for q in path.T])
                parts.tube(guard, 0.53 if not i else 0.83, 19, sides=9)
                if i:
                    parts.pin(
                        guard[-2], _unit(guard[-1] - guard[-3]), 0.83, 0.85, 1, sides=10
                    )
            tip = black[-1]
            if i:
                fitting = data.xmat[self.links[i]].reshape(3, 3)
                # Link-side mounting shoe and a tiny crimp on the wire pair.
                elbow = tip - fitting @ [0, 3, self.exits[i, 2] * 0.53]
                base = tip - fitting @ [0, 7, self.exits[i, 2]]
                parts.tube([base, elbow, tip], 0.91, 19, sides=12, samples=8)
                parts.pin(elbow, fitting[:, 1], 1.37, 1.32, 1, sides=14)
                if i < 3:
                    _crimp(parts, black, red, 4.3 if i == 1 else 3.2)
            else:
                axis = data.xmat[self.links[i]].reshape(3, 3)[:, 0]
                parts.pin(tip, axis, 0.91, 1.53, 17, sides=12)
