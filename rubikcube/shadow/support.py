"""Measure opposed support, isolate the active layer and verify the pinky stroke."""

from dataclasses import dataclass
from typing import ClassVar

import mujoco
import numpy as np

from .cube import OCTAHEDRAL, extract_cube_state
from .physics import restore, snapshot
from .planning import apply_logical_moves
from .scene import BEVEL, CELLS, CUBE_MASS, FACES, NORMALS, PITCH, SIDE
from .sensors import MIN_CONTACT_N, SEATED_ANGLE

PAD_CENTROID_TOLERANCE = 0.003

# A working finger should move its own layer while the other seventeen pieces
# and the freely suspended core stay close to their posture at stroke onset.
MAX_CORE_ANGLE = np.deg2rad(8.0)
MAX_CORE_TRAVEL = 0.008
MAX_OTHER_ANGLE = np.deg2rad(8.0)
MIN_PAD_ARC = np.deg2rad(30.0)


def _angle(trace):
    return np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))


class PinchMotion:
    def __init__(self, scene, data, move):
        self.core = scene.core
        self.orientation = data.xmat[self.core].reshape(3, 3).copy()
        self.origin = data.xpos[self.core].copy()
        cells = (data.xpos[scene.bodies] - self.origin) @ self.orientation / PITCH
        axis = NORMALS[FACES.index(move[0])]
        self.others = scene.bodies[cells @ axis < 0.5]
        if len(self.others) != 17:
            raise ValueError("An isolated quarter turn requires nine cubelets in the moving layer")
        relative = self.orientation.T @ data.xmat[self.others].reshape(-1, 3, 3)
        alignment = relative.reshape(-1, 9) @ OCTAHEDRAL.reshape(24, 9).T
        self.reference = OCTAHEDRAL[np.argmax(alignment, axis=1)]
        self.core_trace = self.other_trace = 3.0
        self.travel = 0.0

        self.moving = np.zeros(scene.model.nbody, dtype=bool)
        self.moving[scene.bodies[cells @ axis > 0.5]] = True
        center = scene.centers[np.argmax(CELLS[scene.centers] @ axis)]
        self.hinge = scene.cube_qpos[center]
        self.sign = 1.0 if move.endswith("'") else -1.0
        self.initial_angle = float(data.qpos[self.hinge])
        self.peak_angle = self.recent_contact_arc = self.same_step_arc = 0.0
        self.previous_contact = False

    def record_progress(self, data, on_layer):
        """Count only new forward travel, separately tracking same-step contact.

        After mj_step, qpos ends the interval and contact forces describe its
        start. The calibrated rule also credits one interval after contact ends.
        """
        angle = self.sign * (data.qpos[self.hinge] - self.initial_angle)
        progress = max(0.0, angle - self.peak_angle)
        if on_layer:
            self.same_step_arc += progress
        if on_layer or self.previous_contact:
            self.recent_contact_arc += progress
        self.peak_angle += progress
        self.previous_contact = on_layer

    def sample(self, data):
        rotation = data.xmat[self.core].reshape(3, 3)
        self.core_trace = min(self.core_trace, float(np.sum(rotation * self.orientation)))
        self.travel = max(self.travel, float(np.linalg.norm(data.xpos[self.core] - self.origin)))
        self.other_trace = min(self.other_trace, self.stationary_alignment(data, rotation))

    def stationary_alignment(self, data, rotation):
        """Least alignment trace of the seventeen stationary cubelets in the current core frame."""
        relative = rotation.T @ data.xmat[self.others].reshape(-1, 3, 3)
        return float(np.einsum("nij,nij->n", relative, self.reference).min())

    @property
    def isolated(self):
        return (
            self.core_trace >= 1.0 + 2.0 * np.cos(MAX_CORE_ANGLE)
            and self.travel <= MAX_CORE_TRAVEL
            and self.other_trace >= 1.0 + 2.0 * np.cos(MAX_OTHER_ANGLE)
        )

    def metrics(self):
        return {
            "pinky_arc_deg": float(np.degrees(self.recent_contact_arc)),
            "pinky_same_step_deg": float(np.degrees(self.same_step_arc)),
            "isolated": bool(self.isolated),
            "core_rotation_deg": float(np.rad2deg(_angle(self.core_trace))),
            "core_travel_mm": 1000.0 * self.travel,
            "off_layer_rotation_deg": float(np.rad2deg(_angle(self.other_trace))),
        }


class SupportedBoard:
    """Bound all 26 material orientations in the core frame during a whole-cube rotation."""

    def __init__(self, scene, world):
        self.scene = scene
        local = world.xmat[scene.core].reshape(3, 3).T @ world.xmat[scene.bodies].reshape(-1, 3, 3)
        index = (local.reshape(-1, 9) @ OCTAHEDRAL.reshape(24, 9).T).argmax(axis=1)
        self.reference = OCTAHEDRAL[index]
        self.minimum = 1.0 + 2.0 * np.cos(MAX_OTHER_ANGLE)

    def least_alignment(self, world):
        local = world.xmat[self.scene.core].reshape(3, 3).T @ world.xmat[self.scene.bodies].reshape(
            -1, 3, 3
        )
        return float(np.einsum("nij,nij->n", local, self.reference).min())

    def holds(self, world):
        return self.scene.supports_cube(world) and self.least_alignment(world) >= self.minimum


@dataclass(frozen=True)
class PinchReading:
    # Normal load per opposed side contact needed to carry the cube against gravity.
    gravity_load: ClassVar[float] = CUBE_MASS * 9.81 / (2 * 0.9)
    minimum_opposition: ClassVar[float] = 0.60
    minimum_bearing: ClassVar[float] = 0.45
    width: float
    smaller_load: float
    opposition: float
    bearing: float
    normal_loads: tuple[float, float] | None = None

    @classmethod
    def from_contacts(cls, points, normals, loads):
        separation = points[1] - points[0]
        width = np.linalg.norm(separation)
        line = separation / max(1e-12, width)
        return cls(
            float(width),
            float(min(loads)),
            float(-normals[0] @ normals[1]),
            float(min(-normals[0] @ line, normals[1] @ line)),
            tuple(map(float, loads)),
        )

    @property
    def opposed(self):
        return (
            abs(self.width - (2 * PITCH + SIDE)) <= 0.010
            and self.opposition >= self.minimum_opposition
            and self.bearing >= self.minimum_bearing
        )

    @property
    def loaded(self):
        return self.opposed and self.smaller_load >= self.gravity_load


@dataclass(frozen=True)
class SharedPinch:
    sides: tuple[tuple[int, ...], tuple[int, ...]]
    reading: PinchReading


def _shared_pinch(points, forces, center, rotation, move, friction=None):
    """Group flat stationary contacts by opposing face and sum their normal loads on each side."""
    half = PITCH + SIDE / 2
    local = (points - center) @ rotation
    work = NORMALS[FACES.index(move[0])]
    behind = local @ work < PITCH / 2 - PAD_CENTROID_TOLERANCE
    flat = np.abs(local) <= half - BEVEL
    on_plane = np.abs(np.abs(local) - half) <= PAD_CENTROID_TOLERANCE
    local_force = forces @ rotation
    magnitude = np.linalg.norm(forces, axis=1)
    best = None
    for axis in range(3):
        directions = np.sign(local[:, axis])
        projection = local_force[:, axis] * directions
        usable = behind & on_plane[:, axis] & np.all(np.delete(flat, axis, axis=1), axis=1)
        if friction is None:
            # The physical auditor has the resultant of the actual contact normals.
            usable &= projection >= 0.9 * magnitude
            loads = projection
        else:
            # A tactile wrench includes shear. Only credit the load its friction cone guarantees.
            lower = magnitude / np.hypot(1.0, friction)
            usable &= projection >= lower
            loads = np.minimum(lower, projection)
        usable &= loads > 0.05
        negative = np.flatnonzero(usable & (directions < 0))
        positive = np.flatnonzero(usable & (directions > 0))
        if not negative.size or not positive.size:
            continue
        sides = (negative, positive)
        totals = np.array([loads[side].sum() for side in sides])
        centroids = np.array([loads[side] @ points[side] / total for side, total in zip(sides, totals)])
        normal = rotation[:, axis]
        reading = PinchReading.from_contacts(centroids, np.array([-normal, normal]), totals)
        if reading.loaded and (best is None or reading.smaller_load > best.reading.smaller_load):
            best = SharedPinch(tuple(tuple(map(int, side)) for side in sides), reading)
    return best


def measured_support(hand, observed, world, move):
    """Use OEM pad wrenches, encoders and the controller's own cube-position estimate."""
    touching = observed["tactile_in_contact"][:4].astype(bool)
    if not (touching[1] or touching[3]) or np.count_nonzero(touching) < 2:
        return None
    fingers = np.arange(4)
    origins, frames = hand.frames(observed["joint_pos"], fingers)
    points = origins + np.einsum("nij,nj->ni", frames, observed["tactile_contact_pos"][:4])
    forces = np.einsum("nij,nj->ni", frames, observed["tactile_force"][:4]) * touching[:, None]
    scene = hand.scene
    return _shared_pinch(
        points,
        forces,
        world.xpos[scene.core],
        world.xmat[scene.core].reshape(3, 3),
        move,
        scene.model.geom_friction[scene.pads[:4], 0],
    )


def physical_support(scene, data, move, moving):
    """Use native contacts on stationary cubelets. The pinky is reserved for the working layer."""
    contacts = data.contact
    a, b = contacts.geom.T
    owner = scene.pad_cube_pairs[a, b]
    finger = np.abs(owner) - 1
    rows = contacts.efc_address
    active = (finger >= 0) & (finger < 4) & (rows >= 0)
    if not np.any(active & ((finger == 1) | (finger == 3))):
        return None
    idx = np.flatnonzero(active)
    digits = finger[idx]
    pieces = scene.model.geom_bodyid[np.where(a[idx] == scene.pads[digits], b[idx], a[idx])]
    # Elliptic contacts store normal force in the first constraint row.
    weights = np.maximum(0.0, data.efc_force[rows[idx]])
    force = np.zeros((4, 3))
    points = np.zeros((4, 3))
    for digit in np.unique(digits):
        use = digits == digit
        if weights[use & moving[pieces]].sum() > MIN_CONTACT_N:
            continue
        use &= ~moving[pieces]
        load = weights[use].sum()
        if load <= MIN_CONTACT_N:
            continue
        sample = idx[use]
        points[digit] = weights[use] @ contacts.pos[sample] / load
        force[digit] = (weights[use] * np.sign(owner[sample])) @ contacts.frame[sample, :3]
    return _shared_pinch(points, force, data.xpos[scene.core], data.xmat[scene.core].reshape(3, 3), move)


def pinky_on_layer(scene, data, moving):
    """Credit the layer only if it carries the strongest contact on the little finger."""
    contacts = data.contact
    pairs = contacts.geom
    owners = scene.pad_cube_pairs[pairs[:, 0], pairs[:, 1]]
    rows = contacts.efc_address
    active = np.flatnonzero((np.abs(owners) == 5) & (rows >= 0))
    if not active.size:
        return False
    loads = np.maximum(0.0, data.efc_force[rows[active]])
    if loads.sum() <= MIN_CONTACT_N:
        return False
    index = active[np.argmax(loads)]
    cubelet = pairs[index, int(owners[index] < 0)]
    return moving[scene.model.geom_bodyid[cubelet]]


@dataclass
class Stroke:
    final: mujoco.MjData
    target: str
    held_s: float


def forecast_stroke(model, world, board, move, targets):
    """Reject a sweep unless it drives the layer and holds the expected board."""
    trial = restore(model, snapshot(model, world))
    scene = model.scene
    motion = PinchMotion(scene, trial, move)
    target = apply_logical_moves(board, (move,))
    held = 0
    valid = True
    actions = model.action(targets)
    remaining = len(actions) * model.physics.substeps
    previous = trial.ctrl.copy()
    first_sample = True
    fixed = False

    def check(native):
        nonlocal held, valid, first_sample, fixed
        if not valid:
            return
        if first_sample:
            # Use the actual target after float32 action quantization.
            fixed = np.allclose(native.ctrl, previous, atol=1.0e-7, rtol=0.0)
            previous[:] = native.ctrl
            first_sample = False
        motion.sample(native)
        pinch = physical_support(scene, native, move, motion.moving)
        pair = pinch.reading if pinch else None
        valid = motion.isolated and pair is not None and pair.loaded and scene.supports_cube(native)
        if valid:
            motion.record_progress(native, pinky_on_layer(scene, native, motion.moving))
            seated = fixed and extract_cube_state(scene, native, board, SEATED_ANGLE).confirms(target)
            held = held + 1 if seated else 0

    def stop():
        nonlocal remaining, first_sample
        first_sample = True
        remaining -= model.physics.substeps
        # Even a perfectly still finish cannot recover a missing second.
        return not valid or (held + remaining) * model.m.opt.timestep < 1.0

    # Keep every native force and motion check. Only the final state
    # needs a fresh contact solve after Euler integration.
    model.advance_sequence(trial, actions, contact_sample=check, stop=stop)
    seconds = held * model.m.opt.timestep
    if not valid or seconds < 1.0 or motion.recent_contact_arc < MIN_PAD_ARC:
        return None
    if not extract_cube_state(scene, trial, board, SEATED_ANGLE).confirms(target):
        return None
    return Stroke(trial, target, seconds)
