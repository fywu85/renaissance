"""The controller receives angular state, hand encoders and local fingertip signals."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .cube import OCTAHEDRAL
from .scene import Scene

SEATED_ANGLE = np.deg2rad(4.0)
MIN_CONTACT_N = 0.05


@dataclass(frozen=True)
class OracleReading:
    facelets: str
    aligned: bool
    attitude: np.ndarray
    articulation: np.ndarray
    previous_angles: np.ndarray | None = None
    sample_dt: float = 0.0
    seated_seconds: float | None = None
    max_layer_misalignment_rad: float | None = None


def articulation_addresses(scene):
    """Addresses of the six hinge angles and twenty ball quaternions in cubelet order."""
    widths = np.where(np.isin(np.arange(len(scene.bodies)), scene.centers), 1, 4)
    return np.concatenate(
        [np.arange(start, start + width) for start, width in zip(scene.cube_qpos, widths)]
    )


class OracleAngleSensor:
    """Measure core and cubelet angles and their continuous time inside the seated tolerance."""

    def __init__(self, scene):
        self.scene = scene
        self.seated_since = None
        self.seat_trace = 1.0 + 2.0 * np.cos(SEATED_ANGLE)
        free = scene.free_qpos
        self.addresses = np.r_[np.arange(free + 3, free + 7), articulation_addresses(scene)]
        self.previous = self.latest = None

    def _observe_seat(self, data, time):
        rotation = data.xmat[self.scene.core].reshape(3, 3)
        relative = rotation.T @ data.xmat[self.scene.bodies].reshape(-1, 3, 3)
        nearest = (relative.reshape(-1, 9) @ OCTAHEDRAL.reshape(24, 9).T).max(axis=1)
        trace = nearest.min()
        if trace <= self.seat_trace:
            self.seated_since = None
        elif self.seated_since is None or time < self.seated_since:
            self.seated_since = time
        return trace

    def sample(self, data):
        # Euler's xmat still represents the start of the native interval, while
        # qpos and time already represent its end.
        step = self.scene.model.opt.timestep
        if self.latest is not None and abs(data.time - self.latest[0] - step) > 1.0e-8:
            self.seated_since = self.latest = None
        self._observe_seat(data, data.time - step)
        self.previous = self.latest
        self.latest = float(data.time), data.qpos[self.addresses].copy()

    def reading(self, data, facelets, aligned):
        # Reset and the first servo interval can precede a pair of samples.
        angles = data.qpos[self.addresses].copy()
        previous, dt = None, 0.0
        if self.previous is not None and self.latest[0] == data.time and self.previous[0] < data.time:
            previous, dt = self.previous[1], data.time - self.previous[0]
        trace = self._observe_seat(data, data.time)
        error = float(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))
        seated = data.time - self.seated_since if dt and self.seated_since is not None else None
        return OracleReading(facelets, aligned, angles[:4], angles[4:], previous, dt, seated, error)


class HandContacts:
    """Evaluate OEM forward kinematics in a private data object using only hand encoders."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.data = mujoco.MjData(scene.model)

    def frames(self, joint_pos, fingers):
        """Return world-frame OEM pad origins and rotations from hand encoders."""
        s, d = self.scene, self.data
        d.qpos[s.hand_qpos] = joint_pos
        mujoco.mj_kinematics(s.model, d)
        bodies = s.pad_bodies[fingers]
        return d.xpos[bodies], d.xmat[bodies].reshape(-1, 3, 3)


def observe(scene, data):
    """Measure pad forces and normal-force weighted centroids in the local frames."""
    force, centroid = np.zeros((2, 5, 3))
    normal = np.zeros(5)
    wrench = np.empty(6)
    contacts = data.contact
    rows = scene.pad_cube_pairs[contacts.geom[:, 0], contacts.geom[:, 1]]
    for idx in np.flatnonzero((rows != 0) & (contacts.efc_address >= 0)):
        mujoco.mj_contactForce(scene.model, data, idx, wrench)
        if wrench[0] <= 0:
            continue
        i = abs(rows[idx]) - 1
        body = scene.pad_bodies[i]
        to_pad = data.xmat[body].reshape(3, 3).T
        contact = contacts[idx]
        rotation = to_pad @ contact.frame.reshape(3, 3).T
        force[i] += rotation @ (wrench[:3] if rows[idx] > 0 else -wrench[:3])
        centroid[i] += wrench[0] * (to_pad @ (contact.pos - data.xpos[body]))
        normal[i] += wrench[0]
    active = normal > MIN_CONTACT_N
    centroid[active] /= normal[active, None]
    centroid[~active] = 0.0
    return {
        "joint_pos": data.qpos[scene.hand_qpos].astype(np.float32),
        "joint_vel": data.qvel[scene.hand_dofs].astype(np.float32),
        "actuator_force": data.actuator_force[scene.actuators].astype(np.float32),
        "tactile_in_contact": active.astype(np.float32),
        "tactile_force": force.astype(np.float32),
        "tactile_contact_pos": centroid.astype(np.float32),
    }
