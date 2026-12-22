"""Fit translation in private simulations using hand and angle measurements."""

from dataclasses import dataclass
from functools import cached_property

import mujoco
import mujoco.rollout
import numpy as np

from .scene import CUBE_MASS, NOMINAL_RELEASE
from .sensors import HandContacts, articulation_addresses
from .support import MAX_OTHER_ANGLE


@dataclass(frozen=True)
class RestingContactEstimate:
    position: np.ndarray
    residual: float


def measured_velocities(model, data, observed, packet, addresses):
    """Initialize a private world's angular and hand velocities from consecutive sensor samples."""
    free = model.scene.free_qpos
    data.qvel[:] = 0.0
    if packet.previous_angles is not None:
        if not np.isfinite(packet.sample_dt) or packet.sample_dt <= 0.0:
            raise ValueError("angular samples need a positive elapsed time")
        previous = data.qpos.copy()
        previous[free + 3 : free + 7] = packet.previous_angles[:4]
        previous[addresses] = packet.previous_angles[4:]
        mujoco.mj_differentiatePos(model.m, data.qvel, packet.sample_dt, previous, data.qpos)
    data.qvel[model.scene.hand_dofs] = observed["joint_vel"]


class RestingContactFit:
    """Fit one native step of near-static contact dynamics in private MuJoCo worlds."""

    def __init__(self, model, workers=4):
        if workers < 1:
            raise ValueError("use at least one worker")
        self.model = model
        self.hand = HandContacts(model.scene)
        self.angular_q = articulation_addresses(model.scene)
        self.core_v = model.m.body_dofadr[model.scene.core]
        self.workspace = mujoco.MjData(model.m)
        self.pool = mujoco.rollout.Rollout(nthread=workers)
        self.worlds = [mujoco.MjData(model.m) for _ in range(workers)]
        self.state = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.inputs = mujoco.mjtState.mjSTATE_CTRL | mujoco.mjtState.mjSTATE_QFRC_APPLIED

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _surface_height(self, position):
        return surface_position(self.model.scene, self.model.m, self.workspace, position)

    def _residual(self, sample, template, control, velocity, prior, prior_weight=0.8):
        model, scene = self.model.m, self.model.scene
        q, v = 1 + scene.free_qpos, 1 + model.nq + self.core_v
        initial = np.tile(template, (len(sample), 1))
        initial[:, q : q + 3] = 0.001 * sample[:, :3]
        has_velocity = sample.shape[1] == 6
        if has_velocity:
            initial[:, v : v + 3] = 0.001 * sample[:, 3:]
        state, _ = self.pool.rollout(
            model, self.worlds, initial, control=control, control_spec=self.inputs, nstep=1
        )
        new_velocity = state[:, 0, 1 + model.nq : 1 + model.nq + model.nv]
        acceleration = (new_velocity - velocity) / model.opt.timestep
        # A moving center cannot be observed directly. Bound its speed and compare only
        # hand and angular accelerations. Penalize departures from the measured location prior.
        result = [
            acceleration[:, self.core_v + 3 :],
            acceleration[:, scene.hand_dofs],
            prior_weight * (sample[:, :3] - prior),
        ]
        if has_velocity:
            result.append(0.2 * sample[:, 3:])
        return np.column_stack(result)

    def _measured_state(self, observed, packet, targets):
        model, scene, data = self.model.m, self.model.scene, self.workspace
        if not packet.aligned:
            raise ValueError("resting contact registration requires a seated board")
        mujoco.mj_resetData(model, data)
        q = scene.free_qpos
        data.qpos[scene.hand_qpos] = observed["joint_pos"]
        data.qpos[q + 3 : q + 7] = packet.attitude
        data.qpos[self.angular_q] = packet.articulation
        measured_velocities(self.model, data, observed, packet, self.angular_q)
        data.ctrl[scene.actuators] = targets
        data.qfrc_applied[self.model.hinge_v] = -self.model.physics.detent_kappa * np.sin(
            4.0 * data.qpos[self.model.hinge_q]
        )
        control = np.r_[data.ctrl, data.qfrc_applied][None, None, :]
        template = np.empty(mujoco.mj_stateSize(model, self.state))
        mujoco.mj_getState(model, data, template, self.state)
        return template, control, data.qvel.copy()

    def _fit_patches(
        self,
        surface,
        normal,
        bands,
        residual,
        *,
        count,
        spacing,
        coordinates,
        stationary=False,
    ):
        for offsets in bands:
            trials = surface[:, None, :] + np.asarray(offsets)[:, None] * normal
            cost = (residual(trials.reshape(-1, 3)) ** 2).sum(axis=1).reshape(len(surface), -1)
            rows = np.arange(len(surface))
            choice = cost.argmin(axis=1)
            surface, scores = trials[rows, choice], cost[rows, choice]
        starts = []
        for point in surface[np.argsort(scores)]:
            if all(np.linalg.norm((point - other)[coordinates]) > spacing for other in starts):
                starts.append(point)
                if len(starts) == count:
                    break
        initial = (
            np.asarray(starts) if stationary else np.column_stack((starts, np.zeros((len(starts), 3))))
        )
        proposed, costs = self._refine(residual, initial, max_iterations=8 if stationary else 16)
        best = np.argmin(costs)
        return RestingContactEstimate(0.001 * proposed[best, :3], float(costs[best]))

    @staticmethod
    def _refine(residual, initial, *, max_iterations=16):
        """Damped Gauss–Newton updates for competing contact patches in the same batch."""
        x = initial.copy()
        dimensions = initial.shape[1]
        bounds = np.array([4.0, 4.0, 1.5, 10.0, 10.0, 10.0])[:dimensions]
        lower, upper = initial - bounds, initial + bounds
        increments = np.array([0.012, 0.012, 0.008, 0.3, 0.3, 0.3])[:dimensions]
        probes = np.vstack((np.diag(increments), -np.diag(increments)))
        trust = np.array([1.2, 1.2, 0.3, 3.0, 3.0, 3.0])[:dimensions]
        damping = np.full(len(x), 0.003)
        rows, dims = np.arange(len(x)), np.arange(dimensions)
        current = residual(x)
        jac = np.empty((len(x), dimensions, current.shape[1]))
        moved = np.ones(len(x), dtype=bool)
        for iteration in range(max_iterations):
            # An unsuccessful step changes only its damping. Its contact forecast
            # and derivatives still describe exactly the same pose and velocity.
            if moved.any():
                patches = x[moved, None] + probes
                r = residual(patches.reshape(-1, dimensions)).reshape(len(patches), len(probes), -1)
                jac[moved] = (r[:, :dimensions] - r[:, dimensions:]) / (2.0 * increments[None, :, None])
            normal = jac @ jac.transpose(0, 2, 1)
            normal[:, dims, dims] += damping[:, None] * np.maximum(normal[:, dims, dims], 0.01)
            delta = np.linalg.solve(normal, -jac @ current[:, :, None])[:, :, 0]
            delta = np.clip(delta, -trust, trust)
            choices = x[:, None] + np.array([1.0, 0.45, 0.18])[:, None] * delta[:, None]
            choices = np.clip(choices, lower[:, None], upper[:, None])
            tested = residual(choices.reshape(-1, dimensions)).reshape(len(x), choices.shape[1], -1)
            cost = (tested**2).sum(axis=2)
            choice = cost.argmin(axis=1)
            moved = cost[rows, choice] < np.sum(current**2, axis=1)
            x[moved] = choices[rows[moved], choice[moved]]
            current[moved] = tested[rows[moved], choice[moved]]
            damping = np.where(
                moved, np.maximum(1.0e-5, 0.65 * damping), np.minimum(100.0, 3.0 * damping)
            )
            if iteration >= 5 and not moved.any():
                break
        return x, np.linalg.norm(current, axis=1)


class ShadowRegistration(RestingContactFit):
    """Fit the support patch in a private world built from the public sensor packet."""

    def wrist_prior(self, obs, prior=NOMINAL_RELEASE):
        """Estimate the gravitational lever arm after a quiet dwell on an open hand."""
        model, data = self.model.m, self.workspace
        mujoco.mj_resetData(model, data)
        data.qpos[self.model.scene.hand_qpos] = obs["joint_pos"]
        data.qvel[self.model.scene.hand_dofs] = obs["joint_vel"]
        # Inverse dynamics on the *empty* hand includes the wrist's low-speed
        # friction and passive damping, which bias the gravity-only lever arm.
        data.qpos[self.model.scene.free_qpos + 2] += 1.0
        mujoco.mj_inverse(model, data)
        wrist = model.joint("rh_WRJ1").id
        torque = obs["actuator_force"][1] - data.qfrc_inverse[model.jnt_dofadr[wrist]]
        moment = np.cross(-CUBE_MASS * model.opt.gravity, data.xaxis[wrist])
        miss = torque - moment @ (prior - data.xanchor[wrist])
        return prior + moment * (miss / (moment @ moment))

    def on_palm(self, observed, angles, targets, *, position_prior=NOMINAL_RELEASE):
        """Find a static contact fit across the width of the hand in millimetres."""
        prior = self.wrist_prior(observed, position_prior)
        across = self.workspace.xaxis[self.model.m.joint("rh_WRJ1").id].copy()
        template, control, velocity = self._measured_state(observed, angles, targets)
        xy = 0.001 * np.arange(-38, 39)[:, None] * across
        surface = 1000 * np.stack([self._surface_height(prior + step) for step in xy])

        def residual(params):
            motion = self._residual(params, template, control, velocity, 1000 * prior, prior_weight=0.01)
            along = np.array([-across[1], across[0], 0.0])
            return np.column_stack((motion, 70.0 * ((params - 1000 * prior) @ along)))

        bands = ((-0.35, -0.18, -0.07, 0.03, 0.09, 0.15), (-0.055, -0.024, 0.0, 0.024, 0.055))
        vertical = np.array([0.0, 0.0, 1.0])
        first = self._fit_patches(
            surface,
            vertical,
            bands,
            residual,
            count=10,
            spacing=1.6,
            coordinates=slice(0, 2),
            stationary=True,
        )
        # Rollouts can put the best coarse match on a neighboring cubelet.
        # Resolve the contact depth again along the same measured lever arm.
        fine = first.position + 0.00010 * np.arange(-18, 19)[:, None] * across
        heights = 1000 * np.stack([self._surface_height(point) for point in fine])
        refined = self._fit_patches(
            heights,
            vertical,
            bands,
            residual,
            count=6,
            spacing=0.32,
            coordinates=slice(0, 2),
            stationary=True,
        )
        return min((first, refined), key=lambda estimate: estimate.residual)

    def in_grip(self, observed, angles, targets, prior):
        """Refine a predicted grasp using the loaded thumb and ring fingertips.

        Search in the plane of the two held faces, solving for pad compression
        along the pinch line. Allow translation velocity in this fit because
        the fingertips can still be settling as the hand closes.
        """
        jaws = [0, 3]
        if not observed["tactile_in_contact"][jaws].all():
            raise ValueError("both the thumb and ring pads must touch the puzzle")
        origins, frames = self.hand.frames(observed["joint_pos"], jaws)
        patches = origins + np.einsum("nij,nj->ni", frames, observed["tactile_contact_pos"][jaws])
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, angles.attitude)
        axes = rotation.reshape(3, 3)
        normal = np.argmax(abs(axes.T @ (patches[0] - patches[1])))
        a, b, c = axes[:, [i for i in range(3) if i != normal] + [normal]].T
        template, control, velocity = self._measured_state(observed, angles, targets)
        center_mm = 1000.0 * np.asarray(prior)

        def residual(params):
            return self._residual(params, template, control, velocity, center_mm, prior_weight=0.035)

        grid = np.arange(-2.0, 2.01, 0.5)
        surface = center_mm + np.asarray([i * a + j * b for i in grid for j in grid])
        bands = (
            (-0.6, -0.3, 0.0, 0.3, 0.6),
            (-0.15, -0.07, 0.0, 0.07, 0.15),
            (-0.03, -0.015, 0.0, 0.015, 0.03),
        )
        return self._fit_patches(
            surface, c, bands, residual, count=8, spacing=0.77, coordinates=slice(None)
        )

    def world(self, obs, angles, targets, center):
        """Rebuild a fresh prediction state. The simulator's free translation stays private."""
        model, scene = self.model.m, self.model.scene
        trial = mujoco.MjData(model)
        q = scene.free_qpos
        trial.qpos[scene.hand_qpos] = obs["joint_pos"]
        trial.qpos[q : q + 3] = center
        trial.qpos[q + 3 : q + 7] = angles.attitude
        trial.qpos[self.angular_q] = angles.articulation
        measured_velocities(self.model, trial, obs, angles, self.angular_q)
        trial.ctrl[scene.actuators] = targets
        trial.qfrc_applied[self.model.hinge_v] = -self.model.physics.detent_kappa * np.sin(
            4 * trial.qpos[self.model.hinge_q]
        )
        mujoco.mj_forward(model, trial)
        return trial


def surface_position(scene, model, data, position):
    """Fit the cubelet hulls to the hand at a fixed horizontal position in a scratch workspace."""
    q = scene.free_qpos
    point = position.copy()
    point[2] -= 0.005
    for _ in range(8):
        data.qpos[q : q + 3] = point
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        a, b = data.contact.geom.T
        hand = scene._cube_support_pairs[a, b] == 1
        delta = 0.006
        if hand.any():
            cube_second = model.body_rootid[model.geom_bodyid[b[hand]]] == scene.core
            vertical = data.contact.frame[hand, 2] * np.where(cube_second, 1.0, -1.0)
            top = vertical > 0.18
            delta = 0.003
            if top.any():
                delta = np.min(data.contact.dist[hand][top] / vertical[top])
        delta += 0.0001
        point[2] -= np.clip(delta, -0.008, 0.006)
        if abs(delta) < 0.000016:
            break
    return point


SLOW_WRIST_RAD_S = 0.003


class PalmRegistration(ShadowRegistration):
    """Resolve a resting surface over the curved finger links."""

    @cached_property
    def _surface_workspace(self):
        model = self.model.m
        return model, mujoco.MjData(model)

    def wrist_prior(self, obs, prior=NOMINAL_RELEASE):
        """Remove the residual wrist acceleration from a slow, supported return."""
        position = super().wrist_prior(obs, prior)
        model, data = self.model.m, self.workspace
        wrist = model.joint("rh_WRJ1").id
        dof = model.jnt_dofadr[wrist]
        velocity = data.qvel[dof]
        # The slow decay approximation is local to the final open dwell.
        # Leave larger transients to the normal contact fit and reweigh guard.
        if abs(velocity) >= SLOW_WRIST_RAD_S or velocity == 0.0:
            return position

        # Differentiate inverse dynamics on the same empty hand. This
        # includes low-speed friction as well as the nominal viscous loss.
        torque = data.qfrc_inverse[dof]

        def derivative(values, index):
            step = 1.0e-7
            original = values[index]
            values[index] = original + step
            mujoco.mj_inverse(model, data)
            values[index] = original
            return (data.qfrc_inverse[dof] - torque) / step

        stiffness = derivative(data.qpos, model.jnt_qposadr[wrist])
        damping = derivative(data.qvel, dof)
        inertia = derivative(data.qacc, dof)
        mujoco.mj_inverse(model, data)
        if damping <= 0.0:
            return position
        # At a fixed target the slow mode follows b * v + k * x = 0.
        # Its acceleration is -k * v / b. Subtract the inertial torque
        # before attributing the rest of the load to the puzzle.
        stiffness += model.actuator("rh_A_WRJ1").gainprm[0]
        acceleration = -stiffness / damping * velocity
        moment = np.cross(-CUBE_MASS * model.opt.gravity, data.xaxis[wrist])
        return position - inertia * acceleration * moment / (moment @ moment)

    def _surface_height(self, position):
        # Extrapolating from one penetration normal can skip over a shallow
        # contact patch when a cubelet bridges two fingers. Bracket the first
        # supporting contact to within 11 micrometres before refining depth.
        model, data = self._surface_workspace
        data.qpos[:] = self.workspace.qpos
        scene = self.model.scene
        point = position.copy()
        low, high = point[2] - 0.021, point[2] + 0.021
        for _ in range(12):
            point[2] = 0.5 * (high + low)
            data.qpos[scene.free_qpos : scene.free_qpos + 3] = point
            mujoco.mj_kinematics(model, data)
            mujoco.mj_collision(model, data)
            if not data.ncon:
                high = point[2]
                continue
            a, b = data.contact.geom.T
            hand = scene._cube_support_pairs[a, b] == 1
            first = model.body_rootid[model.geom_bodyid[a[hand]]] == scene.core
            vertical = data.contact.frame[hand, 2] * np.where(first, -1.0, 1.0)
            if np.any(vertical > 0.18):
                low = point[2]
            else:
                high = point[2]
        point[2] = low - 0.0001
        return point


class ReleaseRegistration(ShadowRegistration):
    """Weigh a stable initial release before fully seating the puzzle.

    The common release sampler checks that no turn is underway. A slightly
    twisted layer can still rest against the palm outside the turn-ready
    tolerance. Keep the actual angular readings in the predicted geometry.
    """

    def _articulated_state(self, observed, packet, targets):
        """Build a rollout template retaining every measured cubelet angle."""
        data = self.world(observed, packet, targets, NOMINAL_RELEASE)
        self.workspace = data
        template = np.empty(mujoco.mj_stateSize(self.model.m, self.state))
        mujoco.mj_getState(self.model.m, data, template, self.state)
        control = np.r_[data.ctrl, data.qfrc_applied][None, None, :]
        return template, control, data.qvel.copy()

    def _measured_state(self, observed, packet, targets):
        if packet.aligned:
            return super()._measured_state(observed, packet, targets)
        error = packet.max_layer_misalignment_rad
        if error is None or not 0.0 <= error < MAX_OTHER_ANGLE:
            raise ValueError("release exceeds the supported transfer tolerance")
        return self._articulated_state(observed, packet, targets)
