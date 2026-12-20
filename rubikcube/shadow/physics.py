"""Shared native integration for private predictions and the evaluation hand."""

import mujoco
import numpy as np

from .scene import PHYSICS, Physics, Scene


def absolute_motor_targets(limits, normalized):
    """Map one action or a sequence of actions to absolute servo positions."""
    lo, hi = limits.T
    return np.clip(lo + (normalized + 1) * 0.5 * (hi - lo), lo, hi)


def set_motor_targets(limits, actuators, data, normalized):
    data.ctrl[actuators] = absolute_motor_targets(limits, normalized)


def refresh_physics(model, data, hinge_q, hinge_v, kappa):
    data.qfrc_applied[hinge_v] = -kappa * np.sin(4 * data.qpos[hinge_q])
    mujoco.mj_forward(model, data)


def advance_physics(
    model, data, hinge_q, hinge_v, kappa, substeps, *, contact_sample=None, update_endpoint=True
):
    for _ in range(substeps):
        data.qfrc_applied[hinge_v] = -kappa * np.sin(4 * data.qpos[hinge_q])
        mujoco.mj_step(model, data)
        if contact_sample is not None:
            # Contact forces and body frames still describe the instant before Euler integration.
            contact_sample(data)
    # mj_step integrates after evaluating contacts. Refresh derived state at observed endpoints.
    if update_endpoint:
        refresh_physics(model, data, hinge_q, hinge_v, kappa)


def snapshot(model, data):
    signature = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model.m, signature))
    mujoco.mj_getState(model.m, data, state, signature)
    return state


def restore(model, state):
    data = mujoco.MjData(model.m)
    mujoco.mj_setState(model.m, data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(model.m, data)
    return data


class ForwardModel:
    """Private simulator for hypothesized worlds. No live environment handle is needed."""

    def __init__(self, scene: Scene, physics: Physics = PHYSICS):
        self.scene = scene
        self.physics = physics
        self.m = scene.model
        self.limits = self.m.actuator_ctrlrange[scene.actuators].copy()
        self.hinge_q = scene.cube_qpos[scene.centers]
        self.hinge_v = scene.cube_dofs[scene.centers]

    def action(self, targets):
        lo, hi = self.limits.T
        return np.clip(2 * (targets - lo) / (hi - lo) - 1, -1, 1).astype(np.float32)

    def targets(self, action):
        return absolute_motor_targets(self.limits, action)

    def advance(self, d, a, *, contact_sample=None):
        set_motor_targets(self.limits, self.scene.actuators, d, a)
        self.integrate(d, contact_sample=contact_sample)

    def advance_sequence(self, data, actions, *, contact_sample=None, stop=None):
        """Forecast commands and refresh the endpoint, including an early stop.

        A native contact sample sees the forces and poses from the start of
        each Euler interval. A stop predicate can inspect accumulated samples
        after each command. Neither needs an extra solve between commands.
        """
        last = len(actions) - 1
        # Euler on MuJoCo 4.0.1 preserves the solver warm start across mj_forward.
        for index, action in enumerate(actions):
            set_motor_targets(self.limits, self.scene.actuators, data, action)
            refresh = index == last
            advance_physics(
                self.m,
                data,
                self.hinge_q,
                self.hinge_v,
                self.physics.detent_kappa,
                self.physics.substeps,
                contact_sample=contact_sample,
                update_endpoint=refresh,
            )
            if stop is not None and stop():
                if not refresh:
                    refresh_physics(self.m, data, self.hinge_q, self.hinge_v, self.physics.detent_kappa)
                return

    def integrate(self, d, *, contact_sample=None):
        advance_physics(
            self.m,
            d,
            self.hinge_q,
            self.hinge_v,
            self.physics.detent_kappa,
            self.physics.substeps,
            contact_sample=contact_sample,
        )
