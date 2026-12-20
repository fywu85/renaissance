"""Shared native integration for private predictions and the evaluation hand."""

import mujoco
import numpy as np

from .scene import PHYSICS, Physics, Scene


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
        """Invert the normalized float32 command in actuator order."""
        lo, hi = self.limits.T
        return np.clip(lo + (action + 1) * 0.5 * (hi - lo), lo, hi)

    def _detents(self, data):
        data.qfrc_applied[self.hinge_v] = -self.physics.detent_kappa * np.sin(
            4 * data.qpos[self.hinge_q]
        )

    def integrate(self, data, *, contact_sample=None, refresh=True):
        for _ in range(self.physics.substeps):
            self._detents(data)
            mujoco.mj_step(self.m, data)
            if contact_sample is not None:
                # Contact forces and body frames still describe the instant before Euler integration.
                contact_sample(data)
        if refresh:
            self._detents(data)
            mujoco.mj_forward(self.m, data)

    def advance(self, data, action, *, contact_sample=None):
        data.ctrl[self.scene.actuators] = self.targets(action)
        self.integrate(data, contact_sample=contact_sample)

    def advance_sequence(self, data, actions, *, contact_sample, stop):
        """Refresh only the final forecast endpoint. MuJoCo 4.0.1 preserves
        the solver warm start across mj_forward with this Euler model."""
        for action in actions:
            data.ctrl[self.scene.actuators] = self.targets(action)
            self.integrate(data, contact_sample=contact_sample, refresh=False)
            if stop():
                break
        self._detents(data)
        mujoco.mj_forward(self.m, data)
