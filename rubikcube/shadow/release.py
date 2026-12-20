"""Seeded TNoodle challenge and drop onto the palm."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .cube import SOLVED_STR, apply_moves, extract_cube_state, inverse_moves
from .physics import ForwardModel, restore, snapshot
from .planning import apply_logical_moves, solve_facelets
from .scene import OPEN_TARGET, PITCH, SIDE

SEED = 20261122
SCRAMBLE = "F L' F' D2 B' D L F' D2 B2 R F2 U2 R U2 R U2 R2 F'"
BOARD = "UBRRUDDDDBLBRRRFUURRLFFFBFDULRDDFDLFFBBULDFBLULLUBBRUL"


def _stable(model, data):
    """Check a further 240 ms on a copy without changing the release."""
    trial = restore(model, snapshot(model, data))
    s = model.scene
    center = trial.xpos[s.core].copy()
    quaternion = trial.xquat[s.core].copy()
    v = model.m.jnt_dofadr[model.m.joint("cube_free").id]
    for step in range(13):
        if step:
            model.integrate(trial)
        if (
            not s.supports_cube(trial)
            or trial.xpos[s.core, 2] < 0.055
            or np.linalg.norm(trial.qvel[v : v + 3]) > 0.01
            or np.linalg.norm(trial.qvel[v + 3 : v + 6]) > 0.25
            or np.linalg.norm(trial.xpos[s.core] - center) > 0.0015
            or abs(trial.xquat[s.core] @ quaternion) < np.cos(np.deg2rad(1.0))
        ):
            return False
    return True


def release(model: ForwardModel, board=BOARD, seed=SEED):
    """Use the first supported release. Only this initializer writes evaluation poses."""
    if apply_logical_moves(SOLVED_STR, SCRAMBLE.split()) != BOARD:
        raise ValueError("TNoodle scramble and starting facelets disagree")
    solution = solve_facelets(board)
    if solution is None:
        raise ValueError("invalid starting board")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 613]))
    q = model.scene.free_qpos
    for attempt in range(1, 33):
        data = mujoco.MjData(model.m)
        data.ctrl[model.scene.actuators] = OPEN_TARGET
        pose = data.qpos[q : q + 7]
        angle = rng.uniform(-np.pi, np.pi)
        pose[:2] += 0.015 * np.sqrt(rng.random()) * np.array([np.cos(angle), np.sin(angle)])
        rotation = Rotation.random(random_state=rng)
        pose[3:] = np.roll(rotation.as_quat(), 1)
        pose[2] += (PITCH + SIDE / 2) * (np.abs(rotation.as_matrix()[2]).sum() - 1)
        # The same facelets can have different center hinge angles. Initialize
        # by inverting the primary two-phase solution for reproducible hinges.
        apply_moves(model.scene, data, inverse_moves(solution.moves))
        while data.ncon:
            external = np.isin(data.contact.geom, model.scene.geoms).sum(axis=1) == 1
            depths = data.contact.dist[external]
            if not depths.size or depths.min() >= 0:
                break
            pose[2] += max(0.001, -depths.min() + 0.0001)
            mujoco.mj_forward(model.m, data)
        for _ in range(100):
            model.integrate(data)
        data.time = 0.0
        if extract_cube_state(model.scene, data).confirms(board) and _stable(model, data):
            return data, attempt
    raise RuntimeError("no stable release in 32 attempts")
