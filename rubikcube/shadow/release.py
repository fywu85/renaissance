"""Reconstruct the hand and puzzle at the start of the uncut 2019 demonstration."""

import mujoco
import numpy as np

from .cube import apply_moves, extract_cube_state, inverse_moves
from .physics import ForwardModel
from .planning import solve_facelets
from .sensors import SEATED_ANGLE

BOARD = "RFUDULRLFDUFRRULDDBBLRFDBRFRBUBDLUFLDBDULFBUURDFRBFBLL"

# Estimated from the clip. Radians in the MJCF's hand joint order, then
# metres and a scalar-first quaternion in the simulator's world frame.
HAND = (
    -0.220727122,
    -0.203663531,
    -0.294631172,
    0.675190082,
    1.45243104,
    0.056362927,
    -0.04817536,
    0.698519335,
    1.390321394,
    0.0,
    -0.113802697,
    0.646108179,
    1.140199057,
    0.215007764,
    0.0,
    -0.349066,
    1.051703057,
    0.83592831,
    0.517028011,
    -0.754790656,
    0.788533294,
    -0.023334245,
    -0.174539224,
    1.034783691,
)
POSE = (
    -0.018671328264,
    0.112442371325,
    0.138723008588,
    -0.042993385670700573,
    0.6897071629744466,
    0.1861533028873844,
    0.6984286262421009,
)


def release(model: ForwardModel):
    """Set the initial pose once and let the hand settle freely for two seconds."""
    scene, m = model.scene, model.m
    data = mujoco.MjData(m)
    # Invert the primary solution to set the stickers and hidden center hinge
    # angles. The pinky planner can subsequently choose a different route.
    solution = solve_facelets(BOARD)
    if solution is None:
        raise ValueError("invalid starting board")
    apply_moves(scene, data, inverse_moves(solution))
    data.qpos[scene.hand_qpos] = HAND
    data.qpos[scene.free_qpos : scene.free_qpos + 7] = POSE
    data.qacc_warmstart.fill(0)
    mujoco.mj_forward(m, data)

    # Balance gravity through all 20 actuators, including the four tendons.
    jac = np.zeros((m.nu, m.nv))
    mujoco.mju_sparse2dense(
        jac, data.actuator_moment, data.moment_rownnz, data.moment_rowadr, data.moment_colind
    )
    effort = np.linalg.lstsq(jac.T, data.qfrc_bias, rcond=None)[0]
    rest = data.actuator_length + effort / m.actuator_gainprm[:, 0]
    rest[m.actuator("rh_A_WRJ1").id] += 0.007  # wrist flexion under the cube's weight
    data.ctrl[:] = np.clip(rest, *m.actuator_ctrlrange.T)
    data.qacc_warmstart.fill(0)
    for _ in range(100):
        model.integrate(data)
    mujoco.mj_forward(m, data)
    if not scene.supports_cube(data) or not extract_cube_state(
        scene, data, BOARD, SEATED_ANGLE
    ).confirms(BOARD):
        raise RuntimeError("opening did not settle with the reconstructed board supported")
    return data
