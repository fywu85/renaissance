"""Test palm transfers on the measured placement and four nearby hypotheses."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .cube import extract_cube_state
from .observer import surface_position
from .physics import snapshot
from .sensors import SEATED_ANGLE
from .support import SupportedBoard


@dataclass
class SupportedPath:
    final: mujoco.MjData
    min_load: float


def forecast_path(model, world, board, targets, *, support_check=None):
    """Advance a private estimate. Enforce hand support and layer limits every 2 ms."""
    scene = model.scene
    guard = SupportedBoard(scene, world)
    low = np.inf

    def sample(data):
        nonlocal low
        if low <= 0:
            return
        load = scene.hand_support_load(data)
        if (
            not load
            or guard.least_alignment(data) < guard.minimum
            or (support_check is not None and not support_check(data))
        ):
            low = 0.0
        else:
            low = min(low, load)

    model.advance_sequence(world, model.action(targets), contact_sample=sample, stop=lambda: low <= 0)
    sample(world)
    if low <= 0 or not extract_cube_state(scene, world, board, SEATED_ANGLE).confirms(board):
        return None
    return SupportedPath(world, low)


def nearby_placements(model, world):
    """Probe ±0.32 mm across and ±0.128 mm along the fingers at the measured attitude."""
    scene = model.scene
    center = world.xpos[scene.core].copy()
    probe = mujoco.MjData(model.m)
    probe.qpos[:] = world.qpos

    def height(point):
        return surface_position(scene, model.m, probe, point)[2]

    initial = height(center)
    # Keep the measured velocities, articulation and solver warm start.
    trial = mujoco.MjData(model.m)
    mujoco.mj_setState(model.m, trial, snapshot(model, world), mujoco.mjtState.mjSTATE_INTEGRATION)
    for x, y in ((1, 0.4), (-1, -0.4), (1, -0.4), (-1, 0.4)):
        point = center + 0.00032 * np.array([x, y, 0.0])
        # Follow the slope without jumping to a different link at the edge.
        point[2] += np.clip(height(point) - initial, -5.0e-5, 5.0e-5)
        trial.qpos[scene.free_qpos : scene.free_qpos + 3] = point
        yield snapshot(model, trial)
