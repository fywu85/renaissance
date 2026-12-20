"""Core-frame layer turns and center-normalized Kociemba facelet extraction."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from math import pi

import mujoco
import numpy as np
from kociemba.pykociemba.facecube import FaceCube
from scipy.spatial.transform import Rotation

from .scene import CELLS, FACES, NORMALS, PITCH, Scene

SOLVED_STR = "".join(face * 9 for face in FACES)
OCTAHEDRAL = np.rint(Rotation.create_group("O").as_matrix()).astype(int)
# Screen right and down axes when looking directly at each face in URFDLB order.
RIGHT = np.array([(1, 0, 0), (0, 1, 0), (1, 0, 0), (1, 0, 0), (0, -1, 0), (-1, 0, 0)])
DOWN = np.array([(0, -1, 0), (0, 0, -1), (0, 0, -1), (0, 1, 0), (0, 0, -1), (0, 0, -1)])
PIECES, LOCAL_FACES = np.nonzero(CELLS @ NORMALS.T == 1)
CENTER_PIECES = np.array([np.flatnonzero((CELLS == n).all(axis=1))[0] for n in NORMALS])
QUARTERS = tuple(face + suffix for face in FACES for suffix in ("", "'"))


@dataclass(frozen=True)
class CubeState:
    facelet_str: str
    is_aligned: bool
    is_mid_turn: bool
    max_layer_misalignment_rad: float

    def confirms(self, facelets: str | None) -> bool:
        """True when this sample decodes to the requested sticker configuration."""
        return self.is_aligned and not self.is_mid_turn and self.facelet_str == facelets


def inverse_moves(moves: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        m if m.endswith("2") else m[0] if m.endswith("'") else m + "'" for m in reversed(tuple(moves))
    )


def apply_moves(scene: Scene, data: mujoco.MjData, moves: Iterable[str]) -> None:
    """Apply Singmaster moves to an aligned puzzle, preserving the free core pose."""
    centers = scene.centers
    balls = np.flatnonzero(np.count_nonzero(CELLS, axis=1) > 1)
    ball_q = scene.cube_qpos[balls, None] + np.arange(4)
    center_q = scene.cube_qpos[centers]
    angles = data.qpos[center_q].copy()
    matrices = np.empty((26, 3, 3))
    matrices[balls] = Rotation.from_quat(np.roll(data.qpos[ball_q], -1, axis=1)).as_matrix()
    matrices[centers] = Rotation.from_rotvec(angles[:, None] * CELLS[centers]).as_matrix()
    if isinstance(moves, str):
        moves = moves.split()
    for token in moves:
        if len(token) not in (1, 2) or token[0] not in FACES or token[1:] not in ("", "'", "2"):
            raise ValueError(f"invalid face turn {token!r}")
        axis = NORMALS[FACES.index(token[0])]
        quarter_turns = {"": -1, "'": 1, "2": -2}[token[1:]]
        theta = quarter_turns * pi / 2
        turn = np.rint(Rotation.from_rotvec(theta * axis).as_matrix()).astype(int)
        positions = np.einsum("nij,nj->ni", matrices, CELLS)
        layer = np.rint(positions @ axis) == 1
        if np.count_nonzero(layer) != 9:
            raise ValueError("kinematic turns require an aligned layer")
        matrices[layer] = turn @ matrices[layer]
        angles[layer[centers]] += theta
    data.qpos[center_q] = angles
    data.qpos[ball_q] = np.roll(Rotation.from_matrix(matrices[balls]).as_quat(), 1, axis=1)
    mujoco.mj_forward(scene.model, data)


@lru_cache(maxsize=4096)
def valid_facelets(facelets: str) -> bool:
    """Verify centers, sticker multiplicities, piece inventory, flips, twists and parity."""
    if len(facelets) != 54 or facelets[4::9] != FACES or any(facelets.count(c) != 9 for c in FACES):
        return False
    cubies = FaceCube(facelets).toCubieCube()
    return cubies.verify() == 0 and cubies.toFaceCube().to_String() == facelets


@lru_cache(maxsize=4096)
def _aligned_facelets(grid: bytes, orientations: bytes) -> str | None:
    """Decode a discrete placement shared by successive physics steps and planning worlds."""
    cells = np.frombuffer(grid, dtype=np.intp).reshape(26, 3)
    best = np.frombuffer(orientations, dtype=np.uint8)
    normals = np.einsum("nij,nj->ni", OCTAHEDRAL[best[PIECES]], NORMALS[LOCAL_FACES])
    # The R, B, U centers define the positive x, y, z axes of the notation.
    basis = cells[CENTER_PIECES[[1, 5, 0]]].T
    cells = cells @ basis
    normals = normals @ basis
    sides = np.argmax(normals @ NORMALS.T, axis=1)
    row = 1 + np.einsum("ij,ij->i", cells[PIECES], DOWN[sides])
    col = 1 + np.einsum("ij,ij->i", cells[PIECES], RIGHT[sides])
    slots = 9 * sides + 3 * row + col
    if (
        np.max(np.abs(cells)) <= 1
        and np.array_equal(cells[CENTER_PIECES], NORMALS)
        and np.array_equal(np.sort(slots), np.arange(54))
    ):
        colors = np.empty(54, dtype="U1")
        colors[slots] = np.array(list(FACES))[LOCAL_FACES]
        candidate = "".join(colors)
        if valid_facelets(candidate):
            return candidate
    return None


def extract_cube_state(
    scene: Scene, data: mujoco.MjData, last_valid: str = SOLVED_STR, align_threshold_rad: float = pi / 12
) -> CubeState:
    core_rot = data.xmat[scene.core].reshape(3, 3)
    relative = core_rot.T @ data.xmat[scene.bodies].reshape(-1, 3, 3)
    # trace(A.T @ B) = 1 + 2 cos(angle). Maximizing the trace finds the nearest rotation.
    traces = relative.reshape(-1, 9) @ OCTAHEDRAL.reshape(-1, 9).T
    best = np.argmax(traces, axis=1)
    cos_angle = (traces[np.arange(26), best].min() - 1) / 2
    deviation = float(np.arccos(np.clip(cos_angle, -1, 1)))
    aligned = deviation < align_threshold_rad
    if not aligned:
        return CubeState(last_valid, False, True, deviation)

    positions = (data.xpos[scene.bodies] - data.xpos[scene.core]) @ core_rot
    cells = np.rint(positions / PITCH).astype(np.intp)
    candidate = _aligned_facelets(cells.tobytes(), best.astype(np.uint8).tobytes())
    if candidate is None:
        # A deformed or physically impossible grid holds this caller's last valid state.
        return CubeState(last_valid, True, True, deviation)
    return CubeState(candidate, True, False, deviation)
