"""Rank two-phase plans by the number of pinky strokes and changes of face."""

import logging
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import groupby
from os import cpu_count
from threading import Lock

import kociemba
import numpy as np
from kociemba.pykociemba.cubiecube import moveCube
from kociemba.pykociemba.facecube import FaceCube

from .cube import (
    DOWN,
    OCTAHEDRAL,
    QUARTERS,
    RIGHT,
    SOLVED_STR,
    inverse_moves,
    valid_facelets,
)
from .scene import FACES, NORMALS

LOG = logging.getLogger(__name__)
_solver_init_lock = Lock()
_solver_ready = False


def _solve(facelets):
    # Kociemba builds process-global pruning tables on the first call. Subsequent
    # searches have independent state and can read those tables concurrently.
    global _solver_ready
    if not _solver_ready:
        with _solver_init_lock:
            if not _solver_ready:
                solution = kociemba.solve(facelets)
                _solver_ready = True
                return solution
    return kociemba.solve(facelets)


@lru_cache(maxsize=100_000)
def solve_facelets(facelets: str) -> tuple[str, ...] | None:
    """Return a two-phase solution. Invalid input is logged once per cache entry."""
    if facelets == SOLVED_STR:
        return ()
    if not isinstance(facelets, str) or not valid_facelets(facelets):
        LOG.warning("Rejected invalid Kociemba facelets %r", facelets)
        return None
    try:
        moves = tuple(_solve(facelets).split())
    except (ValueError, RuntimeError) as exc:
        LOG.warning("Kociemba failed for %s: %s", facelets, exc)
        return None
    return moves


def _rotated_slots(rotation):
    """Map all scan-frame sticker indices into a rotated notation frame."""
    side, row, col = np.unravel_index(np.arange(54), (6, 3, 3))
    grid = NORMALS[side] + (row - 1)[:, None] * DOWN[side] + (col - 1)[:, None] * RIGHT[side]
    side = np.argmax((NORMALS[side] @ rotation.T) @ NORMALS.T, axis=1)
    grid = grid @ rotation.T
    row = 1 + np.sum(grid * DOWN[side], axis=1)
    col = 1 + np.sum(grid * RIGHT[side], axis=1)
    return side * 9 + row * 3 + col


ROTATED_SLOTS = np.array([_rotated_slots(r) for r in OCTAHEDRAL])
CENTERS = np.arange(4, 54, 9)


def _turn_slots(move):
    # An outward clockwise turn has a negative angle about the outward face normal.
    axis = NORMALS[FACES.index(move[0])]
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.outer(axis, axis) + (1 if move.endswith("'") else -1) * cross
    side, row, col = np.unravel_index(np.arange(54), (6, 3, 3))
    grid = NORMALS[side] + (row - 1)[:, None] * DOWN[side] + (col - 1)[:, None] * RIGHT[side]
    return np.where(grid @ axis == 1, _rotated_slots(rotation), np.arange(54))


TURN_SLOTS = {move: _turn_slots(move) for move in QUARTERS}


def pinky_quarters(moves):
    """Express a face sequence with one counterclockwise stroke, combining adjacent turns."""
    runs = []
    for move in moves:
        face, count = move[0], {"": -1, "'": 1, "2": 2}[move[1:]]
        if runs and runs[-1][0] == face:
            count += runs.pop()[1]
        if count % 4:
            runs.append((face, count % 4))
    return tuple(face + "'" for face, count in runs for _ in range(count))


def apply_logical_moves(facelets: str, moves) -> str:
    cubies = FaceCube(facelets).toCubieCube()
    for m in moves:
        turns = {"": 1, "2": 2, "'": 3}[m[1:]]
        for _ in range(turns):
            cubies.multiply(moveCube[FACES.index(m[0])])
    return cubies.toFaceCube().to_String()


FACE_CHANGE_COST = 3  # Approximate work of one regrip, in pinky strokes.
_OPPOSITE = {face: FACES[np.argmin(NORMALS @ normal)] for face, normal in zip(FACES, NORMALS)}


@lru_cache(maxsize=16384)
def _permutation(seq):
    slots = np.arange(54)
    for token in seq:
        slots = TURN_SLOTS[token][slots]
    return bytes(slots.tolist() + list(range(54, 256)))


def _locations(board):
    cube = FaceCube(board).toCubieCube()
    positions = bytearray(range(256))
    for faces, pieces, turns in (
        (FaceCube.cornerFacelet, cube.cp, cube.co),
        (FaceCube.edgeFacelet, cube.ep, cube.eo),
    ):
        for slot, (piece, turn) in enumerate(zip(pieces, turns)):
            positions[faces[piece][0]] = faces[slot][turn]
    return bytes(positions)


def _notation_frames(board):
    """Rotate the sticker slots and color names together so all six centers remain canonical."""
    colors = np.array([FACES.index(c) for c in board])
    for destination in ROTATED_SLOTS:
        faces = destination[CENTERS] // 9
        rotated = np.empty(54, dtype=int)
        rotated[destination] = faces[colors]
        yield "".join(FACES[color] for color in rotated), np.argsort(faces)


def _material_moves(sequence, original_faces):
    return tuple(FACES[original_faces[FACES.index(token[0])]] + token[1:] for token in sequence)


@lru_cache(maxsize=1)
def _five_stroke_finishes():
    # The slot of one labeled sticker on each cubie determines its position and orientation.
    home = bytes(faces[0] for faces in (*FaceCube.cornerFacelet, *FaceCube.edgeFacelet))
    backward = tuple(_permutation((face,)) for face in FACES)
    table = layer = {home: b""}
    for _ in range(5):
        next_layer = {}
        for state, tail in layer.items():
            for digit, permutation in enumerate(backward):
                previous = state.translate(permutation)
                if previous not in table and previous not in next_layer:
                    next_layer[previous] = bytes((digit,)) + tail
        table.update(next_layer)
        layer = next_layer
    return home, table


def _short_pinky_solution(board):
    """Meet the reverse five-stroke table to find a shortest directed route within ten strokes."""
    home, finishes = _five_stroke_finishes()
    start = home.translate(_locations(board))
    forward = tuple(_permutation((face + "'",)) for face in FACES)
    layer = {start: b""}
    seen = {start}
    for depth in range(6):
        matches = [head + finishes[state] for state, head in layer.items() if state in finishes]
        if matches:
            path = min(matches, key=lambda p: (len(p), sum(a != b for a, b in zip(p, p[1:])), p))
            # A shortest directed path has at most three consecutive turns of one face.
            suffix = ("'", "2", "")
            return tuple(FACES[face] + suffix[sum(1 for _ in run) - 1] for face, run in groupby(path))
        if depth == 5:
            break
        next_layer = {}
        for state, head in layer.items():
            for digit, permutation in enumerate(forward):
                following = state.translate(permutation)
                if following not in seen:
                    seen.add(following)
                    next_layer[following] = head + bytes((digit,))
        layer = next_layer
    return None


@lru_cache(maxsize=4096)
def pinky_two_phase_plan(board):
    """Choose an independently verified two-phase solution for a single turning finger."""
    primary = solve_facelets(board)
    if primary is None:
        return None
    chosen = primary
    if len(chosen) <= 1:
        return chosen

    def workload(moves):
        strokes = pinky_quarters(moves)
        changes = sum(a != b for a, b in zip(strokes, strokes[1:]))
        quarters = sum(1 + token.endswith("2") for token in moves)
        opposite = sum(_OPPOSITE[a[0]] == b[0] for a, b in zip(strokes, strokes[1:]))
        return len(strokes), changes, quarters, opposite

    limit = workload(chosen)
    if limit[0] > 10:
        short = _short_pinky_solution(board)
        if short is not None:
            cost = workload(short)
            if cost[1] <= limit[1] and cost[2] <= limit[2]:
                if apply_logical_moves(board, short) != SOLVED_STR:
                    raise RuntimeError("the short directed route failed material facelet replay")
                return short
    best = limit[0] + FACE_CHANGE_COST * limit[1], *limit[1:]
    # A solution of the inverse puzzle runs backwards on the original.
    inverse_board = apply_logical_moves(SOLVED_STR, chosen)
    # The primary solution has initialized the C pruning tables. Score the independent
    # notations in their original order so concurrent solves preserve every tie break.
    frames = [
        (inverse, notation, faces)
        for inverse, start in ((False, board), (True, inverse_board))
        for notation, faces in _notation_frames(start)
    ]
    notations = tuple(dict.fromkeys(notation for _, notation, _ in frames))
    with ThreadPoolExecutor(max_workers=min(4, cpu_count() or 1, len(notations))) as pool:
        solutions = dict(zip(notations, pool.map(solve_facelets, notations), strict=True))
    for inverse, notation, original_faces in frames:
        candidate = solutions[notation]
        if candidate is None:
            continue
        route = _material_moves(candidate, original_faces)
        if inverse:
            route = inverse_moves(route)
        count, changes, quarters, opposite = workload(route)
        # Among equally short routes, prefer fewer 180-degree changes of working face.
        score = count + FACE_CHANGE_COST * changes, changes, quarters, opposite
        if count <= limit[0] and changes <= limit[1] and quarters <= limit[2] and score < best:
            chosen, best = route, score
    if apply_logical_moves(board, chosen) != SOLVED_STR:
        raise RuntimeError("the two-phase route failed material facelet replay")
    return chosen


def prefer_forward_pivots(moves):
    """Order commuting opposite layers for the wider forward wrist sweep.

    After rolling from one working face to the next, the previous top
    identifies which edge points away from the wrist. Its opposite is
    already facing the wrist. For three mutually perpendicular faces, the
    handedness of the normals determines the direction of the next pivot.
    """
    route = list(moves)

    def normal(i):
        return NORMALS[FACES.index(route[i][0])]

    for i in range(2, len(route) - 1):
        # Exchange only an isolated pair. Never split a run of one layer.
        if normal(i) @ normal(i + 1) != -1 or normal(i - 1) @ normal(i):
            continue
        if i + 2 < len(route) and normal(i + 2) @ normal(i):
            continue
        # Revisiting the previous top would require about half a revolution.
        # Take its opposite first and keep the same two-roll transfer.
        previous, top, candidate = normal(i - 2), normal(i - 1), normal(i)
        if previous @ candidate == 1 or np.cross(previous, top) @ candidate > 0:
            route[i], route[i + 1] = route[i + 1], route[i]
    return tuple(route)
