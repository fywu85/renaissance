"""Reconstruct the opening board in the uncut 2019 OpenAI solve.

The first unobstructed white face defines the front of the viewing frame.
Rows below are read left to right when looking at each face. Rotations of
a face image compensate for the hand turning the entire puzzle. The two
intervening single-layer moves are inferred by enumeration.
"""

import unittest
from itertools import product

import numpy as np
from kociemba.pykociemba.facecube import FaceCube

from shadow.cube import DOWN, QUARTERS, RIGHT
from shadow.planning import apply_logical_moves
from shadow.release import BOARD
from shadow.scene import FACES, NORMALS

# SHA-256 of the 1920 × 1080 uncut MP4 used for the readings below.
# 9b4d59e4d5945477700dd88d5c1dcc463f94260dba3df07fb85c3d146831a659
# In this frame red is up, green is right, white is front.
CENTERS = "RGWOBY"
TO_FACE = str.maketrans(CENTERS, FACES)
TO_COLOR = str.maketrans(FACES, CENTERS)
CANONICAL = str.maketrans("WRGYOB", FACES)
# Columns are the right, away and up directions in the canonical puzzle.
VIEW_TO_CUBE = np.stack((NORMALS[2], -NORMALS[0], NORMALS[1]), axis=1)


def rotated(grid, quarters):
    return "".join(np.rot90(np.array(list(grid)).reshape(3, 3), quarters).flat)


def _placements(groups, observed):
    """Each physical piece occurs once. Its sticker order preserves handedness."""

    def assign(i, unused, colors, orientation):
        if i == len(groups):
            if orientation % len(groups[0]) == 0:
                yield colors
            return
        for j in sorted(unused):
            slots = groups[j]
            for twist in range(len(slots)):
                indices = slots[twist:] + slots[:twist]
                piece = {a: CENTERS[b // 9] for a, b in zip(groups[i], indices, strict=True)}
                if all(observed[a] in ("?", c) for a, c in piece.items()):
                    yield from assign(i + 1, unused - {j}, colors | piece, orientation + twist)

    yield from assign(0, set(range(len(groups))), {}, 0)


def opening_candidates():
    # 0.00 s, 2.63 s, 4.43 s and 12.40 s. The visible corner patterns
    # rotate together through this part of the pickup.
    white = "WOGGWORYR"
    red = "YYOWRRGWY"
    green = rotated("GRBYGROBB", -1)
    orange = rotated("YGWBOWYWB", -1)
    partial = red + green + white + orange + "????B????" + "????Y????"
    corners = _placements(FaceCube.cornerFacelet, partial)
    edges = _placements(FaceCube.edgeFacelet, partial)
    for corner, edge in product(corners, edges):
        pieces = corner | edge
        board = "".join(pieces.get(i, c) for i, c in enumerate(partial)).translate(TO_FACE)
        if FaceCube(board).toCubieCube().verify() == 0:
            yield board


def canonical(board):
    """Express both sticker labels and grid locations in the simulator's white-up convention."""
    output = ["?"] * 54
    for i, label in enumerate(board):
        side, cell = divmod(i, 9)
        face = FACES.index(CENTERS[side].translate(CANONICAL))
        offset = RIGHT[side] * (cell % 3 - 1) + DOWN[side] * (cell // 3 - 1)
        local = VIEW_TO_CUBE @ offset
        slot = 9 * face + 4 + RIGHT[face] @ local + 3 * (DOWN[face] @ local)
        output[slot] = CENTERS[FACES.index(label)]
    return "".join(output).translate(CANONICAL)


def matches():
    for initial in opening_candidates():
        for first in QUARTERS:
            one = apply_logical_moves(initial, (first,))
            colors = one.translate(TO_COLOR)
            # White top row at 16.94 s and green face at 18.47 s.
            if (
                not rotated(colors[18:27], 2).startswith("GGO")
                or rotated(colors[9:18], 1) != "GRRYGYOBR"
            ):
                continue
            for second in QUARTERS:
                two = apply_logical_moves(one, (second,)).translate(TO_COLOR)
                # Yellow and blue faces at 25.50 and 30.50 s.
                if rotated(two[45:], 2) == "OGBOYRWBB" and rotated(two[36:45], -1) == "YYOBBRWYR":
                    yield (
                        canonical(initial),
                        tuple(CENTERS[FACES.index(m[0])] + m[1:] for m in (first, second)),
                    )


class ReconstructionTest(unittest.TestCase):
    def test_unique_opening(self):
        candidates = [
            (board, tuple(m.translate(CANONICAL) for m in moves)) for board, moves in matches()
        ]
        self.assertEqual(candidates, [(BOARD, ("L", "D"))])
