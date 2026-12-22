"""Evaluate every native interval on the simulated hand, independently of the controller."""

import numpy as np

from .cube import SOLVED_STR, extract_cube_state
from .planning import apply_logical_moves
from .sensors import SEATED_ANGLE
from .support import (
    MIN_PAD_ARC,
    PinchMotion,
    SupportedBoard,
    physical_support,
    pinky_on_layer,
)


class TurnAudit:
    """One reach per planned stroke. No retries, state edits or skipped transfers."""

    def __init__(self, scene, data, board, requests):
        self.scene = scene
        self.board = board
        self.requests = requests
        self.guard = SupportedBoard(scene, data)
        self.turns = []
        self.samples = 0
        self.active_samples = 0
        self.max_overlap_mm = {"stroke": 0.0, "transfer": 0.0}
        self.motion = None

    def require(self, valid, message):
        if not valid:
            raise RuntimeError(f"Native step {self.samples}, stroke {len(self.turns) + 1}: {message}")

    def reach(self, data, tick, move):
        self.require(self.motion is None, "another reach before completing the hold")
        self.require(move == self.requests[len(self.turns)], "unexpected face")
        self.start = tick
        self.move = move
        self.target = apply_logical_moves(self.board, (move,))
        self.motion = PinchMotion(self.scene, data, move)
        self.minimum = np.inf
        self.crossed = False
        self.held = 0

    def sample(self, data, fixed):
        """Euler exposes contacts at the beginning of each 2 ms interval."""
        self.samples += 1
        phase = "transfer" if self.motion is None else "stroke"
        self.max_overlap_mm[phase] = max(
            self.max_overlap_mm[phase], self.scene.hand_cube_overlap_mm(data)
        )
        if self.motion is None:
            self.require(
                self.guard.holds(data), "lost hand support or disturbed a layer during transfer"
            )
            return
        self.active_samples += 1
        self.motion.sample(data)
        self.require(self.motion.isolated, "core displacement or inactive layer above limit")
        pinch = physical_support(self.scene, data, self.move, self.motion.moving)
        self.require(pinch is not None and self.scene.supports_cube(data), "lost opposed support")
        self.minimum = min(self.minimum, pinch.reading.smaller_load)
        self.motion.record_progress(data, pinky_on_layer(self.scene, data, self.motion.moving))
        state = extract_cube_state(self.scene, data, self.board, SEATED_ANGLE)
        target = state.confirms(self.target)
        if state.is_aligned and not state.is_mid_turn and not target:
            self.require(not self.crossed and state.facelet_str == self.board, "unexpected seated board")
        self.crossed |= target
        self.held = self.held + 1 if fixed and target else 0

    def finish(self, data, tick, state):
        if self.motion is None:
            return False
        duration = self.held * self.scene.model.opt.timestep
        if duration < 1.0 or not state.confirms(self.target):
            return False
        self.require(
            self.motion.recent_contact_arc >= MIN_PAD_ARC, "insufficient pinky contact during turn"
        )
        self.turns.append(
            dict(
                move=self.move,
                start=self.start,
                end=tick,
                held_s=duration,
                min_side_n=float(self.minimum),
                **self.motion.metrics(),
            )
        )
        self.board = self.target
        self.guard = SupportedBoard(self.scene, data)
        self.motion = None
        return True


def terminal_hold(model, data, move):
    """Extend a complete solve by one second with the last motor targets fixed."""
    scene = model.scene
    moving = PinchMotion(scene, data, move).moving
    loads = []

    def check(world):
        state = extract_cube_state(scene, world, SOLVED_STR, SEATED_ANGLE)
        pair = physical_support(scene, world, move, moving)
        hand = scene.hand_support_load(world)
        if not state.confirms(SOLVED_STR) or pair is None or not hand:
            raise RuntimeError("terminal hold lost the solved board or hand support")
        loads.append((hand, pair.reading.smaller_load, np.degrees(state.max_layer_misalignment_rad)))

    for _ in range(round(1.0 / model.physics.control_dt)):
        model.integrate(data, contact_sample=check)
    check(data)  # Euler's last integrated endpoint
    hand, side, error = np.asarray(loads).T
    return {
        "samples": len(loads),
        "min_hand_n": float(hand.min()),
        "min_side_n": float(side.min()),
        "max_layer_error_deg": float(error.max()),
    }
