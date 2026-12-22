"""Choose shorter wrist approaches and test support on nearby placements."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .forecast import forecast_path, nearby_placements
from .motions import (
    Grasp,
    Landing,
    Pivot,
    advance_angle,
    nearest_region,
    palm_yaw,
    wrist_error,
)
from .observer import PalmRegistration, ReleaseRegistration
from .physics import restore, snapshot
from .scene import FACES, NORMALS, OPEN_TARGET
from .support import MAX_OTHER_ANGLE
from .turnover import OpeningPolicy, Transfer

# Calibrations are relative to the hand. A side needs a good bearing for the
# next roll. Once uppermost, the same face needs a good bearing for the jaws.
LOWER = Transfer(9, 124, -9.5, "tip_over_index")
CROSSING = (
    Transfer(26, 180, -23, "draw_angled_long"),
    Transfer(26, 187, -34, "draw_angled_long"),
    Transfer(23, 171, -21, "draw_along_edge"),
    Transfer(12, 151, -5, "aim_for_roll"),
    Transfer(4.5, 132, -3.0, "tip_from_knuckles", final_roll=True),
    Transfer(7, 120, 1.5, "roll_from_edge", final_roll=True),
)
SIDE = (
    Transfer(13.5, 179, -23, "center_angled"),
    Transfer(8, 165, -12, "draw_to_wrist"),
    Transfer(4, 123, -1, "roll_past_index", final_roll=True),
)
UPPER = (
    Transfer(21, 168, -1.5, "draw_inward"),
    Transfer(11, 150, -25, "draw_to_base"),
    Transfer(13.5, 133, -31, "seat_corner", brace=True),
)
OBLIQUE = Grasp(7.0, 120.0, -20.0, "_compact", True)

# Wide wrist movement in the palm, then use the finger pads as the corner
# approaches the knuckles. Recompute the bearing at every release.
PIVOTS = (
    Pivot(8, 124, 350.0, "pivot_close_short", clockwise=True),
    Pivot(10, 123, 174, "pivot_wide_far"),
    Pivot(6, 115, 141, "pivot_near_heel"),
    Pivot(14, 115, 118, "pivot_near_index"),
    Pivot(13, 126, 105, "pivot_near_flat"),
    Pivot(19, 123, 94, "pivot_near_outer"),
    Pivot(13, 132, 87, "pivot_wide_outer"),
    Pivot(7, 124, 80, "pivot_wide"),
    Pivot(8, 116, 55, "pivot_inside_short"),
    Pivot(7.5, 113, 54, "pivot_wide_heel"),
    Pivot(7, 116, 51, "pivot_wide_short"),
    Pivot(5, 121, 41, "pivot_near_short"),
    Pivot(5, 117, 37, "pivot_near_swing"),
    Pivot(4.5, 124, 35.5, "pivot_close_rim"),
    Pivot(4, 127, 27, "pivot_fingers"),
    Pivot(3, 119, 32, "pivot_close_short"),
    Pivot(10, 122, 9, "pivot_corner_short"),
    Pivot(11, 122, 7, "pivot_wide_finish"),
)
PIVOT_ALTERNATIVES = {
    "pivot_wide_far": ("pivot_wide_outer",),
    "pivot_near_index": ("pivot_near_reach",),
    "pivot_corner_short": ("pivot_toward_center",),
}
LIFT = Transfer(4, 122, 2, "roll_above_thumb", final_roll=True)
LOW_LIFT = Transfer(-1, 123, 1, "roll_from_low_palm", final_roll=True)
CENTER_LIFT = Transfer(4, 120.5, 2.5, "roll_center_short", final_roll=True)
# A pull along the index cuts across the gap between two fingers.
# Use it only when the contact lies close to the measured edge.
CROSS_INDEX = (
    Landing(22.7, 165, -16, "draw_across_index", "short_pull"),
    Landing(12, 147, -29, "draw_down_index", "settle_on_fingers"),
    Landing(12.75, 126, -27, "seat_from_edge", "rotate_in_hand"),
)
FROM_THUMB = Landing(11.5, 121.5, -24.5, "square_from_thumb", "rotate_in_hand")
RETURNS = (
    Landing(25, 188, -3, "draw_from_tips", "guide_to_palm", ("draw_from_rim",)),
    Landing(27, 179, -12, "draw_angled_long", "guide_to_palm", ("draw_in_short_wrist",)),
    Landing(22, 175, -9, "draw_over_knuckles", "guide_to_palm", ("draw_from_rim", "draw_across_index")),
    Landing(22, 169, -14, "draw_inward", "short_pull", ("short_pull_light", "short_pull_outside")),
    Landing(20, 169, -10, "gather_from_outside", "short_pull", ("center_lateral",)),
    Landing(17, 162, -10, "gather_at_seam", "short_pull", ("short_pull_outside", "draw_between")),
    Landing(23, 157.5, -8, "gather_from_edge", "settle_on_fingers"),
    Landing(25, 155, -11, "bend_from_edge", "short_pull"),
    Landing(19, 151, -11, "pull_from_outside", "settle_on_fingers"),
    Landing(18, 152.5, -20, "return_below_knuckles", "settle_on_fingers", ("gather_from_edge",)),
    Landing(14.5, 154.5, -16.5, "draw_under_thumb", "settle_on_fingers", ("draw_down_index",)),
    Landing(18, 149, -25, "pull_across_palm", "settle_on_fingers"),
    Landing(13, 151, -22, "draw_below_index", "settle_on_fingers", ("slide_along_index",)),
    Landing(13, 142, -31, "seat_at_seam", "settle_on_fingers"),
    Landing(19, 142, -13, "center_across_palm", "rotate_in_hand"),
    Landing(17.5, 139, -19, "draw_past_index", "settle_on_fingers"),
    Landing(14, 133, -24, "square_from_knuckles", "rotate_in_hand"),
    Landing(11, 131.5, -27, "seat_under_thumb", "rotate_in_hand"),
    Landing(7, 126, -16, "square_inside", "rotate_in_hand"),
    Landing(10, 123, -22, "seat_below_index", "rotate_in_hand", ("seat_from_index",)),
    Landing(11.5, 122.5, -25, "square_from_outside", "rotate_in_hand"),
    Landing(11, 120, -23, "square_for_grip", "rotate_in_hand", ("square_along_index",)),
)


def nearby_pivots(position, error, pivots=PIVOTS):
    """Rank supported wrist approaches by hand geometry and target bearing."""
    if error <= 5.0:
        return ()
    x, y = 1000.0 * position[:2]

    def distance(pivot):
        return (pivot.x - x) ** 2 + (pivot.y - y) ** 2 + (0.5 * (pivot.degrees - error)) ** 2

    return tuple(step for step in sorted(pivots, key=distance) if distance(step) <= 8.0**2)


def compact_step(position, rotation, move, *, returning=False):
    """Select by edge bearing and measured center, never by solution index."""
    up = rotation[2] @ NORMALS[FACES.index(move[0])]
    if up < -0.95 and returning:
        sides = (wrist_error(rotation, face) for face in FACES)
        error = min((v for v in sides if v is not None), key=abs, default=None)
        regions = (LOWER,)
    elif up > 0.95:
        regions, error = UPPER, palm_yaw(rotation)
    else:
        regions = (*CROSSING, *SIDE) if returning else SIDE
        error = wrist_error(rotation, move)
    if error is None:
        return None
    best = min(regions, key=lambda r: r.distance(position, error))
    return best if best.distance(position, error) <= 6.0 else None


class CompactOpeningPolicy(OpeningPolicy):
    """Try shorter supported returns inside calibrated regions of the palm."""

    pivots = PIVOTS
    lifts = (LIFT, LOW_LIFT, CENTER_LIFT)
    returns = RETURNS

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_seat = None

    def _pivot(self, error, position):
        options = nearby_pivots(position, error, self.pivots)
        return options[0] if options else super()._pivot(error, position)

    def _landing(self, position, rotation):
        cross = nearest_region(CROSS_INDEX, position, rotation)
        if cross.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 2.5**2:
            return cross
        if (
            self.last_seat == "draw_past_index"
            and FROM_THUMB.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 6.0**2
        ):
            return FROM_THUMB
        step = nearest_region(self.returns, position, rotation)
        if step.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 6.0**2:
            return step
        return super()._landing(position, rotation)

    def _grasp(self, position, rotation):
        if OBLIQUE.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 5.0**2:
            if self.last_seat == "seat_from_edge":
                return Grasp(7.5, 120.0, -19.5, "_firm", True)
            if self.last_seat == "square_along_index" and palm_yaw(rotation) < -21.5:
                return Grasp(7.0, 120.0, -22.5, "_reduced", True)
            if self.last_seat == "square_from_thumb":
                return Grasp(8.0, 120.0, -17.5, "_inner", True)
            return OBLIQUE
        return super()._grasp(position, rotation)

    def _register(self, obs, angles):
        rechecking = self.phase == "release_for_rotation" and self.reweighing
        crossing = self.phase == "present_underside" and self.after_roll
        outer = (
            self.phase == "release_for_rotation"
            and self.last_pivot_error is not None
            and self.forecast is not None
            and self.forecast.xpos[self.forward.scene.core, 0] > 0.016
        )
        curved = ("reorient_cube", "guide_to_palm", "short_pull", "settle_on_fingers", "rotate_in_hand")
        if not (rechecking or crossing or outer) and self.phase not in curved:
            return super()._register(obs, angles)
        # At distal catches the load can rest on a rounded finger segment.
        # Reconstruct its surface and compensate for residual wrist motion.
        with PalmRegistration(self.forward, self.workers) as sensor:
            fit = sensor.on_palm(obs, angles, self.targets)
            self.last_fit = fit
            return sensor.world(obs, angles, self.targets, fit.position)

    def _ready_to_pivot(self, world):
        # A quiet wrist can still give two plausible lateral contact fits.
        # A good contact fit can legitimately disagree with a forecast.
        # Use the adaptive palm guard's high residual threshold before
        # requesting another measurement with wrist acceleration compensation.
        if self.last_pivot_error is not None and self.forecast is not None:
            core = self.forward.scene.core
            delta = world.xpos[core, :2] - self.forecast.xpos[core, :2]
            if self.last_fit.residual > 14.0 and np.linalg.norm(delta) > 0.004:
                if self.reweighing:
                    self.failure = "palm position remained ambiguous after the pivot"
                else:
                    self.reweighing = True
                    self._transfer(self.forecast, np.tile(OPEN_TARGET, (4, 1)), self.phase)
                return False
        return super()._ready_to_pivot(world)

    def _transfer(self, trial, targets, phase, alternatives=()):
        # A pull can be reused while the target is on the side and also
        # when it is already on top. The phase selects the end condition.
        if phase == "release_for_rotation":
            self.last_seat = None
        turnover = phase in ("present_underside", "reorient_cube") and any(
            targets is self.motions[step.motion] for step in (LOWER, *CROSSING)
        )
        returning = any(
            phase == step.phase and targets is self.motions[step.motion]
            for step in (*self.returns, *CROSS_INDEX, FROM_THUMB)
        )
        if turnover and targets is self.motions[LOWER.motion]:
            alternatives = ("tip_from_inner",)
        if turnover and targets is self.motions["draw_along_edge"]:
            alternatives = ("draw_inward",)
        if turnover and targets is self.motions["aim_for_roll"]:
            alternatives = ("slide_to_knuckles", "return_below_knuckles", "draw_under_thumb")
        if turnover or returning:
            return self._steer(trial, targets, phase, alternatives=alternatives)
        if self.phase == "release_for_rotation" and phase in ("release_for_rotation", "reorient_cube"):
            core = self.forward.scene.core
            move = self.requests[self.completed]
            error = wrist_error(trial.xmat[core].reshape(3, 3), move)
            if error is not None:
                # An off-center approach sometimes clears the index without
                # a separate aligning pull. Check the whole catch first.
                center_mm = trial.xpos[core, :2] * 1000.0
                if -8.0 <= error < -5.0 and np.linalg.norm(center_mm - [8.0, 123.0]) < 5.0:
                    return self._steer(trial, self.motions["roll_near_side"], "reorient_cube")
                lifting = phase == "reorient_cube" or targets is self.motions["align_for_roll"]
                lift = min(self.lifts, key=lambda step: step.distance(trial.xpos[core], error))
                if lifting and lift.distance(trial.xpos[core], error) <= 6.0:
                    return self._steer(
                        trial,
                        self.motions[lift.motion],
                        "reorient_cube",
                        alternatives=("roll_low", "roll_clear_thumb", "lift_from_side", "lift_across"),
                    )
                pivots = nearby_pivots(trial.xpos[core], advance_angle(error), self.pivots)
                if pivots and np.shares_memory(targets, self.motions[pivots[0].motion]):
                    # A small shift at the heel can change which finger
                    # contacts the corner. Check other nearby approaches
                    # from the same measurement if the closest one fails.
                    backups = tuple(step.motion for step in pivots[1:])
                    backups += PIVOT_ALTERNATIVES.get(pivots[0].motion, ())
                    return self._steer(trial, targets, phase, error, alternatives=backups)
        super()._transfer(trial, targets, phase, alternatives)

    def _steer(self, trial, targets, phase, error=None, *, alternatives=()):
        """Use the first path with support and progress on every placement."""
        model = self.forward
        # The pool preserves input order. Advance from the nominal world
        # only when all four other placements also clear the checks.
        starts = [snapshot(model, trial), *nearby_placements(model, trial)]
        with ThreadPoolExecutor(max_workers=len(starts)) as pool:
            for name in (None, *alternatives):
                candidate = targets if name is None else self.motions[name]

                def check(state, candidate=candidate):
                    return forecast_path(model, restore(model, state), self.board, candidate)

                paths = list(pool.map(check, starts))
                if len(paths) != len(starts):
                    self.failure = "missing placement forecast"
                    return
                failure = self._check_steering(paths, error, phase)
                if failure is None:
                    self.forecast = paths[0].final
                    # A fallback can leave different shear from the first
                    # proposal. Record only the motion actually issued.
                    self.last_seat = next(
                        (
                            key
                            for key in (
                                "square_along_index",
                                "draw_past_index",
                                "square_from_thumb",
                                "seat_from_edge",
                            )
                            if candidate is self.motions[key]
                        ),
                        None,
                    )
                    self.commands.extend(candidate)
                    self.phase = phase
                    return
        self.failure = failure

    def _check_steering(self, paths, error, phase):
        core = self.forward.scene.core
        move = self.requests[self.completed]
        for path in paths:
            if path is None:
                return "wrist movement failed the support or seating check"
            world = path.final
            if phase == "present_underside":
                # Between the two rolls the requested face must stay lateral.
                rotation = world.xmat[core].reshape(3, 3)
                if abs(rotation[2] @ NORMALS[FACES.index(move[0])]) > 0.2:
                    return "the first roll did not leave the requested face on the side"
            elif error is None:
                if not self._face_up(world):
                    return "uncertain catch on a neighboring placement"
            else:
                end = wrist_error(world.xmat[core].reshape(3, 3), move)
                if end is None or abs(end) >= abs(error) - 2.0:
                    return "pivot did not reliably advance the requested face"
        return None

    def _turnover_step(self, position, rotation, move):
        nearby = compact_step(position, rotation, move, returning=self.after_roll)
        return nearby or super()._turnover_step(position, rotation, move)

    def _turnover_grip(self, position, rotation):
        if OBLIQUE.distance(*(1000.0 * position[:2]), palm_yaw(rotation)) <= 6.0**2:
            if self.last_seat == "square_from_thumb":
                return Grasp(8.0, 120.0, -17.5, "_inner", True)
            return OBLIQUE
        return super()._turnover_grip(position, rotation)

    def _turnover_world(self, obs, angles):
        # A corner bearing on a finger can leave a small twist between pulls.
        # Retain the measured articulation. Only another supported pull can
        # proceed from here. Rolling, closing and sweeping still require seating.
        error = angles.max_layer_misalignment_rad
        if (
            angles.aligned
            or self.phase != "present_underside"
            or error is None
            or not 0.0 <= error < MAX_OTHER_ANGLE
        ):
            return super()._turnover_world(obs, angles)
        with ReleaseRegistration(self.forward, self.workers) as registration:
            fit = registration.on_palm(obs, angles, self.targets)
            self.last_fit = fit
            world = registration.world(obs, angles, self.targets, fit.position)
        core = self.forward.scene.core
        step = compact_step(
            fit.position,
            world.xmat[core].reshape(3, 3),
            self.requests[self.completed],
            returning=self.after_roll,
        )
        if step is None or step.brace or step.final_roll:
            self.failure = "no supported draw to seat the puzzle"
            return None
        return world
