"""Present an initially covered face with two sensed rolls across the palm."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from .control import ShadowPolicy
from .motions import (
    GRASPS,
    RETURNS,
    Grasp,
    Landing,
    Pivot,
    advance_angle,
    nearest_region,
    palm_yaw,
    wrist_error,
)
from .physics import restore, snapshot
from .scene import FACES, NORMALS, OPEN_TARGET


def _ease(start, end, travel, dwell, dt):
    n = max(1, round(travel / dt))
    t = np.arange(1, n + 1, dtype=float) / n
    path = start + (end - start) * (t * t * (3 - 2 * t))[:, None]
    return np.vstack((path, np.tile(end, (round(dwell / dt), 1))))


@dataclass(frozen=True)
class Transfer:
    """A calibrated palm location (mm) and side bearing error (degrees)."""

    x: float
    y: float
    error: float
    motion: str
    rest: int = 0
    final_roll: bool = False
    brace: bool = False

    def distance(self, position, error):
        x, y = position[:2] * 1000.0
        return np.hypot(np.hypot(self.x - x, self.y - y), 0.5 * (self.error - error))


# Which side faces the wrist depends on orientation. The first roll can use
# any side. After that, steer the requested normal toward the wrist.
UNDERNEATH = (
    Transfer(5, 108, -39, "align", 20),
    Transfer(-6, 134, -12, "across_palm"),
    Transfer(4, 127, 1, "roll_to_side", 32),
    Transfer(4, 128.7, 0.7, "roll_from_knuckle_edge", 32),
)
SIDE = (
    Transfer(13, 179, -23, "return"),
    Transfer(16, 165, -24, "draw_shallow"),
    Transfer(15, 162, -26, "roll_after_pivot"),
    Transfer(2, 157, -2, "gather"),
    Transfer(3, 132, -3, "over_fingers", 32, final_roll=True),
    # With the near edge over the index finger the long draw rolls the
    # puzzle back onto the covered face. Pull at the outer corner instead.
    Transfer(20, 184, -35, "return_outer"),
    Transfer(24, 149, -43, "return_angled"),
    Transfer(24, 133, -31, "scoop_to_knuckles"),
    Transfer(6, 128, -16, "pivot_near_center"),
    Transfer(0, 123, -2, "roll_over_index", 32, final_roll=True),
    # A shallow catch can leave a second corner on the ring finger.
    # Slide clear of that pad before rolling down across the wrist.
    Transfer(23, 151, -39.5, "return_shallow"),
    Transfer(22, 140, -35, "return_extended"),
    Transfer(18, 126, -16, "scoop_across_palm"),
    Transfer(2.7, 120, 1.7, "roll_from_lower_edge", 32, final_roll=True),
)

# Once the face is uppermost, use the nearest horizontal edge for the
# approach to the jaws. The long catch needs a quiet interval to reweigh.
UPPER = (
    Transfer(26, 182, -10, "draw_in", 24),
    Transfer(24, 164, -15, "short_pull"),
    Transfer(25, 156, -15, "draw_shallow"),
    Transfer(26, 147, -14, "pull_from_knuckles"),
    Transfer(30, 132, -28, "thumb_center", brace=True),
)

# A shallow corner between the middle and ring fingers needs an extra
# purchase before drawing the cube all the way back toward the wrist.
PULLS = (
    Landing(25, 183, -9, "draw_in", "guide_to_palm"),
    Landing(22.6, 179.6, -8, "draw_far", "guide_to_palm", ("draw_distal", "draw_light")),
    Landing(18, 173, -15, "draw_inner", "guide_to_palm", ("draw_oblique", "draw_across")),
    Landing(18, 174, 1.5, "draw_angled", "guide_to_palm", ("draw_light",)),
    Landing(23, 174, -11, "short_pull_outside", "guide_to_palm"),
    Landing(28, 165, -19, "center_light", "short_pull"),
    Landing(22, 164, -4, "short_pull_wide", "short_pull"),
    Landing(
        24, 166, -8, "short_pull", "short_pull", ("short_pull_light", "short_pull_wide", "draw_angled")
    ),
    Landing(23, 164, -15.5, "short_pull_light", "short_pull"),
    Landing(21, 162, -11, "draw_between", "short_pull"),
    Landing(22, 154, -14, "return_between", "settle_on_fingers"),
    Landing(23, 156, -8, "return_centered", "settle_on_fingers"),
    Landing(25, 154, -14.5, "short_pull_wide", "short_pull"),
    Landing(21, 129, -17, "gather_from_edge", "settle_on_fingers"),
    Landing(4.7, 119, -19, "slide_to_thumb", "rotate_in_hand"),
    # At the outer corner, try the ordinary tuck. A wider draw keeps
    # support if the corner would slip past the pad during that tuck.
    Landing(26, 135, -13.5, "tuck", "settle_on_fingers", ("draw_to_knuckles",)),
    Landing(11, 135, -5.5, "return_extended", "settle_on_fingers"),
    Landing(5, 126, -17, "slide_from_knuckles", "rotate_in_hand"),
    # At the thumb side the same edge clears the finger bases with a
    # shorter slide. Square the cube there before closing the jaws.
    Landing(12.5, 126.6, -17, "square", "rotate_in_hand"),
    Landing(8.3, 126.7, -17, "slide_from_knuckles", "rotate_in_hand"),
    Landing(20.3, 128.2, -18.5, "center_from_oblique_edge", "rotate_in_hand"),
    Landing(21, 132, -18, "center_light", "rotate_in_hand"),
    Landing(22, 127, -24, "center_from_edge", "rotate_in_hand"),
    Landing(23.6, 126, -16, "center_from_corner", "rotate_in_hand"),
)

# When the upper corner crosses the thumb, a short pivot changes the
# bearing. The last pivot also advances the cube to the knuckles for a roll.
PIVOTS = (
    Pivot(5.3, 126.7, 178, "pivot_inside"),
    Pivot(11, 116.7, 107, "pivot_wide"),
    Pivot(2, 111, 58, "pivot_wide"),
    Pivot(0, 107.5, 43.5, "pivot_close"),
    Pivot(2, 107, 34.5, "pivot_tip"),
    Pivot(3, 115, 13.5, "pivot_low"),
    Pivot(0, 132, 182, "pivot_inside"),
    Pivot(9, 117, 138, "pivot_wide"),
    Pivot(3, 135, 94, "pivot_inside"),
    Pivot(8, 124.5, 55, "pivot_corner"),
    Pivot(10, 121.5, 52, "pivot_fingers"),
    Pivot(-4, 119, 17, "pivot_close"),
    Pivot(15, 120, 44, "pivot_corner"),
    Pivot(6, 120, 36, "pivot_close"),
    Pivot(13.6, 121.7, 11, "pivot_outside"),
    Pivot(13, 124, 8, "pivot_advance"),
    Pivot(-6, 104, 323, "pivot_clockwise_under_knuckles", clockwise=True),
    Pivot(-2, 116, 351, "pivot_clockwise_finish", clockwise=True),
    Pivot(3.6, 128, 271, "pivot_clockwise", clockwise=True),
    Pivot(-10.5, 103.5, 334, "pivot_clockwise_swing", clockwise=True),
    Pivot(-3, 105, 342, "pivot_clockwise_swing", clockwise=True),
    Pivot(0, 109.5, 348, "pivot_clockwise_rim", clockwise=True),
)

# The farther corner sits past the thumb in the ordinary pivot grip.
# Close obliquely, re-estimate between opposed pads, then advance the jaws.
PINCHES = (
    *GRASPS,
    Grasp(7.5, 122, -27, "_knuckles", True),
    Grasp(7, 121, -16, "_rim", True),
    Grasp(9.5, 122, -15, "_wide_rim", True),
    Grasp(5.4, 118.65, -24, "_oblique_return", True),
    Grasp(6.7, 120.3, -17.6, "_near_rim", True),
    Grasp(4.8, 118.2, -21, "_from_thumb", False),
)


def approach(position, rotation, move):
    """Find a nearby approach to a covered face, independently of the stickers."""
    up = rotation[2] @ NORMALS[FACES.index(move[0])]
    error = wrist_error(rotation, move)
    if up < -0.95:
        candidates = UNDERNEATH
        sides = (wrist_error(rotation, face) for face in FACES)
        error = min((v for v in sides if v is not None), key=abs)
    elif up > 0.95:
        candidates = UPPER
        error = palm_yaw(rotation)
    elif error is not None:
        candidates = SIDE
    else:
        return None
    nearest = min(candidates, key=lambda c: c.distance(position, error))
    return nearest if nearest.distance(position, error) <= 13.0 else None


class OpeningPolicy(ShadowPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visited = set()
        self.corrected_at = None

    def _pivot(self, error, position):
        usual = super()._pivot(error, position)
        if usual is None:
            return usual
        x, y = position[:2] * 1000.0
        return min(
            (usual, *PIVOTS),
            key=lambda p: (p.x - x) ** 2 + (p.y - y) ** 2 + (0.5 * (p.degrees - error)) ** 2,
        )

    def _stalled_pivot(self, world, error):
        """Allow one forecasted correction per face change in the last 15 degrees."""
        if error <= 15.0 and self.corrected_at != self.completed:
            start = snapshot(self.forward, world)
            phase = "release_for_rotation"
            move = self.requests[self.completed]
            for name in ("pivot_release", "pivot_tip", "pivot_to_wrist"):
                trial = restore(self.forward, start)
                targets = self.motions[name]
                if self._preview(trial, targets, phase) is not None:
                    continue
                rotation = trial.xmat[self.forward.scene.core].reshape(3, 3)
                remaining = wrist_error(rotation, move)
                if remaining is None or advance_angle(remaining) > min(5.0, error - 2.0):
                    continue
                self.corrected_at = self.completed
                self.last_pivot_error = error
                self.forecast = trial
                self.commands.extend(targets)
                self.phase = phase
                return
        super()._stalled_pivot(world, error)

    def _landing(self, position, rotation):
        return nearest_region((*RETURNS, *PULLS), position, rotation)

    def _grasp(self, position, rotation):
        return nearest_region(PINCHES, position, rotation)

    def _transfer(self, trial, targets, phase, alternatives=()):
        core = self.forward.scene.core
        x, y = trial.xpos[core, :2]
        if phase == "release_for_rotation" and np.shares_memory(targets, self.motions["pivot_inside"]):
            # A farther landing can clear the inside fingers entirely.
            # Check a wider arc from the same estimate before stopping.
            alternatives = (*alternatives, "pivot_wide")
        # Move a load close to the wrist out onto the fingers. A sideways
        # nudge here leaves its lower edge behind the bend of the knuckles.
        if targets is self.motions["align_for_roll"] and 0.116 < y < 0.123 and x < 0.008:
            targets = self.motions["advance_from_palm"]
            # With the lower edge already across the wrist, advancing the
            # grip can unload it. Try lifting directly from that edge only
            # if advancing fails the support check on the estimated hand.
            start = snapshot(self.forward, trial)
            if self._preview(trial, targets, phase) is None:
                self.forecast = trial
                self.commands.extend(targets)
                self.phase = phase
                return
            trial = restore(self.forward, start)
            targets = self.motions["roll_from_low_palm"]
            alternatives = ("roll_above_wrist",)
            phase = "reorient_cube"
        if phase == "reorient_cube" and "roll_across_palm" in alternatives:
            # A catch on the little finger side needs the extra reach.
            if self.last_pivot_error is None and y > 0.133 and x > 0.002:
                roll = "roll_over_fingers"
            elif self.roll_adjusted and 0.001 <= x < 0.004 and y > 0.130:
                roll = "roll_from_outer_edge"
            elif self.roll_adjusted and not self.clockwise and x > 0.008 and y < 0.120:
                roll = "roll_above_thumb"
            elif self.clockwise and 0 < x < 0.004 and 0.110 <= y < 0.116:
                roll = "roll_low_corner"
            elif self.clockwise and x < 0.002 and 0.12 <= y <= 0.13:
                roll = "roll_near_wrist"
            elif x < 0.001 and y > 0.130:
                roll = "roll_across_palm"
            else:
                roll = None
            if roll is not None:
                previous = next((k for k, path in self.motions.items() if path is targets), None)
                # A custom path may include an extra dwell. Keep that exact
                # proposal first when we cannot recover it by name.
                if previous is not None:
                    alternatives = (previous, *(name for name in alternatives if name != roll))
                    targets = self.motions[roll]
        if phase == "recover_pinch" and targets is self.motions["present_outside"]:
            # The same opposed grip can leave the bottom corner wedged
            # against the palm. If the first forecast fails, cup the corner
            # and keep the corresponding release of shear for repeats.
            cupped = self.motions["present_cupped"]
            super()._transfer(trial, targets, phase, (*alternatives, "present_cupped"))
            if not self.failure and np.array_equal(self.pinch_command, cupped[-1]):
                self.grip = replace(self.grip, suffix="_cupped")
            return
        super()._transfer(trial, targets, phase, alternatives)

    def _grip_path(self, name):
        if name == "third" and self.grip is not None and self.grip.suffix == "_turnover":
            # Relax jaw shear while keeping the little finger parked. A full
            # return to the original brace would tip the exposed face away.
            start = self.targets
            brace = self.motions["brace"][-1]
            relaxed = start.copy()
            relaxed[:16] += 0.43 * (brace[:16] - start[:16])
            dt = self.forward.physics.control_dt
            away = _ease(start, relaxed, 0.20, 0.12, dt)
            back = _ease(relaxed, start, 0.26, 0.24, dt)
            return np.clip(np.vstack((away, back)), *self.forward.limits.T)
        return super()._grip_path(name)

    def _turnover_step(self, position, rotation, move):
        return approach(position, rotation, move)

    def _turnover_grip(self, position, rotation):
        return Grasp(6.0, 120.0, -19.0, "_turnover", True)

    def _turnover_world(self, obs, angles):
        if not angles.aligned:
            self.failure = "puzzle changed during turnover"
            return None
        return self._register(obs, angles)

    def _plan(self, obs, angles):
        if self.phase == "release_for_rotation":
            # A request opposite the last face takes two rolls. The angle
            # oracle supplies orientation only. Weigh the cube after each
            # motion, just as for the first presentation from the palm.
            move = self.requests[self.completed]
            attitude = Rotation.from_quat(np.roll(angles.attitude, -1))
            if attitude.apply(NORMALS[FACES.index(move[0])])[2] >= -0.95:
                return super()._plan(obs, angles)
        elif self.phase not in (
            "weigh_on_fingers",
            "present_underside",
            "catch_underside",
            "brace_turnover",
        ):
            return super()._plan(obs, angles)
        if angles.facelets != self.board:
            self.failure = "puzzle changed during turnover"
            return
        world = self._turnover_world(obs, angles)
        if world is None:
            return
        core = self.forward.scene.core
        up = self._face_up(world)
        if self.phase == "brace_turnover":
            pos = world.xpos[core]
            self.grip = self._turnover_grip(pos, world.xmat[core].reshape(3, 3))
            if (
                not up
                or self.grip.distance(*(1000.0 * pos[:2]), palm_yaw(world.xmat[core].reshape(3, 3)))
                > 7.0**2
            ):
                self.failure = "puzzle outside the calibrated grasp after turnover"
                return
            self._transfer(world, self._grip_path("brace"), "repinch_after_rotation")
            return
        if up and self.phase == "weigh_on_fingers":
            self._transfer(
                world, np.vstack((self.motions["wrist"], self.motions["align"])), "rotate_in_hand"
            )
            return
        if self.phase == "catch_underside" and not up:
            self.failure = "the second roll missed the requested face"
            return
        step = self._turnover_step(
            world.xpos[core], world.xmat[core].reshape(3, 3), self.requests[self.completed]
        )
        if step is None or (self.completed, step) in self.visited:
            self.failure = "no further calibrated turnover from this placement"
            return
        self.visited.add((self.completed, step))
        targets = self.motions[step.motion]
        if step.rest:
            targets = np.vstack((targets, np.tile(OPEN_TARGET, (step.rest, 1))))
        if up:
            self.after_roll = True
        if step.final_roll:
            self._transfer(world, targets, "reorient_cube")
            if not self.completed and not self.failure:
                self.phase = "catch_underside"
        else:
            phase = "brace_turnover" if step.brace else "present_underside"
            self._transfer(world, targets, phase)

    def act(self, obs, angles):
        if self.board is None:
            # Ease from the hand's last commanded posture. No cube position,
            # calibration, reference image or integration state is available.
            self.targets = self.forward.targets(obs["prev_action"])
            duration = 1.0
            count = round(duration / self.forward.physics.control_dt)
            t = np.linspace(0.0, 1.0, count + 1)[1:, None]
            targets = self.targets + (OPEN_TARGET - self.targets) * t**2 * (3 - 2 * t)
            self.commands.extendleft(reversed(targets))
            self.commands.extend([OPEN_TARGET] * round(0.5 / self.forward.physics.control_dt))
        return super().act(obs, angles)
