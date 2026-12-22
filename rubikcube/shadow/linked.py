"""Preserve a loaded grip across successive turns of the same layer."""

from typing import ClassVar

import numpy as np

from .forecast import forecast_path
from .motions import Grasp, Landing, Pivot, palm_yaw, wrist_error
from .observer import ShadowRegistration
from .scene import FACES, NORMALS
from .support import PinchMotion, forecast_stroke, measured_support, physical_support
from .transfers import CompactOpeningPolicy
from .turnover import Transfer

LIGHT_LOAD_N = 0.14


def shift_grip(start, finish, dt):
    """Ease the supporting fingers to the next loaded posture in 200 ms."""
    n = max(1, round(0.2 / dt))
    t = np.arange(1, n + 1)[:, None] / n
    targets = start + (finish - start) * (t * t * (3.0 - 2.0 * t))
    targets[:, -4:] = start[-4:]
    return targets


class LinkedOpeningPolicy(CompactOpeningPolicy):
    """Link repeated strokes and start opposite-face rolls at the first verified hold."""

    # Less jaw travel leaves a different edge bearing at release. Keep the
    # thumb clear at the heel, then lift from the inside of the index.
    pivots = (
        *CompactOpeningPolicy.pivots,
        Pivot(6.0, 116.5, 38.0, "pivot_clear_heel"),
        Pivot(11.0, 116.0, 21.0, "pivot_align_outer"),
        Pivot(10.0, 121.0, 15.0, "pivot_near_reach"),
        Pivot(9.0, 122.0, 9.0, "pivot_wide"),
    )
    lifts = (
        *CompactOpeningPolicy.lifts,
        Transfer(4.0, 122.0, 0.0, "lift_inside", final_roll=True),
        Transfer(-1.0, 124.5, 4.0, "lift_low_edge", final_roll=True),
    )
    long_pivots = (
        Pivot(10.0, 123.0, 174.5, "swing_across"),
        Pivot(7.0, 122.0, 131.5, "swing_to_heel"),
        Pivot(13.0, 114.0, 95.0, "swing_from_heel"),
        Pivot(8.5, 113.0, 80.0, "swing_across", steps=62),
        Pivot(3.5, 119.5, 55.0, "swing_to_center"),
        Pivot(0.0, 123.0, 22.0, "pivot_fingers"),
    )
    long_lift = Transfer(5.0, 122.5, -2.0, "roll_after_swing", final_roll=True)
    long_returns = (
        Landing(22.5, 184.5, -5.0, "draw_from_rim", "guide_to_palm"),
        Landing(20.0, 164.5, -20.5, "draw_across_index", "short_pull"),
        Landing(10.0, 147.5, -34.0, "draw_into_grip", "rotate_in_hand"),
    )
    side_pivots = (
        Pivot(9.0, 123.5, 85.0, "swing_across"),
        Pivot(6.5, 122.0, 40.5, "turn_at_heel"),
        Pivot(8.5, 123.5, 9.5, "clear_for_lift"),
    )
    side_lift = Transfer(5.0, 118.0, -3.0, "lift_at_wrist", final_roll=True)
    side_draw = Landing(11.5, 147.5, -31.0, "draw_from_side", "rotate_in_hand")
    side_returns = (
        Landing(22.0, 179.5, -3.5, "draw_second_angled", "guide_to_palm"),
        Landing(22.0, 165.5, -16.0, "draw_across_index", "short_pull"),
    )
    # A repeat can leave the working edge loaded closer to the thumb.
    # Check the measured corner before committing to a second large swing.
    heel_pivots = (
        Pivot(8.0, 123.5, 85.0, "swing_across", steps=62),
        Pivot(6.8, 120.6, 40.4, "swing_over_heel"),
    )
    heel_lift = Transfer(11.0, 120.8, 3.3, "lift_over_thumb", final_roll=True)
    heel_returns = (
        Landing(24.5, 182.0, -2.6, "draw_in_deep", "guide_to_palm"),
        Landing(23.2, 162.8, -13.7, "draw_across_index", "short_pull"),
        Landing(16.4, 148.9, -23.6, "draw_under_index", "rotate_in_hand"),
    )
    # Just past the wrist bearing, pivot back toward the thumb once.
    # The lift starts lower on the palm than the ordinary clockwise roll.
    clockwise_pivot = Pivot(10.0, 123.0, 348.5, "tip_back", clockwise=True)
    clockwise_lift = Transfer(4.7, 118.7, -5.4, "lift_forward", final_roll=True)
    clockwise_returns = (
        Landing(26.5, 179.0, -9.8, "draw_angled_long", "guide_to_palm"),
        Landing(22.4, 169.6, -16.0, "draw_inward", "short_pull"),
        Landing(12.4, 150.6, -25.0, "draw_from_side", "rotate_in_hand"),
    )
    knuckle_lift = Transfer(6.2, 127.3, -2.7, "catch_at_knuckles", final_roll=True)
    knuckle_returns = (
        Landing(20.7, 169.1, -1.8, "draw_from_rim", "guide_to_palm"),
        Landing(20.2, 160.5, -12.4, "gather_from_edge", "short_pull"),
        Landing(19.2, 142.2, -14.0, "seat_past_index", "rotate_in_hand"),
    )
    # A turnover can land on the index side with the next face still
    # pointing sideways. Pull that edge to the wrist for the second roll.
    across_fingers = (
        Transfer(16.2, 186.8, -39.3, "draw_in"),
        Transfer(11.0, 162.6, -19.2, "draw_inward"),
        Transfer(6.0, 154.6, -11.4, "draw_for_lift"),
        Transfer(2.7, 119.2, -6.3, "lift_after_draw", final_roll=True),
    )
    turnover_returns = (
        Landing(25.9, 182.0, -8.5, "draw_in_deep", "guide_to_palm"),
        Landing(22.6, 162.5, -15.5, "draw_across_index", "short_pull"),
        Landing(16.0, 148.5, -24.8, "draw_from_knuckles", "rotate_in_hand"),
    )
    # After a loaded double turn the far side can rest closer to the
    # centerline. A wide pivot then needs extra time for the wrist to settle.
    inside_pivots = (
        Pivot(8.4, 123.6, 171.5, "pivot_wide_far"),
        Pivot(5.1, 119.7, 131.7, "swing_inward"),
        Pivot(11.8, 126.9, 96.9, "swing_to_index"),
        Pivot(7.8, 127.4, 41.6, "swing_under_index"),
        Pivot(11.0, 127.1, 17.0, "swing_for_lift"),
    )
    inside_lift = Transfer(8.7, 123.5, 2.4, "lift_along_thumb", final_roll=True)
    inside_returns = (
        Landing(15.0, 187.7, 2.8, "draw_distal", "guide_to_palm"),
        Landing(18.0, 166.1, -9.3, "gather_from_outside", "short_pull"),
        Landing(19.8, 150.0, -2.2, "square_from_index", "rotate_in_hand"),
    )
    # On the edge between fingers, the same pose can follow a pull along
    # the seam or across it. Retain that direction until the next weighing.
    after_crossing: ClassVar[dict[str, Landing]] = {
        "draw_outside": Landing(23.0, 162.5, -11.5, "draw_across_index", "short_pull"),
        "draw_across_index": Landing(13.0, 147.0, -26.0, "return_below_knuckles", "settle_on_fingers"),
        "return_below_knuckles": Landing(11.5, 124.5, -28.0, "square_after_roll", "rotate_in_hand"),
    }
    returns = (
        *CompactOpeningPolicy.returns,
        Landing(25.0, 172.0, -11.0, "draw_from_rim", "guide_to_palm"),
        Landing(15.0, 150.0, -26.0, "slide_to_knuckles", "settle_on_fingers"),
        Landing(6.5, 127.0, -25.0, "slide_from_knuckles", "rotate_in_hand"),
        Landing(21.0, 169.0, -10.0, "draw_along_edge", "short_pull"),
        Landing(8.0, 124.0, -26.5, "return_far", "rotate_in_hand"),
        # From the outer fingertips draw diagonally across the seam.
        # A straight pull here can leave the cube on the same finger.
        Landing(21.0, 185.0, -7.5, "center_angled", "guide_to_palm"),
        Landing(18.0, 165.5, -15.0, "draw_between", "short_pull"),
        Landing(15.5, 154.5, -15.0, "slide_to_knuckles", "settle_on_fingers"),
        Landing(23.5, 172.0, -9.5, "draw_outside", "guide_to_palm"),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checked_handoff = False

    def _set_approach(self, pivots=(), lifts=(), returns=()):
        self.pivots = type(self).pivots + pivots
        self.lifts = type(self).lifts + lifts
        self.returns = type(self).returns + returns

    def _pivot(self, error, position):
        # Similar bearings can occur halfway through a larger rotation.
        # Choose at release, then use measured positions for individual steps.
        if self.last_pivot_error is None:
            x, y = position[:2] * 1000.0

            def distance(first):
                return np.linalg.norm([x - first.x, y - first.y, 0.5 * (error - first.degrees)])

            i = self.completed
            repeated = i >= 2 and self.requests[i - 2] == self.requests[i - 1]
            if (
                repeated
                and self.grip
                and self.grip.suffix == "_reduced"
                and distance(self.inside_pivots[0]) <= 2.0
            ):
                self._set_approach(self.inside_pivots, (self.inside_lift,), self.inside_returns)
            elif abs(error - 180.0) <= 15.0:
                self._set_approach(self.long_pivots, (self.long_lift,), self.long_returns)
            elif (
                self.grip
                and self.grip.suffix == "_crossed"
                and self.knuckle_lift.distance(position, error) <= 3.0
            ):
                self._set_approach(lifts=(self.knuckle_lift,), returns=self.knuckle_returns)
                return None
            elif distance(self.clockwise_pivot) <= 4.0:
                self._set_approach(
                    (self.clockwise_pivot,), (self.clockwise_lift,), self.clockwise_returns
                )
            elif (
                repeated
                and self.grip
                and self.grip.suffix == "_reduced"
                and distance(self.heel_pivots[0]) <= 1.5
            ):
                self._set_approach(self.heel_pivots, (self.heel_lift,), self.heel_returns)
            elif not repeated and distance(self.side_pivots[0]) <= 3.5:
                # This shorter approach is calibrated for a single turn.
                # Repeats shift the load even at similar palm locations.
                self._set_approach(self.side_pivots, (self.side_lift,), self.side_returns)
            else:
                self._set_approach()
        if self.last_pivot_error is not None and self.clockwise_lift in self.lifts:
            signed = error - 360.0 if error > 180.0 else error
            if self.clockwise_lift.distance(position, signed) <= 3.0:
                return None
        choice = super()._pivot(error, position)
        if choice == self.heel_pivots[1]:
            # Wrist torque alone can admit two contact fits several mm apart.
            # Fall back to the ordinary approaches if the short dwell left
            # the measured position inconsistent with the predicted landing.
            consistent = (
                self.forecast is not None
                and self.last_fit is not None
                and self.last_fit.residual < 8.0
                and np.linalg.norm(self.forecast.xpos[self.forward.scene.core] - position) < 0.0008
            )
            if not consistent:
                self._set_approach()
                return super()._pivot(error, position)
        return choice

    def _turnover_step(self, position, rotation, move):
        if self.after_roll and self.phase == "present_underside":
            error = wrist_error(rotation, move)
            if error is not None:
                for step in self.across_fingers:
                    if step.distance(position, error) <= 3.0:
                        if step.final_roll:
                            self._set_approach(returns=self.turnover_returns)
                        return step
        return super()._turnover_step(position, rotation, move)

    def _landing(self, position, rotation):
        for steps in (
            self.clockwise_returns,
            self.knuckle_returns,
            self.turnover_returns,
            self.inside_returns,
        ):
            if steps[0] in self.returns:
                for step in steps:
                    if step.distance(*(1000.0 * position[:2]), palm_yaw(rotation)) <= 3.0**2:
                        return step
        # A steep diagonal across the index can go directly into the grip.
        # A flatter crossing still needs a separate pull below the knuckles.
        if (
            self.previous_pull == "draw_across_index"
            and self.side_lift in self.lifts
            and self.side_draw.distance(*(1000.0 * position[:2]), palm_yaw(rotation)) <= 2.5**2
        ):
            return self.side_draw
        step = self.after_crossing.get(self.previous_pull)
        if step and step.distance(*(1000.0 * position[:2]), palm_yaw(rotation)) <= 2.5**2:
            return step
        return super()._landing(position, rotation)

    def _steer(self, trial, targets, phase, error=None, *, alternatives=()):
        # On the way to the opposite face, catch the first roll with the
        # requested face still sideways, then guide its edge to the wrist.
        if phase == "present_underside" and self.after_roll:
            for original, preferred in (
                ("tip_over_index", "lift_outer_corner"),
                ("draw_along_edge", "draw_across_index"),
                ("aim_for_roll", "scoop_on_index"),
            ):
                if targets is self.motions[original]:
                    targets = self.motions[preferred]
                    alternatives = (original, *alternatives)
                    break
        return super()._steer(trial, targets, phase, error, alternatives=alternatives)

    def _transfer(self, trial, targets, phase, alternatives=()):
        if (
            self.phase == "present_underside"
            and self.after_roll
            and any(targets is self.motions[step.motion] for step in self.across_fingers)
        ):
            return self._steer(trial, targets, phase, alternatives=alternatives)
        if any(
            phase == step.phase and targets is self.motions[step.motion]
            for step in (*self.after_crossing.values(), self.side_draw)
        ):
            return self._steer(trial, targets, phase, alternatives=alternatives)
        if (
            phase == "reorient_cube"
            and self.phase == "present_underside"
            and self.after_roll
            and targets is self.motions["roll_past_index"]
        ):
            return self._steer(
                trial, self.motions["lift_across_index"], phase, alternatives=("roll_past_index",)
            )
        return super()._transfer(trial, targets, phase, alternatives)

    def _grasp(self, position, rotation):
        if self.previous_pull == "square_from_index":
            grip = Grasp(7.0, 119.8, -21.9, "_compact", True)
            if grip.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 3.0**2:
                return grip
        if self.previous_pull == "draw_from_knuckles":
            grip = Grasp(7.9, 119.8, -22.3, "_reduced", True)
            if grip.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 3.0**2:
                return grip
        if self.previous_pull == "seat_past_index":
            # A deeper return retains more jaw shear at first contact.
            # Leave the wrist short of full extension for a linked repeat.
            grip = Grasp(6.3, 119.9, -24.7, "_reduced", True)
            if grip.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 3.0**2:
                return grip
        if self.previous_pull == "draw_from_side" and self.clockwise_lift in self.lifts:
            grip = Grasp(7.8, 121.4, -25.2, "_crossed", True)
            if grip.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 3.0**2:
                return grip
        if self.previous_pull == "draw_under_index":
            grip = Grasp(8.0, 120.0, -22.0, "_inner", True)
            if grip.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 3.0**2:
                return grip
        if self.previous_pull in ("draw_into_grip", "draw_from_side"):
            # The long diagonal pull already presents the working edge.
            # A full wrist movement here over-rotates the loaded cube.
            grip = Grasp(7.5, 121.0, -26.0, "_reduced", True)
            if grip.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 3.0**2:
                return grip
        # A longer draw along the index can leave the corner farther from
        # the thumb. Use the firmer presentation only after weighing again.
        if self.previous_pull == "return_far":
            grip = Grasp(9.0, 121.0, -22.0, "_firm", True)
            if grip.distance(*(position[:2] * 1000.0), palm_yaw(rotation)) <= 3.0**2:
                return grip
        return super()._grasp(position, rotation)

    def _sweep(self):
        sweep = super()._sweep()
        i = self.completed
        if (
            self.previous_pull == "draw_under_index"
            and self.grip
            and self.grip.suffix == "_inner"
            and i
            and self.requests[i - 1] == self.requests[i]
        ):
            # On a repeat from the inside grip, curl LFJ3 as the pad crosses
            # the edge. Release before withdrawing. Keep the jaws untouched.
            pulse = np.interp(np.arange(len(sweep)), [18, 22, 25, 33], [0.0, 1.0, 1.0, 0.0])
            sweep[:, 18] = np.clip(sweep[:, 18] + 0.04 * pulse, *self.forward.limits[18])
        return sweep

    def _check_steering(self, paths, error, phase):
        issue = super()._check_steering(paths, error, phase)
        if issue is None and error is not None and any(path.min_load < LIGHT_LOAD_N for path in paths):
            # A quicker release changes which edge rests against the palm.
            # Reject light pivots even if only one displaced forecast unloads.
            return "insufficient support margin while pivoting after a repeat"
        return issue

    def _try_handoff(self, obs, angles):
        """Return true only when a new reach starts on the current command."""
        stroke = self.stroke
        i = self.completed
        if stroke is None or self.checked_handoff or i + 1 >= len(self.requests):
            return False
        move = self.requests[i]
        following_move = self.requests[i + 1]
        opposite = NORMALS[FACES.index(move[0])] @ NORMALS[FACES.index(following_move[0])] == -1
        release = move != following_move and (opposite or (self.grip and self.grip.suffix == "_crossed"))
        if move != following_move and not release:
            return False
        # The sensor counts continuous alignment. The forecast also counts
        # how long the motors have been stationary on the target board.
        remaining = len(self.commands) * self.forward.physics.control_dt
        if (
            not angles.aligned
            or angles.facelets != stroke.target
            or (angles.seated_seconds or 0.0) < 1.0
            or stroke.held_s - remaining < 1.0 - 1.0e-9
        ):
            return False
        self.checked_handoff = True
        if not obs["tactile_in_contact"][[0, 3]].all():
            return False
        with ShadowRegistration(self.forward, self.workers) as sensor:
            prior = stroke.final.xpos[self.forward.scene.core]
            fit = sensor.in_grip(obs, angles, self.targets, prior)
            world = sensor.world(obs, angles, self.targets, fit.position)
        if measured_support(self.hand, obs, world, move) is None:
            return False
        if release:
            # The first roll can start with a fresh measurement of the grip.
            # Drop only the surplus stationary commands. The normal release
            # still checks support from this measured world before moving.
            self.forecast = world
            self.commands.clear()
            return False

        # Hold the wrist and all motors except the last four (little finger).
        # Keep the original queue and its forecast intact on rejection.
        sweep = self._sweep()
        sweep[:, :-4] = self.targets[:-4]
        following = forecast_stroke(self.forward, world, stroke.target, move, sweep)
        if following is None:
            # The last stroke may have changed the load at the jaws. Check
            # a direct shift between loaded postures, omitting the excursion
            # to the intermediate posture in the usual recovery.
            third = i > 0 and self.requests[i - 1] == move
            finish = self._grip_path("third" if third else "repeat")[-1]
            shift = shift_grip(self.targets, finish, self.forward.physics.control_dt)
            # A cube resting on the palm can pass an ordinary transfer
            # forecast even if a jaw unloads partway through the shift.
            scene = self.forward.scene
            moving = PinchMotion(scene, world, move).moving
            path = forecast_path(
                self.forward,
                world,
                stroke.target,
                shift,
                support_check=lambda data: physical_support(scene, data, move, moving) is not None,
            )
            if path is None:
                return False
            sweep[:, :-4] = shift[-1, :-4]
            if forecast_stroke(self.forward, path.final, stroke.target, move, sweep) is None:
                return False
            self.commands.clear()
            self.commands.extend(shift)
            self.board = stroke.target
            self.completed += 1
            self.stroke = None
            self.pinch_command = shift[-1]
            self.forecast = path.final
            # Recheck the measured pads at the end of the shift before
            # authorizing the reach, just as for a conventional recovery.
            self.phase = "recover_pinch"
            return False
        self.commands.clear()
        self.commands.extend(sweep)
        self.board = stroke.target
        self.completed += 1
        self.stroke = following
        self.forecast = following.final
        return True

    def act(self, obs, angles):
        linked = self._try_handoff(obs, angles)
        action = super().act(obs, angles)
        if linked:
            # There is no phase change. The independent audit still needs a
            # new reach marker on the first command of the next stroke.
            self.reach = self.requests[self.completed]
        if self.reach:
            self.checked_handoff = False
            # A following turnover can bypass _pivot entirely.
            self._set_approach()
        return action
