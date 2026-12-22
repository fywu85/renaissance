"""Phase feedback for supported palm transfers, thumb–ring grips and pinky turns."""

from collections import deque

import numpy as np

from .cube import extract_cube_state
from .motions import (
    GRASPS,
    advance_angle,
    calibrated_targets,
    nearest_region,
    palm_pivot,
    return_motion,
    wrist_error,
    wrist_rolls,
)
from .observer import ShadowRegistration
from .physics import ForwardModel, restore, snapshot
from .scene import FACES, NORMALS, OPEN_TARGET, PITCH
from .sensors import SEATED_ANGLE, HandContacts, OracleReading
from .support import SupportedBoard, forecast_stroke, measured_support


class ShadowPolicy:
    """Follow a sequence of directed pinky turns, one 20 ms command per call.

    The scene provides immutable geometry and transmissions. All MjData instances
    used here are private reconstructions from encoders, pad and angle readings.
    """

    def __init__(self, scene, physics, requests, *, workers=3):
        if not np.isclose(physics.control_dt, 0.02):
            raise ValueError("Shadow calibrations use absolute 20 ms position commands")
        self.requests = tuple(requests)
        if any(move not in tuple(f + "'" for f in FACES) for move in self.requests):
            raise ValueError("expand the solution with pinky_quarters before execution")
        self.workers = workers
        self.forward = ForwardModel(scene, physics)
        self.hand = HandContacts(scene)
        self.motions = calibrated_targets()
        self.targets = OPEN_TARGET.copy()
        self.pinch_command = None
        self.after_roll = False
        self.grip = None
        self.last_pivot_error = None
        self.clockwise = False
        self.roll_adjusted = False
        self.reweighing = False
        self.previous_pull = None
        self.phase = "weigh_on_fingers"
        self.reach = self.failure = self.forecast = self.board = None
        self.completed = 0
        self.stroke = None
        self.commands = deque([self.targets] * 10)
        self.last_fit = None

    @property
    def done(self):
        return self.completed == len(self.requests)

    def _register(self, obs, angles):
        with ShadowRegistration(self.forward, self.workers) as registration:
            estimate = registration.on_palm(obs, angles, self.targets)
            if self.forecast is not None:
                # Similar fingertips can produce an ambiguous wrist moment.
                # Check a second set of contact patches around the predicted
                # catch when the two centers disagree by more than a cubie.
                prior = self.forecast.xpos[self.forward.scene.core]
                if np.linalg.norm(estimate.position - prior) > PITCH:
                    alternate = registration.on_palm(obs, angles, self.targets, position_prior=prior)
                    if alternate.residual < estimate.residual:
                        estimate = alternate
            self.last_fit = estimate
            return registration.world(obs, angles, self.targets, estimate.position)

    def _grip_path(self, name):
        if self.grip is not None and name + self.grip.suffix in self.motions:
            return self.motions[name + self.grip.suffix]
        return self.motions[name]

    def _sweep(self):
        sweep = self._grip_path("sweep").copy()
        if self.after_roll:
            # A repeat may unwind to a different pinch. Hold the final raw
            # servo targets so only the four little finger motors move.
            sweep[:, :16] = self.pinch_command[:16]
        return sweep

    @property
    def _roll_target(self):
        """The working face for the next whole-cube rotation."""
        return self.requests[self.completed]

    def _face_up(self, world):
        rotation = world.xmat[self.forward.scene.core].reshape(3, 3)
        requested = NORMALS[FACES.index(self._roll_target[0])]
        return rotation[2] @ requested >= 0.95

    def _stalled_pivot(self, world, error):
        """Stop if the last palm pivot failed to improve the measured bearing."""
        self.failure = "the palm pivot did not advance the requested face"

    def _pivot(self, error, position):
        """Choose a supported pivot for the measured bearing and estimated center."""
        return palm_pivot(error, position)

    def _landing(self, position, rotation):
        """Choose a pull from the current estimate in hand coordinates."""
        return return_motion(position, rotation)

    def _grasp(self, position, rotation):
        """Choose a calibrated pinch from the reweighed puzzle pose."""
        return nearest_region(GRASPS, position, rotation)

    def _preview(self, trial, targets, phase):
        """Check every native step on the estimated placement before issuing a path."""
        model = self.forward
        guard = SupportedBoard(model.scene, trial)
        valid = True

        def check(native):
            nonlocal valid
            valid = valid and guard.holds(native)

        for target in targets:
            model.advance(trial, model.action(target), contact_sample=check)
            if not valid or not guard.holds(trial):
                return "forecast lost support or disturbed a seated layer during " + phase
        if not extract_cube_state(model.scene, trial, self.board, SEATED_ANGLE).confirms(self.board):
            return "forecast did not finish seated after " + phase
        if phase == "reorient_cube" and not self._face_up(trial):
            return "forecast did not expose the requested face"
        return None

    def _transfer(self, trial, targets, phase, alternatives=()):
        """Test each alternative from the same estimated state until one passes."""
        initial = snapshot(self.forward, trial) if alternatives else None
        start_y = trial.xpos[self.forward.scene.core, 1]
        for name in (None, *alternatives):
            if name is not None:
                targets = self.motions[name]
                trial = restore(self.forward, initial)
            issue = self._preview(trial, targets, phase)
            # A small pull can leave the same edge caught between two fingers.
            if (
                issue is None
                and alternatives
                and phase == "guide_to_palm"
                and start_y - trial.xpos[self.forward.scene.core, 1] < 0.4 * PITCH
            ):
                issue = "forecast did not draw the cube far enough onto the fingers"
            if issue is None:
                self.forecast = trial
                if phase == "recover_pinch":
                    self.pinch_command = targets[-1]
                self.commands.extend(targets)
                self.phase = phase
                return
        self.failure = issue

    def _ready_to_pivot(self, world):
        """Check that the wrist has settled under a registered palm load."""
        if self.forward.scene.supports_cube(world):
            self.reweighing = False
            return True
        # The static moment fit can put the cube above the palm
        # while the hand is still decelerating. Continue the open
        # dwell from the supported prediction and measure again.
        if self.reweighing:
            self.failure = "the palm load could not be registered after settling"
        else:
            self.reweighing = True
            self._transfer(self.forecast, np.tile(OPEN_TARGET, (24, 1)), self.phase)
        return False

    def _plan(self, obs, angles):
        if self.stroke is not None:
            waiting = angles.seated_seconds is None or angles.seated_seconds < 1.0
            if waiting or not angles.aligned or angles.facelets != self.stroke.target:
                self.failure = "the expected board did not remain seated for one second"
                return
            self.board = self.stroke.target
            self.completed += 1
            self.stroke = None
            if self.done:
                self.phase = "hold"
                return
            if self.requests[self.completed] != self.requests[self.completed - 1]:
                self.last_pivot_error = None
                self.clockwise = False
                self.roll_adjusted = False
                self.previous_pull = None
                self._transfer(self.forecast, self._grip_path("release"), "release_for_rotation")
                return
            # Unwind the shear left in the supporting jaws before a repeat.
            same = (
                self.completed >= 2
                and self.requests[self.completed - 2] == self.requests[self.completed]
            )
            carry = self._grip_path("third" if same else "repeat")
            self._transfer(self.forecast, carry, "recover_pinch")
            return
        if not angles.aligned or angles.facelets != self.board:
            self.failure = "the observed board changed during preparation"
            return
        move = self.requests[self.completed]
        if self.phase == "weigh_on_fingers":
            world = self._register(obs, angles)
            if not self._face_up(world):
                self.failure = "the requested face needs a change of grip"
                return
            motion = np.vstack((self.motions["wrist"], self.motions["align"]))
            self._transfer(world, motion, "rotate_in_hand")
        elif self.phase == "release_for_rotation":
            world = self._register(obs, angles)
            if not self._ready_to_pivot(world):
                return
            rotation = world.xmat[self.forward.scene.core].reshape(3, 3)
            error = wrist_error(rotation, self._roll_target)
            if error is None:
                self.failure = "the requested face is outside the wrist roll approach"
                return
            error = advance_angle(error)
            center = world.xpos[self.forward.scene.core]
            if 5.0 < error < 10.0 and center[0] < 0.004 and center[1] > 0.130:
                # A corner already over the knuckles tips up in a single
                # pivot. Give the fingers time to settle under the catch.
                motion = np.vstack((self.motions["pivot_close"], np.tile(OPEN_TARGET, (18, 1))))
                self._transfer(world, motion, "reorient_cube")
                return
            pivot = self._pivot(error, center)
            if pivot is not None:
                remaining = pivot.remaining(error)
                if self.last_pivot_error is not None and remaining >= self.last_pivot_error - 2.0:
                    self._stalled_pivot(world, error)
                    return
                self.last_pivot_error = remaining
                self.clockwise = pivot.clockwise
                options = ("pivot_wide",) if pivot.motion == "pivot_side" else ()
                self._transfer(
                    world, self.motions[pivot.motion][: pivot.steps], "release_for_rotation", options
                )
                return
            if self.last_pivot_error is not None and not self.roll_adjusted:
                # Move a low landing forward onto the knuckles. A landing
                # near the thumb instead needs to clear the index finger.
                advance = self.clockwise and center[1] < 0.110
                if advance or center[0] > 0.004:
                    self.roll_adjusted = True
                    name = "advance_for_roll" if advance else "align_for_roll"
                    self._transfer(world, self.motions[name], "release_for_rotation")
                    return
            roll, alternatives = wrist_rolls(
                center, adjusted=self.roll_adjusted, clockwise=self.clockwise
            )
            self._transfer(world, self.motions[roll], "reorient_cube", alternatives)
        elif self.phase in ("reorient_cube", "guide_to_palm", "short_pull", "settle_on_fingers"):
            world = self._register(obs, angles)
            rotation = world.xmat[self.forward.scene.core].reshape(3, 3)
            if not self._face_up(world):
                self.failure = "the rolled puzzle did not expose the requested layer"
                return
            # Reweigh the load between pulls. A small error at release can
            # otherwise shift the catch to a neighboring finger.
            landing = self._landing(world.xpos[self.forward.scene.core], rotation)
            if landing.motion == self.previous_pull:
                self.failure = "the return did not advance the puzzle toward the palm"
                return
            self.after_roll = True
            self.previous_pull = landing.motion
            self._transfer(world, self.motions[landing.motion], landing.phase, landing.alternatives)
        elif self.phase == "rotate_in_hand":
            # The wrist load is a useful absolute reference only after settling.
            world = self._register(obs, angles)
            if self.after_roll:
                core = self.forward.scene.core
                self.grip = self._grasp(world.xpos[core], world.xmat[core].reshape(3, 3))
            self._transfer(world, self._grip_path("brace"), "repinch_after_rotation")
        elif self.phase == "repinch_after_rotation":
            if self.grip and self.grip.refit and obs["tactile_in_contact"][[0, 3]].all():
                # The long return from the fingers can leave the position
                # estimate off by enough to aim the pinky at the wrong corner.
                with ShadowRegistration(self.forward, self.workers) as registration:
                    prior = self.forecast.xpos[self.forward.scene.core]
                    estimate = registration.in_grip(obs, angles, self.targets, prior)
                    self.last_fit = estimate
                    self.forecast = registration.world(obs, angles, self.targets, estimate.position)
            pair = measured_support(self.hand, obs, self.forecast, move)
            if pair is None:
                self.failure = "the tactile pads did not confirm an opposed grip"
                return
            self._transfer(self.forecast, self._grip_path("present"), "recover_pinch")
        elif self.phase == "recover_pinch":
            if measured_support(self.hand, obs, self.forecast, move) is None:
                self.failure = "tactile support lost before reaching for the layer"
                return
            sweep = self._sweep()
            self.stroke = forecast_stroke(self.forward, self.forecast, self.board, move, sweep)
            if self.stroke is None:
                self.failure = "no verified stroke from the measured grip"
                return
            self.forecast = self.stroke.final
            self.reach, self.phase = move, "pinky_sweep"
            self.commands.extend(sweep)

    def act(self, obs, angles: OracleReading):
        self.reach = None
        if self.board is None:
            self.board = angles.facelets
        if not (self.commands or self.done or self.failure):
            self._plan(obs, angles)
        target = self.commands.popleft() if self.commands and not self.done else self.targets
        action = self.forward.action(target)
        self.targets = self.forward.targets(action)
        return action
