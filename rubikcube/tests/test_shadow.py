"""Run from the rubikcube directory with python -m unittest discover -s tests."""

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from shadow.__main__ import run, validate_actions
from shadow.audit import TurnAudit
from shadow.cube import SOLVED_STR, apply_moves, extract_cube_state, inverse_moves
from shadow.linked import LinkedOpeningPolicy
from shadow.motions import PIVOTS, RETURNS, ROLLS, calibrated_targets
from shadow.planning import (
    apply_logical_moves,
    pinky_quarters,
    pinky_two_phase_plan,
    prefer_forward_pivots,
    solve_facelets,
)
from shadow.release import BOARD
from shadow.scene import build_scene
from shadow.sensors import OracleAngleSensor, observe
from shadow.support import PinchMotion


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = build_scene()

    def test_scene_and_calibrations(self):
        s = self.scene
        self.assertEqual((s.model.nu, s.model.ntendon, len(s.hand_qpos)), (20, 4, 24))
        self.assertEqual((len(s.centers), len(s.bodies), s.model.npair), (6, 26, 325))
        self.assertAlmostEqual(s.model.body_subtreemass[s.core], 0.0685)
        paths = calibrated_targets()
        names = {entry.motion for entry in (*PIVOTS, *RETURNS)}
        names.update(ROLLS)
        policy = LinkedOpeningPolicy
        for group in (
            policy.pivots,
            policy.lifts,
            policy.returns,
            policy.across_fingers,
            policy.turnover_returns,
            policy.after_crossing.values(),
        ):
            names.update(step.motion for step in group)
        names.update({"roll_after_clockwise", "wrist", "align", "advance_for_roll", "align_for_roll"})
        names.update({"brace", "present", "sweep", "release", "repeat", "third"})
        names.update(key for landing in RETURNS for key in landing.alternatives)
        self.assertFalse(names.difference(paths))
        for name, targets in paths.items():
            self.assertEqual(targets.shape[1:], (20,), name)
            self.assertTrue(len(targets) > 0 and np.isfinite(targets).all(), name)

    def test_logical_plan_on_articulated_cube(self):
        s = self.scene
        d = mujoco.MjData(s.model)
        moves = inverse_moves(solve_facelets(BOARD))
        self.assertEqual(apply_logical_moves(SOLVED_STR, moves), BOARD)
        apply_moves(s, d, moves)
        d.qpos[s.free_qpos + 3 : s.free_qpos + 7] = np.array([1.0, -2.0, 3.0, 4.0]) / np.sqrt(30.0)
        mujoco.mj_forward(s.model, d)
        self.assertTrue(extract_cube_state(s, d).confirms(BOARD))
        plan = prefer_forward_pivots(pinky_two_phase_plan(BOARD))
        strokes = pinky_quarters(plan)
        self.assertEqual(" ".join(plan), "L D B L R' F' U2 R2 D' L2 R2 U'")
        self.assertEqual(len(strokes), 24)
        self.assertEqual(set(strokes), {f + "'" for f in "URFDLB"})
        apply_moves(s, d, strokes)
        self.assertTrue(extract_cube_state(s, d).confirms(SOLVED_STR))
        apply_moves(s, d, inverse_moves(strokes))
        self.assertTrue(extract_cube_state(s, d).confirms(BOARD))

    def test_contact_timing_counts_only_new_forward_travel(self):
        data = mujoco.MjData(self.scene.model)
        mujoco.mj_forward(self.scene.model, data)
        motion = PinchMotion(self.scene, data, "U'")
        for angle, contact in [(4, True), (7, False), (9, False), (6, True), (10, True)]:
            data.qpos[motion.hinge] = motion.initial_angle + np.deg2rad(angle)
            motion.record_progress(data, contact)
        self.assertAlmostEqual(motion.metrics()["pinky_arc_deg"], 8.0)
        self.assertAlmostEqual(motion.metrics()["pinky_same_step_deg"], 5.0)

    def test_sensor_boundary_and_airborne_rejection(self):
        s = self.scene
        d = mujoco.MjData(s.model)
        d.qpos[s.free_qpos + 2] = 0.6
        mujoco.mj_forward(s.model, d)
        obs = observe(s, d)
        self.assertEqual(
            set(obs),
            {
                "joint_pos",
                "joint_vel",
                "actuator_force",
                "tactile_force",
                "tactile_contact_pos",
                "tactile_in_contact",
            },
        )
        self.assertFalse(obs["tactile_in_contact"].any())
        sensor = OracleAngleSensor(s)
        self.assertEqual(len(sensor.addresses), 90)
        self.assertFalse(set(range(s.free_qpos, s.free_qpos + 3)).intersection(sensor.addresses))
        audit = TurnAudit(s, d, SOLVED_STR, ("U'",))
        with self.assertRaisesRegex(RuntimeError, "support"):
            audit.sample(d, False)


class ReproductionTests(unittest.TestCase):
    def test_recording_validation(self):
        a = np.zeros((3, 20), dtype=np.float32)
        with self.assertRaises(ValueError):
            validate_actions(a, np.empty(0, dtype=np.int64), 0)
        for indexes in ([1, 1], [1, 0], [-1, 1], [0, 3], [0]):
            with self.assertRaises(ValueError):
                validate_actions(a, np.array(indexes), 2)
        for value in (np.nan, np.inf, 1.01):
            a[0, 0] = value
            with self.assertRaises(ValueError):
                validate_actions(a, np.array([0, 2]), 2)

    def test_linked_strokes_and_fresh_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "smoke"
            live = run(output, verify=False, strokes=3)
            self.assertFalse(live["solved"])
            self.assertNotIn("matches_demo", live)
            self.assertEqual(live["initial_facelets"], BOARD)
            self.assertEqual((live["commands"], live["checkpoints"]), (1031, 27))
            self.assertEqual(
                live["commands_sha256"],
                "b79bead77f378cd2b3cc9cb0bf1fbfed037feaf0c5b010a50ba9e9a5650f46c2",
            )
            # The first repeat starts immediately. The second uses a 200 ms
            # loaded grip shift. Both must follow a full fixed-command hold.
            self.assertEqual([t["start"] for t in live["turns"]], [718, 819, 930])
            self.assertEqual([t["end"] for t in live["turns"]], [819, 920, 1031])
            for turn in live["turns"]:
                self.assertEqual(turn["move"], "L'")
                self.assertGreaterEqual(turn["held_s"], 1.0)
                self.assertGreaterEqual(turn["pinky_arc_deg"], 30.0)
            self.assertAlmostEqual(live["turns"][0]["pinky_same_step_deg"], 28.14, places=2)
            replay = run(output, verify=True, strokes=3)
            for phase in ("stroke", "transfer"):
                self.assertGreater(live["max_hand_cube_overlap_mm"][phase], 0)
            for name in (
                "commands_sha256",
                "turns",
                "facelets",
                "native_samples",
                "opposed_samples",
                "max_hand_cube_overlap_mm",
            ):
                self.assertEqual(live[name], replay[name], name)
            report = output / "verify.json"
            verified = report.read_bytes()
            with self.assertRaisesRegex(ValueError, "strokes"):
                run(output, verify=True, strokes=99)
            self.assertEqual(report.read_bytes(), verified)
            # A partial recording must never count as a solve.
            with self.assertRaises(ValueError):
                run(output, verify=True, strokes=None)
            self.assertFalse(report.exists())
            self.assertTrue((output / "solve.json").is_file())
            path = output / "motors.npz"
            with np.load(path, allow_pickle=False) as record:
                changed = dict(record)
            # Single-column arrays would otherwise compare like scalar strings.
            np.savez_compressed(path, **dict(changed, checkpoints=changed["checkpoints"][:, None]))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                run(output, verify=True, strokes=3)
            changed["actions"][0, 0] += 0.0001
            np.savez_compressed(path, **changed)
            with self.assertRaisesRegex(RuntimeError, "state mismatch"):
                run(output, verify=True, strokes=3)
