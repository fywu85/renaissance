"""Run from the rubikcube directory with python -m unittest discover -s tests."""

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from shadow.__main__ import run, validate_actions
from shadow.audit import TurnAudit
from shadow.cube import SOLVED_STR, apply_moves, extract_cube_state, inverse_moves
from shadow.motions import PIVOTS, RETURNS, ROLLS, calibrated_targets
from shadow.planning import apply_logical_moves, pinky_quarters, pinky_two_phase_plan
from shadow.release import BOARD, SCRAMBLE
from shadow.scene import build_scene
from shadow.sensors import OracleAngleSensor, observe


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
        names.update(key for landing in RETURNS for key in landing.alternatives)
        self.assertFalse(names.difference(paths))
        for name, targets in paths.items():
            self.assertEqual(targets.shape[1:], (20,), name)
            self.assertTrue(len(targets) > 0 and np.isfinite(targets).all(), name)

    def test_logical_plan_on_articulated_cube(self):
        s = self.scene
        d = mujoco.MjData(s.model)
        moves = SCRAMBLE.split()
        self.assertEqual(apply_logical_moves(SOLVED_STR, moves), BOARD)
        apply_moves(s, d, moves)
        d.qpos[s.free_qpos + 3 : s.free_qpos + 7] = np.array([1.0, -2.0, 3.0, 4.0]) / np.sqrt(30.0)
        mujoco.mj_forward(s.model, d)
        self.assertTrue(extract_cube_state(s, d).confirms(BOARD))
        plan = pinky_two_phase_plan(BOARD)
        strokes = pinky_quarters(plan)
        self.assertEqual((len(plan), len(strokes)), (19, 39))
        self.assertEqual(set(strokes), {f + "'" for f in "URFDLB"})
        apply_moves(s, d, strokes)
        self.assertTrue(extract_cube_state(s, d).confirms(SOLVED_STR))
        apply_moves(s, d, inverse_moves(strokes))
        self.assertTrue(extract_cube_state(s, d).confirms(BOARD))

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
        for indexes in ([1, 1], [1, 0], [-1, 1], [0, 3], [0]):
            with self.assertRaises(ValueError):
                validate_actions(a, np.array(indexes), 2)
        for value in (np.nan, np.inf, 1.01):
            a[0, 0] = value
            with self.assertRaises(ValueError):
                validate_actions(a, np.array([0, 2]), 2)

    def test_first_stroke_and_fresh_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "smoke"
            live = run(output, verify=False, strokes=1)
            self.assertFalse(live["solved"])
            self.assertEqual(live["release_attempt"], 1)
            self.assertEqual((live["commands"], live["checkpoints"]), (316, 9))
            self.assertEqual(live["turns"][0]["move"], "U'")
            self.assertGreater(live["turns"][0]["pinky_arc_deg"], 38.0)
            replay = run(output, verify=True, strokes=1)
            for name in ("commands_sha256", "turns", "facelets", "native_samples", "opposed_samples"):
                self.assertEqual(live[name], replay[name], name)
            # A partial recording must never count as a solve.
            with self.assertRaises(ValueError):
                run(output, verify=True, strokes=None)
            path = output / "motors.npz"
            with np.load(path, allow_pickle=False) as record:
                changed = dict(record)
            changed["actions"][0, 0] += 0.0001
            np.savez_compressed(path, **changed)
            with self.assertRaisesRegex(RuntimeError, "state mismatch"):
                run(output, verify=True, strokes=1)
