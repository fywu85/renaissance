import json
from pathlib import Path
import unittest

import numpy as np

from ensemble import STAGES, efficient, fit_target
from verify import verify
from paired import derivatives, sums


class Exchanges(unittest.TestCase):
    def test_historical_decisions(self):
        ref = json.loads(Path(__file__).with_name("reference.json").read_bytes())
        for split in ("validation", "test"):
            files = ref["decisions"][split]
            self.assertEqual(set(files), {stage + ".de" for stage in STAGES})
            self.assertEqual(files["paths.de"], ref["inputs"][split]["draft.de"])
            self.assertEqual(files["restoration.de"], ref["inputs"][split]["prior.de"])
        with self.assertRaisesRegex(ValueError, "--final-eval"):
            verify("decisions", None, "test")
        with self.assertRaisesRegex(ValueError, "No recorded decisions"):
            verify("decisions", None, "fit")

    def test_frontier(self):
        # A better score on another sentence or another width is irrelevant.
        keep = efficient(
            np.array([0, 0, 0, 0, 1, 1]),
            np.array([-1, -1, -1, 1, -1, -2]),
            np.ones(6, bool),
            np.array([2, 2, 1, 4, 7, 0]),
            np.array([1, 1, 3, 8, 9, 1]),
        )
        np.testing.assert_array_equal(keep, [1, 0, 1, 1, 1, 1])

    def test_mass_and_gradient(self):
        a, b = np.array([1.0, -3.0, 7.0]), np.array([4.0, -8.0])
        combined = a[:, None] + b
        np.testing.assert_allclose(sums(a, b), [combined.clip(min=0).sum(), -combined.clip(max=0).sum()])
        i, j = np.array([0, 1, 1]), np.array([2, 3, 4])
        y, point = np.r_[a, b], np.arange(5) / 7
        g, h = derivatives(y, point, i, j)

        def objective(x):
            return np.sum(np.abs(y[i] + y[j]) * np.logaddexp(0.0, -np.sign(y[i] + y[j]) * (x[i] + x[j])))

        for grad, inc in zip(g, np.eye(5) * 1.0e-5, strict=True):
            self.assertAlmostEqual(grad, (objective(point + inc) - objective(point - inc)) / 2.0e-5)
        self.assertTrue(np.all(h >= 0))

    def test_gap_price(self):
        batch = dict(
            base=np.array([[4, 3, 2, 1]]),
            sizes=np.array([4]),
            labels=np.zeros((2, 4), int),
            delta=np.array([1, -1]),
            valid=np.ones(2, bool),
            owner=np.zeros(2, int),
        )
        z, _ = fit_target(batch, "restoration", "complete")
        self.assertLess(z[0], 0)
        self.assertEqual(z[0], -z[1])
