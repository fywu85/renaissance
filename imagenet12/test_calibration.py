"""Small analytical checks of gallery statistics and train-to-query separation."""

import unittest
from itertools import combinations

import numpy as np

from calibration import design, precision
from fit import backgrounds, objective
from gallery import neighbors, profile


class TestCalibration(unittest.TestCase):
    def test_order_statistics_by_enumeration(self):
        x = np.arange(34, dtype=float) ** 2
        mean = np.mean(
            [np.sort(x[list(group)])[::-1] for group in combinations(range(34), 32)], axis=0
        )
        k = np.arange(1, 32)
        splits = (mean.cumsum()[:-1] - k * mean.mean()) / (x.std() * np.sqrt(k * (32 - k) / 32))
        row = profile(x, [np.arange(len(x))])[0]
        np.testing.assert_allclose(row, np.r_[32 * x.mean(), splits], atol=1.0e-12)

    def test_neighbors_tie(self):
        labels = np.array([0, 0, 1, 1])
        a = neighbors(np.ones(4), labels, np.array([2, 2]), 2)
        np.testing.assert_allclose(a, [[1.0, 2.0, 0.0, 0.0, 0.0]] * 2, atol=1.0e-14)

    def test_rank_deficiency(self):
        rng = np.random.default_rng(7)
        z = rng.normal(size=(31, 6))
        z[:, 5] = z[:, 0] + z[:, 1]
        np.testing.assert_allclose(precision(z), z @ np.linalg.pinv(z.T @ z / len(z)), atol=1.0e-11)
        np.testing.assert_array_equal(precision(z * 0), z * 0)

    def test_all_classes_receive_scores(self):
        rng = np.random.default_rng(72)
        m = rng.normal(size=(1000, 10))
        m[:, :4] = 0.0
        m[:12, 0] = 1.0
        x = design(m, np.zeros((1000, 1000)), np.zeros((1000, 6)), np.ones((1000, 6)))
        self.assertEqual(x.shape, (1000, 29))
        np.testing.assert_array_equal(x[12:, :5], 0.0)
        np.testing.assert_allclose(x[12:, 5], m[12:, 5])
        np.testing.assert_allclose(x[:, -6:], 0.0)

    def test_background_excludes_true_class_and_self(self):
        x = np.random.default_rng(77).normal(size=(20, 4, 6))
        y = np.arange(20) % 4
        mean, sd, b, s = backgrounds(x, y)
        for j in range(4):
            v = x[y != j, j]
            np.testing.assert_allclose([mean[j], sd[j]], [v.mean(0), v.std(0)])
            for i in range(20):
                t = x[(y != j) & (np.arange(len(y)) != i), j]
                np.testing.assert_allclose([b[i, j], s[i, j]], [t.mean(0), t.std(0)])

    def test_multinomial_derivatives(self):
        r = np.random.default_rng(43)
        x, y = r.normal(size=(17, 7, 4)), r.integers(7, size=17)
        b = r.normal(size=4)
        _, g, h = objective(x, y, b)
        eps = 1.0e-5
        for i, d in enumerate(eps * np.eye(4)):
            fp, gp, _ = objective(x, y, b + d)
            fm, gm, _ = objective(x, y, b - d)
            self.assertAlmostEqual(g[i], (fp - fm) / (2 * eps), places=7)
            np.testing.assert_allclose(h[:, i], (gp - gm) / (2 * eps), atol=1.0e-8)


if __name__ == "__main__":
    unittest.main()
