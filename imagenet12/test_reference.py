"""Numerical checks of metric learning, ridge maps and class geometry."""

import unittest

import numpy as np
import torch

from patches import combine, spatial_columns
from training.metric import distance, objective
from training.patch_heads import calibrated
from training.reference import class_kernel, linearize, prototype_basis


class TestReference(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(228)

    def test_training_gradient(self):
        t = lambda *shape: torch.from_numpy(self.rng.normal(size=shape))
        x, a, f, d = t(9, 6, 7), t(8, 7), t(7, 7), t(7, 7)
        y = torch.eye(3, dtype=torch.float64).repeat_interleave(3, dim=0)

        def loss(factor):
            return objective(x, y, a, torch.ones(7, dtype=torch.float64), 2.0, factor)

        _, g, _ = loss(f)
        step = 1.0e-6
        num = (loss(f + step * d)[0] - loss(f - step * d)[0]) / (2 * step)
        self.assertAlmostEqual(float(num), float((g * d).sum()), places=6)
        self.assertAlmostEqual(float(distance(f).trace()), 7.0)
        self.assertGreater(float(torch.linalg.eigvalsh(distance(f)).min()), 0.09999)

    def test_project_query(self):
        rng = self.rng
        x, q = rng.normal(size=(21, 16)), rng.normal(size=(3, 16))
        w = np.empty((17, len(x)))
        lengths = linearize(x.copy(), w, penalty=0.8, block=3)
        centered = x - x.mean(0)
        g = centered @ centered.T
        direct = np.linalg.solve(
            g + 0.8 * np.eye(len(x)) * np.trace(g) / len(x), centered @ (q - x.mean(0)).T
        )
        np.testing.assert_allclose(q @ w[:-1] + w[-1], direct.T, atol=1.0e-12)
        np.testing.assert_allclose(lengths, np.linalg.norm(w[:-1], axis=0))

    def test_class_filters(self):
        rng = self.rng
        n = np.array([11, 12, 13, 14])
        x = rng.normal(size=(n.sum(), 17))
        sums = np.add.reduceat(x, np.r_[0, n.cumsum()[:-1]], axis=0)
        mean, basis = prototype_basis(x.T @ x, sums, n, penalty_width=7)
        np.testing.assert_allclose(mean, x.mean(0))
        np.testing.assert_allclose(basis[0], sums / n[:, None] - mean)
        a = x - mean
        scatter = a.T @ a
        penalty = np.trace(scatter) / 7
        within = scatter - basis[0].T @ (n[:, None] * basis[0])
        direct = penalty * np.linalg.solve(within + penalty * np.eye(17), basis[0].T).T
        np.testing.assert_allclose(basis[1] + basis[7], direct, atol=1.0e-12)
        k = class_kernel(basis[0])
        self.assertTrue(np.all(k.diagonal() == 0))
        np.testing.assert_allclose(k.sum(1), 0, atol=1.0e-12)

    def test_spatial_replay(self):
        maps = torch.from_numpy(self.rng.normal(size=(1, 50, 64)))
        first = maps.mean(-1)
        second = torch.from_numpy(self.rng.normal(size=(1, 50)))
        weights = np.r_[1.0, self.rng.normal(size=13)]
        columns = spatial_columns(first, maps)
        x = torch.stack([first, second, *columns[1:]], dim=2).numpy()
        model = dict(scales=[0.8, 0.11], head=dict(weights=weights))
        np.testing.assert_allclose(
            calibrated(x, model)[0],
            combine(0.8 * first + 0.11 * second, first, maps, weights),
            atol=1.0e-12,
        )
