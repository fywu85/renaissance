"""Small, label-aware checks of the stacked classifiers, with no downloaded model."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import nominations
import rankings
from training import alignment, fusion, ranking
from training.store import Parameters
from views import log_prior


class TestFusion(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(419)

    def test_ranks_and_conditional_fit(self):
        scores = self.rng.normal(size=(22, 8, 1000))
        tables = np.argsort(-scores, axis=-1, kind="stable")[:, :, :100]
        y = tables[:, 2, 0].copy()
        y[-1] = next(k for k in range(1000) if k not in tables[-1])
        with redirect_stdout(StringIO()):
            beta = ranking.rank_weights(tables, y)
        self.assertEqual(beta.shape, (60,))
        self.assertTrue(np.isfinite(beta).all())
        for table in tables:
            elig, base, x = rankings.rank_terms(table)
            z = base + x @ beta
            out, ids = rankings.fused(table, beta)
            selected = np.lexsort((elig, -z))[:100]
            np.testing.assert_array_equal(ids[0], elig[selected])
            np.testing.assert_allclose(out[0, ids[0]], z[selected])

    def test_nonoverlapping_profiles(self):
        labels = self.rng.permutation(np.arange(7).repeat(5))
        folds = fusion.profile_folds(labels)
        for k in range(5):
            np.testing.assert_array_equal(np.sort(labels[folds == k]), np.arange(7))
        np.testing.assert_array_equal(folds, fusion.profile_folds(labels))
        with self.assertRaises(ValueError):
            fusion.profile_folds(labels[:-1])

    def test_templates_and_score_margins(self):
        n = 12
        labels = np.arange(1000)
        examples = np.broadcast_to(
            (labels[:, None, None] + np.arange(100)) % 1000, (1000, 15, 100)
        ).astype(np.uint16)
        raw = self.rng.normal(size=(n, 15, 1000))
        other = self.rng.normal(size=(n, 2, 1000))
        orders = fusion.orders(raw)
        alternate = fusion.orders(raw, other)
        np.testing.assert_array_equal(alternate[:, [6, 8]], fusion.orders(other))
        y = orders[:, 0, 1]
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            cp = Parameters(Path(tmp))
            ref = nominations.reference_profiles(examples, labels)
            small = fusion.orders(self.rng.normal(size=(60, 15, 12)))
            weights = fusion.fit_templates(small, np.tile(np.arange(12), 5), classes=12)
            cp.save("reference-profiles.npz", dict(order=examples, labels=labels))
            cp.save("coef.npz", dict(templates=weights))
            head = nominations.Template(cp, "", "coef")
            b = head.scores(orders)
            off, x = nominations.template_terms(orders, ref)
            np.testing.assert_allclose(
                b, (off + x.double() @ torch.from_numpy(weights)).numpy(), atol=1e-10
            )
            fitted = fusion.fit_margins(raw, b, y)
        ids, ranks, offset, shape, _ = nominations.describe(raw, b)
        w = fitted["genuine"]
        self.assertEqual(w.shape, (91,))
        self.assertTrue((ids < 0).any())
        z = nominations.rescore(ranks, offset, shape, fitted["width"], w)
        self.assertTrue(np.isfinite(z).all())

    def test_gaussian_and_arbiter(self):
        x = self.rng.normal(size=(3, 14, 10))
        y = np.repeat(np.arange(3), 14)
        model = ranking.gaussian(np.bincount(y), x.sum(1), x.transpose(0, 2, 1) @ x, 4, (0.3, 0.8))
        f = x.reshape(-1, 10)
        a = rankings.likelihood(f, model, 0)
        np.testing.assert_allclose(a.std(axis=1), 1)
        np.testing.assert_allclose(a.mean(axis=1), 0, atol=1e-12)
        w, b = alignment.discriminant(a, y)
        self.assertTrue(np.isfinite(a @ w + b).all())
        top = np.tile(np.arange(5), (len(f), 1))
        five = np.stack([np.roll(top, i, axis=1) for i in range(5)], axis=1)
        coef = fusion.arbiter(top, five, f[:, :8], y)
        self.assertEqual(coef.shape, (75,))
        self.assertTrue(np.isfinite(coef).all())

    def test_rank_tail(self):
        pos = np.minimum(1000, self.rng.zipf(1.7, size=2000))
        prior, _ = ranking.rank_prior(pos)
        z = log_prior(prior, np.arange(100)[None], np.arange(5)[None])
        self.assertTrue((np.diff(z[0, :100]) < 0).all())
        self.assertEqual(z[0, 100:].ptp(), 0)
