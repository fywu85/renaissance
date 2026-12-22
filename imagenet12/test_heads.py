"""Fit the photo, texture and part models on deterministic small inputs."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
import torch

import sketch
import spatial
import texture
import wavelet
from test_training import Fixture
from training import global_heads as global_fit
from training import parts, photo_heads
from training import texture_heads as texture_fit


class TestHeads(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1979)
        self.photos = Fixture().images

    def test_nystrom_and_covariance(self):
        x = self.rng.standard_normal((30, 24))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        w, b = global_fit.native(x, 6)
        a = x @ w + b
        np.testing.assert_allclose(a.mean(0), 0, atol=2e-7)
        np.testing.assert_allclose(
            a.T @ a, np.diag(np.linalg.eigvalsh(np.cov(x.T) * 29)[-6:]), atol=1e-6
        )
        y = np.repeat(np.arange(5), 6)
        mean, v = global_fit.discriminant(a, y, 3)
        self.assertEqual(((a - mean) @ v).shape, (30, 3))
        layout = (2, 3, 2)
        grouped = global_fit.group(x, *layout)
        np.testing.assert_array_equal(global_fit.ungroup(grouped, *layout), x)
        transforms = []
        for row in grouped:
            m = row.T @ row
            s = global_fit.whiten(m, m)
            np.testing.assert_allclose(np.trace(s.T @ m @ s), np.trace(m))
            transforms.append(s)
        weights = self.rng.normal(size=(24, 4))
        z = global_fit.ungroup(grouped @ np.stack(transforms), *layout)
        np.testing.assert_allclose(
            z @ weights, x @ global_fit.fold(weights, transforms, layout), atol=1e-10
        )

    def test_binary_and_exemplar_fits(self):
        x = self.rng.normal(size=(30, 8))
        y = np.repeat(np.arange(5), 6)
        support = photo_heads.mine(x, y, x, y, "cpu", neighbors=8, negatives=3)
        self.assertTrue((support >= 0).any())
        self.assertFalse(((y[:, None] == y[support]) & (support >= 0)).any())
        base = photo_heads.unit(torch.tensor(x[:, :4]))
        unit, err, _, _ = photo_heads.directions(base, base, torch.tensor(support).long())
        torch.testing.assert_close(unit.norm(dim=1), torch.ones(len(base), dtype=unit.dtype))
        self.assertLess(err, 1e-7)
        st = photo_heads.fit_statistics(x, y, "cpu")
        mu = torch.tensor(st["means"])
        i, j = torch.triu_indices(len(mu), len(mu), 1)
        weights, err = photo_heads.coefficients(mu, torch.tensor(st["within"]), i, j)
        self.assertLess(err.max(), 1e-5)
        midpoint = (mu[i] + mu[j]) / 2
        np.testing.assert_allclose(
            (midpoint * weights[:, :-1]).sum(1) + weights[:, -1], 0, atol=2e-6
        )

    def test_explicit_patch_derivatives(self):
        rng = self.rng
        x = torch.tensor(rng.normal(size=(3, 2, 5, 4)), requires_grad=True)
        ok = torch.tensor(rng.random((3, 2, 5)) > 0.5)
        w = torch.tensor(rng.normal(size=(6, 4)))
        coef = torch.tensor(rng.normal(size=(12, 3)))
        f = texture.representation(x, ok, w) @ coef
        exact = x.new_zeros(4, 4)
        for col in f.T:
            j = torch.autograd.grad(col.sum(), x, retain_graph=True)[0].flatten(0, 2)
            exact += j.T @ j
        gram = texture_fit.gate_gram(x.detach(), ok, w)
        measured = texture_fit.unscaled_agop(gram, w, coef)
        torch.testing.assert_close(measured, exact)
        m, _ = texture_fit.standardize_metric(measured)
        self.assertAlmostEqual(np.trace(m), 4.0)
        im, box = texture.pixels(self.photos[0])
        for first, width in (
            (None, 75),
            (torch.from_numpy(texture_fit.filters(np.eye(75), 64, 2)), 576),
        ):
            grid, mask = texture.patch_grid(
                torch.from_numpy(im[None]), torch.from_numpy(box[None]), first
            )
            self.assertEqual(grid.shape[-1], width)
            self.assertEqual(grid.shape[:-1], mask.shape)

    def test_fit_tree(self):
        data = [
            np.stack(a)
            for a in zip(*(wavelet.observations(b, size=8) for b in self.photos), strict=True)
        ]
        p, log = texture_fit.fit_tree(data, 3, 2, "cpu", 5)
        self.assertGreater(log[-1]["regularized_objective"], log[0]["regularized_objective"])
        features = wavelet.Tree(p, "cpu").features(data)[0]
        self.assertTrue(features.isfinite().all())
        self.assertEqual(len(features), len(self.photos))

    def test_spatial_and_deformable(self):
        packets = np.stack([spatial.raw_cells(self.photos[i]) for i in range(15) if i % 5 != 4])
        lookup = spatial.tables("cpu")
        x, mask = spatial.stem(packets, "cpu", lookup)
        basis = torch.tensor(spatial.position_basis())
        maps = parts.spatial_maps(x, mask, basis, count=12, rank=6, iterations=3)
        z = spatial.describe(packets, lookup, maps, basis)
        self.assertEqual(z.shape, (12, 4 * 28 * 6))
        filters = sketch.gabor_bank("cpu")
        geom = sketch.geometry("cpu")
        data, support = sketch.observations(packets, "cpu", filters)
        stats = {"mean": data.mean((0, 2, 3), keepdim=True), "scale": torch.ones((1, 28, 1, 1))}
        y = torch.arange(3).repeat_interleave(4)
        with redirect_stdout(StringIO()):
            _, weights, _, _ = parts.learn(
                sketch.normalized(data, support, stats), support, y, geom, iterations=1
            )
        torch.testing.assert_close(sketch.unpack(parts.pack(weights), "cpu"), weights)
        terms = sketch.describe(packets, filters, geom, stats, sketch.template_matrix(weights))
        self.assertEqual(terms.shape, (12, 1176 + 6 + 6))
        fit = texture_fit.Ridge(30, 3, "cpu")
        fit.add(torch.cat((z[:, :18], terms[:, -12:]), 1), y)
        w, b, info = texture_fit.fold_ridge(fit, [18, 6, 6])
        self.assertLess(info["folded_residual"], 3e-4)
        self.assertEqual(w.shape, (30, 3))
        self.assertEqual(b.shape, (3,))
