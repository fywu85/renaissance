"""Deterministic checks of dense extraction and spatial pooling, without any weights."""

from io import BytesIO
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch
from PIL import Image

from appearance import orientation, sites
from detectors import Detectors
from patches import classify, moments_by_tile, pool, tiles
from sift import fisher, normalize_components
from views import tilt


class TestPatches(TestCase):
    def test_exemplar_rejects_all_near_copies(self):
        copies = torch.ones((64, 1), dtype=torch.double)
        model = SimpleNamespace(directions=copies)
        photos = SimpleNamespace(bank=(copies, copies))
        with self.assertRaisesRegex(ValueError, "distinct exemplar"):
            Detectors.exemplar(model, photos, np.ones(2))

    def test_grids_and_fisher(self):
        rng = np.random.default_rng(293)
        rgb = rng.integers(0, 256, (51, 75, 3), dtype=np.uint8)
        stream = BytesIO()
        Image.fromarray(rgb).save(stream, "PNG")
        fields, ids, grids = sites(stream.getvalue())
        x, c, xy, group, n = fields
        self.assertEqual(x.shape, (n[0], 128))
        self.assertEqual(c.shape, (n[0], 96))
        torch.testing.assert_close(x.norm(dim=1), torch.ones(len(x)))
        np.testing.assert_allclose(c[0, :3], rgb[:6, :6].mean((0, 1)) / 255, atol=1.0e-6)
        for original, twice in zip(fields[:3], orientation(orientation(fields))[:3], strict=True):
            torch.testing.assert_close(original, twice)
        self.assertEqual(len(ids), sum(h * w for h, w, _ in grids))
        observations = x.numpy()[:, :8].copy()
        means = observations[:2].copy()
        f = fisher(observations, means, np.ones_like(means), np.full(2, 0.5, np.float32))
        self.assertEqual(f.shape, (32,))
        self.assertAlmostEqual(float(np.linalg.norm(f)), 1.0, places=5)

    def test_tile_average(self):
        rng = torch.Generator().manual_seed(1)

        def values(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.double)

        layout = tiles([(3, 5, 0), (2, 2, 1)], 19)
        torch.testing.assert_close(layout[1].sum(1), torch.ones(64, dtype=torch.double))
        state = dict(
            centers=values(4, 3),
            sigma=torch.ones(3),
            learned_M=torch.eye(3, dtype=torch.double),
            temp=torch.ones(1),
            learned_mean=values(16),
        )
        a, b = (moments_by_tile(values(19, 3), state, layout) for _ in range(2))
        value, parts = pool(a, b)
        torch.testing.assert_close(value, parts.mean(1))
        score, maps = classify(value, (values(16), values(16, 8)), parts)
        torch.testing.assert_close(score, maps.mean(-1))

    def test_component_scaling(self):
        # Two channels, three mixture components and two coordinates per moment.
        x = np.arange(24, dtype=np.float32).reshape(2, 2, 3, 2)
        x[0, :, 0] = 0
        v = x.astype(float)
        v /= np.maximum(np.sqrt(np.sum(v * v, axis=(1, 3), keepdims=True)), 0.5 / np.sqrt(3))
        v /= np.linalg.norm(v.reshape(2, -1), axis=1)[:, None, None, None]
        out = normalize_components(x.ravel(), 2, 3, 2)
        np.testing.assert_allclose(out, v.ravel(), atol=1.0e-7)

    def test_tilt_gate(self):
        y, x = np.indices((120, 160))
        image = Image.fromarray(
            (128 + 110 * np.cos(0.24 * (x + 0.25 * y))).astype(np.uint8)
        ).convert("RGB")
        degrees, size = tilt(image)
        self.assertLess(abs(degrees - np.degrees(np.arctan(0.25))), 1.0)
        self.assertTrue(all(0 < a < b for a, b in zip(size, image.size, strict=True)))
        self.assertIsNone(tilt(Image.new("RGB", (64, 64))))
