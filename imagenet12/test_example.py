"""Offline smoke test using only generated images. Run after building the CPU operators."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from PIL import Image

from example import predict, train


def texture(name, seed):
    y, x = np.indices((60, 72))
    z = {"horizontal": y // 6, "vertical": x // 6, "checker": x // 6 + y // 6}[name]
    noise = np.random.default_rng(seed).integers(0, 18, z.shape)
    return Image.fromarray((20 + 200 * (z % 2) + noise).astype(np.uint8))


class TestExample(TestCase):
    def test_train_save_reload_predict(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            names = ("horizontal", "vertical", "checker")
            for i, name in enumerate(names):
                (root / name).mkdir()
                for j in range(3):
                    texture(name, i * 3 + j).save(root / name / f"{j}.jpg")
            arrays = train(sorted(root.glob("*/*.jpg")))
            self.assertEqual(arrays["bank"].shape, (9, 576))
            np.testing.assert_allclose(np.linalg.norm(arrays["bank"], axis=1), 1.0, atol=1.0e-6)
            np.savez(root / "model.npz", **arrays)
            with np.load(root / "model.npz", allow_pickle=False) as data:
                for name in names:
                    path = root / "query.png"
                    texture(name, 42).save(path)
                    result = predict(data, path.read_bytes())
                    self.assertEqual(result[0], name)
                    self.assertEqual(set(result), set(names))
