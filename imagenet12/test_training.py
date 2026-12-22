"""Small actual fits. No downloaded weights, corpus, GPU or network."""

from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from features import encode
from sift import CFG
from training import alignment, photo_heads
from training.dictionaries import MIX, dense, fit_children, sample, two_channel
from training.solvers import logistic, multiclass, ridge, svm
from training.store import Parameters, Run
from weights import Weights


class Fixture:
    def __init__(self):
        self.images = []
        rng = np.random.default_rng(39)
        for i in range(3):
            for _ in range(5):
                x = rng.integers(0, 65, (54, 60, 3), dtype=np.uint8)
                x[:, :, i] += 140
                x[4 : i * 9 + 12, 10:40, i] = 20
                io = BytesIO()
                Image.fromarray(x).save(io, format="JPEG")
                self.images.append(io.getvalue())

    def training_row(self, i):
        return self.images[i]


def fixture(path):
    r = object.__new__(Run)
    r.db = Fixture()
    r.jobs = 2
    r.cache = path / "cache"
    return r


class TestTraining(TestCase):
    def test_dictionary_svm_and_manifest(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            run = fixture(Path(tmp))
            idx = np.flatnonzero(np.arange(15) % 5 != 4)
            plan = [(i, 2012 + i) for i in idx]
            values = sample(run, plan, 40, dense)
            cfg = dict(MIX, components=4, em_iterations=8)
            encoder = two_channel(values, 8, cfg, Path(tmp) / "em")
            model = Parameters(Path(tmp) / "model")
            model.save("vocabulary.npz", encoder)

            def feature(blob):
                return encode(blob, CFG, encoder)

            cache = run.features("global", idx, feature, step=5)
            y = idx // 5
            state = Path(tmp) / "epoch.npz"
            svm(cache, y, 3, epochs=2, state=state, batch=3)
            w, b = svm(cache, y, 3, epochs=5, state=state, batch=3)
            uninterrupted = svm(cache, y, 3, epochs=5, batch=3)
            np.testing.assert_array_equal(w, uninterrupted[0])
            np.testing.assert_array_equal(b, uninterrupted[1])
            np.testing.assert_array_equal(
                cache.get([11, 0, 6]), [feature(run.db.training_row(idx[i])) for i in [11, 0, 6]]
            )
            run.features("global", idx, lambda _: self.fail("repeated work"), step=5)
            with self.assertRaises(ValueError):
                run.features("global", idx[::-1], feature, step=5)
            self.assertEqual(w.shape, (160, 3))
            model.save("weights.npy", w)
            model.save("bias.npy", b)
            digest = model.freeze()
            with self.assertRaises(ValueError):
                Weights(model.path)
            cp = Weights(model.path, expected=digest)
            vocabulary = cp.arrays("vocabulary.npz")
            query = np.stack([encode(run.db.training_row(i), CFG, vocabulary) for i in (4, 9, 14)])
            scores = query @ cp.array("weights.npy") + cp.array("bias.npy")
            np.testing.assert_array_equal(scores.argmax(1), [0, 1, 2])
            with (model.path / "weights.npy").open("r+b") as stream:
                stream.write(b"?")
            with self.assertRaises(ValueError):
                Weights(model.path, expected=digest).file("weights.npy")
            cache.remove()

    def test_prefix_and_alignment(self):
        # The prefix callback must see a strictly earlier state than the epoch checkpoint.
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            run = fixture(Path(tmp))
            rows = np.arange(15)
            rng = np.random.default_rng(470)
            x = iter(rng.normal(size=(len(rows), 6)))
            run.jobs = 1
            data = run.features("calibration", rows, lambda _: next(x), step=3)
            y = rows // 5
            snapshots = {}

            def capture(epoch, w, b):
                snapshots[epoch] = (w.copy(), b.copy())

            svm(data, y, 3, epochs=2, prefix=1, snapshot=capture)
            self.assertEqual(set(snapshots), {0, 1, 2})
            self.assertFalse(np.array_equal(snapshots[0][0], snapshots[1][0]))
            early = snapshots[0]
            selected = np.setdiff1d(
                rows, np.arange(3) + 3 * np.random.default_rng([2012, 0]).permutation(5)[0]
            )
            params = alignment.prefix_model(
                data, y, (selected, np.ones(len(selected), bool), [0, 1]), *early
            )
            before = snapshots[2][0].copy()
            folded = alignment.fold(data, [0, 1], *snapshots[2], params)
            np.testing.assert_array_equal(snapshots[2][0], before)
            mean, sd = alignment.anchor_moments(data, [0, 1], *folded)
            np.testing.assert_allclose(
                mean, params["mean"] * params["slope"] + params["offset"], atol=1.0e-6
            )
            np.testing.assert_allclose(sd, params["sd"] * np.abs(params["slope"]), atol=1.0e-6)
            # Both score and intercept equations must vanish at each Platt optimum.
            z = data.get(selected) @ early[0] + early[1]
            labels = y[selected]
            score = z * params["slope"] + params["offset"]
            pos = np.bincount(labels)
            target = np.where(
                labels[:, None] == np.arange(3), (pos + 1) / (pos + 2), 1 / (len(labels) - pos + 2)
            )
            gradient = 1 / (1 + np.exp(-score)) - target
            np.testing.assert_allclose(gradient.sum(0), 0.0, atol=1.0e-6)
            np.testing.assert_allclose((gradient * z).sum(0), 0.0, atol=1.0e-6)

    def test_interrupted_cache_removal(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            run = fixture(Path(tmp))
            run.split = "dev"
            run.work = Parameters(Path(tmp) / "work")
            cache = run.features("dev/opponent", np.arange(8), lambda b: [len(b)], step=4)
            first = cache.folder / "0000000.npy"

            def interrupt(name):
                first.unlink()
                raise InterruptedError()

            with (
                patch.object(photo_heads, "color_and_pairs") as fit,
                patch.object(photo_heads, "fit_affine"),
                patch.object(photo_heads, "fit_exemplars"),
            ):
                with patch.object(run, "discard", interrupt), self.assertRaises(InterruptedError):
                    photo_heads.train(run, None, None)
                photo_heads.train(run, None, None)
                fit.assert_called_once()
            self.assertFalse(cache.folder.exists())
            run.discard("dev/opponent")

    def test_streamed_fits(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            run = fixture(Path(tmp))
            rows = np.arange(15)

            def feature(blob):
                with Image.open(BytesIO(blob)) as image:
                    return np.asarray(image).mean((0, 1)) / 255.0

            cache = run.features("pixels", rows, feature, step=4)
            z = cache.get(rows)
            y = rows // 5
            w, b = ridge(z, y, 3, 0.1)
            np.testing.assert_array_equal((z @ w + b).argmax(1), y)
            result = logistic(cache, y, 3)
            vals = (z - result["center"]) @ result["weights"]
            np.testing.assert_array_equal(vals.argmax(1), y)
            weights = multiclass(np.stack([z, -z], -1), y)
            self.assertGreater(weights[0], 0)
            self.assertLess(weights[1], 0)

    def test_two_child_mixture(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(240, 7))
        with redirect_stdout(StringIO()):
            child, _ = fit_children(x, x[:6], np.ones((6, 7)), np.full(6, 1 / 6), "cpu", sweeps=3)
        self.assertEqual(child["child_means"].shape, (6, 2, 7))
        np.testing.assert_allclose(child["child_prob"].sum(1), 1.0)
        self.assertTrue(np.all(child["child_variances"] > 0))
