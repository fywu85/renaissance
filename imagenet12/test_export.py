"""Check the data-only export on a miniature parameter bundle with no image data."""

from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

import calibration
import export
import weights


def manifest_digest(folder):
    files = {
        p.name: {"bytes": p.stat().st_size, "sha256": sha256(p.read_bytes()).hexdigest()}
        for p in folder.iterdir()
    }
    manifest = export.canonical({"files": files})
    (folder / "MANIFEST.json").write_bytes(manifest)
    return sha256(manifest).hexdigest()


@contextmanager
def portable_digest(source):
    catalog = {k: r for k, r, _ in export.converted(source)}
    expected = sha256(export.canonical({"files": catalog})).hexdigest()
    with (
        mock.patch.object(export, "EXPORT_SHA256", expected),
        mock.patch.object(weights, "EXPORT_SHA256", expected),
    ):
        yield catalog


class TestExport(TestCase):
    def test_subset_integrity_and_corruption(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            original = Path(tmp) / "original"
            original.mkdir()
            np.savez(original / "fit.npz", coef=[3.0], unused=[4.0])
            np.save(original / "shard.npy", np.arange(12, dtype=np.float32))
            (original / "unused.py").write_text("raise RuntimeError")
            digest = manifest_digest(original)
            with (
                mock.patch.object(weights, "MANIFEST_SHA256", digest),
                mock.patch.object(export, "MEMBERS", {"fit.npz": "coef"}),
                mock.patch.object(export, "inventory", return_value=["fit.npz", "shard.npy"]),
            ):
                source = weights.Weights(original)
                with portable_digest(source):
                    export.verify(source)
                    for link in (True, False):
                        dest = Path(tmp) / str(link)
                        export.export(source, dest, link)
                        target = weights.Weights(dest)
                        export.verify(target)
                        self.assertEqual(set(target.arrays("fit.npz")), {"coef"})
                        self.assertFalse((dest / "unused.py").exists())
                        self.assertEqual(
                            (original / "shard.npy").samefile(dest / "shard.npy"), link
                        )
                        np.testing.assert_array_equal(target.array("shard.npy"), np.arange(12))
                    with (dest / "shard.npy").open("r+b") as f:
                        f.write(b"?")
                    with self.assertRaisesRegex(ValueError, "Checksum"):
                        export.verify(weights.Weights(dest))
                    export.verify(source)

    def test_export_uses_selected_fit(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            source = Path(tmp) / "source"
            source.mkdir()
            words = np.array([f"n{i:08d}" for i in range(1000)])
            np.savez(
                source / "study.npz",
                words=words,
                k=np.eye(1000),
                mean=np.zeros((1000, 6)),
                sd=np.ones((1000, 6)),
                chosen=np.arange(29),
                other=np.zeros(29),
            )
            columns = [c.replace("background_", "chosen_") for c in calibration.TERMS]
            settings = {"proposal": "combined_chosen", "columns": {"chosen": columns}}
            (source / "study.json").write_bytes(export.canonical(settings))
            digest = sha256((source / "study.npz").read_bytes()).hexdigest()
            with (
                mock.patch.object(weights, "MANIFEST_SHA256", manifest_digest(source)),
                mock.patch.object(calibration, "FIT_SHA256", digest),
                mock.patch.object(export, "inventory", return_value=["study.npz"]),
            ):
                bundle = weights.Weights(source)
                original = calibration.Calibration(bundle)
                np.testing.assert_array_equal(original.beta, np.arange(29))
                with portable_digest(bundle) as catalog:
                    self.assertEqual(set(catalog), {"calibration.npz"})
                    dest = Path(tmp) / "export"
                    export.export(bundle, dest, False)
                    target = weights.Weights(dest)
                    export.verify(target)
                    head = calibration.Calibration(target)
                    row = np.random.default_rng(21).normal(size=(1000, 10))
                    np.testing.assert_array_equal(head.score(row), original.score(row))

    def test_unknown_checkpoint(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "MANIFEST.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                weights.Weights(tmp)
