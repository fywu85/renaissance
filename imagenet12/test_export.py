"""Check the data-only export on a miniature parameter bundle with no image data."""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

import export
import weights


class TestExport(TestCase):
    def test_subset_integrity_and_corruption(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            original = Path(tmp) / "original"
            original.mkdir()
            np.savez(original / "fit.npz", coef=[3.0], unused=[4.0])
            np.save(original / "shard.npy", np.arange(12, dtype=np.float32))
            (original / "unused.py").write_text("raise RuntimeError")
            files = {
                p.name: {"bytes": p.stat().st_size, "sha256": sha256(p.read_bytes()).hexdigest()}
                for p in original.iterdir()
            }
            manifest = export.canonical({"files": files})
            (original / "MANIFEST.json").write_bytes(manifest)
            with (
                mock.patch.object(weights, "MANIFEST_SHA256", sha256(manifest).hexdigest()),
                mock.patch.object(export, "MEMBERS", {"fit.npz": "coef"}),
                mock.patch.object(export, "inventory", return_value=["fit.npz", "shard.npy"]),
            ):
                source = weights.Weights(original)
                catalog = {k: r for k, r, _ in export.converted(source)}
                expected = sha256(export.canonical({"files": catalog})).hexdigest()
                with (
                    mock.patch.object(export, "EXPORT_SHA256", expected),
                    mock.patch.object(weights, "EXPORT_SHA256", expected),
                ):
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

    def test_unknown_checkpoint(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "MANIFEST.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                weights.Weights(tmp)
