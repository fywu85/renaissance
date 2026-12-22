"""Self-contained checks of archive addressing and devkit-style scoring."""

import tarfile
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from images import training
from population import class_ids, partitions, reference_rows, roles
from score import count_rows


def tar_bytes(entries):
    buf = BytesIO()
    with tarfile.open(mode="w", fileobj=buf) as tar:
        for name, data in entries:
            header = tarfile.TarInfo(name)
            header.size = len(data)
            tar.addfile(header, BytesIO(data))
    return buf.getvalue()


class TestData(unittest.TestCase):
    def test_nested_offsets_and_numeric_order(self):
        files = [("n00000002", b"cat"), ("n00000001", b"camera")]
        entries = []
        for w, content in files:
            inner = tar_bytes([(w + "_12.JPEG", content), (w + "_2.JPEG", b"other")])
            entries.append((w + ".tar", inner))
        with TemporaryDirectory() as temp:
            path = Path(temp) / "train.tar"
            raw = tar_bytes(entries)
            path.write_bytes(raw)
            table = training(path, {w: 2 for w, _ in files})
            np.testing.assert_array_equal(table[:, 0], [2, 12, 2, 12])
            self.assertEqual(
                [raw[p : p + n] for _, p, n in table], [b"other", b"camera", b"other", b"cat"]
            )
            with self.assertRaises(ValueError):
                training(path, {"n00000001": 2})

    def test_reference_mapping(self):
        ix = dict(indptr=np.array([0, 330, 650]), train_ids=np.r_[1:331, 1:321])
        parts = partitions(ix, held=25)
        self.assertEqual(len(np.intersect1d(parts["dev"], parts["holdout"])), 0)
        np.testing.assert_array_equal(np.sort(parts["full"]), np.arange(650))
        np.testing.assert_array_equal(np.bincount(class_ids(ix, parts["holdout"])), [25, 25])
        p = roles(class_ids(ix, parts["full"]))
        np.testing.assert_array_equal(
            np.sort(np.concatenate([p[k] for k in ("gallery", "landmarks", "anchors", "readout")])),
            np.arange(650),
        )
        self.assertTrue(np.isin(p["anchors"], p["metric"]).all())
        ids, labels = reference_rows(ix)
        np.testing.assert_array_equal(labels, class_ids(ix, ids))
        np.testing.assert_array_equal(np.bincount(labels), [118, 108])

    def test_ordered_ranks(self):
        labels = dict(zip("abcdef", [9, 7, 2, 4, 8, 6]))
        header = "image\ttop1\ttop2\ttop3\ttop4\ttop5\n"
        rows = "".join(f"ILSVRC2012_val_{i:08}.JPEG\ta\tb\tc\td\te\n" for i in range(1, 4))
        self.assertEqual(count_rows(StringIO(header + rows), labels, [9, 8, 6]), (3, 1, 2))
        for bad in (
            rows.replace("0001.", "0002."),
            rows.replace("\te", "\td"),
            rows.replace("\td", "\tg"),
            rows.splitlines()[0],
            rows + rows,
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                count_rows(StringIO(header + bad), labels, [9, 8, 6])


if __name__ == "__main__":
    unittest.main()
