"""Small offline checks on the expanded file formats."""

import gzip
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import earlier
import measure
import verify
from expanded import SHARED, VARYING
from ranks import moses, rank


class InputsTest(unittest.TestCase):
    def test_rank_order_and_multiplicity(self):
        forms, indices = rank([["Hut", "Tag", "Hut"], ["Tag"], ["Tag"], ["Hut"], ["Tag"]], "Alt")
        self.assertEqual(forms, ["Alt", "Hut", "Tag"])
        self.assertEqual(indices, [[1, 2, 1], [2], [2], [1], [2]])
        with self.assertRaises(ValueError):
            rank([["a"]] * 4)
        with self.assertRaises(ValueError):
            rank([["a"]] * 4 + [[]])

    def test_moses_input_counts_and_order(self):
        with TemporaryDirectory() as root:
            prefix = Path(root) / "list"
            prefix.with_suffix(".de").write_text("Ein Tag\nEin Morgen\nDer Baum\n")
            rows = prefix.with_suffix(".nbest")
            rows.write_text("0 ||| x\n0 ||| y\n1 ||| z\n")
            self.assertEqual(list(moses(prefix)), [["Ein Tag", "Ein Morgen"], ["Der Baum"]])
            rows.write_text("0 ||| x\n1 ||| y\n")
            with self.assertRaises(ValueError):
                list(moses(prefix))
            rows.write_text("0 ||| x\n2 ||| y\n2 ||| z\n")
            with self.assertRaises(ValueError):
                list(moses(prefix))

    def test_archive_id_and_spacing(self):
        data = b'<doc docid="D1" origlang="en"><seg id="4"> A  &amp;\n B </seg></doc>'
        self.assertEqual(earlier.records(data), {("D1", 4): ("en", "A & B")})
        with self.assertRaises(ValueError):
            earlier.records(data + data)

    def test_measurement_layout(self):
        columns = measure.columns()
        self.assertEqual(len(columns), 307)
        self.assertEqual(len(set(columns)), len(columns))
        self.assertTrue(set(SHARED + VARYING) <= set(columns))

    def test_hash_ignores_gzip_metadata_and_guards_test(self):
        with TemporaryDirectory() as folder:
            raw = Path(folder) / "data"
            raw.write_bytes(b"Ein Satz.\n")
            packed = raw.with_suffix(".gz")
            packed.write_bytes(gzip.compress(raw.read_bytes(), mtime=9))
            self.assertEqual(verify.digest(packed), verify.digest(raw))
            with self.assertRaisesRegex(ValueError, "--final-eval"):
                verify.verify("inputs", raw, "test")
