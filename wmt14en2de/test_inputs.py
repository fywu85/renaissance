"""Small offline checks on the expanded file formats."""

import gzip
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import archives
import earlier
import measure
import verify
from expanded import SHARED, VARYING
from ranks import moses, rank


class InputsTest(unittest.TestCase):
    def test_public_archive_catalog(self):
        items = list(archives.catalog())
        self.assertEqual(len({name for _, name, _, _ in items}), 16)
        self.assertEqual(set(archives.GROUPS), {key for key, *_ in items})
        for _, name, url, digest in items:
            self.assertEqual(Path(name).name, name)
            self.assertTrue(url.startswith("https://"))
            self.assertEqual(len(bytes.fromhex(digest)), 32)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "sample"
            with self.assertRaises(FileNotFoundError):
                archives.obtain(path, "unused", "0" * 64, False)
            path.write_bytes(b"data")
            with self.assertRaises(ValueError):
                archives.obtain(path, "unused", "0" * 64, True)
            self.assertEqual(path.read_bytes(), b"data")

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

    def test_native_dependencies(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with self.assertRaisesRegex(FileNotFoundError, "native/Makefile"):
                measure.check_native(folder)
            for program in ("window", "news", "matching", "likelihood", "local"):
                (folder / program).symlink_to(sys.executable)
            with patch("measure.shutil.which", return_value="ldd"), patch("measure.subprocess.run") as run:
                run.return_value.stdout = "libboost_thread.so => not found\n"
                with self.assertRaisesRegex(RuntimeError, "LD_LIBRARY_PATH.*libboost_thread"):
                    measure.check_native(folder)
                run.return_value.stdout = "libboost_thread.so => /lib/libboost_thread.so\n"
                measure.check_native(folder)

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
