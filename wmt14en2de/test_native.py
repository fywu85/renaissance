"""Offline integration checks. Run after building the native programs."""

import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import propose
from ranks import rank

NATIVE = Path(os.environ.get("NATIVE", "work/native"))


@unittest.skipUnless((NATIVE / "estimate").is_file(), "build the native estimators first")
class BilingualTest(unittest.TestCase):
    def fit(self, root, ambiguous):
        en = ["birds", "ducks"] if ambiguous else ["birds"]
        de = ["Vögel", "Enten"] if ambiguous else ["Vögel"]
        (root / "words.en").write_text("".join(
            f"some small green {en[i % len(en)]} sing\n" for i in range(256)))
        (root / "words.de").write_text("".join(
            f"einige kleine grüne {de[int(i % 3 == 0) % len(de)]} singen\n" for i in range(256)))
        (root / "links").write_text("0-0 1-1 2-2 3-3 4-4\n" * 256)
        return subprocess.run(["bash", "fit_evidence.sh", root / "words", root / "links", root / "model"],
                              env={**os.environ, "JOBS": "2", "PARALLEL_FITS": "0"},
                              capture_output=True, text=True)

    def test_no_ambiguity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            result = self.fit(root, False)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("no eligible ambiguous source words", result.stderr)
            self.assertIn("16 or more", result.stderr)
            self.assertIn("3 links", result.stderr)
            self.assertNotIn("Aborted", result.stderr)
            self.assertFalse((root / "model").exists())

    def test_ambiguous_in_both_directions(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            result = self.fit(root, True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for direction in ("forward", "channel"):
                self.assertGreater((root / "model" / direction / "weights").stat().st_size, 0)


@unittest.skipUnless((NATIVE / "ballots.so").is_file(), "build the vote counters first")
class ClippingTest(unittest.TestCase):
    def test_labels_and_unequal_lengths(self):
        propose.init(NATIVE, [])
        menu = [("", "a b"), ("", "a a b")]
        forms, ranks = rank([["a a b", "a b"]] * 5)
        views, risk, hits = propose.clipped(menu, forms, ranks, "a a b")
        # One extra copy of 'a', 'a a' and 'a a b'. Each receives two thirds of the mass.
        np.testing.assert_allclose(views[0][0, 2:6], [2 / 3, 2 / 3, 2 / 3, 0])
        np.testing.assert_array_equal(hits[1] - hits[0], [1, 1, 1, 0])
        more, other, absent = propose.clipped(menu, forms, ranks, None)
        self.assertIsNone(absent)
        np.testing.assert_array_equal(risk, other)
        np.testing.assert_array_equal(views, more)
