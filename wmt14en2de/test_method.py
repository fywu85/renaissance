"""Small CPU checks. All text is synthetic. No downloads or benchmark data."""

from pathlib import Path
import unittest

import evaluate


class EvaluationTest(unittest.TestCase):
    def test_corpus_bleu(self):
        ref = "Das ist ein neuer Tag .\n".encode()
        self.assertAlmostEqual(evaluate.token_bleu(ref, ref)["score"], 100)
        hyp = ref.replace(b"Das", b"Es")
        expected = 100 * ((5/6) * (4/5) * (3/4) * (2/3)) ** 0.25
        self.assertAlmostEqual(evaluate.token_bleu(hyp, ref)["score"], expected)
        with self.assertRaises(ValueError):
            evaluate.token_bleu(hyp * 2, ref)

    def test_gate_before_data_access(self):
        with self.assertRaisesRegex(ValueError, "final-eval"):
            evaluate.evaluate(b"", Path("."), "test")
        with self.assertRaisesRegex(ValueError, "3000"):
            evaluate.evaluate(b"satz\n", Path("."), "validation")
