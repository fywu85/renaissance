"""Small CPU checks. All text is synthetic. No downloads or benchmark data."""

import gzip
import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import evaluate
from balance import allocate
from cautious import NAMES, Sites, estimates, fit
from expanded import SHARED, VARYING, pack
from menus import spans, splice, transfer
from prepare import blocks, copies, measure, orders
from run import translate


class EvaluationTest(unittest.TestCase):
    def test_blank_corpus_rejected_before_reference_access(self):
        with self.assertRaisesRegex(ValueError, "All hypotheses are blank"):
            evaluate.evaluate(b" \t\n" * 3000, Path("."), "validation")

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


class BalanceTest(unittest.TestCase):
    def test_no_positive_trade_alone(self):
        chosen = allocate(np.array([0, 1, 3]), np.array([1, -1, 0]),
                          np.ones(3, bool), np.array([4., -1., 2.]))
        self.assertEqual(chosen.tolist(), [0, 1])

    def test_compare_exhaustive(self):
        rng = np.random.default_rng(18)
        for _ in range(40):
            offset = np.r_[0, np.cumsum(rng.integers(0, 5, 5))]
            n = offset[-1]
            delta = rng.integers(-5, 6, n)
            value = rng.normal(size=n)
            allow = rng.random(n) > .2
            result = allocate(offset, delta, allow, value)
            selected = result[result >= 0]
            self.assertTrue(allow[selected].all())
            self.assertEqual(delta[selected].sum(), 0)
            lists = [[-1] + [j for j in range(a, b) if allow[j]]
                     for a, b in zip(offset[:-1], offset[1:], strict=True)]
            answers = ([j for j in row if j >= 0] for row in product(*lists))
            self.assertAlmostEqual(value[selected].sum(),
                                   max(value[j].sum() for j in answers if delta[j].sum() == 0))

    def test_ties(self):
        offsets, delta = np.array([0, 2]), np.zeros(2, int)
        for score, index in [(0., -1), (3., 0)]:
            self.assertEqual(allocate(offsets, delta, np.ones(2, bool),
                                      np.full(2, score)).item(), index)


class CautiousTest(unittest.TestCase):
    def setUp(self):
        self.batch = dict(
            schema="example", offset=np.array([0, 4, 5]), valid=np.array([1, 1, 1, 0, 1], bool),
            coord=np.array([[2, 1, 1]] * 5), counts=np.ones((5, 2, 4), int),
            shared=np.ones((5, 1), "f"), varying=np.arange(5, dtype="f")[:, None],
            before=np.empty((5, 0), "f"), after=np.empty((5, 0), "f"),
            base=np.array([[5, 4, 3, 2], [6, 5, 4, 3]]),
            labels=np.array([[0, 0, 0, k] for k in (1, -1, 0, 1, -1)]))

    def test_groups(self):
        sites = Sites(self.batch)
        self.assertEqual(sites.size.tolist(), [3, 1])
        self.assertEqual(sites.site[0].tolist(), [3., 1., 0., 1., 2.])
        self.assertEqual(sites.sample().sum(), 3)
        net = self.batch["labels"][:, 3]
        best, cost, regret, gain, loss = sites.targets(net)
        ok = sites.valid
        np.testing.assert_array_equal(((best - cost)[sites.group] - regret)[ok], (gain - loss)[ok])

    def test_fit_and_guard(self):
        model = fit(self.batch, leaf=1)
        sites = Sites(self.batch)
        values = estimates(sites, model)
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values[4, 2], 0.)
        with self.assertRaisesRegex(ValueError, "supervision"):
            translate(Path("."), self.batch, model, Path("."))

    def test_compound_prefix_deletion(self):
        text = "Das ist ein alt-neu Haus."
        words = "Das ist ein alt ##AT##-##AT## neu Haus .".split()
        places = spans(text, words)
        self.assertIsNone(splice(text, words, places, 3, 1, []))
        self.assertEqual(splice(text, words, places, 2, 1, []), "Das ist alt-neu Haus.")
        self.assertEqual(splice(text, words, places, 3, 1, [], historical_compounds=True),
                         "Das ist ein-neu Haus.")

    def test_prior_with_identical_tokens_preserves_surface(self):
        tokens = "Er sagte &quot; hallo &quot; zu dem alten Mann ."
        prior = ("Er sagte “hallo” zu dem alten Mann.", tokens)
        row = [('Er sagte "hallo" zu dem alten Mann.', tokens),
               ('Er sagte "hallo" zu dem jungen Mann.', tokens.replace("alten", "jungen"))]
        _, allowed = transfer(row, prior, np.array([[7, 1, 1]]), np.array([True]))
        self.assertEqual(allowed, {0: "Er sagte “hallo” zu dem jungen Mann."})

    def test_transfer(self):
        base = "Die Stadt hat heute einen alten Park ."
        prior = "Die Stadt hat heute einen neuen Park ."
        edit = "Die Gemeinde hat heute einen alten Park ."
        row = [[s.replace(" .", "."), s] for s in (base, edit)]
        _, allowed = transfer(row, (prior.replace(" .", "."), prior),
                              np.array([[1, 1, 1]]), np.array([True]))
        self.assertEqual(allowed[0], "Die Gemeinde hat heute einen neuen Park.")
        # An earlier change within three words shares at least one clipping window.
        near = "Die Stadt hat dort einen alten Park ."
        _, allowed = transfer(row, (near.replace(" .", "."), near),
                              np.array([[1, 1, 1]]), np.array([True]))
        self.assertFalse(allowed)


class ProposalTest(unittest.TestCase):
    @staticmethod
    def candidate(words, score=0., links="0=0 1=1 2=2 3=3 4=4 5=5"):
        return (0, words.replace(" .", "."), words.split(), score, words.split(), links.split())

    def test_clip_repeated_words(self):
        long = copies("Sie lacht und sie lacht und sie lacht".split())
        short = copies("Sie lacht und sie lacht".split())
        self.assertEqual(orders(long & short), [5, 4, 3, 2])
        self.assertEqual(orders(long - short), [3, 3, 3, 3])

    def test_aligned_edits_and_labels(self):
        original = "Wir sehen das alte Haus ."
        target = "Wir sehen das neue Haus ."
        rows = [self.candidate(original), self.candidate(target, -2),
                self.candidate("Wir sehen das große Haus .", -3)]
        menu, features, hits = measure(([rows], target))
        self.assertEqual(menu[0][1], original)
        self.assertEqual(len(menu), 3)
        self.assertEqual(features[0][0], (3, 1, 1))
        self.assertEqual(features[0][-1], [1, 2, 3, 3])
        np.testing.assert_array_equal(np.add(hits, features[0][-1]), [6, 5, 4, 3])
        self.assertEqual(features[1][-1], [0, 0, 0, 0])
        unlabeled = measure(([rows], None))
        self.assertEqual(menu, unlabeled[0])
        self.assertIsNone(unlabeled[2])
        for a, b in zip(features, unlabeled[1], strict=True):
            self.assertEqual(a[:-1], b[:-1])
            self.assertIsNone(b[-1])

    def test_reversed_blocks_require_adjacency(self):
        item = self.candidate("rote Blumen blühen", links="1=0 0=1 3=2")
        chunks = list(blocks(item))
        self.assertIn(((0, 2), 0, 2), chunks)
        self.assertNotIn(((0, 4), 1, 3), chunks)


class ExpandedFormatTest(unittest.TestCase):
    def test_round_trip(self):
        # Reverse the source column order so loading must use names.
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            columns = (SHARED + VARYING)[::-1]
            (folder / "columns.json").write_text(json.dumps(columns))
            x = np.zeros((2, len(columns)), dtype=np.float32)
            for name in ("index", "old", "new"):
                x[:, columns.index(name)] = 1
            risk = np.ones((2, 2, 4, 8), dtype=np.float32)
            local = np.zeros_like(risk)
            for name, data in dict(measurements=x, risk=risk, local=local, offset=[0, 2],
                                   valid=[True, True]).items():
                np.save(folder / (name + ".npy"), data)
            pack(folder, "input")
            text = ["Ein gutes Buch.", "Ein rotes Buch.", "Ein neues Buch."]
            with gzip.open(folder / "options.gz", "wt") as f:
                f.write(json.dumps([[s, s.replace(".", " .")] for s in text]) + "\n")
            with np.load(folder / "features.npz", allow_pickle=False) as batch:
                sites = Sites(batch)
                self.assertEqual(sites.site.shape, (1, 390))
                self.assertEqual(sites.choice.shape, (2, 278))
                self.assertEqual(sites.coord[0].tolist(), [1, 1, 1])
                # A model with all components zero must always keep its input.
                model = dict(schema=str(batch["schema"]), widths=[390, 278],
                             prices=[1.] * 4, forests=dict.fromkeys(NAMES))
                body, choices = translate(folder, batch, model, folder)
                self.assertEqual(choices.tolist(), [-1])
                self.assertEqual(body, (text[0] + "\n").encode())
            np.save(folder / "labels.npy", np.zeros((2, 4), int))
            with self.assertRaisesRegex(ValueError, "supervision"):
                pack(folder, "input")
