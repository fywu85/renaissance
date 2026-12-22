import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from decoder.factored import DENSE, materialize
from decoder.factors import parser_words
from decoder.parallel_mira import merge_candidates
from exclusions import filtered
from fit_mira import initial, read
from news_models import fingerprint, windows, stories
from train_factored import numeric_token


class PeriodTraining(unittest.TestCase):
    def test_classes_survive_table_packing(self):
        self.assertEqual(numeric_token(b"read|E008", "en"), b"read|008")
        self.assertEqual(numeric_token(b"lese|D73|vvfin|sg", "de"), b"lese|73|vvfin|sg")
        self.assertEqual(numeric_token(b"dom_x", "de"), b"dom_x")
        with self.assertRaises(ValueError):
            numeric_token(b"read|D007", "en")
        self.assertEqual(
            parser_words(["Ä", "x&amp;y", "λ", "<s>"]), [b"\xc4", b"x&y", b"&#955;", b"&lt;s&gt;"]
        )

    def test_merge_mira_shards(self):
        dest = io.BytesIO()
        rows = [b"0 ||| A\n", b"0 ||| B\n", b"1 ||| C\n"]
        merge_candidates(rows, dest, 10, 2, 2)
        self.assertEqual(dest.getvalue(), b"10 ||| A\n10 ||| B\n11 ||| C\n")
        for invalid in [rows[:-1], rows[1:][::-1], rows[:1] * 3 + rows[2:]]:
            with self.assertRaises(ValueError):
                merge_candidates(invalid, io.BytesIO(), 0, 2, 2)

    def test_reduced_and_full_settings(self):
        for omit in [False, True]:
            ini = initial(Path("/models"), omit)
            self.assertEqual("ClassLM=" in ini, not omit)
            self.assertEqual("name=ClassOSM" in ini, not omit)
            self.assertIn("name=GrammaticalOSM", ini)
            self.assertNotIn("@M@", ini)
        with TemporaryDirectory() as td:
            root = Path(td)
            (root / "run1.sparse-weights").write_text("a 0\nb 2\n")
            (root / "run2.sparse-weights").write_text("b 3\n")
            (root / "run2.dense").write_text("LM0= 0.12345678\n")
            self.assertEqual(read(root, "2", True), dict(a=[0.0], b=[3.0], LM0=[0.123457]))
            self.assertEqual(read(root, "2", False)["LM0"], [0.12345678])
            base = root / "base"
            base.write_text("[weight-file]\nold\n[weight]\nLM0= 100\n")
            own = {name: [0.1] for name in DENSE}
            own["a"] = [0.25]
            path = materialize(root, "transfer", own, base, "old")
            self.assertIn("LM0= 0.1", path.read_text())
            self.assertIn(str(root / "transfer.sparse"), path.read_text())
            self.assertEqual((root / "transfer.sparse").read_text(), "a 0.25\n")


class RejectionFilters(unittest.TestCase):
    def test_windows(self):
        source = " ".join("W" + str(i) for i in range(17))
        values = list(windows(source))
        self.assertEqual(len(values), 6)
        self.assertEqual(values[-1], next(windows(" ".join(source.lower().split()[5:]))))
        self.assertEqual(fingerprint("MÜNCHEN &amp; Bonn"), fingerprint("München, Bonn"))
        self.assertEqual(list(windows("short")), [])

    def test_omit_flagged(self):
        lines = [json.dumps(dict(target="a\r\nb", is_bad_source=v)) for v in (True, False)]
        self.assertEqual(list(filtered(lines)), ["a b\n"])
        with self.assertRaises(ValueError):
            list(filtered([json.dumps(dict(target="a", is_bad_source=1))]))

    def test_story_dedup_and_overlap(self):
        phrase = " ".join("W" + str(i) for i in range(12))
        meta = dict(
            language="de",
            provider="NS:RTRS",
            pubStatus="stat:usable",
            mimeType="text/plain",
            firstCreated="2011-03-02",
            altId="id",
        )
        with TemporaryDirectory() as td:
            file = Path(td) / "month"
            rows = [
                json.dumps({"data": dict(meta, body=v)}) for v in (phrase, "short example", "duplicate")
            ]
            file.write_text(
                '{"RIC":"MRN_STORY","Start":"2011-03","Items":[\n' + ",\n".join(rows) + "]}\n"
            )
            self.assertEqual(
                list(stories(file, "2011-03", set(windows(phrase)), set())), ["short example"]
            )
            with self.assertRaises(ValueError):
                list(stories(file, "2011-04", set(), set()))
