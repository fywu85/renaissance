import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from decoder.classes import category, class_ids
from decoder.factored import coordinates, ordered, pool
from search import configuration, escape, restore, surface
from train_search import mirror_links


class NativeSearch(unittest.TestCase):
    def test_rank_merging(self):
        # Shared decoder score, stable tie resolution and a forced first path.
        table = coordinates({"v": [1, 0]}, {"v": [0, 1]})
        rows = ["A ||| v= 2 1 ||| 2", "B ||| v= 1 3 ||| 1", "C ||| v= 0 12 ||| -100"]
        final = ordered(rows, table, False)
        self.assertEqual(list(final), ["A", "B", "C"])
        self.assertEqual(list(ordered(rows, table, True)), ["B", "A", "C"])
        self.assertEqual(pool([final, {"C": 4, "D": 3}]), ["A", "C", "B", "D"])
        with self.assertRaises(ValueError):
            ordered(["X ||| v= 2 0 ||| 1"], table, False)

    def test_posterior_after_segmentation(self):
        encoded = escape(b"x@y~z <A>") + b"\n"
        self.assertEqual(restore(encoded), b"x@y~z <A>\n")
        pairs = [("Ha@@ us", 0.0), ("Haus", 0.0), ("Baum", 0.0)]
        text, weight = surface("pieces", pairs)
        self.assertEqual(text, ["Haus", "Baum"])
        np.testing.assert_allclose(weight, [2 / 3, 1 / 3])
        self.assertEqual(
            surface("reverse", [("Welt Hallo", 1.0), ("Welt Hallo", -2.0)]), (["Hallo Welt"], [1.0])
        )
        self.assertEqual(mirror_links(b"0-2 2-1", 3, 5), b"0-3 2-2")
        with self.assertRaises(ValueError):
            mirror_links(b"1-2", 2, 2)

    def test_classes(self):
        self.assertEqual(category("Aktion", set()), "C_N_tion")
        self.assertEqual(category("Aktion", {"Aktion"}), "W_Aktion")
        self.assertEqual(
            class_ids({b"x": b"n", b"y": b"n"}, {b"x": 2, b"y": 1}, b"D"), {b"x": b"D1", b"y": b"D0"}
        )

    def test_inventory_includes_all_configs(self):
        r = Path(__file__).resolve().parent
        weights = json.loads((r / "decoder/factored.json").read_bytes())
        for step in ["1", "2", "3", "4", "5", "7"]:
            for mode in ("production", "fit"):
                self.assertEqual(coordinates(weights[step][mode], weights["transfer"])[1].shape, (70, 2))
        names = json.loads((r / "decoders.json").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            base = work / "decoders"
            for key in names:
                file = work / key
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            for name in ("forward", "chart", "reverse", "pieces", "factored"):
                cfg = configuration(name, base, base / "parallel", work).read_text()
                self.assertNotIn("@M@", cfg)
                self.assertNotIn("@L@", cfg)
                for item in cfg.split():
                    if item.startswith(("path=", "en-map=", "de-map=")):
                        file = Path(item.partition("=")[2])
                        self.assertTrue(
                            file.exists() or any(file.parent.glob(file.name + ".*")), str(file)
                        )
            self.assertTrue((work / "german.class.klm.classes.tsv").exists())
