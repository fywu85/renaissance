"""Rescore the phrase changes with four LMs, two lexical channels and a word matching model."""

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluate import OLD, guard, scripts, segments, tokenize
from expanded import pack
from menus import options

LMS = ("forward", "reverse", "small", "news")


def columns():
    base = """
length index end_gap old new change old_chars new_chars old_upper new_upper insert delete first
last repeat_old repeat_new reordered introduced unseen overlap anchored ways duplicates
""".split()
    site = """
source source_size relative splits options before_size after_size left_trim right_trim moved
strength old_score new_score
""".split()
    surface = """
direct count straight inverse shape inside outside joint combinations peak inverted cut
near_length far_length rank_first rank_last p_first p_last logshape loginside logoutside
logjoint
""".split()
    vote = "gain metric_gain unigram bigram trigram fourgram least largest".split()
    window = """
old_sum old_lowest old_order old_long new_sum new_lowest new_order new_long old_right_sum
old_right_lowest old_right_order old_right_long new_right_sum new_right_lowest new_right_order
new_right_long old_base new_base unknown new_unknown first last next second third fourth change
within following corrected
""".split()
    lexical = """
forward relative reverse numerator largest smallest wins losses lift drop covered uncovered
""".split()
    matching = """
slot_null slot_english_mass slot_english_odds slot_english_links slot_english_certainty
slot_english_excess slot_english_collisions slot_german_mass slot_german_odds slot_german_links
slot_german_certainty slot_german_excess slot_german_collisions slot_relaxed_src_gain
slot_relaxed_src_loss slot_relaxed_src_best slot_relaxed_src_worst slot_relaxed_old
slot_relaxed_now slot_relaxed_local slot_relaxed_rest_gain slot_relaxed_rest_loss
slot_relaxed_rest_best slot_relaxed_rest_worst slot_visits_src_gain slot_visits_src_loss
slot_visits_src_best slot_visits_src_worst slot_visits_old slot_visits_now slot_visits_local
slot_visits_rest_gain slot_visits_rest_loss slot_visits_rest_best slot_visits_rest_worst
mutual_mass mutual_odds mutual_competition mutual_links mutual_certainty mutual_entropy
mutual_src_gain mutual_src_loss mutual_src_best mutual_src_worst mutual_old mutual_now
mutual_local mutual_rest_gain mutual_rest_loss mutual_rest_best mutual_rest_worst
""".split()
    base.extend("block_" + s for s in site)
    base.extend(f"block_{side}_{s}" for side in ("before", "after") for s in surface)
    base.extend("relative_" + s for s in surface[:8] if s != "count")
    base.extend(f"{name}_{s}" for name in ("mean", "historical", "other") for s in vote)
    base.extend(f"{name}_{s}" for name in LMS for s in window)
    base.extend(f"{name}_{s}" for name in ("static", "conditional") for s in lexical)
    return base + matching


def printable(folder, cache, jobs):
    scripts(cache, OLD)
    choices = chain.from_iterable(row[1:] for row in options(folder))

    def verify(rows):
        raw = ("\n".join(a for a, _ in rows) + "\n").encode()
        actual = segments(tokenize(raw, cache))
        return np.array([line == target for line, (_, target) in zip(actual, rows, strict=True)])

    masks = []
    with ThreadPoolExecutor(jobs) as pool:
        while batch := list(islice(choices, 2048 * jobs)):
            masks.extend(pool.map(verify, (batch[i:i + 2048] for i in range(0, len(batch), 2048))))
    np.save(folder / "valid.npy", np.concatenate(masks))


def describe(folder, models, coords, temp):
    with (models / "truecase.de").open(encoding="utf-8") as f:
        names = {word.lower(): word for word in (row.split()[0] for row in f)}

    def matched(i, words):
        return " ".join("@-@" if w == "##AT##-##AT##" else names.get(w.lower(), w) if j == 0 else w
                        for j, w in enumerate(words, i))

    offset = np.load(folder / "offset.npy", allow_pickle=False)
    source = segments((folder / "source.tok.en").read_bytes())
    coords.astype(np.uint32).tofile(temp / "edits")
    count = 0
    with ExitStack() as stack:
        joint, pairs, surface, true = [stack.enter_context((temp / name).open("w", encoding="utf-8"))
                                       for name in ("local", "pairs", "surface", "true")]
        for line, menu, n in zip(source, options(folder), np.diff(offset), strict=True):
            if n + 1 != len(menu):
                raise ValueError("Draft and all alternatives required")
            draft = menu[0][1]
            print(n, line, draft, sep="\n", file=joint)
            print(n, line, draft, sep="\n", file=pairs)
            print(n, draft, file=surface)
            print(n, matched(0, draft.split()), file=true)
            for _, proposal in menu[1:]:
                i, old, new = map(int, coords[count])
                part = proposal.split()[i:i + new]
                print(proposal, file=joint)
                for out in (pairs, surface):
                    print(i, old, " ".join(part), file=out)
                print(i, old, matched(i, part), file=true)
                count += 1
    if count != len(coords):
        raise ValueError("Wrong number of proposals")


def check_native(native):
    """Detect missing executables and shared libraries before rescoring a whole corpus."""
    programs = [native / name for name in ("window", "news", "matching", "likelihood", "local")]
    for path in programs:
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"Missing executable {path}. Build with make -f native/Makefile")
    if shutil.which("ldd"):
        result = subprocess.run(["ldd", *programs], env={**os.environ, "LC_ALL": "C"},
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        missing = sorted({row.strip() for row in result.stdout.splitlines() if "not found" in row})
        if missing:
            raise RuntimeError("Missing native dependencies. Install the matching libraries or "
                               "set LD_LIBRARY_PATH to their directory. " + ", ".join(missing))


def measure(args):
    guard(args.split, args.final_eval)
    dest, models = args.folder, args.models
    scores = np.load(dest / "votes.npy", mmap_mode="r", allow_pickle=False)
    jobs = args.jobs
    if not len(scores):
        np.save(dest / "valid.npy", np.empty(0, bool))
        np.save(dest / "local.npy", np.empty((0, 64), "f"))
        np.save(dest / "measurements.npy", np.empty((0, len(columns())), "f"))
        (dest / "columns.json").write_text(json.dumps(columns()) + "\n")
        return pack(dest, args.split, args.final_eval)
    check_native(args.native)
    with TemporaryDirectory(dir=dest) as tempdir:
        temp = Path(tempdir)
        describe(dest, models, scores[:, [1, 3, 4]], temp)
        shared = [models / "bitext", models / "lexical", models / "forward", models / "channel",
                  temp / "pairs"]
        tasks = {
            "matching": ["matching", *shared, temp / "matching.bin", jobs, models / "matching"],
            "lexical": ["likelihood", *shared, temp / "lexical.bin", jobs],
            "local": ["local", models / "bitext", models / "branches", temp / "local",
                      temp / "edits", temp / "local.bin", jobs],
        }
        for lm in LMS:
            matched = lm in ("small", "news")
            tasks[lm] = ["news" if matched else "window", models / (lm + ".klm"), int(lm == "reverse"),
                         temp / ("true" if matched else "surface"), temp / (lm + ".bin"), jobs, 0]

        def compute(key):
            if key == "printable":
                printable(dest, args.cache, jobs)
            else:
                binary, *argv = tasks[key]
                subprocess.run([args.native / binary, *map(str, argv)], check=True)
            print("Computed", key, flush=True)

        with ThreadPoolExecutor(args.concurrent) as pool:
            list(pool.map(compute, [*tasks, "printable"]))

        def read(key, width):
            return np.memmap(temp / (key + ".bin"), dtype="f", mode="r").reshape(len(scores), width)

        parts = [scores, *(read(k, 30) for k in LMS), read("lexical", 24), read("matching", 52)]
        np.save(dest / "local.npy", read("local", 64))
        (dest / "columns.json").write_text(json.dumps(columns()) + "\n")
        np.save(dest / "measurements.npy", np.column_stack(parts))
        del parts  # Release file mappings before removing their directory on network filesystems.
    pack(dest, args.split, args.final_eval)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["fit", "input", "validation", "test"])
    p.add_argument("models", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--native", type=Path, default=Path("work/native"))
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--concurrent", type=int, default=1)
    p.add_argument("--final-eval", action="store_true")
    measure(p.parse_args())
