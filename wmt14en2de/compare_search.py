"""Check generated rankings independently of the earlier consensus anchor."""

import argparse
from contextlib import ExitStack
import gzip
from itertools import islice
import json
from pathlib import Path

from evaluate import guard
from release import check_data
from search import SEARCH


def compare(expected, candidate, family=None, prefix=None):
    names = list(SEARCH)
    indices = list(range(len(names))) if family is None else [names.index(family)]
    count = [0] * len(indices)
    changed = [0] * len(indices)
    scores = [0] * len(indices)
    n = 0
    with ExitStack() as stack:

        def rows(path, name):
            return (
                json.loads(row)
                for row in stack.enter_context(gzip.open(path / (name + ".jsonl.gz"), "rb"))
            )

        reference = zip(rows(expected, "printed"), rows(expected, "mass"), strict=True)
        observed = zip(rows(candidate, "printed"), rows(candidate, "mass"), strict=True)
        for ((_, ref), p), ((_, actual), q) in zip(islice(reference, prefix), observed, strict=True):
            if (
                len(ref) != len(names)
                or len(p) != len(names)
                or len(actual) != len(indices)
                or len(q) != len(indices)
            ):
                raise ValueError("Unexpected number of decoder families")
            n += 1
            for j, i in enumerate(indices):
                count[j] += len(actual[j])
                changed[j] += actual[j] != ref[i]
                scores[j] += q[j] != p[i]
    if n == 0 or (prefix and n != prefix):
        raise ValueError("Different number of input sentences")
    for j, i in enumerate(indices):
        print(
            names[i],
            n,
            "sentences",
            count[j],
            "ranks",
            changed[j],
            "different lists",
            scores[j],
            "different mass vectors",
        )
    if any(changed) or any(scores):
        raise ValueError("Decoded translations or probabilities differ from the archive")
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("fit", "validation", "test"))
    p.add_argument("candidate", type=Path)
    p.add_argument("--family", choices=SEARCH)
    p.add_argument("--prefix", type=int, help="Compare the first N validation sentences")
    p.add_argument("--final-eval", action="store_true")
    a = p.parse_args()
    guard(a.split, a.final_eval)
    if a.prefix is not None and (a.split != "validation" or a.prefix < 1):
        p.error("Use a positive prefix only for a validation smoke test")
    check_data(a.root, a.split, a.final_eval, search=True)
    compare(a.root / "search" / a.split, a.candidate, a.family, a.prefix)
