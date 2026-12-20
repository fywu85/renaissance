"""Make phrase edit proposals, vote features and optional training labels from Moses lists."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from itertools import groupby
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from evaluate import guard, segments, tokenize
from menus import boundary, grams, local, spans, splice

SCHEMA = "moses-phrase-v1"


def lists(prefix, cache):
    raw = Path(str(prefix) + ".de").read_bytes()
    tok = segments(tokenize(raw, cache))

    def rows():
        with Path(str(prefix) + ".nbest").open(encoding="utf-8") as f:
            for line, text, words in zip(f, segments(raw), tok, strict=True):
                fields = line.split("|||")
                if len(fields) != 5:
                    raise ValueError("Need Moses phrase segmentation in the n-best list")
                i, decoder, _, score, links = fields
                yield int(i), text, words.split(), float(score), decoder.split(), links.split()

    for i, (key, group) in enumerate(groupby(rows(), lambda r: r[0])):
        if i != key:
            raise ValueError("Expected consecutive sentence IDs starting at zero")
        yield list(group)


def interval(value):
    bits = value.split("-")
    return int(bits[0]), int(bits[-1]) + 1


def blocks(row):
    """Map one phrase or two adjacent phrases in either order to their English interval."""
    _, _, words, _, original, links = row
    if len(words) != len(original):
        return
    parts = [tuple(map(interval, edge.split("="))) for edge in links]
    for j, ((a, b), (i, k)) in enumerate(parts):
        if not (0 <= i < k <= len(words)):
            raise ValueError("Invalid Moses target offsets")
        # Use only positions that can be verified after detruecasing and retokenization.
        if any(x.casefold() != y.casefold() for x, y in zip(words[i:k], original[i:k], strict=True)):
            continue
        yield (a, b), i, k
        if not j:
            continue
        (c, d), (left, right) = parts[j - 1]
        if right == i and (a == d or b == c) and max(b, d) - min(a, c) <= 8:
            if all(x.casefold() == y.casefold()
                   for x, y in zip(words[left:i], original[left:i], strict=True)):
                yield (min(a, c), max(b, d)), left, k


def copies(words):
    """A separate event for each occurrence of the same n-gram, as in clipped BLEU."""
    return {(g, k) for g, count in grams(words).items() for k in range(count)}


def orders(events):
    result = [0] * 4
    for g, _ in events:
        result[len(g) - 1] += 1
    return result


def pool(systems):
    donor = defaultdict(Counter)
    support = Counter()
    candidates = []
    expected_length = 0.
    for system in systems:
        top = max(row[3] for row in system)
        mass = [math.exp(row[3] - top) for row in system]
        total = sum(mass) * len(systems)
        for row, weight in zip(system, mass, strict=True):
            p = weight / total
            words = row[2]
            events = copies(words)
            expected_length += p * len(words)
            for event in events:
                support[event] += p
            for source, i, end in blocks(row):
                donor[source][tuple(words[i:end])] += p
            candidates.append((row, events))

    def expected(item):
        row, events = item
        length = max(1, len(row[2]))
        evidence = [1.] * 4
        for g, k in sorted(events):
            evidence[len(g) - 1] += support[g, k]
        score = sum(math.log(v / (1 + max(0, length - n))) for n, v in enumerate(evidence))
        return min(0., 1 - expected_length / length) + score / 4

    return max(candidates, key=expected), support, donor


def propose(row, donor):
    _, text, words, *_ = row
    where = spans(text, words)
    result = {}
    for source, a, b in blocks(row):
        old = tuple(words[a:b])
        for phrase, mass in donor[source].items():
            left, stop, end = boundary(old, phrase)
            if old == phrase or abs(stop - end) > 5:
                continue
            i, m, n = a + left, stop - left, end - left
            patch = list(phrase[left:end])
            raw = splice(text, words, where, i, m, patch)
            if raw is None:
                continue
            new = words[:i] + patch + words[i + m:]
            # Collapse the same printed proposal reached by two derivations.
            if raw not in result or mass > result[raw][2]:
                result[raw] = (new, (i, m, n), mass, donor[source][old])
    return result


def context(words, i, size, support):
    values = [[] for _ in range(4)]
    for g, freq in local(words, i, size).items():
        values[len(g) - 1].extend([support[g, 0]] * freq)
    return [v for col in values for v in (len(col), min(col, default=0.), sum(col))]


def measure(job):
    systems, answer = job
    (row, current), support, donor = pool(systems)
    _, text, words, *_ = row
    menu = [(text, " ".join(words))]
    reference = copies(answer.split()) if answer is not None else None
    base = orders(current & reference) if reference is not None else None
    rows = []
    for raw, (new, coord, mass, earlier) in propose(row, donor).items():
        i, m, n = coord
        old_part, patch = words[i:i + m], new[i:i + n]
        events = copies(new)
        lost, gained = current - events, events - current
        counts = [orders(lost), orders(gained)]
        fixed = [len(words), i, len(words) - i - m, m, n, n - m, sum(map(len, old_part)),
                 sum(w.istitle() for w in old_part), m == 0, n == 0, i == 0, i + m == len(words),
                 sum(words.count(w) > 1 for w in old_part)]
        varying = [sum(map(len, patch)), sum(w.istitle() for w in patch),
                   sum(new.count(w) > 1 for w in patch), mass, earlier, mass - earlier]
        for side in (lost, gained):
            values = [[] for _ in range(4)]
            for g, k in sorted(side):
                values[len(g) - 1].append(support[g, k])
            for col in values:
                varying.extend([len(col), sum(col), sum(p > 1 - 1e-8 for p in col)])
        before = context(words, i, m, support)
        after = context(new, i, n, support)
        label = None
        if reference is not None:
            label = np.subtract(orders(events & reference), base).tolist()
        rows.append((coord, counts, fixed, varying, before, after, label))
        menu.append((raw, " ".join(new)))
    return menu, rows, base


def jobs(args):
    n = len(segments(args.source.read_bytes()))
    answers = (segments(tokenize(args.answers.read_bytes(), args.cache))
               if args.answers else [None] * n)
    for _, answer, *systems in zip(range(n), answers, *(lists(p, args.cache) for p in args.lists),
                                   strict=True):
        yield systems, answer


def prepare(args):
    guard(args.split, args.final_eval)
    if (args.answers is not None) != (args.split == "fit"):
        raise ValueError("German answers are required for fit and prohibited for prediction")
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=False)
    offset, base, rows, drafts, raw, expected = [0], [], [], [], [], []
    with gzip.open(folder / "options.gz", "wt", encoding="utf-8") as f, Pool(args.jobs) as workers:
        for menu, records, matches in workers.imap(measure, jobs(args), chunksize=12):
            f.write(json.dumps(menu, ensure_ascii=False) + "\n")
            drafts.append(menu[0][0])
            raw.extend(text for text, _ in menu[1:])
            expected.extend(tokens for _, tokens in menu[1:])
            rows.extend(records)
            base.append(matches)
            offset.append(len(rows))
    valid = np.zeros(len(rows), dtype=bool)
    if raw:
        printed = segments(tokenize(("\n".join(raw) + "\n").encode(), args.cache))
        valid[:] = [a == b for a, b in zip(printed, expected, strict=True)]
    values = dict(offset=np.array(offset), valid=valid, schema=np.array(SCHEMA))
    layout = dict(coord=(3,), counts=(2, 4), shared=(13,), varying=(30,), before=(12,), after=(12,))
    for j, (name, shape) in enumerate(layout.items()):
        values[name] = np.asarray([r[j] for r in rows], "i" if j < 2 else "f").reshape(-1, *shape)
    if args.answers:
        values.update(base=np.asarray(base, "i"), labels=np.asarray([r[-1] for r in rows], "i").reshape(-1, 4))
    np.savez(folder / "features.npz", **values)
    (folder / "draft.de").write_text("\n".join(drafts) + "\n", encoding="utf-8")
    print(json.dumps(dict(sentences=len(base), proposals=len(rows), valid=int(valid.sum()))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["fit", "input", "validation", "test"])
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("lists", nargs="+", type=Path)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("work/scorer"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--final-eval", action="store_true")
    prepare(parser.parse_args())
