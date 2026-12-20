"""Prepare five ranked lists per sentence, starting from detokenized German."""

import argparse
import gzip
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby, islice
from pathlib import Path

from evaluate import OLD, guard, scripts, segments, tokenize


def moses(prefix):
    """Read ranks and detokenized words. No decoder weights or segmentations are needed."""
    def sentences():
        with Path(str(prefix) + ".de").open(encoding="utf-8") as de, \
                Path(str(prefix) + ".nbest").open(encoding="utf-8") as table:
            for text, row in zip(de, table, strict=True):
                index, sep, _ = row.partition("|||")
                if not sep:
                    raise ValueError("Expected a Moses n-best list")
                yield int(index), text.rstrip("\n")

    for i, (sid, rows) in enumerate(groupby(sentences(), lambda r: r[0])):
        if sid != i:
            raise ValueError("Expected consecutive sentence IDs starting at zero")
        yield [text for _, text in rows]


def rank(systems, anchor=None):
    """Intern printed strings in first appearance order. Preserve all repeated rank votes."""
    if len(systems) != 5:
        raise ValueError("Five rankings required")
    seen = {} if anchor is None else {anchor: 0}
    rankings = []
    for system in systems:
        if not isinstance(system, list) or not system:
            raise ValueError("Missing ranked translations")
        rankings.append([seen.setdefault(text, len(seen)) for text in system])
    if any(not text.strip() or "\n" in text or "\r" in text for text in seen):
        raise ValueError("Each translation must occupy one nonempty line")
    return list(seen), rankings


def inputs(args):
    if args.printed:
        if args.prefixes:
            raise ValueError("Choose either printed rankings or Moses prefixes")
        with gzip.open(args.printed, "rb") as f:
            for line in f:
                anchor, systems = json.loads(line)
                yield systems[0][0], rank(systems, anchor)
    else:
        if len(args.prefixes) != 5:
            raise ValueError("Five list prefixes required")
        for systems in zip(*(moses(p) for p in args.prefixes), strict=True):
            yield systems[0][0], rank(systems)


def encode(batch, cache):
    text = "\n".join(s for _, (forms, _) in batch for s in forms)
    tokens = iter(segments(tokenize((text + "\n").encode(), cache)))
    rows = []
    for first, (forms, rankings) in batch:
        values = list(islice(tokens, len(forms)))
        if len(values) != len(forms) or not all(values):
            raise ValueError("Missing scoring tokens")
        item = json.dumps([values, rankings], ensure_ascii=False, separators=(",", ":"))
        rows.append((first, item))
    if next(tokens, None) is not None:
        raise ValueError("Tokenizer changed line count")
    return rows


def convert(args):
    guard(args.split, args.final_eval)
    if (args.split == "fit") != bool(args.answers) or (args.answers and args.prior):
        raise ValueError("Provide answers for fit only and an optional prior at inference")
    dest = args.output
    dest.mkdir(parents=True)
    n = len(segments(args.source.read_bytes()))
    shutil.copyfile(args.source, dest / "input.en")
    for path, name in [(args.answers, "answers.tok.de"), (args.prior, "prior.de"),
                       (args.draft, "draft.de")]:
        if not path:
            continue
        data = path.read_bytes()
        if len(segments(data)) != n:
            raise ValueError(f"Wrong number of segments in {path}")
        (dest / name).write_bytes(tokenize(data, args.cache) if name == "answers.tok.de" else data)
    scripts(args.cache, OLD)
    rows = inputs(args)
    batches = iter(lambda: list(islice(rows, 32)), [])
    first = []
    with gzip.open(dest / "lists.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as out:
        with ThreadPoolExecutor(args.jobs) as pool:
            while group := list(islice(batches, args.jobs)):
                for block in pool.map(lambda b: encode(b, args.cache), group):
                    for best, line in block:
                        first.append(best)
                        out.write(line + "\n")
    if len(first) != n:
        raise ValueError(f"Expected {n} lists, got {len(first)}")
    if not args.draft:
        (dest / "draft.de").write_text("\n".join(first) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["fit", "input", "validation", "test"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("prefixes", type=Path, nargs="*", help="Five list prefixes in fixed order")
    p.add_argument("--printed", type=Path, help="Alternatively, a gzip JSON Lines file of ranked text")
    p.add_argument("--answers", type=Path, help="Detokenized German training translations")
    p.add_argument("--draft", type=Path, help="Defaults to the first system's best hypotheses")
    p.add_argument("--prior", type=Path, help="Optional translations to preserve during inference")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--final-eval", action="store_true")
    convert(p.parse_args())
