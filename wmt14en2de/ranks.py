"""Turn five aligned Moses searches into the input format for expanded proposals."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

from evaluate import guard, segments, tokenize
from prepare import lists


def rank(systems):
    """Deduplicate surface forms across searches while retaining every rank within a list."""
    seen = {}
    rankings = []
    for system in systems:
        if not system:
            raise ValueError("Missing ranked translations")
        ids = []
        for words in system:
            form = " ".join(words)
            if not form:
                raise ValueError("Empty ranked translation")
            ids.append(seen.setdefault(form, len(seen)))
        rankings.append(ids)
    if len(rankings) != 5:
        raise ValueError("Five rankings required")
    return list(seen), rankings


def convert(args):
    guard(args.split, args.final_eval)
    if (args.split == "fit") != bool(args.answers) or (args.answers and args.prior):
        raise ValueError("Provide training answers for fit only and an optional prior at inference")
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
        (dest / name).write_bytes(tokenize(data, args.cache) if path == args.answers else data)
    searches = [lists(p, args.cache) for p in args.prefixes]
    first = []
    with gzip.open(dest / "lists.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as out:
        for _, *systems in zip(range(n), *searches, strict=True):
            first.append(systems[0][0][1])
            item = rank([[row[2] for row in system] for system in systems])
            out.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
    if not args.draft:
        (dest / "draft.de").write_text("\n".join(first) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["fit", "input", "validation", "test"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("prefixes", type=Path, nargs=5, help="List prefixes in fixed order")
    p.add_argument("--answers", type=Path, help="Detokenized German training translations")
    p.add_argument("--draft", type=Path, help="Defaults to the first system's best hypotheses")
    p.add_argument("--prior", type=Path, help="Optional translations to preserve during inference")
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--final-eval", action="store_true")
    convert(p.parse_args())
