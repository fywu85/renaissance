"""Check optional checkpoint groups before loading numerical data."""

import argparse
import json
from pathlib import Path

from evaluate import guard
from release import checksum


PARTS = {
    "classes": {"class-operations", "classes", "distributional", "reverse-word-classes", "within-class"},
    "factored": {"factored"},
    "evidence": {"evidence"},
    "phrase": {
        "phrase",
        "phrase-reverse",
        "phrase-hier-mslr",
        "phrase-reverse-operations",
        "phrase-subwords",
    },
    "grammar": {"hiero"},
    "operations": {"osm", "reverse-operations"},
    "parallel": {"parallel"},
}


def verify(root, bundle, split=None, final_eval=False, part=None):
    guard(split, final_eval)
    if bundle not in ("ensemble", "decoders") or (bundle == "ensemble") != bool(split):
        raise ValueError("Specify a split only for the ensemble")
    index = json.loads(Path(__file__).with_name(bundle + ".json").read_bytes())
    if part is not None and (bundle != "decoders" or part not in PARTS):
        raise ValueError("Use a valid --part only for decoder models")
    count = size = 0
    for key, (length, expected) in index.items():
        if split and len(key.split("/")) == 3 and key.split("/")[1] != split:
            continue
        if part and key.split("/")[1] not in PARTS[part]:
            continue
        path = root / key
        if not path.is_file() or path.stat().st_size != length or checksum(path) != expected:
            raise ValueError(f"Missing or changed {key}")
        count += 1
        size += length
    if not count:
        raise ValueError("Empty artifact group")
    print(f"Verified {count} {bundle} files ({size:,} bytes)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("bundle", choices=("decoders", "ensemble"))
    p.add_argument("--split", choices=("fit", "validation", "test"))
    p.add_argument("--final-eval", action="store_true")
    p.add_argument("--part", choices=list(PARTS), help="Check just this subset after retraining")
    a = p.parse_args()
    verify(a.root, a.bundle, a.split, a.final_eval, a.part)
