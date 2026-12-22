"""Check optional checkpoint groups before loading numerical data."""

import argparse
import json
from pathlib import Path

from evaluate import guard
from release import checksum


def verify(root, bundle, split=None, final_eval=False):
    guard(split, final_eval)
    if bundle not in ("ensemble", "decoders") or (bundle == "ensemble") != bool(split):
        raise ValueError("Specify a split only for the ensemble")
    index = json.loads(Path(__file__).with_name(bundle + ".json").read_bytes())
    count = size = 0
    for key, (length, expected) in index.items():
        if split and len(key.split("/")) == 3 and key.split("/")[1] != split:
            continue
        path = root / key
        if not path.is_file() or path.stat().st_size != length or checksum(path) != expected:
            raise ValueError(f"Missing or changed {key}")
        count += 1
        size += length
    print(f"Verified {count} {bundle} files ({size:,} bytes)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("bundle", choices=("decoders", "ensemble"))
    p.add_argument("--split", choices=("fit", "validation", "test"))
    p.add_argument("--final-eval", action="store_true")
    a = p.parse_args()
    verify(a.root, a.bundle, a.split, a.final_eval)
