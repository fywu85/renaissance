"""Compare supplied files to the recorded expanded run without printing segment text."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from evaluate import guard


def digest(path):
    sha = hashlib.sha256()
    with (gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")) as source:
        for chunk in iter(lambda: source.read(1 << 22), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify(group, path, split=None, final_eval=False):
    guard(split, final_eval)
    reference = json.loads(Path(__file__).with_name("reference.json").read_bytes())
    per_split = group in ("printed", "inputs", "decisions", "batch")
    if per_split != bool(split):
        raise ValueError("Use --split only for printed, inputs, decisions or batch")
    if per_split and split not in reference[group]:
        raise ValueError(f"No recorded {group} for {split}")
    expected = reference[group][split] if split else reference[group]
    if group == "printed":
        expected = {path.name: expected}
        path = path.parent
    failed = []
    for name, wanted in expected.items():
        if not (path / name).is_file():
            failed.append(f"missing {name}")
        elif digest(path / name) != wanted:
            failed.append(f"different {name}")
    if failed:
        raise ValueError("\n".join(failed))
    print(f"Matched {len(expected)} {group} file(s)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["domains", "bitext", "models", "printed", "inputs", "batch",
                                     "full", "period", "mira", "decisions"])
    p.add_argument("path", type=Path)
    p.add_argument("--split", choices=["fit", "validation", "test"])
    p.add_argument("--final-eval", action="store_true")
    a = p.parse_args()
    verify(a.group, a.path, a.split, a.final_eval)
