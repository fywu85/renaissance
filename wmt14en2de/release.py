"""Check and replay the released Cautious model, with optional earlier-news refitting."""
import argparse
import hashlib
import json
from pathlib import Path

from evaluate import evaluate, guard
from run import translate
from verify import digest

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "validation": "2bbb2fe0e44fe6576c136142d593c39907213af0a503b6e155709cb1eb0fd6e2",
    "test": "befd2b47029d946aa7b9bd39d760c4783ce3f8f4a43c1dddd3e6c90ca5f21338",
}


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(root, names):
    published = json.loads((HERE / "checkpoint.json").read_bytes())
    for name in names:
        size, expected = published[name]
        path = root / name
        if not path.is_file() or path.stat().st_size != size or checksum(path) != expected:
            raise ValueError(f"Missing or changed checkpoint file {name}")
    print(f"Verified {len(names)} checkpoint files", flush=True)


def check_data(root, split, final_eval=False, search=False):
    guard(split, final_eval)
    prefix = f"search/{split}" if search else f"selector/{split}"
    if search:
        verify(root, [f"{prefix}/{name}" for name in ("printed.jsonl.gz", "mass.jsonl.gz", "draft.de")])
        reference = json.loads((HERE / "reference.json").read_bytes())
        if (digest(root / prefix / "printed.jsonl.gz") != reference["printed"][split]
                or digest(root / prefix / "draft.de") != reference["inputs"][split]["draft.de"]):
            raise ValueError("Inconsistent archived search")
    else:
        names = ["features.npz"]
        if split != "fit":
            names.extend(["options.gz", "prior.de"])
        verify(root, [f"{prefix}/{name}" for name in names])


def replay(root, split, dest, cache, workers=1, model_path=None, score=True, final_eval=False):
    guard(split, final_eval)
    if split not in EXPECTED:
        raise ValueError("Choose validation or test for translation")
    check_data(root, split, final_eval)
    if model_path is None:
        verify(root, ["selector.json"])
        model_path = root / "selector.json"
    import numpy as np
    folder = root / "selector" / split
    with np.load(folder / "features.npz", allow_pickle=False) as batch:
        data, choices = translate(folder, batch, json.loads(model_path.read_bytes()), cache, workers)
    actual = hashlib.sha256(data).hexdigest()
    if actual != EXPECTED[split]:
        raise ValueError(f"Different {split} German output SHA-256 {actual}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(json.dumps(dict(sentences=len(choices), changed=int((choices >= 0).sum()), sha256=actual)))
    if score:
        print(json.dumps(evaluate(data, cache, split, final_eval), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Unpacked checkpoint directory containing selector.json")
    p.add_argument("split", choices=["fit", "validation", "test"])
    p.add_argument("--output", type=Path, help="New refitted model or translated German file")
    p.add_argument("--model", type=Path, help="Replay a local refit in place of the released model")
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    p.add_argument("--final-eval", action="store_true")
    p.add_argument("--verify-search", action="store_true", help="Additionally check the upstream rankings")
    p.add_argument("--check-only", action="store_true", help="Offline integrity check without scoring")
    p.add_argument("--skip-score", action="store_true", help="Check translations without reading references")
    a = p.parse_args()
    guard(a.split, a.final_eval)
    if a.verify_search:
        check_data(a.root, a.split, a.final_eval, search=True)
    if a.check_only:
        check_data(a.root, a.split, a.final_eval)
        verify(a.root, ["selector.json"])
        return
    if not a.output:
        p.error("Use --output with an unused path")
    if a.output.exists():
        p.error("Choose a fresh output path")
    if a.split == "fit":
        if a.model:
            p.error("--model is for inference")
        from cautious import fit
        import numpy as np
        check_data(a.root, "fit")
        with np.load(a.root / "selector/fit/features.npz", allow_pickle=False) as batch:
            model = fit(batch, a.workers)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(model, allow_nan=False, separators=(",", ":")) + "\n")
    else:
        replay(a.root, a.split, a.output, a.cache, a.workers, a.model, not a.skip_score, a.final_eval)


if __name__ == "__main__":
    main()
