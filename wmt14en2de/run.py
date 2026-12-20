"""Train the site and wording models, or translate from prepared phrase alternatives."""

import argparse
import json
from pathlib import Path

import numpy as np

from balance import allocate
from cautious import Sites, estimates, fit
from evaluate import guard, segments, tokenize
from menus import admissible, render


def translate(folder, batch, model, cache, workers=1):
    if "base" in batch or "labels" in batch:
        raise ValueError("Prediction inputs must exclude supervision")
    if str(batch["schema"]) != model["schema"]:
        raise ValueError("Feature schema differs from training")
    sites = Sites(batch)
    prior = None
    if (folder / "prior.de").is_file():
        raw = (folder / "prior.de").read_bytes()
        prior = list(zip(segments(raw), segments(tokenize(raw, cache)), strict=True))
        if len(prior) + 1 != len(sites.offset):
            raise ValueError("Different number of prior sentences")
    if sites.site is None:
        chosen = np.full(len(sites.offset) - 1, -1, dtype=int)
    else:
        allowed = admissible(folder, sites, prior)
        best, cost, regret, gain, loss = estimates(sites, model, workers).T
        utility = np.minimum(best - cost - regret, gain - loss)
        chosen = allocate(sites.offset, sites.change, allowed, utility)
    return render(folder, sites, prior, chosen), chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1, help="Concurrent tree ensembles (1 to 5)")
    cmds = p.add_subparsers(dest="action", required=True)
    train = cmds.add_parser("fit")
    train.add_argument("folder", type=Path)
    train.add_argument("model", type=Path)
    train.add_argument("--leaf", type=int, default=120, help="Minimum training rows in a leaf")
    predict = cmds.add_parser("translate")
    predict.add_argument("folder", type=Path)
    predict.add_argument("model", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--split", choices=["input", "validation", "test"], default="input")
    predict.add_argument("--final-eval", action="store_true")
    predict.add_argument("--cache", type=Path, default=Path("work/scorer"))
    args = p.parse_args()
    if not 1 <= args.workers <= 5:
        p.error("Choose one to five workers")
    if args.action == "translate":
        guard(args.split, args.final_eval)
    with np.load(args.folder / "features.npz", allow_pickle=False) as batch:
        if args.action == "fit":
            model = fit(batch, args.workers, args.leaf)
            args.model.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")
        else:
            model = json.loads(args.model.read_text())
            data, chosen = translate(args.folder, batch, model, args.cache, args.workers)
            args.output.write_bytes(data)
            print(json.dumps({"sentences": len(chosen), "changed": int((chosen >= 0).sum())}))


if __name__ == "__main__":
    main()
