"""Refit final ranking coefficients using only the 3,607 held training queries."""

import argparse
from pathlib import Path

import numpy as np
from calibration import TERMS
from fit import fit
from threadpoolctl import threadpool_limits


def train(folder):
    with np.load(folder / "queries.npz", allow_pickle=False) as batch:
        scores = batch["scores"]
        target = batch["target"]
    if (
        scores.shape != (3607, 1000, 10)
        or not np.isfinite(scores).all()
        or target.shape != (len(scores),)
        or not np.issubdtype(target.dtype, np.integer)
        or not np.array_equal(np.unique(target), np.arange(1000))
    ):
        raise ValueError("Invalid training measurements or targets")
    with np.load(folder / "calibration.npz", allow_pickle=False) as reference:
        if tuple(reference["columns"]) != TERMS:
            raise ValueError("Unexpected feature order")
        # The upstream class kernel is fixed. Use the deployed slopes and
        # normalization statistics only to check the fit after optimization.
        result = fit(scores, target, reference["k"])
        for key in ("mean", "sd", "beta"):
            expected = reference[key]
            np.testing.assert_allclose(result[key], expected, rtol=0, atol=1e-7)
            print(f"{key} max absolute error {np.max(abs(result[key] - expected)):.3g}")
        return dict(words=reference["words"], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="downloaded imagenet12-refit directory")
    parser.add_argument("--output", required=True, type=Path, help="new head for predict.py --refit")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    with threadpool_limits(1):
        result = train(args.folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez(stream, **result)


if __name__ == "__main__":
    main()
