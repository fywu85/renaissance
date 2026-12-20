"""Small trainable two-channel Fisher example. Its weights cannot replace the Cohort model."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax

from features import CHANNELS, descriptors, encode, project, unit_rows
from sift import CFG


def diagonal_gmm(x, rng, k=8):
    """Twelve EM steps, with a positive floor for each diagonal variance."""
    x = x.astype(float)
    mu = x[rng.choice(len(x), k, replace=False)]
    scale = np.maximum(x.var(0), 1.0e-6)
    var = np.tile(scale, (k, 1))
    prior = np.full(k, 1.0 / k)
    for _ in range(12):
        ll = np.stack([((x - m) ** 2 / s).sum(1) for m, s in zip(mu, var, strict=True)], axis=1)
        a = softmax(np.log(prior) - 0.5 * (ll + np.log(var).sum(1)), axis=1)
        count = a.sum(0).clip(min=1.0e-10)
        mu = (a.T @ x) / count[:, None]
        var = np.maximum((a.T @ (x * x)) / count[:, None] - mu**2, 1.0e-3 * scale)
        prior = count / count.sum()
    return [np.ascontiguousarray(v, dtype=np.float32) for v in (mu, var, prior)]


def train(paths):
    """Sample training patches, fit two PCAs and GMMs, then ridge on the linear gallery kernel."""
    words, labels = np.unique([p.parent.name for p in paths], return_inverse=True)
    if len(words) < 2:
        raise ValueError("Expected at least two class directories")
    rng = np.random.default_rng(2012)
    samples = []
    for path in paths:
        data = descriptors(path, CFG)
        n = len(data[-1])
        take = rng.choice(n, min(n, 128), replace=False)
        samples.append([x[take] for x in data])
    sift, color, xy = [np.concatenate(v) for v in zip(*samples, strict=True)]
    if len(xy) < 16:
        raise ValueError("Supply more training patches")
    arrays = {}
    for name, x in zip(CHANNELS, (sift, color), strict=True):
        center = x.mean(0)
        arrays[name + "_center"] = center
        h = (x - center).astype(float)
        basis = np.linalg.eigh(h.T @ h)[1][:, -16:]
        arrays[name + "_projection"] = np.ascontiguousarray(basis, np.float32)
        gmm = diagonal_gmm(project(x, xy, arrays, name), rng)
        arrays.update(
            zip([name + "_" + k for k in ("means", "variances", "priors")], gmm, strict=True)
        )
    bank = unit_rows(np.stack([encode(p, CFG, arrays) for p in paths])).astype(float)
    targets = np.eye(len(words))[labels]
    coefs = np.linalg.solve(bank @ bank.T + 0.1 * np.eye(len(paths)), targets)
    return dict(**arrays, words=words, bank=bank, coefs=coefs)


def predict(arrays, image):
    query = unit_rows(encode(image, CFG, arrays)[None])[0]
    score = (query @ arrays["bank"].T) @ arrays["coefs"]
    return arrays["words"][np.argsort(-score, kind="stable")[:5]].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    for cmd in ("train", "predict"):
        p = sub.add_parser(cmd)
        p.add_argument("model", type=Path)
        p.add_argument("source", type=Path)
    args = ap.parse_args()
    if args.action == "train":
        if args.model.exists() or args.model.is_symlink() or not args.model.parent.is_dir():
            ap.error("Use a new model path in an existing directory")
        paths = sorted(
            p for p in args.source.glob("*/*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        model = train(paths)
        with args.model.open("xb") as f:
            np.savez(f, **model)
    else:
        with np.load(args.model, allow_pickle=False) as model:
            print(*predict(model, args.source))


if __name__ == "__main__":
    main()
