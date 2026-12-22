"""Refit the final score calibration on the original training-query measurements."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits

from calibration import Calibration, design, evidence, standard
from weights import Weights


def measurements(weights, patch, gallery, proposals, multiview):
    """Join training-only inputs by photograph, with a common sorted WNID order."""
    with np.load(patch, allow_pickle=False) as d:
        photos, words, labels, p = (d[k] for k in ("photos", "words", "labels", "patch"))
    n = len(photos)
    if (
        n != 3607
        or len(set(photos)) != n
        or words.shape != (1000,)
        or labels.shape != (n,)
        or set(labels) != set(range(len(words)))
        or p.shape != (n, 1000)
        or not all(name.startswith("train/" + w + "/") for name, w in zip(photos, words[labels]))
    ):
        raise ValueError("Invalid training roles or class indexing")
    with np.load(gallery, allow_pickle=False) as d:
        np.testing.assert_array_equal(photos, d["photos"])
        np.testing.assert_array_equal(words, d["classes"])
        # The historical tables also stored three unused auxiliary orders.
        support = d["support"]
        if support.shape == (7, n, 1000):
            support = support[[0, 1, 3, 6]]
        if support.shape != (4, n, 1000):
            raise ValueError("Expected Complete, Adaptive, Mean and Joint gallery terms")
        terms = support.transpose(1, 2, 0)
    with np.load(proposals, allow_pickle=False) as d:
        np.testing.assert_array_equal(photos, d["names"])
        np.testing.assert_array_equal(words, d["classes"])
        candidates, stats = d["hundred"], d["stats"]
    with np.load(multiview, allow_pickle=False) as d:
        np.testing.assert_array_equal(words, d["classes"])
        positions = {name: i for i, name in enumerate(d["names"])}
        if len(positions) != len(d["names"]):
            raise ValueError("Duplicated multiview photo")
        v = d["parent"][[positions[name] for name in photos]]
    raw = np.stack(
        [evidence(v[i], candidates[i], stats[i], p[i], terms[i], weights) for i in range(n)]
    )
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite training measurements")
    return raw, labels, words


def backgrounds(z, y):
    """Mean and population SD among other classes. Downdate each fit row when eligible."""
    include = np.arange(z.shape[1])[None, :] != y[:, None]
    n = include.sum(0)[:, None]
    if n.min() < 3:
        raise ValueError("Too few negatives to leave one out")
    total = np.einsum("nc,ncd->cd", include, z)
    square = np.einsum("nc,ncd,ncd->cd", include, z, z)
    mean = total / n
    sd = np.sqrt(square / n - mean**2)
    mask = include[:, :, None]
    reduced = n - mask
    leave_mean = (total - mask * z) / reduced
    leave_sd = np.sqrt((square - mask * z**2) / reduced - leave_mean**2)
    if not (sd.min() > 0 and leave_sd.min() > 0):
        raise ValueError("Degenerate background distribution")
    return mean, sd, leave_mean, leave_sd


def objective(x, y, beta, hessian=True):
    """Sum negative log likelihood and half the squared standardized slope norm."""
    f = 0.5 * (beta @ beta)
    grad = beta.copy()
    h = np.eye(len(beta)) if hessian else None
    for j in range(0, len(x), 128):
        u = x[j : j + 128]
        row = np.arange(len(u))
        target = y[j : j + len(u)]
        score = u @ beta
        f += (logsumexp(score, axis=1) - score[row, target]).sum()
        prob = softmax(score, axis=1)
        if hessian:
            avg = (prob[:, None, :] @ u)[:, 0]
            flat = u.reshape(-1, len(beta))
            h += flat.T @ (flat * prob.reshape(-1, 1)) - avg.T @ avg
        prob[row, target] -= 1.0
        grad += np.einsum("ijk,ij->k", u, prob)
    return f, grad, h


def solve(x, y):
    """Newton iterations with backtracking. Takes ownership of x."""
    x -= x.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(x * x, axis=(0, 1)))
    if not scale.min() > 1.0e-10:
        raise ValueError("Constant score column")
    x /= scale
    beta = np.zeros(x.shape[2])
    for i in range(51):
        f, g, h = objective(x, y, beta)
        residual = np.max(abs(g))
        if residual < 1.0e-6:
            return beta / scale, i, residual
        step = np.linalg.solve(h, -g)
        for power in range(50):
            rate = 0.5**power
            trial = beta + rate * step
            v, grad, _ = objective(x, y, trial, hessian=False)
            if v <= f + 1.0e-4 * rate * (step @ g) or (
                v <= f + 1.0e-9 and np.max(abs(grad)) < residual
            ):
                beta = trial
                break
        else:
            raise ArithmeticError("Line search failed")
    raise ArithmeticError("Newton iteration did not converge")


def fit(raw, y, kernel):
    mean, sd, b, s = backgrounds(standard(raw[:, :, 4:]), y)
    x = np.stack([design(row, kernel, m, a) for row, m, a in zip(raw, b, s, strict=True)])
    del b, s
    beta, steps, error = solve(x, y)
    print(f"{steps} Newton steps, max absolute gradient {error:.3g}")
    return dict(mean=mean, sd=sd, beta=beta)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-sha256", help="Digest printed by train.py for a local fit")
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--patch", required=True, type=Path)
    p.add_argument("--gallery", required=True, type=Path)
    p.add_argument("--proposals", required=True, type=Path)
    p.add_argument("--multiview", required=True, type=Path)
    p.add_argument("--output", type=Path, help="Save the refitted head to a new NPZ file")
    a = p.parse_args()
    if a.output and a.output.exists():
        p.error("Use a new output file")
    weights = Weights(a.weights, expected=a.manifest_sha256)
    params = weights.json("results/classical-studies/prototype-fusion/model.json")["support"]
    reference = Calibration(weights)
    raw, labels, words = measurements(params, a.patch, a.gallery, a.proposals, a.multiview)
    np.testing.assert_array_equal(words, reference.words)
    result = fit(raw, labels, reference.kernel)
    for k, known in (("mean", reference.mean), ("sd", reference.sd), ("beta", reference.beta)):
        print(f"{k} max absolute error {np.max(abs(result[k] - known)):.4g}")
        np.testing.assert_allclose(result[k], known, rtol=0.0, atol=1.0e-7)
    if a.output:
        with a.output.open("xb") as out:
            np.savez(out, words=words, **result)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
