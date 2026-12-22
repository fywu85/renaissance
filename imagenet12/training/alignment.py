"""Learn out-of-prefix Fisher score scales and transfer them using shared training photos."""

from io import BytesIO

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from features import encode
from photos import GLOBAL
from rankings import average
from sift import CFG, normalize_components
from training.sampling import paired_anchors
from training.solvers import platt
from training.store import slices
from views import reflected_pixels


def discriminant(scores, labels, shrinkage=0.5, ridge=1e-6):
    """Shrink pooled within-class covariance toward its diagonal in standardized units."""
    x = np.array(scores, dtype=float, copy=True, order="C")
    count = np.bincount(labels)
    if count.min() < 2 or not np.isfinite(x).all():
        raise ValueError("Insufficient observations for the score discriminant")
    center, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    x -= center
    x /= scale
    mean = np.zeros((len(count), x.shape[1]))
    np.add.at(mean, labels, x)
    mean /= count[:, None]
    for sl in slices(len(x), 1024):
        x[sl] -= mean[labels[sl]]
    pooled = x.T @ x / (len(labels) - len(count))
    v = pooled.diagonal()
    matrix = (1 - shrinkage) * pooled
    matrix.flat[:: len(v) + 1] += shrinkage * v + ridge * v.mean()
    w = cho_solve(cho_factor(matrix, lower=True), mean.T)
    bias = -0.5 * np.einsum("cd,dc->c", mean, w)
    w = w / scale[:, None]
    return w, bias - center @ w


def prefix_fit(scores, labels, keep):
    """Fit sigmoids on unseen rows. Remove duplicate content for the discriminant."""
    slope, offset = platt(scores, labels)
    w, b = discriminant(scores[keep] * slope + offset, labels[keep])
    return dict(slope=slope, offset=offset, discriminant_w=w, discriminant_b=b)


def anchor_moments(cache, order, w, b):
    n = 0
    sums = np.zeros(len(b))
    squares = np.zeros_like(sums)
    for i in order:
        z = (cache.read(cache.blocks[i]) @ w + b).astype(float)
        sums += z.sum(0)
        squares += np.einsum("ij,ij->j", z, z)
        n += len(z)
    mean = sums / n
    sd = np.sqrt(np.maximum(squares / n - mean**2, 0))
    sd[sd == 0] = 1
    return mean, sd


def prefix_model(cache, targets, rows, w, b):
    selected, keep, anchors = rows
    scores = np.empty((len(selected), len(b)), np.float32)
    for sl in slices(len(selected), 128):
        scores[sl] = cache.get(selected[sl]) @ w + b
    fit = prefix_fit(scores, targets[selected], keep)
    mean, sd = anchor_moments(cache, anchors, w, b)
    return dict(mean=mean, sd=sd, **fit)


def align(slope, offset, old_mean, old_sd, mean, sd):
    """Keep the classwise mean and SD of calibrated anchor margins fixed."""
    if not np.isfinite(sd).all() or np.any(sd <= 0):
        raise ValueError("Degenerate score scale")
    new = slope * old_sd / sd
    return new, offset + slope * old_mean - new * mean


def fold(cache, anchors, w, b, model):
    mean, sd = anchor_moments(cache, anchors, w, b)
    slope, offset = align(model["slope"], model["offset"], model["mean"], model["sd"], mean, sd)
    # The two-pass snapshot may still be in use by the six-pass solver.
    weights = np.empty_like(w)
    for sl in slices(len(w), 2048):
        weights[sl] = w[sl] * slope
    return weights, (b * slope + offset).astype(np.float32)


def transfer_views(run, biases):
    """Align the normalized and covariance SVMs across the two visual dictionaries."""
    rows = run.parts["dev"][paired_anchors(run)]
    encoder = run.cp.arrays(GLOBAL + "global-dictionary.npz")
    params = [
        (run.cp.array(GLOBAL + name + ".npy"), biases[name + "_bias"])
        for name in ("normalized_global", "full_covariance")
    ]

    def responses(blob):
        views = (blob, reflected_pixels(BytesIO(blob)).getvalue())
        x = normalize_components(np.stack([encode(view, CFG, encoder) for view in views]))
        scores = [x @ w + b for w, b in params]
        return np.stack([average(z[0], z[1]) for z in scores])

    data = run.features(run.split + "/alignment", rows, responses, step=32)
    scores = data.get(np.arange(len(rows)))
    mean = scores.mean(0, dtype=float)
    sd = scores.std(0, dtype=float)
    key = "view-anchors.npz"
    if run.split == "dev":
        run.work.save(key, dict(mean=mean, sd=sd))
    else:
        old = run.work.arrays(key)
        for i, name in enumerate(("gradient", "cov")):
            a, b = name + "_slope", name + "_offset"
            biases[a], biases[b] = align(
                biases[a], biases[b], old["mean"][i], old["sd"][i], mean[i], sd[i]
            )
    data.remove()
