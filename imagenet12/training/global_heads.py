"""Full-image Fisher SVMs, within-component whitening and landmark retrieval."""

import numpy as np
from scipy.linalg import eigh

from features import encode, unit_rows
from photos import GLOBAL, VOTE
from rankings import opponent
from sift import CFG, normalize_components
from training import alignment
from training.sampling import PREFIX_SHARDS, color_order
from training.solvers import svm
from training.store import slices


def group(x, channels=2, words=1024, width=66):
    return np.ascontiguousarray(
        x.reshape(len(x), channels, 2, words, width).transpose(1, 3, 0, 2, 4)
    ).reshape(channels * words, len(x), 2 * width)


def ungroup(x, channels=2, words=1024, width=66):
    return np.ascontiguousarray(
        x.reshape(channels, words, -1, 2, width).transpose(2, 0, 3, 1, 4)
    ).reshape(x.shape[1], -1)


def whiten(second, within):
    """Symmetric shrinkage whitening with preserved expected squared norm."""
    d = len(within)
    if np.trace(second) <= 1.0e-20:
        return np.eye(d)
    cov = (within + within.T) * 0.5
    ridge = 0.75 * cov / max(np.trace(cov) / d, 1.0e-15) + 0.25 * np.eye(d)
    s, v = np.linalg.eigh(ridge)
    w = (v * s**-0.5) @ v.T
    return w * np.sqrt(np.trace(second) / np.sum(second * (w @ w.T)))


def covariance(
    data, y, c, per_class=60, shards=1500, layout=(2, 1024, 66), seed=22418437, pool=None
):
    if pool is None:
        rng = np.random.default_rng([seed, 1])
        chosen = np.sort(rng.choice(len(y) // data.step, shards, replace=False))
        pool = (chosen[:, None] * data.step + np.arange(data.step)).ravel()
    rows = np.concatenate(
        [
            np.random.default_rng([seed, 2, k]).choice(
                pool[y[pool] == k], per_class, replace=False
            )
            for k in range(c)
        ]
    )
    channels, words, width = layout
    sums = np.zeros((c, 2 * channels * words * width))
    second = np.zeros((channels * words, 2 * width, 2 * width))
    selected = np.sort(rows)
    for sl in slices(len(rows), 256):
        ids = selected[sl]
        x = normalize_components(data.get(ids), *layout).astype(float)
        grouped = group(x, *layout)
        second += grouped.transpose(0, 2, 1) @ grouped
        np.add.at(sums, y[ids], x)
    means = group(sums / per_class, *layout)
    within = (second - per_class * (means.transpose(0, 2, 1) @ means)) / (len(rows) - c)
    return np.stack([whiten(a, b) for a, b in zip(second, within, strict=True)]).astype(np.float32)


def fold(weights, matrix, layout=(2, 1024, 66)):
    result = np.empty_like(weights)
    index = group(np.arange(weights.shape[0])[None], *layout)[:, 0]
    for t, indices in zip(matrix, index, strict=True):
        result[indices] = t.astype(float) @ weights[indices].astype(float)
    return result


def signed(x):
    signs = np.sign(x[np.abs(x).argmax(0), np.arange(x.shape[1])])
    return x * np.where(signs == 0, 1, signs)


def native(landmarks, d=512):
    """Fold the centered linear Nyström transform into raw image coordinates."""
    x = np.asarray(landmarks, dtype=float)
    gram = x @ x.T
    gram = (gram + gram.T) * 0.5
    np.fill_diagonal(gram, 1.0)
    center = gram.mean(0)
    mean = center.mean()
    gram += mean - center[:, None] - center[None, :]
    s, v = np.linalg.eigh(gram)
    if s[-d] <= max(1.0e-7, 1.0e-7 * s[-1]):
        raise ArithmeticError("Too few independent landmarks")
    transform = (v[:, -d:] / np.sqrt(s[-d:])).astype(np.float32).astype(float)
    bias = (np.float32(mean).astype(float) - center.astype(np.float32).astype(float)) @ transform
    w = x.T @ (transform - transform.mean(0))
    return w.astype(np.float32), bias.astype(np.float32)


def discriminant(wide, labels, d=128):
    x = np.asarray(wide, dtype=float)
    mean = x.mean(0)
    x = x - mean
    n, width = x.shape
    counts = np.bincount(labels)
    sums = np.zeros((len(counts), width))
    np.add.at(sums, labels, x)
    z = sums / counts[:, None]
    between = (z.T * counts) @ z / n
    within = (x.T @ x - n * between) / (n - len(z))
    within.flat[:: width + 1] += 0.1 * np.trace(within) / width
    s, v = eigh(between, within, subset_by_index=[width - d, width - 1])
    if s.min() <= 0:
        raise ArithmeticError("Insufficient discriminant rank")
    return mean, signed(v)


def project_photos(run, data):
    key = VOTE + "gallery.npz"
    projected = run.work.path / run.split / "projected.npy"
    if run.cp.exists(key) and projected.exists():
        return
    landmark_ids = run.roles["landmarks"]
    w, b = native(unit_rows(data.get(landmark_ids)))
    wide = np.empty((len(run.rows), 512), np.float32)
    for sl in data.blocks:
        wide[sl] = unit_rows(data.read(sl)) @ w + b
    ids = run.roles["metric"]
    mean, t = discriminant(wide[ids], run.y[ids])
    matrix = np.column_stack(((w.astype(float) @ t).astype(np.float32), w[:, -128:]))
    offset = np.r_[((b - mean) @ t).astype(np.float32), b[-128:]]
    run.cp.save(VOTE + "projection.npz", dict(matrix=matrix, offset=offset))
    x = np.column_stack((((wide.astype(float) - mean) @ t).astype(np.float32), wide[:, -128:]))
    if not np.isfinite(x).all():
        raise ArithmeticError("Invalid Fisher coordinates")
    run.work.save(run.split + "/projected.npy", x)
    gallery = x[run.roles["gallery"]]
    run.cp.save(key, dict(s=gallery[:, :128], n=gallery[:, 128:]))


def train(run, margins):
    cp = run.cp
    key = run.split + "/early-margins.npz"

    def persist(name, w, b):
        cp.save(GLOBAL + name + ".npy", w)
        run.work.save(f"{run.split}/{name}-bias.npy", b)

    def done(name):
        return cp.exists(GLOBAL + name + ".npy") and run.work.exists(
            f"{run.split}/{name}-bias.npy"
        )

    def solve(data, name, labels=None, **kwargs):
        restart = run.work.path / run.split / ("svm-" + name + ".npz")
        w, b = svm(
            data,
            run.y if labels is None else labels,
            len(run.words),
            device=run.device,
            state=restart,
            **kwargs,
        )
        return w, b, restart

    def snapshot(epoch, w, b):
        if epoch == 0:
            run.work.save(key, alignment.prefix_model(cache, run.y, margins, w, b))
        elif epoch == 2:
            persist(
                "earlier_global", *alignment.fold(cache, margins[2], w, b, run.work.arrays(key))
            )

    keys = ("earlier_global", "later_global", "normalized_global", "full_covariance")
    if not all(map(done, keys)) or not cp.exists(VOTE + "gallery.npz"):
        enc = cp.arrays(GLOBAL + "global-dictionary.npz")
        cache = run.features(run.split + "/global", run.rows, lambda blob: encode(blob, CFG, enc))
        project_photos(run, cache)
        if not done("later_global"):
            w, b, restart = solve(
                cache, "global", epochs=6, snapshot=snapshot, prefix=PREFIX_SHARDS
            )
            persist("later_global", *alignment.fold(cache, margins[2], w, b, run.work.arrays(key)))
            restart.unlink()
            del w
        if not done("normalized_global"):
            w, b, restart = solve(cache, "normalized", transform=normalize_components)
            persist("normalized_global", w, b)
            restart.unlink()
            del w
        if not done("full_covariance"):
            matrix = covariance(cache, run.y, len(run.words))

            def transform(x):
                return ungroup(group(normalize_components(x)) @ matrix)

            w, b, restart = solve(cache, "covariance", transform=transform)
            persist("full_covariance", fold(w, matrix), b)
            restart.unlink()
            del w
    run.discard(run.split + "/global")

    if not done("opponent"):
        enc = cp.arrays(GLOBAL + "opponent-dictionary.npz")
        ids = color_order(run)
        color = run.features(run.split + "/opponent", ids, lambda b: opponent(b, enc))
        w, b, restart = solve(color, "opponent", labels=run.labels[ids], seed=730637)
        persist("opponent", w, b)
        restart.unlink()
        del w
        # The colour covariance and binary classifiers reuse this cache.
    prior = run.work.arrays("global-calibration.npz") if run.split == "full" else {}
    for k in (*keys, "opponent"):
        prior[k + "_bias"] = run.work.array(f"{run.split}/{k}-bias.npy")
    prefix = run.work.arrays(key)
    for name in ("discriminant_w", "discriminant_b"):
        prior[name] = prefix[name]
    alignment.transfer_views(run, prior)
    cp.save(GLOBAL + "small.npz", prior)
