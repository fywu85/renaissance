"""Recreate the order of the training experiments without distributing a filename list."""

from pathlib import Path
from typing import NamedTuple

import numpy as np

from training.store import by_class, sha

SCHEDULE = "40d477d2aee8563cac5fddfc6a37009aefbd471de3162165fa9530cd696f7f46"


def training_roles(parts, labels):
    """Positions in two seeded training permutations, independent of storage layout."""
    path = Path(__file__).with_suffix(".npz")
    if sha(path) != SCHEDULE:
        raise ValueError("Changed training schedule")
    dev, held = parts["dev"], parts["holdout"]
    with np.load(path, allow_pickle=False) as f:
        prefix = dev[f["prefix"]]
        roles = {k: held[f[k]] for k in ("ranks", "profiles", "fusion", "arbiter", "transfer")}
        excluded = held[f["exclude"]]
        available = np.delete(held, np.r_[f["transfer"], f["exclude"]])
    groups = by_class(labels[prefix])
    if len(np.unique(prefix)) != 180000 or any(len(g) != 180 for g in groups):
        raise ValueError("Invalid metric training population")
    prefix_by_class = prefix[np.stack(groups)]
    remaining = dev[~np.isin(dev, prefix)]
    stack = np.concatenate([excluded, *roles.values()])
    if len(np.unique(stack)) != len(stack) or len(available) != 45950:
        raise ValueError("Overlapping or incomplete score calibration groups")
    # Patch fits proceed independently of the rank and margin stack. Both
    # withhold the final transfer images until their outputs are combined.
    roles["patch"] = np.concatenate([available[g[16:24]] for g in by_class(labels[available])])
    for k, count in (("profiles", 5), ("fusion", 8), ("ranks", 5), ("patch", 8)):
        if not np.array_equal(np.bincount(labels[roles[k]]), np.full(1000, count)):
            raise ValueError(f"Unbalanced calibration group {k}")
    if len(roles["arbiter"]) != 9393 or len(np.unique(labels[roles["transfer"]])) != 1000:
        raise ValueError("Incorrect training population")
    return prefix, prefix_by_class, remaining, roles


def projection_groups(prefix, remaining, labels):
    """Twenty balanced sets and twenty cyclically balanced sets of leftover rows."""
    starts = (0, 32, 96, 128, 64)
    batches = [prefix[:, s : s + 32].ravel() for s in starts]
    groups = by_class(labels[remaining])
    parts = [[] for _ in range(15)]
    extra = [[] for _ in range(20)]
    counts = np.empty((20, len(prefix)), dtype=np.int32)
    for c, group in enumerate(groups):
        rest = remaining[group]
        permutation = np.random.default_rng([20131112, c]).permutation(len(rest))
        for j, block in enumerate(parts):
            block.append(rest[permutation[32 * j : 32 * (j + 1)]])
        # Preserve the input order of every unused item before the second shuffle.
        candidates = np.r_[prefix[c, 160:], np.delete(rest, permutation[:480])]
        order = np.random.default_rng([20131118, 1, c]).permutation(len(candidates))
        for j, block in enumerate(extra):
            take = order[(j - c) % 20 :: 20]
            block.append(candidates[take])
            counts[j, c] = len(take)
    batches.extend(np.concatenate(b) for b in parts + extra)
    if (
        len(np.unique(np.concatenate(batches))) != prefix.size + len(remaining)
        or counts.min() < 1
        or counts.max() > 32
    ):
        raise ValueError("Incorrect reference allocation")
    return batches, counts


def opponent_sample(parts):
    path = Path(__file__).with_suffix(".npz")
    if sha(path) != SCHEDULE:
        raise ValueError("Changed training schedule")
    with np.load(path) as f:
        return parts["dev"][f["opponent"]]


def color_order(run):
    """The opponent-channel training order starts with several balanced samples."""
    path = Path(__file__).with_suffix(".npz")
    if sha(path) != SCHEDULE:
        raise ValueError("Changed training schedule")
    with np.load(path, allow_pickle=False) as f:
        dev = run.parts["dev"]
        first = f["color_prefix"]
        rows = np.concatenate((dev[first], np.delete(dev, first)))
        if run.split == "full":
            rows = np.concatenate((rows, run.parts["holdout"][f["color_tail"]]))
    if not np.array_equal(np.sort(rows), np.sort(run.rows)):
        raise ValueError("Different colour population")
    return rows


def specialist_key(run, i):
    import hashlib

    word = run.words[run.labels[i]]
    number = run.db.rows["train_ids"][i]
    return hashlib.sha256(f"22706849 train/{word}/{word}_{number}.JPEG".encode()).digest()


def full_specialists(run):
    """Return the ordered 300 rows per class for the smaller training problems."""
    return np.asarray(
        [sorted(run.rows[g], key=lambda i: specialist_key(run, i))[:300] for g in run.groups],
        dtype=np.int32,
    ).T


def pair_visitors(run, order, dictionary_rows):
    """Five out-of-fit visitors per class, excluding both dictionaries and specialist sets.

    Return positions within the current phase, which also index the projection table.
    """
    mask = np.zeros_like(run.labels, dtype=bool)
    mask[run.rows[run.roles["readout"]]] = True
    mask[dictionary_rows] = False
    mask[opponent_sample(run.parts)] = False
    mask[order.ravel()] = False
    groups = [g[mask[run.rows[g]]] for g in run.groups]
    if any(len(g) < 5 for g in groups):
        raise ValueError("Missing out-of-fit pair calibration photos")
    return np.asarray(
        [sorted(g, key=lambda i: specialist_key(run, run.rows[i]))[:5] for g in groups], np.int32
    ).T.ravel()


class SpecialistRows(NamedTuple):
    """Absolute training rows, preserving the order seen by each solver."""

    visual: np.ndarray
    fisher: np.ndarray
    tree: np.ndarray
    wavelet: np.ndarray
    spatial: np.ndarray
    sketch: np.ndarray
    readout: np.ndarray
    visitors: np.ndarray


def specialists(run, color, prefix, ranks, dictionary_rows):
    if run.split == "full":
        order = full_specialists(run)
        path = Path(__file__).with_suffix(".npz")
        if sha(path) != SCHEDULE:
            raise ValueError("Changed training schedule")
        with np.load(path, allow_pickle=False) as f:
            extension = run.rows[f["extension"]]
        return SpecialistRows(
            order.ravel(),
            np.r_[order[:90].ravel(), extension],
            order[:2].ravel(),
            order[2:32].ravel(),
            order[:8].ravel(),
            order[:48].T.ravel(),
            order[60:210].ravel(),
            run.rows[pair_visitors(run, order, dictionary_rows)],
        )

    # The development texture fits used a separate 90,000-photo sample.
    # For the wavelet tree preserve the encounter order of each subset.
    first, extra = color[:90000], color[90000:300000]
    index = np.stack(by_class(run.labels[first]))
    tree = first[np.sort(index[:, :2].ravel())]
    wavelet = np.concatenate(
        [first[np.sort(index[:, a:b].ravel())] for a, b in ((2, 26), (26, 32))]
    )
    structural = np.zeros(len(extra), bool)
    for c, group in enumerate(by_class(run.labels[extra])):
        rng = np.random.default_rng([22423171, 1, c])
        structural[rng.choice(group, 60, replace=False)] = True
    pool = extra[structural]
    index = np.stack(by_class(run.labels[pool]))
    return SpecialistRows(
        color[:300000],
        prefix,
        tree,
        wavelet,
        pool[np.sort(index[:, :8].ravel())],
        pool[index[:, :48].ravel()],
        extra[~structural],
        ranks,
    )


PREFIX_SHARDS = 2511


def prefix_rows(run, dictionary_rows):
    """Calibration positions outside the first SVM prefix, in cache order."""
    order = np.random.default_rng([2012, 0]).permutation((len(run.rows) + 127) // 128)
    candidates = (order[PREFIX_SHARDS:, None] * 128 + np.arange(128)).ravel()
    candidates = candidates[candidates < len(run.rows)]
    candidates = candidates[~np.isin(run.rows[candidates], dictionary_rows)]
    groups = by_class(run.y[candidates])
    selected = np.sort(np.concatenate([candidates[g[:50]] for g in groups]))
    if len(selected) != 50000:
        raise ValueError("Too few out-of-prefix training margins")
    path = Path(__file__).with_suffix(".npz")
    if sha(path) != SCHEDULE:
        raise ValueError("Changed training schedule")
    keep = np.ones(len(selected), bool)
    with np.load(path, allow_pickle=False) as f:
        keep[f[run.split + "_duplicates"]] = False
    return selected, keep, order[:128]


def paired_anchors(run):
    """Positions of eight development photos per synset shared with the full fit."""
    rows = run.parts["dev"]
    return np.concatenate(
        [
            np.random.default_rng([202611225, c]).permutation(g)[:8]
            for c, g in enumerate(by_class(run.labels[rows]))
        ]
    )
