"""Reconstruct the training permutations and reference roles from the licensed archive."""

import numpy as np


def partitions(index, held=50, seed=2012):
    """Map the three experiments' row orders back to numeric archive offsets."""
    rng = np.random.default_rng(seed)
    development, calibration = [], []
    bounds = index["indptr"]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if not 0 < held < hi - lo:
            raise ValueError("Too few training photos")
        # The original split used lexicographic basenames within each synset.
        values = index["train_ids"][lo:hi]
        rows = sorted(range(len(values)), key=lambda i: str(values[i]) + ".JPEG")
        ids = lo + np.asarray(rows)[rng.permutation(len(values))]
        calibration.extend(ids[:held])
        development.extend(ids[held:])
    full = development + calibration
    out = {}
    for name, data in zip(("dev", "holdout", "full"), (development, calibration, full)):
        rng.shuffle(data)
        out[name] = np.asarray(data, dtype=np.int32)
    return out


def class_ids(index, rows):
    return np.searchsorted(index["indptr"][1:], rows, side="right")


def roles(labels):
    """Four landmarks, 90 discriminant samples and 200 readout rows per synset."""
    groups = np.argsort(labels, kind="stable")
    sizes = np.bincount(labels)
    if sizes.min() < 294:
        raise ValueError("Each class needs at least 294 photos")
    parts = dict(landmarks=[], metric=[], anchors=[], readout=[])
    for c, members in enumerate(np.split(groups, sizes.cumsum()[:-1])):
        rng = np.random.default_rng([22428243, c, 13])
        parts["landmarks"].extend(members[:4])
        parts["metric"].extend(members[4:94])
        parts["anchors"].extend(rng.choice(members[4:94], 8, replace=False))
        parts["readout"].extend(rng.choice(members[94:], 200, replace=False))
    out = {k: np.sort(np.asarray(v, dtype=np.int32)) for k, v in parts.items()}
    keep = np.ones(len(labels), dtype=bool)
    for k in ("landmarks", "anchors", "readout"):
        keep[out[k]] = False
    out["gallery"] = np.flatnonzero(keep).astype(np.int32)
    return out


def reference_rows(index):
    rows = partitions(index)["full"]
    labels = class_ids(index, rows)
    selected = roles(labels)["gallery"]
    return rows[selected], labels[selected]
