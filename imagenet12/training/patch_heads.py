"""The spectral and partial-correlation classifiers and their spatial calibration."""

import numpy as np
import torch

from appearance import orientation, sites
from patches import (
    BASE,
    classify,
    moments_by_tile,
    partial,
    pool,
    spatial_columns,
    tiles,
    unit,
    vectors,
)
from training.metric import tensor_state, vector
from training.solvers import logistic, multiclass

SPECTRAL = BASE + "full-directions/working/spectral.npz"
PARTIAL = BASE + "pooled-orientations/working/partial.npz"
HEAD = BASE + "full-directions/model.json"


def train(run):
    state = tensor_state(run.model)
    for i, key in enumerate((SPECTRAL, PARTIAL)):
        name = f"{run.split}/patch-{i}"
        if run.cp.exists(key):
            run.discard(name)
            continue
        data = run.features(
            name, run.rows, lambda b: vector(b, state, other=bool(i)), dtype=np.float16, step=512
        )
        restart = run.work.path / (name + ".npz")
        result = logistic(data, run.y, len(run.words), device=run.device, state=restart)
        run.cp.save(key, dict(center=result["center"], weights=result["weights"]))
        restart.unlink(missing_ok=True)
        data.remove()


def tile_terms(blob, state, spectral, correlations):
    fields, ids, grids = sites(blob)
    layout = tiles(grids, len(ids))
    x, y = [vectors(v, ids, state) for v in (fields, orientation(fields))]
    value, maps = pool(*(moments_by_tile(v, state, layout) for v in (x, y)))
    base, local = classify(value, spectral, maps)
    left, right = [partial(v, grids, state).double() for v in (x, y)]
    other = classify(unit(left + right).float(), correlations)
    terms = spatial_columns(base, local)
    return torch.stack([base, other, *terms[1:]], dim=2)[0].numpy()


def calibrated(values, settings):
    first, second = settings["scales"]
    weights = np.asarray(settings["head"]["weights"])
    scores = first * values[:, :, 0] + second * values[:, :, 1]
    update = values[:, :, [0, *range(2, 14)]] @ (weights[1:] / weights[0])
    return scores + update - update.mean(1, keepdims=True)


def fit_spatial(run, held):
    """Learn scales, then the patch coverage correction on the development heads."""

    def head(key):
        z = run.cp.arrays(key)
        return tuple(torch.from_numpy(z[k]).double() for k in ("center", "weights"))

    state = tensor_state(run.model)
    w = head(SPECTRAL), head(PARTIAL)

    def terms(role):
        rows = held[role]
        data = run.features(
            "tiles/" + role, rows, lambda b: tile_terms(b, state, *w), float, step=32
        )
        return data.get(np.arange(len(rows)))

    x = terms("patch")
    y = run.labels[held["patch"]]
    scales = multiclass(x[:, :, :2], y)
    pooled = x[:, :, :2] @ scales
    design = np.concatenate((pooled[:, :, None], x[:, :, :1], x[:, :, 2:]), axis=2)
    weights = multiclass(design, y)
    if not weights[0] > 0:
        raise ArithmeticError("Invalid patch calibration slope")
    settings = dict(scales=scales.tolist(), head=dict(arm="adjacent", weights=weights.tolist()))
    run.model.save(HEAD, settings)
    return calibrated(x, settings), calibrated(terms("transfer"), settings)
