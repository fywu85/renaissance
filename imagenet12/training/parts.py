"""Spatial Nyström hierarchies and supervised sparse deformable sketches."""

import numpy as np
import torch
import torch.nn.functional as F

import sketch as tree
import spatial as kernel
from detectors import PANEL
from training.store import slices
from training.texture_heads import Ridge, fold_ridge

SKETCH = PANEL + "sketch/"
SPATIAL = PANEL + "spatial/"


def sample_sites(x, mask, level):
    eligible = mask.flatten(1).cpu().numpy()
    rng = np.random.default_rng([22425103, 51, level])
    indices = np.empty((len(x), 8), np.int64)
    for i, row in enumerate(eligible):
        active = np.flatnonzero(row)
        if not len(active):
            raise ValueError("Empty observed spatial grid")
        indices[i] = rng.choice(active, 8, replace=len(active) < 8)
    loc = torch.as_tensor(indices, device=x.device)
    return (
        x.flatten(1, 2)[torch.arange(len(x), device=x.device)[:, None], loc].flatten(0, 1).double()
    )


def fit_dictionary(sample, level, count, rank, iterations):
    if level == 0:
        sizes = (18, 59, 59, 6)
        mean = sample.mean(0)
        energy = (sample - mean).square().mean(0)
        scale = torch.cat(
            [v.sum().clamp_min(1e-12).rsqrt().expand(len(v)) for v in energy.split(sizes)]
        )
        x = (sample - mean) * scale
    else:
        mean, scale = sample.new_zeros(sample.shape[1]), sample.new_ones(sample.shape[1])
        x = sample
    rng = np.random.default_rng([22425103, 18, level])
    c = x[rng.choice(len(x), count, replace=False)].clone()
    costs = []
    for iteration in range(iterations):
        d = kernel.distance(x, c)
        nearest, label = d.min(1)
        costs.append(nearest.mean().item())
        weights = torch.nn.functional.one_hot(label, count).double()
        mass = weights.sum(0)
        c = torch.where(mass[:, None] > 0, (weights.T @ x) / mass.clamp_min(1)[:, None], c)
    d = kernel.distance(x, c)
    costs.append(d.min(1).values.mean().item())
    if np.max(np.diff(costs)) > 1e-7 or not np.isfinite(costs).all():
        raise ArithmeticError("Nonmonotone Lloyd objective")
    bandwidth = d.kthvalue(min(8, count), dim=1).values.median().clamp_min(1e-6)
    gram = (-kernel.distance(c, c) / bandwidth).exp()
    eigen, vec = torch.linalg.eigh((gram + gram.T) / 2)
    ev, vec = eigen[-rank:], vec[:, -rank:]
    if ev[0] <= 1e-9:
        raise ArithmeticError("Insufficient Nyström rank")
    whitener = vec * ev.rsqrt()
    err = (
        (whitener.T @ gram @ whitener - torch.eye(rank, device=c.device, dtype=c.dtype))
        .abs()
        .max()
        .item()
    )
    if err > 2e-7:
        raise ArithmeticError("Invalid Nyström orthonormality")
    return {
        "mean": mean,
        "scale": scale,
        "centers": c,
        "bandwidth": bandwidth,
        "whitener": whitener,
    }, {
        "samples": len(x),
        "dimension": x.shape[1],
        "centers": count,
        "rank": rank,
        "occupied_final": int(torch.unique(d.argmin(1)).numel()),
        "lloyd_mean_squared_errors": costs,
        "bandwidth_denominator": bandwidth.item(),
        "retained_eigenvalue_min": ev[0].item(),
        "orthonormality_max_error": err,
    }


def spatial_maps(x, mask, basis, count=256, rank=128, iterations=12):
    parameters = []
    for level in range(kernel.LEVELS):
        sample = sample_sites(x, mask, level)
        p, _ = fit_dictionary(sample, level, count, rank, iterations)
        parameters.append(p)
        if level + 1 == kernel.LEVELS:
            break
        n, h, w, _ = x.shape
        nxt = torch.empty((n, h // 2, w // 2, 4 * rank), device=x.device, dtype=torch.float32)
        active = torch.empty(nxt.shape[:-1], device=x.device, dtype=torch.bool)
        for sl in slices(n, 64):
            z = kernel.appearance(x[sl], p)
            nxt[sl], active[sl] = kernel.neighborhood(z, mask[sl], basis)
        x, mask = nxt, active
    return parameters


def align_images(patches, support, templates, geom):
    """Match each image only to its supplied templates, returning an exact latent placement."""
    n, views = templates.shape[:2]
    values = torch.bmm(
        patches, templates.reshape(n, views * 4, tree.PATCH_DIM).transpose(1, 2)
    ).reshape(n, -1, views, 4)
    sums = tree.root_prior(support, geom)[:, :, None].expand(n, 19, views).clone()
    choices = []
    for q in range(4):
        v, shift = tree.possible_part(values[:, :, :, q], support, geom, q).max(2)
        sums.add_(v, alpha=0.25)
        choices.append(shift)
    score, root = sums.max(1)
    dyx = torch.stack([s.gather(1, root[:, None]).squeeze(1) for s in choices], 2)
    where = torch.stack([geom["loc"][q][root, dyx[:, :, q]] for q in range(4)], 2)
    return score, root, dyx, where


def full_parts(z, cover):
    a = F.adaptive_avg_pool2d(z * cover, 8).permute(0, 2, 3, 1)
    return (
        a.reshape(len(z), 2, 4, 2, 4, tree.CHANNELS)
        .permute(0, 1, 3, 2, 4, 5)
        .reshape(len(z), 4, tree.PATCH_DIM)
    )


def coarse_vector(full):
    return F.normalize(
        full.reshape(*full.shape[:-1], 2, 2, 2, 2, tree.CHANNELS).mean((-4, -2)).flatten(-4),
        dim=-1,
    )


def balanced(difference):
    order = difference.argsort(dim=1, descending=True, stable=True)
    labels = torch.ones_like(order)
    return labels.scatter_(1, order[:, : order.shape[1] // 2], 0)


def assignments(coarse):
    nclass, n, _ = coarse.shape
    distances = torch.cdist(coarse, coarse)
    ends = distances.flatten(1).argmax(1)
    c = torch.arange(nclass, device=coarse.device)
    centers = torch.stack((coarse[c, ends // n], coarse[c, ends % n]), 1)
    for _ in range(4):
        distances = torch.cdist(coarse, centers).square()
        labels = balanced(distances[:, :, 1] - distances[:, :, 0])
        norm = F.one_hot(labels, 2).float().transpose(1, 2) * (2 / n)
        centers = norm @ coarse
    return labels


def suppression(device):
    index = torch.arange(tree.PATCH_DIM, device=device)
    cell = index // tree.CHANNELS
    channel = index % tree.CHANNELS
    near = ((cell[:, None] // 4 - cell[None, :] // 4).abs() <= 1) & (
        (cell[:, None] % 4 - cell[None, :] % 4).abs() <= 1
    )
    orientation = (channel[:, None] % 8 - channel[None, :] % 8).abs()
    edge = (
        (channel[:, None] < tree.EDGE)
        & (channel[None, :] < tree.EDGE)
        & ((orientation <= 1) | (orientation >= 7))
    )
    color = (
        (channel[:, None] >= tree.EDGE)
        & (channel[None, :] >= tree.EDGE)
        & ((channel[:, None] == channel[None, :]) | (cell[:, None] == cell[None, :]))
    )
    return near & (edge | color), channel


def sketch_weights(full, aligned, labels, background, inhibit):
    classes, n = labels.shape
    membership = F.one_hot(labels, 2).to(full.dtype).transpose(1, 2) * (2 / n)
    observed = (full + aligned) * 0.5
    means = (membership @ observed.flatten(2)).reshape(classes, 2, 4, tree.PATCH_DIM)
    moments = 0.5 * (full.square() + aligned.square())
    variance = ((membership @ moments.flatten(2)).reshape_as(means) - means.square()).clamp_min(0)
    effect = (means - background[:, None]) / (0.60 + variance).sqrt()
    effect = effect.reshape(-1, tree.PATCH_DIM)
    matrix, channel = inhibit
    available = torch.ones_like(effect, dtype=torch.bool)
    chosen = torch.zeros_like(effect)
    for i in range(8):
        family = channel < tree.EDGE if i < 6 else channel >= tree.EDGE
        order = effect.abs().masked_fill(~(available & family), -torch.inf)
        col = order.argmax(1)
        if not torch.isfinite(order.gather(1, col[:, None])).all():
            raise ValueError("Exhausted sketch candidates")
        chosen.scatter_(1, col[:, None], effect.gather(1, col[:, None]))
        available &= ~matrix[col]
    return F.normalize(chosen, p=1, dim=1, eps=1.0e-9).reshape(classes, 2, 4, tree.PATCH_DIM)


def learn(z, cover, y, geom, iterations=3):
    labels, count = torch.unique_consecutive(y, return_counts=True)
    classes, n = len(labels), int(count[0])
    if not (count == n).all() or n % 2 or len(labels) < 3 or labels.unique().numel() != classes:
        raise ValueError("Expected balanced, consecutive class blocks")
    full = torch.cat(
        [full_parts(z[i : i + 128], cover[i : i + 128]) for i in range(0, len(y), 128)]
    ).reshape(classes, n, 4, tree.PATCH_DIM)
    coarse = coarse_vector(full)
    view = assignments(coarse)
    visual = F.normalize(coarse.mean(1), dim=1)
    similarity = visual @ visual.T
    similarity.fill_diagonal_(-torch.inf)
    rivals = similarity.argsort(dim=1, descending=True, stable=True)[:, : min(8, classes - 1)]
    centers = full.mean(1)
    background = 0.5 * (centers.mean(0, keepdim=True) + centers[rivals].mean(1))
    inhibit = suppression(z.device)
    weights = sketch_weights(full, full, view, background, inhibit)
    initial = weights.clone()
    log = []
    for iteration in range(iterations):
        proposals = weights.clone()
        changed = translated = moved = 0
        objective = 0.0
        for start in range(0, classes, 4):
            end = min(classes, start + 4)
            g = end - start
            ix = slice(start * n, end * n)
            patches, support = tree.patch_bank(z[ix], cover[ix])
            lookup = (
                weights[start:end, None]
                .expand(g, n, 2, 4, tree.PATCH_DIM)
                .reshape(g * n, 2, 4, tree.PATCH_DIM)
            )
            scores, roots, shifts, locations = align_images(patches, support, lookup, geom)
            scores = scores.reshape(g, n, 2)
            assigned = balanced(scores[:, :, 0] - scores[:, :, 1])
            flat = assigned.flatten()
            ii = torch.arange(len(flat), device=z.device)
            select = locations[ii, flat]
            aligned = patches[ii[:, None], select].reshape(g, n, 4, tree.PATCH_DIM)
            proposals[start:end] = sketch_weights(
                full[start:end], aligned, assigned, background[start:end], inhibit
            )
            changed += int((assigned != view[start:end]).sum())
            translated += int((roots[ii, flat] != 0).sum())
            moved += int((shifts[ii, flat] != 4).sum())
            objective += float(scores.gather(2, assigned[:, :, None]).sum())
            view[start:end] = assigned
        weights = proposals
        log.append(
            {
                "iteration": iteration + 1,
                "reassigned_photos": changed,
                "non_full_frame_photos": translated,
                "noncentral_part_displacements": moved,
                "mean_assigned_score": objective / len(y),
            }
        )
        print("Alignment", iteration + 1, len(y), "photos", log[-1], flush=True)
    if torch.any(
        torch.bincount((torch.arange(classes, device=z.device)[:, None] * 2 + view).flatten())
        != n // 2
    ):
        raise ValueError("Unbalanced latent view")
    return initial, weights, rivals, log


def pack(weights):
    a = weights.cpu().numpy()
    ids = np.argsort(-abs(a), axis=-1, kind="stable")[..., :8].astype(np.int16)
    values = np.take_along_axis(a, ids, axis=-1)
    rebuilt = np.zeros_like(a)
    np.put_along_axis(rebuilt, ids, values, axis=-1)
    np.testing.assert_array_equal(a, rebuilt)
    return {"indices": ids, "weights": values}


def packets(run, rows):
    return np.stack(list(run.apply(kernel.raw_cells, rows)))


def fit_spatial(run, order):
    path = SPATIAL + "aligned-maps.npz"
    if run.cp.exists(path):
        return
    rows = order[:8].ravel()
    x = torch.empty((len(rows), 24, 24, 142), device=run.device, dtype=torch.float32)
    mask = torch.empty(x.shape[:-1], device=run.device, dtype=torch.bool)
    basis = torch.as_tensor(kernel.position_basis(), device=run.device)
    tables = kernel.tables(run.device)
    for sl in slices(len(rows), 64):
        x[sl], mask[sl] = kernel.stem(packets(run, rows[sl]), run.device, tables)
    params = spatial_maps(x, mask, basis)
    run.cp.save(
        path, {f"{j}_{key}": v.cpu().numpy() for j, p in enumerate(params) for key, v in p.items()}
    )


def fit_sketch(run, order):
    if run.cp.exists(SKETCH + "final-sketch.npz"):
        return
    rows = order[:48].T.ravel()
    filters, geometry = tree.gabor_bank(run.device), tree.geometry(run.device)
    data = torch.empty((len(rows), tree.CHANNELS, 16, 16), device=run.device)
    support = torch.empty((len(rows), 1, 16, 16), device=run.device)
    total = data.new_zeros(tree.CHANNELS, dtype=torch.double)
    square, mass = torch.zeros_like(total), total.new_zeros(())
    for sl in slices(len(rows), 96):
        x, w = tree.observations(packets(run, rows[sl]), run.device, filters)
        data[sl], support[sl] = x, w
        total += (x.double() * w).sum((0, 2, 3))
        square += (x.double().square() * w).sum((0, 2, 3))
        mass += w.double().sum()
    mean = total / mass
    scale = (square / mass - mean.square() + 0.0125).rsqrt()
    stats = {k: v.float().reshape(1, -1, 1, 1) for k, v in (("mean", mean), ("scale", scale))}
    for sl in slices(len(rows), 128):
        data[sl] = tree.normalized(data[sl], support[sl], stats)
    labels = torch.as_tensor(run.labels[rows], device=run.device)
    _, final, _, _ = learn(data, support, labels, geometry)
    run.cp.save(SKETCH + "normalization.npz", {k: v.cpu().numpy() for k, v in stats.items()})
    run.cp.save(SKETCH + "final-sketch.npz", pack(final))


def train(run, order):
    fit_spatial(run, order)
    fit_sketch(run, order)
    dev = run.device
    filters, geometry = tree.gabor_bank(dev), tree.geometry(dev)
    stats = {
        k: torch.as_tensor(v, device=dev)
        for k, v in run.cp.arrays(SKETCH + "normalization.npz").items()
    }
    templates = tree.template_matrix(tree.unpack(run.cp.arrays(SKETCH + "final-sketch.npz"), dev))
    lookup = kernel.tables(dev)
    maps = kernel.unpack(run.cp.arrays(SPATIAL + "aligned-maps.npz"), dev)
    basis = torch.as_tensor(kernel.position_basis(), device=dev)
    readouts = {
        SPATIAL + "joint.npz": ([3584] * 4, lambda a: kernel.describe(a, lookup, maps, basis)),
        SKETCH + "deep-head.npz": (
            [1176, 2000, 2000],
            lambda a: tree.describe(a, filters, geometry, stats, templates),
        ),
    }
    rows = order[60:210].ravel()
    for name, (widths, feature) in readouts.items():
        if run.cp.exists(name):
            continue
        model = Ridge(sum(widths), len(run.words), dev)
        for sl in slices(len(rows), 32):
            x = feature(packets(run, rows[sl]))
            model.add(x, torch.as_tensor(run.labels[rows[sl]], device=dev))
        weights, bias, _ = fold_ridge(model, widths)
        run.cp.save(name, dict(weights=weights, bias=bias))
        del model
