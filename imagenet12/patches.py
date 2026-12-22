"""Two patch classifiers and their spatial evidence for one photograph."""

from math import comb

import numpy as np
import torch

from appearance import CHANNELS, DIMS, EPS, descriptor, orientation, sites

SIDE = 8
BASE = "results/classical-studies/"


def vectors(data, ids, params):
    """Gather two supports at a time. ids indexes the full, unpadded site array."""
    sift, rgb, xy, group, _ = data
    rows = torch.as_tensor(ids, dtype=torch.long, device=sift.device)
    parts = []
    for k, d, raw in zip(CHANNELS, DIMS, (sift, rgb), strict=True):
        u = raw.index_select(0, rows.flatten()).double()
        v = (u - params[k + "_center"]) @ params[k + "_axes"]
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
        parts.append(v.reshape(-1, 2, d) * (d / 124) ** 0.5)
    coarse = rows[:, 1]
    scale = (group[coarse].long() // 4 - 3).double()
    return torch.cat(
        [torch.cat(parts, 2).flatten(1), 0.4 * xy[coarse].double(), 0.1 * scale[:, None]], 1
    )


def logits(x, a, m):
    # Subtracting x^T M x/2 from each row would leave every posterior unchanged.
    directions = a @ m
    return x @ directions.T - 0.5 * (a * directions).sum(1)


def moments(x, a, q, sigma, count=None):
    """One mass and one standardized residual vector for each reference pattern."""
    mass = q.sum(1).unsqueeze(2)
    sums = q.mT @ x
    terms = torch.cat((mass, (sums - mass * a) / sigma), 2)
    scale = len(a) / x.shape[1] if count is None else len(a) / count[:, None, None]
    return (terms * scale).flatten(1)


def unit(x):
    scale = x.norm(dim=1, keepdim=True)
    return torch.where(scale > 1.0e-12, x / scale.clamp(min=1.0e-12), 0.0)


def overlap(n):
    """Integer lengths on a common grid. Every source cell has length SIDE."""
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Expected a nonempty grid")
    left = np.arange(SIDE)[:, None] * n
    right = np.arange(n)[None, :] * SIDE
    return (np.minimum(left + n, right + SIDE) - np.maximum(left, right)).clip(min=0)


def cells(h, w):
    """All nonzero tile/site overlaps in row-major order for one scale."""
    y, i = np.nonzero(a := overlap(h))
    x, j = np.nonzero(b := overlap(w))
    tile = (y[:, None] * SIDE + x).ravel()
    site = (i[:, None] * w + j).ravel()
    area = (a[y, i, None] * b[x, j]).ravel()
    return tile, site, area


def tiles(grids, n):
    """Fractional area of each measurement inside each square."""
    parts = []
    start = 0
    for h, w, _ in grids:
        a, b, c = cells(int(h), int(w))
        parts.append((a, b + start, c))
        start += h * w
    tile, site, area = (np.concatenate(x) for x in zip(*parts, strict=True))
    if start != n or not np.all(np.bincount(tile, weights=area) == n):
        raise ArithmeticError("Area lost in pooling")
    order = tile.argsort(kind="stable")
    sizes = np.bincount(tile)
    slot = np.arange(len(tile)) - np.repeat(sizes.cumsum() - sizes, sizes)
    shape = (SIDE**2, int(sizes.max()))
    ids = np.zeros(shape, dtype=np.int64)
    weights = np.zeros(shape, dtype=np.float64)
    ids[tile[order], slot] = site[order]
    weights[tile[order], slot] = area[order] / n
    return torch.from_numpy(ids), torch.from_numpy(weights)


def moments_by_tile(x, state, layout):
    """Apply whole-image power and length factors to the local contributions."""
    a, sigma = state["centers"], state["sigma"]
    index, weight = layout
    prob = (logits(x, a, state["learned_M"]) / state["temp"]).softmax(-1)
    offset = state["learned_mean"]
    centered = moments(x[None], a, prob[None], sigma, x.new_tensor([len(x)])) - offset
    power = centered.square() + EPS**2
    global_value = centered / power.pow(0.25)
    direct = global_value / global_value.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
    local = moments(x[index], a, prob[index] * weight[:, :, None], sigma, x.new_ones(len(index)))
    factor = power.pow(-0.25)
    scale = (centered * factor).norm(dim=1, keepdim=True).clamp_min(1.0e-12)
    parts = (local - offset) * (factor / scale)
    parts.add_(direct - parts.mean(0))
    return direct.view(1, len(a), -1), parts.view(1, SIDE**2, len(a), -1)


def normalized(x, parts):
    length = x.square().sum((-1, -2), keepdim=True).sqrt()
    size = torch.where(length > 0.0, length, 1.0)
    return x / size, parts / size[:, None]


def pool(first, second):
    a, u = first
    b, v = second
    x, parts = normalized(a + b, u + v)
    d = x.size(-1)
    h = (torch.eye(d, dtype=x.dtype) + d * (x.mT @ x)) / (1.0 + d)
    s, r = torch.linalg.eigh(h)
    w = (r * s.rsqrt().unsqueeze(-2)) @ r.mT
    return normalized(x @ w, parts @ w[:, None])


def standardize(gram):
    """Divide by positive column lengths. A constant response contributes no pairs."""
    variances = gram.diagonal(dim1=-2, dim2=-1)
    reciprocal = torch.where(variances > 0, variances.rsqrt(), 0.0)
    return (gram * reciprocal.unsqueeze(-1)) * reciprocal.unsqueeze(-2)


def partial(x, grids, state):
    """Signed, square-rooted partial correlations of the patch memberships."""
    m = state["learned_M"][:-3, :-3]
    z = logits(x[:, :-3], state["centers"][:, :-3], m) / state["temp"]
    rows = z.softmax(-1).sqrt_()
    sizes = torch.tensor([h * w for h, w, _ in grids])
    index = torch.arange(int(sizes.max()))
    valid = index < sizes[:, None]
    start = sizes.cumsum(0) - sizes
    planes = rows[(index + start[:, None]).masked_fill(~valid, 0)]
    shifted = (planes - planes[:, :1]) * valid.unsqueeze(2)
    centered = (shifted - shifted.sum(1, keepdim=True) / sizes[:, None, None]) * valid.unsqueeze(2)
    gram = (centered.mT @ centered).sum(0, keepdim=True)
    eye = torch.eye(gram.size(-1), dtype=gram.dtype)
    noisy = standardize(gram) + eye
    lower = torch.linalg.cholesky((noisy + noisy.mT) * 0.5)
    inverse = torch.linalg.solve_triangular(lower, eye.expand_as(noisy), upper=False)
    correlation = -standardize(inverse.mT @ inverse)
    i, j = torch.triu_indices(*correlation.shape[-2:], offset=1)
    vals = correlation[:, i, j]
    return unit(vals.sign() * vals.abs().sqrt()).float()


def classify(value, params, parts=None):
    """Reproduce the training cache rounding and global mean of the score map."""
    center, weights = params
    z = value.flatten(1).float().half().float()
    row = unit(z.double() - center).float().double()
    score = row @ weights
    if parts is None:
        return score
    length = (z.double() - center).norm(dim=1, keepdim=True)
    local = parts.flatten(2) / length.clamp_min(1.0e-12)[:, None]
    local.masked_fill_((length <= 1.0e-12)[:, None], 0.0)
    local.add_((row - local.mean(1))[:, None, :])
    maps = (local @ weights).transpose(1, 2)
    if not (maps.mean(-1) - score).abs().max() < 1.0e-7:
        raise ArithmeticError("Inconsistent tile contributions")
    return score, maps


def expected_minimum(descending, k):
    """At position j in a descending list there are C(j,k-1) subsets ending there."""
    n = descending.shape[-1]
    if not 1 <= k <= n:
        raise ValueError("Invalid number of distinct cells")
    w = descending.new_tensor([comb(j, k - 1) for j in range(n)])
    return (descending * w).sum(-1) / comb(n, k)


def local(z):
    grid = z.unflatten(-1, (SIDE, SIDE))
    lr = torch.minimum(grid[..., :, :-1], grid[..., :, 1:])
    ud = torch.minimum(grid[..., :-1, :], grid[..., 1:, :])
    square = torch.minimum(lr[..., 1:, :], lr[..., :-1, :])
    return 0.5 * (lr.mean((-1, -2)) + ud.mean((-1, -2))), square.mean((-1, -2))


def spatial_columns(base, maps):
    """Positive and negative coverage and adjacency relative to random tiles."""
    z = maps - maps.mean(1, keepdim=True)
    z = z / z.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1.0e-12)
    columns = [base]
    for v in (z.clamp_min(0.0), (-z).clamp_min(0.0)):
        ordered = v.sort(dim=-1, descending=True).values
        pairs, fours = (expected_minimum(ordered, k) for k in (2, 4))
        edge, square = local(v)
        columns.extend(
            (ordered.mean(-1), ordered[..., 0], pairs, fours, edge - pairs, square - fours)
        )
    return columns


def combine(total, base, maps, weights):
    columns = spatial_columns(base, maps)
    result = total.numpy()
    for col, w in zip(columns, weights[1:], strict=True):
        a = col.numpy()
        result += (w / weights[0]) * (a - a.mean(1, keepdims=True))
    return result[0]


class Patches:
    def __init__(self, checkpoint):
        def head(path):
            data = checkpoint.arrays(BASE + path)
            return tuple(torch.from_numpy(data[k]).double() for k in ("center", "weights"))

        self.params = checkpoint.arrays(BASE + "patch-metric/dictionary.npz")
        self.pca = checkpoint.arrays(BASE + "nested-grams/dictionary.npz")
        self.state = {
            k: torch.as_tensor(self.params[k], dtype=torch.double)
            for k in (
                "sift_center",
                "sift_axes",
                "color_center",
                "color_axes",
                "learned_M",
                "learned_mean",
                "centers",
                "sigma",
                "temp",
            )
        }
        self.spectral = head("full-directions/working/spectral.npz")
        self.partial = head("pooled-orientations/working/partial.npz")
        model = checkpoint.json(BASE + "full-directions/model.json")
        if model["head"]["arm"] != "adjacent":
            raise ValueError("Different spatial evidence rule")
        self.weights = model["head"]["weights"]
        self.scales = model["scales"]

    def measure(self, blob):
        fields, ids, grids = sites(blob)
        q = descriptor(fields, ids, self.params, self.pca)
        layout = tiles(grids, len(ids))
        x, y = (vectors(f, ids, self.state) for f in (fields, orientation(fields)))
        value, maps = pool(*(moments_by_tile(v, self.state, layout) for v in (x, y)))
        base, local_scores = classify(value, self.spectral, maps)
        left, right = (partial(v, grids, self.state).double() for v in (x, y))
        other = classify(unit(left + right).float(), self.partial)
        total = self.scales[0] * base + self.scales[1] * other
        return q, combine(total, base, local_scores, self.weights)
