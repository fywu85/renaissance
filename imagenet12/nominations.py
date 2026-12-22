"""Convert 15 score vectors to the two orderings used for nomination."""

import numpy as np
import torch

from detectors import PANEL
from rankings import ASSETS

TRANSFER = ASSETS + "conditional-full-score-margin-transfer/"
WIDTH = 60


def profile(order, classes=1000):
    n, e, w = order.shape
    indices = torch.as_tensor(order.astype(np.int64, copy=False))
    rank = torch.full((n, e, classes), 500, dtype=torch.int16)
    rank.scatter_(2, indices, torch.arange(1, w + 1, dtype=torch.int16).expand(n, e, w))
    value = torch.arange(1, w + 1, dtype=torch.float32).rsqrt()
    value = value / torch.linalg.vector_norm(value)
    x = torch.zeros(n, e, classes)
    x.scatter_(2, indices, value.expand(n, e, w))
    return rank.float(), x


def standardize(x):
    return (x - x.mean(2, keepdim=True)) / x.std(2, unbiased=False, keepdim=True).clamp_min(1.0e-5)


def correction(x, weights):
    # Avoid a full binary64 copy of every asset during deployment.
    pos = np.flatnonzero(weights)
    if not len(pos):
        return torch.zeros(x.shape[:2], dtype=torch.float64, device=x.device)
    return x[:, :, pos].double() @ torch.as_tensor(weights[pos], device=x.device)


def reference_profiles(order, labels, classes=1000):
    counts = np.bincount(labels, minlength=classes)
    if len(counts) != classes or counts.min() != counts.max():
        raise ValueError("Unbalanced training profiles")
    index = np.argsort(labels, kind="stable")
    profiles = profile(order, classes)[1][index].reshape(classes, -1, 15, classes).mean(1)
    return profiles.permute(1, 0, 2).contiguous()


def template_terms(order, reference):
    rank, x = profile(order, reference.shape[1])
    w = order.shape[2] + 1
    strength = torch.clamp(torch.log(w / rank) / np.log(w), min=0)
    agreement = torch.bmm(x.transpose(0, 1), reference.transpose(1, 2)).transpose(0, 1)
    off = standardize(agreement - x * torch.diagonal(reference, dim1=1, dim2=2)[None])
    terms = torch.cat((strength, (rank == 1).float(), (rank <= 5).float(), off), 1)
    return -torch.log(rank[:, 0]), terms.transpose(1, 2).contiguous()


class Template:
    """Match a query to each class mean of the per-specialist decision profiles."""

    def __init__(self, cp, folder, name):
        support = cp.arrays(folder + "reference-profiles.npz")
        self.weights = cp.arrays(folder + name + ".npz")["templates"][:60]
        order, labels = support["order"], support["labels"]
        self.ref = reference_profiles(order, labels)

    def scores(self, order):
        offset, terms = template_terms(order, self.ref)
        return (offset + correction(terms, self.weights)).numpy()


def describe(scores, panel_scores):
    n = len(scores)
    if (
        scores.shape != (n, 15, 1000)
        or panel_scores.shape != (n, 1000)
        or not np.isfinite(scores).all()
        or not np.isfinite(panel_scores).all()
    ):
        raise ValueError("Expected finite score vectors for all classes")
    order = np.argsort(-scores, axis=2, kind="stable")
    panel = np.argsort(-panel_scores, axis=1, kind="stable")
    possible = np.concatenate(
        (panel[:, :20], order[:, 0, :10], order[:, :, :2].reshape(n, -1)), axis=1
    )
    ids = np.full((n, WIDTH), -1, np.int16)
    for i, row in enumerate(possible):
        # Keep the panel order, then the affine and specialist order in a tie.
        _, first = np.unique(row, return_index=True)
        ids[i, : len(first)] = row[np.sort(first)]
    index = np.empty(order.shape, np.uint16)
    np.put_along_axis(
        index, order, np.broadcast_to(np.arange(1000, dtype=np.uint16), order.shape), axis=2
    )
    ranks = np.take_along_axis(index, np.maximum(ids[:, None], 0), axis=2).transpose(0, 2, 1)
    offset = np.take_along_axis(panel_scores, np.maximum(ids, 0), axis=1).astype(np.float64)
    offset -= offset[:, :1]
    shapes = np.take_along_axis(scores, order, axis=2)
    return ids, ranks, offset, shapes, panel


def margin_terms(ranks, offset, shapes, width):
    """The gap between first and second, and distances to the fifth score in each field."""
    values = np.take_along_axis(shapes, ranks.transpose(0, 2, 1), axis=2).transpose(0, 2, 1)
    first = shapes[:, None, :, 0]
    gap = (first - shapes[:, None, :, 1]) / width
    delta = values - shapes[:, None, :, 4]
    local = np.maximum(first - shapes[:, None, :, 19], 0.05 * width)
    log_rank = 1.0 - np.log1p(ranks.astype(float)) / np.log(1000.0)
    x = np.concatenate(
        (
            np.clip(offset[:, :, None], -15.0, 0.0),
            log_rank,
            ranks == 0,
            ranks < 5,
            np.clip(delta / width, -12.0, 12.0),
            np.clip(delta / local, -12.0, 12.0),
            (ranks == 0) * np.clip(gap, 0.0, 12.0),
        ),
        axis=2,
    )
    return x


def rescore(ranks, offset, shapes, width, coef):
    return margin_terms(ranks, offset, shapes, width) @ coef + offset


class Nominations:
    def __init__(self, cp):
        self.source = Template(cp, TRANSFER + "templates/", "coefficients")
        self.target = Template(cp, PANEL, "template-coefficients")
        data = cp.arrays(TRANSFER + "margin-weights.npz")
        self.width, self.coef = data["width"], data["genuine"]

    def orders(self, scores, original):
        """The template alternative has a separate pair of linear heads at positions 6 and 8."""
        orders = np.argsort(-scores, axis=1, kind="stable")[:, :100][None]
        base = self.source.scores(orders)
        ids, ranks, offset, shapes, panel = describe(scores[None], base)
        score = rescore(ranks, offset, shapes, self.width, self.coef)
        score[ids < 0] = -np.inf
        chosen = ids[0, np.argsort(-score[0], kind="stable")]
        chosen = chosen[chosen >= 0]
        rest = panel[0, ~np.isin(panel[0], chosen)]
        margin = np.concatenate((chosen, rest))[None, :100]
        orders[0, [6, 8]] = np.argsort(-original, axis=1, kind="stable")[:, :100]
        template = np.argsort(-self.target.scores(orders), axis=1, kind="stable")
        return margin, template[:, :100].astype(np.uint16)
