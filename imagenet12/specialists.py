"""Shared-posterior diagonal Fisher statistics and directed word co-occurrences."""

from io import BytesIO

import numpy as np
import torch

from detectors import PANEL
from features import descriptors, project
from nominations import TRANSFER
from sift import CFG, PATCH, dsift, image_grids
from texture import Texture

WORDS = 64
OFFSETS = tuple(pair for d in (6, 12) for pair in ((0, d), (d, 0), (d, d), (d, -d)))


class WordGrid:
    def __init__(self, dictionary, config):
        self.center = dictionary["sift_center"]
        self.projection = dictionary["sift_projection"]
        self.means = np.asarray(dictionary["word_centers"], dtype=np.float64)
        if self.means.shape != (WORDS, 64) or self.projection.shape != (128, 64):
            raise ValueError("Unexpected gradient vocabulary dimensions")
        self.bias = np.square(self.means).sum(axis=1)
        self.config = config

    def __call__(self, blob):
        grids = []
        step = self.config["stride"]
        for pixels, xy in image_grids(BytesIO(blob), self.config):
            gray = np.ascontiguousarray(pixels @ np.array([0.299, 0.587, 0.114], np.float32) / 255)
            hist = dsift(gray, step)
            hist /= np.maximum(hist.sum(axis=1, keepdims=True), np.finfo(np.float32).tiny)
            roots = np.sqrt(hist, out=hist)
            x = ((roots - self.center) @ self.projection).astype(np.float64)
            words = (self.bias - 2 * (x @ self.means.T)).argmin(axis=1)
            shape = tuple(1 + (s - PATCH) // step for s in gray.shape)
            if len(words) != len(xy) or np.prod(shape) != len(words):
                raise ValueError("Word map has lost its native descriptor ordering")
            grids.append(words.astype(np.uint8).reshape(shape))
        return grids


def endpoints(grid, dy, dx):
    height, width = grid.shape
    if dy >= height or abs(dx) >= width:
        return None
    left, right = max(0, -dx), min(width, width - dx)
    source = grid[: height - dy, left:right].ravel().astype(np.int32)
    dest = grid[dy:, left + dx : right + dx].ravel().astype(np.int32)
    return source, dest


def ordered_pairs(grids):
    words = WORDS
    offsets = OFFSETS
    counts = np.zeros((len(offsets), words, words), dtype=np.float64)
    unary = np.zeros(words, dtype=np.int64)
    for grid in grids:
        unary += np.bincount(grid.ravel(), minlength=words)
        for i, (dy, dx) in enumerate(offsets):
            pair = endpoints(grid, dy, dx)
            if pair is not None:
                start, end = pair
                counts[i] += np.bincount(words * start + end, minlength=words**2).reshape(
                    words, words
                )
    total = counts.sum(axis=(1, 2), keepdims=True)
    marginal = unary / unary.sum()
    fallback = np.broadcast_to(np.outer(marginal, marginal), counts.shape).copy()
    frequencies = np.divide(counts, total, out=fallback, where=total > 0)
    return (np.sqrt(frequencies).ravel() / np.sqrt(len(offsets))).astype(np.float32)


def gaussian_terms(mu, var, prior):
    inv = 1 / var
    lin = mu * inv
    bias = prior.clamp_min(1.0e-300).log() - 0.5 * (
        var.log() + mu.square() * inv + np.log(2 * np.pi)
    ).sum(-1)
    return lin.T.contiguous(), (-0.5 * inv.T).contiguous(), bias


def logits(x, xx, coef):
    return x @ coef[0] + xx @ coef[1] + coef[2]


def encode(mass, one, two, mean, var, prior, n):
    a = (one - mass * mean) / var.sqrt()
    b = ((two - 2 * mean * one + mass * mean.square()) / var - mass) / np.sqrt(2.0)
    z = torch.stack((a, b)) * (prior.clamp_min(1.0e-30).rsqrt() / n)[None, :, None]
    z = (z.sign() * z.abs().sqrt()).reshape(-1)
    return (z / z.norm().clamp_min(1.0e-12)).float().cpu().numpy()


def gradients(blob, route, color, dictionary):
    grad, rgb, xy = descriptors(BytesIO(blob), CFG)
    x = torch.from_numpy(project(grad, xy, route, "sift")).double()
    means, var = (torch.as_tensor(color[k][0], dtype=torch.double) for k in ("means", "variances"))
    basis = route["color_projection"][:, : means.shape[-1]]
    c = torch.from_numpy(
        np.ascontiguousarray((rgb - route["color_center"]) @ basis, dtype=np.float32)
    ).double()
    m, v, p = (
        torch.as_tensor(dictionary["sift_" + k], dtype=torch.double)
        for k in ("means", "variances", "priors")
    )
    cm, cv, cw = (
        torch.as_tensor(dictionary["child_" + k], dtype=torch.double)
        for k in ("means", "variances", "prob")
    )
    xx = x.square()
    coarse = logits(x, xx, gaussian_terms(m, v, p))
    coarse[:, p < 1.0e-6] = -torch.inf
    parent = coarse.softmax(1)
    left, right = (gaussian_terms(cm[:, j], cv[:, j], cw[:, j]) for j in (0, 1))
    prob = logits(x, xx, [a - b for a, b in zip(right, left, strict=True)]).sigmoid()
    aligned = encode(
        parent.sum(0)[:, None], parent.T @ c, parent.T @ c.square(), means, var, p, len(x)
    )

    # Children discard small memberships after the conditional colour calculation.
    parent.masked_fill_(parent < 1.0e-6, 0.0)

    def moments(weight):
        return weight.sum(0)[:, None], weight.T @ x, weight.T @ xx

    lower, upper = moments(parent * (1.0 - prob)), moments(parent * prob)
    joint = [
        torch.stack(pair, dim=1).reshape(2 * len(m), -1) for pair in zip(lower, upper, strict=True)
    ]
    split = encode(
        *joint,
        cm.reshape(-1, m.size(1)),
        cv.reshape(-1, m.size(1)),
        (p[:, None] * cw).reshape(-1),
        len(x),
    )
    return aligned, split


class Specialists:
    def __init__(self, cp):
        self.route = cp.arrays(PANEL + "binding/routing.npz")
        self.color = cp.arrays(PANEL + "binding/conditional-color.npz")
        self.dictionary = cp.arrays(PANEL + "gaussians/dictionary.npz")
        self.words = WordGrid(cp.arrays(PANEL + "pairs/word-centers.npz"), CFG)
        self.texture = Texture(cp)
        self.heads = {}
        for base, keys in (
            (PANEL, ("scatter", "binding", "pairs", "gaussians")),
            (TRANSFER, ("binding", "gaussians")),
        ):
            for name in keys:
                root = base + name + "/"
                self.heads[base, name] = (
                    torch.tensor(cp.array(root + "weights.npy"), dtype=torch.double),
                    cp.array(root + "bias.npy"),
                )

    def score(self, base, name, row):
        w, b = self.heads[base, name]
        val = torch.from_numpy(row[None]).double() @ w
        return val[0].numpy() + b

    def scores(self, blob):
        binding, split = gradients(blob, self.route, self.color, self.dictionary)
        pair = ordered_pairs(self.words(blob))
        scatter = self.texture.scatter(blob)
        full = [
            self.score(PANEL, "scatter", scatter),
            self.score(TRANSFER, "binding", binding),
            self.score(PANEL, "pairs", pair),
            self.score(TRANSFER, "gaussians", split),
        ]
        other = [self.score(PANEL, "binding", binding), self.score(PANEL, "gaussians", split)]
        return np.stack(full), np.stack(other), self.texture.rfm(blob)
