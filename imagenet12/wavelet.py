"""Haar observations, exact Gaussian hidden Markov quadtrees, and pooled Fisher scores."""

from io import BytesIO

import numpy as np
import torch
from PIL import Image

LEVELS = 7
STATES = 4
DIMENSIONS = 12
COLOR = np.asarray(
    [
        [1 / np.sqrt(3), 1 / np.sqrt(2), 1 / np.sqrt(6)],
        [1 / np.sqrt(3), -1 / np.sqrt(2), 1 / np.sqrt(6)],
        [1 / np.sqrt(3), 0, -2 / np.sqrt(6)],
    ],
    dtype=np.float64,
)


def observations(blob, size=128):
    """Return signed Haar details and local means, from one root to the finest grid."""
    if size < 2 or size & (size - 1):
        raise ValueError("Expected a power-of-two image width")
    with Image.open(BytesIO(blob)) as source:
        im = source.convert("RGB")
        factor = size / max(im.size)
        shape = tuple(max(1, min(size, round(v * factor))) for v in im.size)
        im = im.resize(shape, Image.Resampling.LANCZOS)
        pixels = np.asarray(im, dtype=np.float64) / 255.0
    for axis in (0, 1):
        missing = size - pixels.shape[axis]
        if missing:
            pad = [(0, 0)] * 3
            pad[axis] = (missing // 2, missing - missing // 2)
            pixels = np.pad(pixels, pad, mode="reflect" if pixels.shape[axis] > 1 else "edge")
    cell = pixels @ COLOR
    fine_to_coarse = []
    while len(cell) > 1:
        a, b, c, d = cell[::2, ::2], cell[::2, 1::2], cell[1::2, ::2], cell[1::2, 1::2]
        local = (a + b + c + d) * 0.25
        h, v, diagonal = (a - b + c - d) * 0.25, (a + b - c - d) * 0.25, (a - b - c + d) * 0.25
        fine_to_coarse.append(
            np.concatenate(
                (local, np.arcsinh(8 * h), np.arcsinh(8 * v), np.arcsinh(8 * diagonal)), axis=-1
            ).astype(np.float32)
        )
        cell = local
    return fine_to_coarse[::-1]


def sum_children(x):
    b, h, w, k = x.shape
    return x.reshape(b, h // 2, 2, w // 2, 2, k).sum((2, 4))


def expand_parent(x):
    return x.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)


class Tree:
    """Shared level-specific multivariate emissions and parent-to-child categorical transitions."""

    def __init__(self, parameters, device="cpu", dtype=torch.float64):
        def local(k):
            return torch.as_tensor(parameters[k], device=device, dtype=dtype)

        self.offset, self.scale = local("offset"), local("scale")
        self.mean, self.var = local("mean"), local("variance")
        self.prior, self.transition = local("prior"), local("transition")
        self.levels, self.states, self.dims = self.mean.shape
        if (
            self.var.shape != self.mean.shape
            or self.prior.shape != (self.states,)
            or self.transition.shape != (self.levels - 1, self.states, self.states)
            or self.offset.shape != (self.levels, self.dims)
            or self.scale.shape != self.offset.shape
            or not all(
                torch.isfinite(v).all()
                for v in (self.offset, self.scale, self.mean, self.var, self.prior, self.transition)
            )
            or (self.var <= 0).any()
            or (self.scale <= 0).any()
            or (self.transition <= 0).any()
            or (self.prior <= 0).any()
        ):
            raise ValueError("Invalid hidden Markov tree parameters")
        if not torch.allclose(
            self.prior.sum(), self.prior.new_tensor(1.0), atol=1.0e-6, rtol=0
        ) or not torch.allclose(
            self.transition.sum(-1), torch.ones_like(self.transition[:, :, 0]), atol=1.0e-6, rtol=0
        ):
            raise ValueError("State probabilities must sum to one")
        self.marginal = [self.prior]
        for tr in self.transition:
            self.marginal.append(self.marginal[-1] @ tr)
        self.logt = self.transition.log()
        self.sd = self.var.sqrt()
        self.normal = -0.5 * torch.log(2 * np.pi * self.var).sum(-1)

    def posterior(self, observed):
        if len(observed) != self.levels:
            raise ValueError("Incorrect number of octaves")
        x = []
        up = [None] * self.levels
        for level, raw in enumerate(observed):
            z = torch.as_tensor(raw, device=self.mean.device, dtype=self.mean.dtype)
            if z.ndim != 4 or z.shape[1:] != (2**level, 2**level, self.dims):
                raise ValueError("Invalid octave grid")
            x.append((z - self.offset[level]) / self.scale[level])
        norm = self.mean.new_zeros(len(x[0]))
        for level in range(self.levels - 1, -1, -1):
            diff = x[level][:, :, :, None, :] - self.mean[level]
            value = self.normal[level] - 0.5 * (diff.square() / self.var[level]).sum(-1)
            if level + 1 < self.levels:
                child_message = torch.logsumexp(
                    self.logt[level] + up[level + 1].unsqueeze(-2), dim=-1
                )
                value = value + sum_children(child_message)
            logsum = torch.logsumexp(value, dim=-1)
            norm = norm + logsum.sum((1, 2))
            up[level] = value - logsum.unsqueeze(-1)
        root = self.prior.log() + up[0]
        loglike = norm + torch.logsumexp(root[:, 0, 0, :], dim=-1)
        gamma = [torch.softmax(root, dim=-1)]
        joint = [None]
        for level in range(1, self.levels):
            cond = torch.softmax(self.logt[level - 1] + up[level].unsqueeze(-2), dim=-1)
            edge = expand_parent(gamma[level - 1]).unsqueeze(-1) * cond
            joint.append(edge)
            gamma.append(edge.sum(-2))
        # Input standardization changes the absolute density by a class-independent Jacobian.
        jac = sum((4**level) * self.scale[level].log().sum() for level in range(self.levels))
        return loglike - jac, x, gamma, joint

    def features(self, observed):
        likelihood, x, gamma, joint = self.posterior(observed)
        octaves = []
        for level, (value, prob) in enumerate(zip(x, gamma, strict=True)):
            residual = (value[:, :, :, None, :] - self.mean[level]) / self.sd[level]
            means = (prob.unsqueeze(-1) * residual).flatten(-2)
            scales = (prob.unsqueeze(-1) * (residual.square() - 1) / np.sqrt(2.0)).flatten(-2)
            if level:
                parent = expand_parent(gamma[level - 1])
                transition = (
                    joint[level] - parent.unsqueeze(-1) * self.transition[level - 1]
                ).flatten(-2)
            else:
                transition = prob.new_zeros((*prob.shape[:3], self.states**2))
            local = torch.cat((prob - self.marginal[level], means, scales, transition), dim=-1)
            b, side, _, k = local.shape
            parts = []
            for g in (1, 2, 4):
                if g <= side:
                    n = side // g
                    pooled = local.reshape(b, g, n, g, n, k).mean((2, 4)).reshape(b, -1)
                    parts.append(pooled)
            v = torch.cat(parts, dim=1)
            v = v.sign() * v.abs().sqrt()
            octaves.append(v / torch.linalg.vector_norm(v, dim=1, keepdim=True).clamp_min(1.0e-15))
        out = torch.cat(octaves, dim=1)
        return out / torch.linalg.vector_norm(out, dim=1, keepdim=True).clamp_min(
            1.0e-15
        ), likelihood


class Wavelet:
    def __init__(self, cp, folder):
        self.tree = Tree(cp.arrays(folder + "tree.npz"))
        head = cp.arrays(folder + "tree-head.npz")
        self.w, self.b = (torch.from_numpy(head[k]) for k in ("weight", "bias"))

    def score(self, blob):
        rows, _ = self.tree.features([v[None] for v in observations(blob)])
        return (rows[0] @ self.w + self.b).numpy()
