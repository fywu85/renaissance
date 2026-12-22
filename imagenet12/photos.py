"""Class votes, affine reconstruction and reciprocal local matching from training photos."""

from io import BytesIO
from itertools import combinations

import numpy as np
import torch
from PIL import Image

from features import encode, unit_rows
from population import class_ids, reference_rows
from sift import CFG, dsift

VOTE = "artifacts/classical-studies/official-direct-photo-vote/"
AFFINE = "artifacts/classical-studies/official-affine-photo-pursuit/"
GLOBAL = "artifacts/classical-studies/official-full-covariance-two-scale/deployment/"
K, SITES, D = 8, 256, 128
PAIRS = tuple(combinations(range(K + 1), 2))


def pixels(blob):
    with Image.open(BytesIO(blob)) as image:
        w, h = image.size
        scale = 144 / max(w, h)
        shape = (max(1, min(144, round(w * scale))), max(1, min(144, round(h * scale))))
        gray = np.asarray(
            image.convert("RGB").resize(shape, Image.Resampling.LANCZOS).convert("L"),
            dtype=np.float32,
        )
    for axis in (0, 1):
        n = gray.shape[axis]
        p = [(0, 0), (0, 0)]
        p[axis] = ((144 - n) // 2, (145 - n) // 2)
        gray = np.pad(gray, p, mode="reflect" if n > 1 else "edge")
    x = dsift(np.ascontiguousarray(gray), 8).astype(np.float64)
    if x.shape != (256, 128) or (x < 0).any() or not np.isfinite(x).all():
        raise ArithmeticError("Wrong pinned dense SIFT grid")
    out = np.sqrt(x / np.maximum(x.sum(1, keepdims=True), 1.0e-15))
    out -= out.mean(axis=0)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1.0e-12)


def unit(x):
    x = np.asarray(x, np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or norm.min() <= 1.0e-12:
        raise ValueError("Invalid projected training photograph")
    return x / norm


def reference_indices(projection, options, s, n, groups):
    """Use Fisher cosine only to choose examples. Exclude near copies in either projection."""
    x, y = unit(projection.reshape(2, -1))
    out = []
    for c in options:
        if c < 0 or c >= len(groups):
            raise ValueError("Wrong synset index")
        subset = groups[int(c)]
        cosine, second = s[subset] @ x, n[subset] @ y
        ids = np.argsort(-cosine, kind="stable")
        ids = ids[(cosine[ids] < 0.98) & (second[ids] < 0.98)]
        unique = {}
        for j in subset[ids]:
            unique.setdefault((s[j].tobytes(), n[j].tobytes()), j)
            if len(unique) == K:
                break
        if len(unique) < K:
            raise ValueError("Too few distinct neighbors")
        out.append(list(unique.values()))
    return np.stack(out)


def log_return(x, y):
    """Log mass of returning to the same patch after a soft match in both directions."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.shape[-2:] != (SITES, D) or b.shape[-2:] != (SITES, D):
        raise ValueError("Expected centered 16 by 16 grids")
    m = np.exp((a @ b.swapaxes(-1, -2) - 1.0) * (2 * np.log(SITES)))
    v = (m / m.sum(axis=-1, keepdims=True)) * (m / m.sum(axis=-2, keepdims=True))
    return np.log(v.sum(axis=(-1, -2)))


def links(q, references):
    """One query, K examples per candidate. Only actual pair comparisons enter the score."""
    if references.ndim != 4 or references.shape[1:] != (K, SITES, D):
        raise ValueError("Expected eight references per candidate")
    z = np.concatenate([np.broadcast_to(q, (len(references), 1, SITES, D)), references], axis=1)
    return np.stack([log_return(z[:, i], z[:, j]) for i, j in PAIRS], axis=1)


def summarize(values):
    """Each row contains the eight query edges and all 28 distinct reference edges."""
    if values.shape[-1] != len(PAIRS) or not np.isfinite(values).all():
        raise ValueError("Missing or invalid pair measurements")
    data = np.asarray(values, dtype=float)
    direct = data[..., :K]
    return np.stack(
        (direct[..., 0], direct[..., : K // 2].mean(-1), direct.mean(-1), data[..., K:].mean(-1)),
        axis=-1,
    )


def affine(s, n, cs, cn):
    """Fit an affine combination of the nearest references in one space.

    Evaluate the same combination in both projections at five prefix lengths.
    The first reference is the origin. Eliminate one coefficient at a time
    with Schur complements and add .25 to the other diagonal entries.
    """
    gs, gn = s @ s.mT, n @ n.mT
    gram = gs[:, 1:, 1:] - gs[:, 1:, :1] - gs[:, :1, 1:] + gs[:, :1, :1]
    gram = gram + 0.25 * torch.eye(15, dtype=gs.dtype)
    rhs = cs[:, 1:] - cs[:, :1] - gs[:, 1:, 0] + gs[:, :1, 0]
    basis = torch.eye(15, dtype=gs.dtype).expand(len(gs), -1, -1)
    a = torch.zeros_like(rhs)
    stages = [a]
    for i in range(15):
        column = gram[:, i]
        direction = basis[:, i]
        ratio = column / column[:, i : i + 1]
        delta = rhs[:, i : i + 1]
        a = a + (delta / column[:, i : i + 1]) * direction
        if i + 2 in (2, 4, 8, 16):
            stages.append(a)
        gram = gram - ratio[:, :, None] * column[:, None, :]
        basis = basis - ratio[:, :, None] * direction[:, None, :]
        rhs = rhs - ratio * delta
    w = torch.stack([torch.cat((1.0 - v.sum(1, keepdim=True), v), 1) for v in stages], dim=1)

    def error(c, g):
        return 2.0 * (w * c[:, None, :]).sum(2) - (w * (w @ g)).sum(2) - 1.0

    v = torch.stack((error(cs, gs), error(cn, gn)), dim=-1).reshape(len(s), 10)
    v = v - v.mean(dim=0, keepdim=True)
    return (v / v.square().mean(dim=0, keepdim=True).sqrt().clamp_min(1.0e-8)).clamp(-12.0, 12.0)


def l2(x):
    return x / torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp_min(1.0e-20)


class Photos:
    def __init__(self, cp, db):
        self.db = db
        self.encoder = cp.arrays(GLOBAL + "global-dictionary.npz")
        p = cp.arrays(VOTE + "projection.npz")
        self.matrix, self.offset = p["matrix"], p["offset"]
        raw = cp.arrays(VOTE + "gallery.npz")
        self.s, self.n = (unit(raw[k]) for k in ("s", "n"))
        self.bank = tuple(l2(torch.as_tensor(raw[k], dtype=torch.double)) for k in ("s", "n"))
        if hasattr(cp, "reference_indices"):
            self.rows = cp.reference_indices
            labels = class_ids(db.rows, self.rows)
        else:
            self.rows, labels = reference_rows(db.rows)
        if "labels" in raw and not np.array_equal(labels, raw["labels"]):
            raise ValueError("Gallery row order differs from training order")
        self.groups = np.split(
            np.argsort(labels, kind="stable"), np.bincount(labels).cumsum()[:-1]
        )
        self.labels = torch.from_numpy(labels)
        self.weight = torch.from_numpy(cp.arrays(AFFINE + "heads.npz")["prefix"])
        if (
            len(self.groups) != 1000
            or self.s.shape != self.n.shape
            or self.s.shape != (len(self.rows), 128)
        ):
            raise ValueError("Inconsistent photo gallery")

    def coordinates(self, blob):
        f = encode(blob, CFG, self.encoder)
        return (unit_rows(f[None]) @ self.matrix + self.offset)[0]

    def verify(self, blob, projection, shortlist):
        ids = reference_indices(projection, shortlist[:12], self.s, self.n, self.groups)
        views = np.stack([pixels(self.db.training_row(self.rows[j])) for j in ids.flat])
        return summarize(links(pixels(blob), views.reshape(12, K, SITES, D)))

    def scores(self, projection):
        vote, terms = responses(projection, self.bank, self.labels)
        return vote, (terms @ self.weight).numpy()[None]


def responses(projection, bank, labels):
    x, y = l2(torch.from_numpy(projection.reshape(2, -1)).double())
    s, n = bank
    cs, cn = (x[None] @ s.T)[0], (y[None] @ n.T)[0]
    eligible = cs.masked_fill((cs >= 0.98) | (cn >= 0.98), -torch.inf)
    # Stable gallery order breaks all ties, including the last retained score.
    order = np.argsort(-eligible.numpy(), kind="stable")
    ids = torch.from_numpy(order[:64])
    vote = cs.new_zeros(1000).scatter_add_(0, labels[ids], torch.softmax(cs[ids] / 0.05, dim=0))
    labels = labels.numpy()[order]
    within = np.argsort(labels, kind="stable")
    positions = np.bincount(labels).cumsum() - np.bincount(labels)
    ids = torch.from_numpy(order[within[positions[:, None] + np.arange(16)]])
    if not eligible[ids].isfinite().all():
        raise ValueError("Too few distinct references")
    scaled = affine(s[ids], n[ids], cs[ids], cn[ids])
    return vote.numpy()[None], scaled
