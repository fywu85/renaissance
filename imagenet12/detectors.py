"""Exemplar SVMs, calibrated pairwise margins and three masked colour fields."""

from io import BytesIO

import numpy as np
import torch

from photos import l2
from rankings import ASSETS, opponent_descriptors
from sift import fisher, normalize_components
from symmetry import crop
from views import reflected_pixels

PANEL = ASSETS + "official-decision-profiles/"
PAIR = PANEL + "binary-fisher/"
GRID = 8
Y, X = np.indices((GRID, GRID))
RADIUS = ((X - 3.5) ** 2 + (Y - 3.5) ** 2).ravel() / 24.5
CENTER = RADIUS <= np.sort(RADIUS)[23]


def gallery_input(raw):
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] != 256:
        raise ValueError("Expected two image projections of 128 coordinates")
    out = []
    for view in (raw[:, :128], raw[:, 128:]):
        norms = np.sqrt(np.einsum("ij,ij->i", view, view, dtype=np.float64))
        if np.any(norms <= 0) or not np.isfinite(norms).all():
            raise ValueError("Invalid photo projection")
        out.append((view / norms[:, None]).astype(np.float32))
    return np.column_stack(out)


def blocks(cp, folder, n, digits):
    """Materialize the contiguous bank once for all queries."""
    out = None
    for first in range(0, n, 8192):
        a = cp.array(folder + f"{first:0{digits}d}.npy")
        if out is None:
            out = np.empty((n, a.shape[1]), dtype=a.dtype)
        if len(a) != min(n - first, 8192):
            raise ValueError("Wrong block length")
        out[first : first + len(a)] = a
    return torch.from_numpy(out)


class Detectors:
    def __init__(self, cp):
        n = len(cp.reference_indices) if hasattr(cp, "reference_indices") else 1069167
        self.directions = blocks(cp, PANEL + "exemplar/directions/", n, 7)
        self.basis = cp.arrays(PAIR + "opponent-basis.npz")
        self.stats = []
        self.weights = []
        for name in ("fisher", "opponent"):
            self.stats.append(cp.arrays(PAIR + name + "-statistics.npz"))
            self.weights.append(blocks(cp, PAIR + "pairs/" + name + "/", 499500, 6))
        self.temperature = self.stats[0].get(
            "temperature", (0.41540280762940096, 0.25599967524036543)
        )
        self.i, self.j = torch.triu_indices(1000, 1000, 1)

    def exemplar(self, photos, query):
        """Class votes from the 64 best exemplar detectors excluding both kinds of near copies."""
        x, y = l2(torch.as_tensor(query.reshape(2, -1), dtype=torch.double))
        s, n = photos.bank
        dots = (x[None] @ self.directions.T)[0]
        dots.masked_fill_(((s @ x) >= 0.98) | ((n @ y) >= 0.98), -torch.inf)
        ids = torch.argsort(dots, descending=True, stable=True)[:64]
        if not dots[ids].isfinite().all():
            raise ValueError("Too few distinct exemplar references")
        votes = torch.softmax(dots[ids] / 0.05, dim=0)
        return votes.new_zeros(1000).scatter_add_(0, photos.labels[ids], votes).numpy()

    def pair(self, query, opponent):
        """For each class, normalize its pairwise log odds against all alternatives."""
        v = normalize_components(opponent, 1, 512, 98)
        color = v @ self.basis["basis"] + self.basis["offset"]
        margins = []
        views = (gallery_input(query[None]), color[None])
        for x, st, w in zip(views, self.stats, self.weights, strict=True):
            z = ((x.astype(float) - st["center"]) @ st["transform"]).astype(np.float32)
            coord = torch.from_numpy(np.column_stack((z, np.ones(1, np.float32))))
            margins.append(coord @ w.T)
        combined = (
            float(self.temperature[0]) * margins[0] + float(self.temperature[1]) * margins[1]
        )
        matrix = combined.new_zeros((1, 1000, 1000))
        matrix[:, self.i, self.j] = combined
        matrix[:, self.j, self.i] = -combined
        return -torch.logsumexp(-matrix, dim=2).numpy()[0]


def select_patches(xy, mask, reflected):
    grid = mask.reshape(GRID, GRID)
    if reflected:
        grid = grid[:, ::-1]
    sites = np.clip(np.floor((xy + 0.5) * GRID).astype(np.int32), 0, GRID - 1)
    keep = grid[sites[:, 1], sites[:, 0]]
    if keep.any():
        return keep, False
    # Exact, deterministic nearest available centers on extremely sparse grids.
    centers = np.column_stack(np.nonzero(grid)[::-1]) + 0.5
    squared = (((xy[:, None, :] + 0.5) * GRID - centers[None, :, :]) ** 2).sum(2).min(1)
    return squared == squared.min(), True


def color_fields(blob, model):
    global_pair, centered_pair = [], []
    for j, image in enumerate((BytesIO(blob), reflected_pixels(BytesIO(blob)))):
        raw, xy = opponent_descriptors(image)
        visual = (raw - model["center"]) @ model["basis"]
        x = np.ascontiguousarray(np.column_stack((visual, xy)), dtype=np.float32)
        selected, _ = select_patches(xy, CENTER, bool(j))
        params = [model[k] for k in ("means", "variances", "priors")]
        global_pair.append(fisher(x, *params))
        centered_pair.append(fisher(x[selected], *params))
    return [
        normalize_components(np.stack(pair), 1, 512, 98).mean(0, dtype=np.float64)
        for pair in (global_pair, centered_pair)
    ]


class Color:
    def __init__(self, cp, dictionary):
        folder = PANEL + "colour/"
        self.dictionary = dictionary
        self.w = torch.tensor(cp.array(folder + "weights.npy"), dtype=torch.double)
        self.b = torch.tensor(cp.array(folder + "bias.npy"), dtype=torch.double)
        cal = cp.arrays(folder + "field-calibration.npz")
        self.slope = cal["covariance_slope"][0]
        self.offset = cal["covariance_offset"][0]

    def scores(self, blob):
        whole, center = color_fields(blob, self.dictionary)
        field = crop(blob)
        aligned = whole if field is None else color_fields(field, self.dictionary)[0]
        z = torch.from_numpy(np.stack((whole, center, aligned)))
        return (z @ self.w + self.b).numpy() * self.slope + self.offset
