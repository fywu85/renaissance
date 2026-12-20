"""Dense paired patch sites and a spectral descriptor for reference lookup."""

from io import BytesIO

import numpy as np
import torch
from scipy.special import softmax

from sift import CFG, LUMA, PATCH, STEP, color_cells, dsift, image_grids

CHANNELS = ("sift", "color")
DIMS = (48, 14)
EPS = 0.02


def rootsift(hist):
    x = hist.double()
    return (x / x.sum(-1, keepdim=True).clamp_min_(torch.finfo(hist.dtype).tiny)).sqrt_().float()


def orientation(data):
    """A reflection of the measured field at fixed site identities."""
    sift, color, xy, group, counts = data
    n = len(sift)
    if (
        not n
        or sift.shape != (n, 128)
        or color.shape != (n, 96)
        or xy.shape != (n, 2)
        or group.shape != (n,)
    ):
        raise ValueError("Malformed site fields")
    channels = torch.tensor((4, 3, 2, 1, 0, 7, 6, 5), device=sift.device)
    rotated = sift.reshape(n, 4, 4, 8).flip(2).index_select(3, channels)
    cells = color.reshape(n, 4, 4, 6).flip(2)
    sites_xy = torch.stack((-xy[:, 0], xy[:, 1]), 1)
    index = (group // 4) * 4 + (sites_xy[:, 1] >= 0).int() * 2 + (sites_xy[:, 0] >= 0).int()
    return rotated.flatten(1), cells.flatten(1), sites_xy, index, counts


def nearest(index, src, dst):
    """Nearest site to the same center one octave below. Round ties upward."""
    a = (STEP * index + PATCH // 2) * dst - PATCH // 2 * src
    return np.clip((2 * a + STEP * src) // (2 * STEP * src), 0, max(0, (dst - PATCH) // STEP))


def sites(blob):
    values, shapes = [], []
    start = 0
    for j, (rgb, xy) in enumerate(image_grids(BytesIO(blob), CFG)):
        gray = np.ascontiguousarray(rgb @ LUMA / 255.0)
        v = rootsift(torch.from_numpy(dsift(gray, STEP)))
        ny, nx = [(s - PATCH) // STEP + 1 for s in rgb.shape[:2]]
        y, x = np.divmod(np.arange(len(xy)), nx)
        color = color_cells(rgb, x * STEP, y * STEP)
        group = 4 * j + 2 * (xy[:, 1] >= 0).astype(np.int32) + (xy[:, 0] >= 0)
        values.append((v.numpy(), color, xy, group))
        shapes.append((start, ny, nx, *rgb.shape[:2]))
        start += len(xy)
    pairs, grids = [], []
    for j in range(min(2, len(shapes) - 1), len(shapes)):
        offset, ny, nx, h, w = shapes[j]
        pos, _, cols, fh, fw = shapes[max(0, j - 2)]
        y = nearest(np.arange(ny), h, fh)
        x = nearest(np.arange(nx), w, fw)
        fine = (pos + y[:, None] * cols + x).ravel()
        pairs.append(np.column_stack((fine, offset + np.arange(ny * nx))))
        grids.append((ny, nx, j))
    fields = tuple(torch.from_numpy(np.concatenate(v)) for v in zip(*values, strict=True))
    return (*fields, np.array([start])), np.concatenate(pairs), grids


def descriptor(fields, ix, state, pca):
    """Compute the spectral coordinate in double precision, using native VLFeat."""
    a = state["centers"]
    sigma = state["sigma"]
    matrix = state["learned_M"]
    temp = float(state["temp"][0])
    width = 124

    def normal(z):
        return z / max(1.0e-30, np.linalg.norm(z))

    def one(data):
        raw = []
        for key, d, channel in zip(CHANNELS, DIMS, data[:2], strict=True):
            vals = (channel.numpy()[ix].astype(np.float64) - pca[key + "_center"]) @ pca[
                key + "_axes"
            ]
            z = vals[:, :, :d]
            raw.append(
                z * np.sqrt(d) / np.maximum(1.0e-12, np.linalg.norm(z, axis=-1, keepdims=True))
            )
        h = np.concatenate(raw, 2).reshape(len(ix), width)
        xy = data[2].numpy()[ix[:, 1]].astype(float)
        scale = data[3].numpy()[ix[:, 1]] // 4
        x = np.column_stack((h / np.sqrt(width), 0.4 * xy, 0.1 * (scale.astype(float) - 3)))
        distance = np.empty((len(x), len(a)))
        for j in range(0, len(x), 128):
            diff = x[j : j + 128, None, :] - a
            distance[j : j + len(diff)] = np.einsum("nkd,nkd->nk", diff @ matrix, diff)
        q = softmax(-0.5 * distance / temp, axis=1)
        m = q.sum(0)
        pooled = np.column_stack((m, (q.T @ x - m[:, None] * a) / sigma)) * len(a) / len(x)
        z = pooled - state["learned_mean"].reshape(len(a), -1)
        if np.linalg.norm(z) <= 1.0e-10:
            return np.zeros_like(z)
        return normal(z / np.sqrt(np.sqrt(z * z + EPS**2)))

    x = normal(one(fields) + one(orientation(fields)))
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    return normal((u * (s / np.sqrt(1.0 / x.shape[1] + s**2))) @ vh).ravel()
