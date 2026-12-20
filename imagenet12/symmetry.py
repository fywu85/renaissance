"""Bilateral symmetry axes from reflected scale-space RootSIFT matches."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image

from sift import library


def extract(blob):
    with Image.open(BytesIO(blob)) as image:
        gray = image.convert("L")
    size = tuple(max(16, round(320 * s / max(gray.size))) for s in gray.size)
    pixels = np.asarray(gray.resize(size, Image.Resampling.BILINEAR), np.float32)
    nmax = 192
    frames = np.empty((nmax, 4), np.float32)
    local = np.empty((nmax, 128), np.float32)
    n = library().keypoint_sift(pixels, *size, nmax, frames, local)
    if not 0 <= n <= nmax:
        raise ValueError("Invalid VLFeat keypoint count")
    f, desc = frames[:n], local[:n]
    if (
        not np.isfinite(f).all()
        or np.any(f[:, 2] <= 0)
        or not np.allclose(np.linalg.norm(desc, axis=1), 1, atol=2e-5)
    ):
        raise ValueError("Invalid scale-space frame or RootSIFT normalization")
    return f, desc, size


def mirrored(descriptors):
    # Canonical keypoint orientation points along +x. Reflection reverses y and gradient azimuth.
    h = np.asarray(descriptors).reshape(-1, 4, 4, 8)
    return np.take(h[:, ::-1, :, :], (-np.arange(8)) % 8, axis=3).reshape(-1, 128)


@dataclass
class Axis:
    normal: np.ndarray
    center: np.ndarray
    half_extent: np.ndarray
    pairs: int
    support: float
    valid: bool


def default(size):
    size = np.asarray(size, np.float64)
    diag = np.linalg.norm(size)
    return Axis(np.array([1.0, 0.0]), (size - 1.0) / (2 * diag), size / (2 * diag), 0, 0.0, False)


def canonical(vector):
    return -vector if vector[0] < 0 or (vector[0] == 0 and vector[1] < 0) else vector


def edges(frames, descriptors, size):
    diagonal = np.linalg.norm(size)
    xy = frames[:, :2].astype(np.float64) / diagonal
    scale = frames[:, 2].astype(np.float64) / diagonal
    angles = frames[:, 3]
    delta = xy[None, :, :] - xy[:, None, :]
    length = np.linalg.norm(delta, axis=2)
    logratio = np.log(scale[:, None] / scale[None, :])
    similarity = np.asarray(descriptors @ mirrored(descriptors).T, np.float64)
    theta = np.arctan2(delta[:, :, 1], delta[:, :, 0])
    facing = 0.5 - 0.5 * np.cos(angles[:, None] + angles[None, :] - 2 * theta)
    eligible = (length >= np.maximum(0.065, 2.5 * (scale[:, None] + scale[None, :]))) & (
        abs(logratio) < 0.65
    )
    weights = (
        np.maximum((similarity - 0.70) / 0.30, 0.0) ** 2
        * facing**2
        * np.exp(-0.5 * (logratio / 0.35) ** 2)
    )
    weights[~eligible] = 0.0
    top = np.argsort(-weights, axis=1, kind="stable")[:, :3]
    keep = np.zeros_like(eligible)
    keep[np.arange(len(xy))[:, None], top] = True
    i, j = np.where(np.triu((keep | keep.T) & (weights > 0), k=1))
    return xy, i, j, weights[i, j], (0.022 + 0.65 * (scale[i] + scale[j]))


def quantile(values, weights, p):
    order = np.argsort(values, kind="stable")
    c = np.cumsum(weights[order])
    return float(values[order[min(int(np.searchsorted(c, c[-1] * p)), len(order) - 1)]])


def estimate(frames, descriptors, size):
    if len(frames) < 6:
        return default(size)
    xy, i, j, weights, tol = edges(frames, descriptors, size)
    if len(i) < 3:
        return default(size)
    delta = xy[j] - xy[i]
    length = np.linalg.norm(delta, axis=1)
    normals = delta / length[:, None]
    mid = (xy[j] + xy[i]) * 0.5
    offsets = np.einsum("ij,ij->i", normals, mid)
    # Squared distance between the reflection of one endpoint and its actual partner.
    err2 = 4 * (normals @ mid.T - offsets[:, None]) ** 2 + np.maximum(
        length[None, :] ** 2 - (normals @ delta.T) ** 2, 0.0
    )
    votes = np.exp(-0.5 * err2 / tol[None, :] ** 2) @ weights
    b = int(votes.argmax())
    n, rho = canonical(normals[b]), float(canonical(normals[b]) @ mid[b])
    for _ in range(2):
        error = 4 * (mid @ n - rho) ** 2 + np.maximum(length**2 - (delta @ n) ** 2, 0.0)
        weight = weights * np.exp(-0.5 * error / tol**2)
        weight /= weight.sum()
        origin = weight @ mid
        centered = mid - origin
        gram = 4 * (centered.T * weight) @ centered - (delta.T * weight) @ delta
        _, vectors = np.linalg.eigh(gram)
        n = canonical(vectors[:, 0])
        rho = float(n @ origin)
    error = 4 * (mid @ n - rho) ** 2 + np.maximum(length**2 - (delta @ n) ** 2, 0.0)
    near = error <= (1.75 * tol) ** 2
    count = int(near.sum())
    if count < 3 or len(np.unique(np.r_[i[near], j[near]])) < 6:
        return default(size)
    weight = weights[near] * np.exp(-0.5 * error[near] / tol[near] ** 2)
    tangent = np.array([-n[1], n[0]])
    center = rho * n + quantile(mid[near] @ tangent, weight, 0.5) * tangent
    ends = np.concatenate((xy[i[near]], xy[j[near]])) - center
    both = np.tile(weight, 2)
    minimum = 0.16 * min(size) / np.linalg.norm(size)
    extent = np.maximum(
        minimum,
        1.35
        * np.array(
            [quantile(abs(ends @ n), both, 0.90), quantile(abs(ends @ tangent), both, 0.90)]
        ),
    )
    return Axis(n, center, extent, count, float(weight.sum()), True)


def crop(blob):
    f, d, size = extract(blob)
    axis = estimate(f, d, size)
    if not axis.valid:
        return None
    with Image.open(BytesIO(blob)) as source:
        im = source.convert("RGB")
    extent = axis.half_extent * np.linalg.norm(size)
    normal = axis.normal
    tangent = np.array([-normal[1], normal[0]])
    half = np.column_stack((extent[0] * normal, extent[1] * tangent))
    span = abs(half).sum(1)
    lim = np.asarray(size, dtype=float) - 1.0
    half *= min(1.0, float(np.min(lim / (2 * np.maximum(span, 1.0e-12)))))
    span = abs(half).sum(1)
    center = np.clip(axis.center * np.linalg.norm(size), span, np.maximum(span, lim - span))
    old = np.array(im.size) / np.array(size)
    center = (center + 0.5) * old - 0.5
    half = old[:, None] * half
    lengths = 2 * np.linalg.norm(half, axis=0)
    dims = np.maximum(24, np.rint(lengths * min(1.0, 320.0 / lengths.max())).astype(int))
    matrix = np.column_stack((2 * half / dims[None, :], center + 0.5 - half.sum(1)))
    field = im.transform(
        tuple(dims),
        Image.Transform.AFFINE,
        tuple(matrix.ravel()),
        resample=Image.Resampling.BILINEAR,
    )
    out = BytesIO()
    field.save(out, format="PNG", compress_level=1, icc_profile=b"")
    return out.getvalue()
