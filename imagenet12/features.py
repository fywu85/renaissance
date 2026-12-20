"""Two-channel improved Fisher vector used for linear classifiers and retrieval."""

from io import BytesIO

import numpy as np

from sift import LUMA, PATCH, color_cells, dsift, fisher, image_grids

CHANNELS = ("sift", "color")


def descriptors(path, cfg):
    parts = []
    step = cfg["stride"]
    for rgb, xy in image_grids(path, cfg):
        gray = np.ascontiguousarray(rgb @ LUMA / 255)
        y, x = np.mgrid[0 : gray.shape[0] - PATCH + 1 : step, 0 : gray.shape[1] - PATCH + 1 : step]
        sift = dsift(gray, step)
        sift /= np.maximum(sift.sum(axis=1, keepdims=True), np.finfo(np.float32).tiny)
        np.sqrt(sift, out=sift)
        parts.append((sift, color_cells(rgb, x.ravel(), y.ravel()), xy))
    return tuple(np.concatenate(channel) for channel in zip(*parts, strict=True))


def project(raw, xy, encoder, name):
    proj = (raw - encoder[name + "_center"]) @ encoder[name + "_projection"]
    return np.ascontiguousarray(np.column_stack((proj, xy)), dtype=np.float32)


def encode(path, cfg, encoder):
    if isinstance(path, bytes):
        path = BytesIO(path)
    sift, color, xy = descriptors(path, cfg)
    parts = []
    for raw, name in zip((sift, color), CHANNELS, strict=True):
        x = project(raw, xy, encoder, name)
        out = fisher(x, *(encoder[name + "_" + k] for k in ("means", "variances", "priors")))
        norm = np.linalg.norm(out)
        if not np.isfinite(norm) or abs(norm - 1.0) > 2.0e-4:
            raise FloatingPointError(f"Invalid {name} Fisher norm {norm}")
        parts.append(out)
    return np.concatenate(parts)


def unit_rows(values):
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("Expected a matrix of feature rows")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Each feature row must have a finite positive norm")
    return values / norms
