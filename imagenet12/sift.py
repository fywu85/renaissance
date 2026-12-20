"""Typed bindings for 24-pixel dense RootSIFT, improved Fisher vectors and normalization."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

PATCH, STEP, CELL = 24, 4, 6
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
LEVELS = (1.0, 2**-0.5, 0.5, 2**-1.5, 0.25)
CFG = dict(pixel_cap=100000, scales=LEVELS, stride=STEP)


@lru_cache(maxsize=1)
def library():
    path = Path(__file__).resolve().parent / ".build/image.so"
    if not path.is_file():
        raise RuntimeError("Build the VLFeat adapters with build.py first")
    lib = ct.CDLL(str(path))
    flags = ("C_CONTIGUOUS", "ALIGNED")
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags=flags)
    i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags=flags)
    n, size = ct.c_int, ct.c_size_t
    lib.vl_get_version_string.restype = ct.c_char_p
    if lib.vl_get_version_string() != b"0.9.21":
        raise RuntimeError("Expected VLFeat 0.9.21")
    lib.keypoint_sift.argtypes = [f32, n, n, n, f32, f32]
    lib.dense.argtypes = [f32, n, n, n, f32, n]
    lib.streamed_fisher.argtypes = [f32, f32, size, size, f32, f32, f32, size, size]
    lib.normalize_fisher_components.argtypes = [
        f32,
        f32,
        size,
        size,
        size,
        size,
        i32,
        n,
        ct.c_double,
    ]
    return lib


def dsift(gray, step):
    h, w = gray.shape
    if step < 1 or min(w, h) < PATCH:
        raise ValueError("Invalid dense SIFT grid")
    n = ((w - 24) // step + 1) * ((h - 24) // step + 1)
    out = np.empty((n, 128), np.float32)
    if library().dense(gray, w, h, step, out, n) != n:
        raise RuntimeError("VLFeat and patch grid disagree")
    return out


def fisher(x, means, variances, priors):
    n, d = x.shape
    k = len(priors)
    if (
        means.shape != (k, d)
        or variances.shape != means.shape
        or priors.ndim != 1
        or min(n, d, k) < 1
    ):
        raise ValueError("Invalid Fisher input shapes")
    out = np.empty(2 * k * d, np.float32)
    if library().streamed_fisher(out, x, n, d, means, variances, priors, k, 16):
        raise MemoryError("Could not allocate the batched Fisher workspace")
    return out


CHANNELS, COMPONENTS, WIDTH = 2, 1024, 66
ARMS = ("coherent", "scrambled", "identity")


@lru_cache(maxsize=4)
def shifts(seed, channels=CHANNELS, components=COMPONENTS, width=WIDTH):
    return np.random.default_rng(seed).integers(0, components, (channels, width), dtype=np.int32)


def normalize_components(x, arm, seed, channels=CHANNELS, components=COMPONENTS, width=WIDTH):
    v = np.asarray(x)
    if (
        arm not in ARMS
        or v.dtype != np.float32
        or v.ndim not in (1, 2)
        or min(channels, components, width) < 1
        or not v.size
        or v.shape[-1] != channels * 2 * components * width
    ):
        raise ValueError("Invalid Fisher coordinates, layout or grouping")
    if arm == "identity":
        return v
    batch = np.ascontiguousarray(v.reshape(-1, v.shape[-1]))
    out = np.empty_like(batch)
    error = library().normalize_fisher_components(
        batch,
        out,
        len(batch),
        channels,
        components,
        width,
        shifts(seed, channels, components, width),
        int(arm == "scrambled"),
        0.5 / np.sqrt(components),
    )
    if error:
        raise ValueError(f"Fisher component normalization failed with code {error}")
    return out.reshape(v.shape)


def color_cells(rgb, x, y):
    """Vectorized cell population mean and std in RGB order using summed areas."""
    # Sum integer intensities and squares exactly. Float32 prefix sums would
    # lose precision in near-uniform cells late in a large image.
    offsets = np.arange(4) * CELL
    left = x[:, None, None] + offsets[None, None, :]
    top = y[:, None, None] + offsets[None, :, None]
    moments = []
    for power in (1, 2):
        a = rgb.astype(np.int64)
        if power == 2:
            a *= a
        t = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
        total = (
            t[top + CELL, left + CELL] - t[top, left + CELL] - t[top + CELL, left] + t[top, left]
        )
        moments.append(total / (CELL**2))
    mean, second = moments
    std = np.sqrt(np.maximum(second - mean**2, 0))
    return (np.concatenate((mean, std), axis=-1).reshape(len(x), 96) / 255).astype(np.float32)


def image_grids(image, cfg):
    with Image.open(image) as source:
        original = source.convert("RGB")
    w, h = original.size
    shrink = min(1.0, (cfg["pixel_cap"] / (w * h)) ** 0.5)
    base = (max(1, int(w * shrink)), max(1, int(h * shrink)))
    if base != original.size:
        original = original.resize(base, Image.Resampling.LANCZOS)
    for i, scale in enumerate(cfg["scales"]):
        width, height = (max(1, round(s * scale)) for s in original.size)
        if i and min(width, height) < PATCH:
            continue
        plane = (
            original
            if (width, height) == original.size
            else original.resize((width, height), Image.Resampling.LANCZOS)
        )
        pixels = np.pad(
            np.asarray(plane),
            ((0, max(0, PATCH - height)), (0, max(0, PATCH - width)), (0, 0)),
            mode="edge",
        )
        step = cfg["stride"]
        y, x = np.mgrid[
            0 : pixels.shape[0] - PATCH + 1 : step, 0 : pixels.shape[1] - PATCH + 1 : step
        ]
        xx = np.minimum(x.ravel() + PATCH / 2, width / 2 if width < PATCH else width) / width - 0.5
        yy = (
            np.minimum(y.ravel() + PATCH / 2, height / 2 if height < PATCH else height) / height
            - 0.5
        )
        yield pixels, np.column_stack((xx, yy)).astype(np.float32)
