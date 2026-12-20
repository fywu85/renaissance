"""Global Fisher SVMs, scale integration, subwindows and photograph orientation."""

from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp

from features import encode
from photos import GLOBAL
from sift import CFG, normalize_components

WIDTH = 135168
WEIGHTS = np.r_[np.full(4, 0.5 / 4), np.full(9, 0.5 / 9)]
LUMA = np.array([0.299, 0.587, 0.114])


def reflected_pixels(image):
    with Image.open(image) as src:
        rgb = src.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    # PPM passes the exact decoded pixels to the existing image encoder.
    data = BytesIO()
    rgb.save(data, format="PPM")
    data.seek(0)
    return data


def window(box, size, center=False):
    rect = np.asarray(box, np.float64).reshape(2, 2)
    extent = np.minimum(1.0, 1.15 * (rect[1] - rect[0]))
    mid = np.full(2, 0.5) if center else rect.mean(axis=0)
    lo = np.clip(mid - 0.5 * extent, 0.0, 1.0 - extent)
    size = np.asarray(size, np.int32)
    start = np.minimum(size - 1, np.floor(lo * size).astype(np.int32))
    stop = np.minimum(size, np.maximum(start + 1, np.ceil((lo + extent) * size).astype(np.int32)))
    return tuple(int(v) for v in np.r_[start, stop])


def scaled_view(rgb, where):
    cropped = rgb.crop(where)
    w, h = cropped.size
    scale = np.sqrt(100000 / (w * h))
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    resized = cropped.resize(size, Image.Resampling.LANCZOS) if cropped.size != size else cropped
    out = BytesIO()
    resized.save(out, format="PPM")
    return out.getvalue()


def corners(size):
    """First the established center field, then corners with diagonals opposite in memory."""
    center = window((0.175, 0.175, 0.825, 0.825), size)
    w, h = center[2] - center[0], center[3] - center[1]
    return (center, *((x, y, x + w, y + h) for y in (0, size[1] - h) for x in (0, size[0] - w)))


def boxes(size):
    """Use the exact five earlier fields and a regular lattice at the next smaller scale."""
    w, h = size
    sw, sh = (w + 1) // 2, (h + 1) // 2
    return (
        *corners(size),
        *(
            (x, y, x + sw, y + sh)
            for y in (0, (h - sh) // 2, h - sh)
            for x in (0, (w - sw) // 2, w - sw)
        ),
    )


def presence(log_p, weights):
    """Log of one minus the weighted geometric mean of probabilities of absence."""
    lp = np.asarray(log_p, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if (
        lp.ndim != 3
        or w.shape != (lp.shape[1],)
        or (w <= 0).any()
        or abs(w.sum() - 1.0) > 1.0e-12
        or not np.isfinite(lp).all()
        or lp.max() > 1.0e-10
    ):
        raise ValueError("Invalid crop probabilities or weights")
    # For very small p, log(-log(1-p)) = log(p) to double precision.
    with np.errstate(divide="ignore"):
        log_hazard = np.log(-np.log(-np.expm1(np.minimum(lp, 0.0))))
        log_hazard = np.where(lp < -33.0, lp, log_hazard)
        union = logsumexp(log_hazard + np.log(w)[None, :, None], axis=1)
        result = np.log(-np.expm1(-np.exp(np.clip(union, -700.0, 700.0))))
    return np.where(union < -33.0, union, result)


def derivatives(pixels, width):
    sigma = (width, width, 0.0) if pixels.ndim == 3 else (width, width)
    x = gaussian_filter(pixels, sigma, order=(0, 1, 0)[: pixels.ndim], mode="reflect")
    y = gaussian_filter(pixels, sigma, order=(1, 0, 0)[: pixels.ndim], mode="reflect")
    return x, y


def angular(x, y):
    """Gradient magnitudes weight unsigned first and second circular moments on axial data."""
    norm = np.hypot(x, y)
    mag = norm.sum()
    u = (x + 1j * y) / np.maximum(1.0e-12, norm)
    den = max(1.0e-12, mag)
    return complex(np.sum(norm * u**2) / den), complex(np.sum(norm * u**4) / den)


def support(size, theta):
    """A common central rectangle inscribed at both signs, leaving a two-pixel filter halo."""
    w, h = size
    if not np.isfinite(theta) or abs(theta) > 22.5 or theta == 0.0 or min(w, h) <= 4:
        raise ValueError("Expected a measurable oblique frame")
    a = np.deg2rad(abs(theta))
    c, s = np.cos(a), np.sin(a)
    ratio = min((w - 4) / (c * w + s * h), (h - 4) / (s * w + c * h))
    width, height = np.floor(np.array(size) * ratio).astype(int)
    if min(width, height) < 1:
        raise ValueError("Frame too narrow")
    return int(width), int(height)


def extract(rgb, theta, shape):
    """A positive angle levels clockwise normals measured in downward-positive raster coordinates."""
    w, h = rgb.size
    dw, dh = shape
    radians = np.deg2rad(theta)
    c, s = np.cos(radians), np.sin(radians)
    mat = (c, -s, (w - c * dw + s * dh) * 0.5, s, c, (h - s * dw - c * dh) * 0.5)
    return rgb.transform(shape, Image.Transform.AFFINE, mat, resample=Image.Resampling.BICUBIC)


def tilt(rgb):
    """Use a tilt correction only for a stable fourth angular moment across scales."""
    ratio = min(1.0, 256 / max(rgb.size))
    img = (
        rgb.resize(tuple(max(1, round(s * ratio)) for s in rgb.size), Image.Resampling.LANCZOS)
        if ratio < 1
        else rgb
    )
    x = np.asarray(img, dtype=float) / 255.0
    gx, gy = derivatives(x, 1.0)
    _, v = angular(gx @ LUMA, gy @ LUMA)
    _, s = angular(*derivatives(x @ LUMA, np.sqrt(5.0)))
    fine, coarse = np.angle([v, s], deg=True) / 4.0
    angle = np.angle(v + s, deg=True) / 4.0
    if min(abs(v), abs(s)) >= 0.10 and abs(fine - coarse) <= 3 and 6 <= abs(angle) <= 22.5:
        try:
            return angle, support(rgb.size, angle)
        except ValueError:
            pass
    return None


def base_order(margin, first_five):
    if margin.ndim != 2 or first_five.shape != (len(margin), 5):
        raise ValueError("Different rank dimensions")
    output = np.empty_like(margin)
    for i, (full, front) in enumerate(zip(margin, first_five, strict=True)):
        # A template can nominate a class outside the margin's first hundred.
        seen = set(front.tolist())
        output[i] = [*front, *(c for c in full.tolist() if c not in seen)][: len(full)]
    return output


def log_prior(theta, margin_hundred, first_five):
    full = base_order(margin_hundred, first_five)
    r = np.arange(1, 1001, dtype=np.float64)
    power, offset = theta
    logp = -power * np.log(r + offset)
    tail = logsumexp(logp[100:]) - np.log(900)
    priors = np.full((len(full), 1000), tail)
    np.put_along_axis(priors, full, logp[:100][None, :], axis=1)
    return priors


class Views:
    def __init__(self, cp, dictionary):
        self.dictionary = dictionary
        self.seed = 762019
        small = cp.arrays(GLOBAL + "small.npz")
        self.heads = []
        for family, key in (("normalized_global", "gradient"), ("full_covariance", "cov")):
            w = cp.array(GLOBAL + family + ".npy")
            self.heads.append(
                (w, small[family + "_bias"], small[key + "_slope"], small[key + "_offset"])
            )
        self.settings = [
            dict(CFG, scales=[s * 2 ** (offset / 6) for s in CFG["scales"]])
            for offset in (0, -1, 1)
        ]

    def vectors(self, blob, cfg):
        return np.stack(
            [encode(src, cfg, self.dictionary) for src in (blob, reflected_pixels(BytesIO(blob)))]
        )

    def scores(self, vectors):
        # Layout before pooling is origin, field, reflection, descriptor.
        if vectors.shape != (3, 2, 2, 270336):
            raise ValueError("Expected twelve RootSIFT and colour descriptors")
        x = normalize_components(vectors.reshape(12, -1), "coherent", self.seed)
        heads = []
        for w, bias, slope, offset in self.heads:
            margin = x @ w
            # Calibrations were fitted on the mean of the two orientation scores.
            average = (margin + bias).reshape(3, 2, 2, -1).mean(2, dtype=np.float64)
            heads.append(average * slope + offset)
        scores = np.mean(heads, axis=0).astype(np.float32)
        if scores.shape != (3, 2, 1000) or not np.isfinite(scores).all():
            raise ValueError("Bad class scores")
        return scores

    def channels(self, images):
        """Keep groups of five fields in both orientations for consistent rounding."""
        scores = []
        for start in range(0, len(images), 5):
            block = [self.vectors(image, CFG) for image in images[start : start + 5]]
            panel = np.stack(block + [block[-1]] * (5 - len(block)))
            scores.append(self.split_scores(panel)[: len(block)])
        return np.concatenate(scores)

    def split_scores(self, vectors):
        x = normalize_components(vectors.reshape(10, -1), "coherent", self.seed)
        out = np.zeros((5, 2, 1000), np.float64)
        for w, bias, slope, offset in self.heads:
            for channel in (0, 1):
                sl = slice(channel * WIDTH, (channel + 1) * WIDTH)
                margins = x[:, sl] @ w[sl]
                aligned = margins.reshape(5, 2, -1).mean(axis=1, dtype=np.float64)
                out[:, channel] += (aligned + 0.5 * bias) * slope + 0.5 * offset
        return (out / len(self.heads)).astype(np.float32)

    def measure(self, blob, margin, front):
        with Image.open(BytesIO(blob)) as source:
            rgb = source.convert("RGB")
        fields = [scaled_view(rgb, box) for box in boxes(rgb.size)]
        z = log_prior((1.4235300913898374, -0.6167313561537402), margin, front)
        vectors = np.stack(
            [[self.vectors(b, cfg) for b in (blob, fields[0])] for cfg in self.settings]
        )
        a, b, c = self.scores(vectors).mean(axis=1, dtype=np.float64)
        z += 0.5 * ((a + b + c) / 3)

        logits = self.channels(fields).astype(float).sum(1)[None]
        lp = logits - np.logaddexp(logsumexp(logits, axis=-1, keepdims=True), 0.0)
        z += 0.5 * (presence(lp[:, 1:], WEIGHTS) - lp[:, 0])
        geometry = tilt(rgb)
        if geometry is not None:
            angle, size = geometry
            data = [scaled_view(extract(rgb, a, size), (0, 0, *size)) for a in (0.0, angle)]
            center, level = self.channels(data).astype(float)
            z += 0.5 * (level - center).sum(0)
        return z[0]
