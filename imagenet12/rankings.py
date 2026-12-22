"""Rank the first five candidates and verify the chosen 12 against training photographs."""

from io import BytesIO

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from features import encode
from photos import GLOBAL, Photos
from sift import CFG, dsift, fisher, image_grids, normalize_components
from views import Views, base_order, reflected_pixels, scaled_view, window

ASSETS = "artifacts/classical-studies/"
WINDOW = np.outer(np.hanning(8), np.hanning(8))
fy, fx = np.meshgrid(np.fft.fftfreq(8) * 8, np.fft.fftfreq(8) * 8, indexing="ij")
r2 = fx**2 + fy**2
orientation = np.floor((np.arctan2(fy, fx) + np.pi / 8) / (np.pi / 4)).astype(int) % 4
radial = np.digitize(r2, (4.5, 12.5))
BANDS = np.eye(12)[4 * radial + orientation].reshape(64, 12)
BANDS[r2.ravel() == 0] = 0.0
BANDS /= BANDS.sum(axis=0)
COLOUR = np.array([[0.299, 0.5, -0.25], [0.587, -0.5, -0.25], [0.114, 0.0, 0.5]])


def descriptor(blob):
    with Image.open(BytesIO(blob)) as im:
        im.draft("RGB", (32, 32))
        pixels = np.asarray(
            im.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float64
        )
    channels = pixels @ COLOUR
    regions = channels.reshape(4, 8, 4, 8, 3)
    mean = regions.mean(axis=(1, 3))
    deviation = regions[..., 0].std(axis=(1, 3))
    patches = sliding_window_view(channels[..., 0], (8, 8))[::4, ::4]
    field = (patches - patches.mean(axis=(-1, -2), keepdims=True)) * WINDOW
    power = np.abs(np.fft.fft2(field, axes=(-1, -2))) ** 2
    bands = np.log1p(power.reshape(7, 7, 64) @ BANDS)
    quadrant = [bands[y : y + 4, x : x + 4].mean(axis=(0, 1)) for y in (0, 3) for x in (0, 3)]
    return np.concatenate([mean.ravel(), deviation.ravel(), *quadrant])


def likelihood(x, model, index):
    z = (x - model["mean"]) @ model["projection"]
    a, b = np.triu_indices(z.shape[1])
    terms = np.column_stack((z[:, a] * z[:, b], z, np.ones(len(z))))
    score = terms @ model["readout"][index]
    std = np.maximum(score.std(axis=1, keepdims=True), 1e-8)
    return (score - score.mean(axis=1, keepdims=True)) / std


def rank(base, signal, strength):
    prior = -np.log(np.arange(1, base.shape[1] + 1))
    utility = prior + strength * np.take_along_axis(signal, base, axis=1)
    order = np.argsort(-utility, axis=1, kind="stable")[:, :5]
    return np.take_along_axis(base, order, axis=1)


def pairs(base, sources):
    winners = sources[:, :, 0]
    eligible = (base[:, 1:, None] == winners[:, None, :]).any(axis=2)
    row, col = np.nonzero(eligible)
    return row, col + 1


def features(base, sources, context):
    row, pos = pairs(base, sources)
    n = len(base)
    if (
        sources.shape != (n, 5, 5)
        or base.shape != (n, 5)
        or context.shape != (n, 8)
        or not np.isfinite(context).all()
    ):
        raise ValueError("Invalid five-source or photo context dimensions")

    def ordinal(classes):
        matches = sources[row] == classes[:, None, None]
        return np.where(matches, np.arange(1, 6), 6).min(axis=2)

    lhs, rhs = ordinal(base[row, pos]), ordinal(base[row, 0])
    votes = (lhs == 1).astype(float) - (rhs == 1)
    named = (lhs == 1).sum(1)
    # Presence, reciprocal rank and image-level overlap are class-ID invariant.
    pair_overlap = (sources[row, :, :, None] == base[row, None, None, :]).any(axis=3).mean(axis=2)
    rank = np.column_stack(
        (
            1 / lhs - 1 / rhs,
            (lhs <= 3).astype(float) - (rhs <= 3),
            (lhs < 6).astype(float) - (rhs < 6),
            np.eye(4)[pos - 1],
            votes * pair_overlap,
            votes * named[:, None],
        )
    )
    pixel = (votes[:, :, None] * context[row, None, :]).reshape(len(row), 40)
    return row, pos, named, (votes, rank, pixel)


def proposal_terms(x, streams, params):
    """The first two sources nominate. All five may propose a change of winner."""
    if any(x.shape != (1, 100) or len(np.unique(x)) != 100 for x in streams):
        raise ValueError("Invalid rank source")
    utility = np.rint(1.0e6 * (1.0 / (np.arange(1, 101) + 2) - 1.0 / 103)).astype(np.int32)
    points = np.zeros(1000, dtype=np.int32)
    for w, source in zip((4, 1), streams[:2], strict=True):
        points[source[0]] += w * utility
    nominees = np.union1d(streams[0][0, :10], streams[1][0, :10])
    front = nominees[np.argsort(-points[nominees], kind="stable")[:5]]
    base = base_order(streams[0], front[None])
    top = rank(base, likelihood(x, params, 0), 0.1)
    five = np.stack([s[:, :5] for s in streams], axis=1)
    context = np.clip((x - params["mean"]) @ params["projection"][:, -8:], -3.0, 3.0)
    return top, five, context


def proposals(blob, streams, params, coef):
    top, five, context = proposal_terms(descriptor(blob)[None], streams, params)
    _, pos, _, cols = features(top, five, context)
    if len(pos):
        score = np.column_stack(cols) @ coef[:-1] + coef[-1]
        if score.max() >= 1.0:
            j = pos[score.argmax()]
            top[0, [0, j]] = top[0, [j, 0]]
    return top


def opponent_descriptors(image, cfg=CFG):
    blocks, positions = [], []
    for pixels, xy in image_grids(image, cfg):
        r, g, b = pixels.astype(np.float32).transpose(2, 0, 1)
        levels = ((r - g, 2), (r + g - 2 * b, 6), (r + g + b, 3))
        channels = []
        for difference, divisor in levels:
            plane = np.ascontiguousarray(difference * np.float32(1 / (255 * np.sqrt(divisor))))
            hist = dsift(plane, cfg["stride"])
            hist /= np.maximum(hist.sum(axis=1, keepdims=True), np.finfo(np.float32).tiny)
            np.sqrt(hist, out=hist)
            channels.append(hist)
        block = np.concatenate(channels, axis=1)
        if len(block) != len(xy):
            raise ValueError("Descriptor rows differ from the grid")
        blocks.append(block)
        positions.append(xy)
    return np.concatenate(blocks), np.concatenate(positions)


def opponent(blob, model):
    raw, xy = opponent_descriptors(BytesIO(blob))
    visual = (raw - model["center"]) @ model["basis"]
    x = np.ascontiguousarray(np.column_stack((visual, xy)), dtype=np.float32)
    return fisher(x, *(model[k] for k in ("means", "variances", "priors")))


def average(original, reflected):
    if original.shape != reflected.shape:
        raise ValueError("The two views must have the same class scores")
    return ((original.astype(np.float64) + reflected.astype(np.float64)) * 0.5).astype(np.float32)


def standardized(scores):
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected a finite matrix of class scores")
    centered = values - values.mean(axis=1, keepdims=True)
    scale = values.std(axis=1, keepdims=True)
    varied = np.ptp(values, axis=1, keepdims=True) > 0
    return np.divide(centered, scale, out=np.zeros_like(centered), where=varied & (scale > 0))


def scale(scores):
    x = np.asarray(scores, dtype=np.float64)
    centered = x - x.mean(axis=1, keepdims=True)
    return (centered / np.maximum(centered.std(axis=1, keepdims=True), 1e-12)).astype(np.float32)


def rank_terms(tables):
    """Eight orderings nominate candidates. Missing classes get a common lower score."""
    n = len(tables)
    eligible = np.unique(np.concatenate((tables[0], tables[1:, :20].ravel())))
    rank = np.full((n, 1000), 101, np.int16)
    np.put_along_axis(rank, tables, np.broadcast_to(np.arange(1, 101), tables.shape), axis=1)
    r = rank[:, eligible].T
    strength = np.where(r <= 100, 1.0 / np.sqrt(r.astype(float)), 0.0)
    products = [strength[:, i] * strength[:, j] for i in range(n) for j in range(i + 1, n)]
    features = np.column_stack((strength, r == 1, r <= 5, r <= 20, *products))
    return eligible, -np.log(r[:, 0].astype(float)), features


def fused(tables, weights):
    eligible, offset, features = rank_terms(tables)
    score = offset + features @ weights
    selected = np.lexsort((eligible, -score))[:100]
    out = np.full((1, 1000), score[selected[-1]] - 1.0)
    out[0, eligible[selected]] = score[selected]
    return out, eligible[selected][None]


def standardize(scores):
    value = scores - scores.mean(1, keepdims=True)
    std = np.sqrt(np.mean(np.square(value), axis=1, keepdims=True))
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Constant or nonfinite tensor evidence")
    return np.clip(value / std, -5, 5)


def order(scores):
    return np.argsort(-scores, axis=1, kind="stable")[:, :100].astype(np.uint16)


class Fields:
    """Shared SVM outputs for training the rank combiner and for scoring new photos."""

    def __init__(self, cp, encoder):
        self.encoder = encoder
        self.weights = cp.arrays(GLOBAL + "small.npz")
        self.colour = cp.arrays(GLOBAL + "opponent-dictionary.npz")
        self.heads = {
            k: cp.array(GLOBAL + k + ".npy")
            for k in (
                "earlier_global",
                "later_global",
                "opponent",
                "normalized_global",
                "full_covariance",
            )
        }

    def margins(self, blob):
        inputs = (blob, reflected_pixels(BytesIO(blob)).getvalue())
        x = np.stack([encode(b, CFG, self.encoder) for b in inputs])
        z = normalize_components(x)
        w = self.weights

        def project(x, key):
            return x @ self.heads[key] + w[key + "_bias"]

        def both(x, key):
            output = project(x, key)
            return average(output[:1], output[1:])

        return (
            both(x, "earlier_global"),
            both(z, "normalized_global"),
            both(z, "full_covariance"),
            project(np.stack([opponent(b, self.colour) for b in inputs]), "opponent"),
            project(x[:1], "later_global"),
        )

    def ordering(self, measured):
        intensity, normalized, covariance, color, late = measured
        w = self.weights
        disc = intensity.astype(float) @ w["discriminant_w"] + w["discriminant_b"]
        base = (standardized(intensity) + 0.25 * standardized(disc)).astype(np.float32)
        grad = normalized * w["gradient_slope"] + w["gradient_offset"]
        large = covariance * w["cov_slope"] + w["cov_offset"]
        mixed = 0.25 * scale(base) + 0.75 * scale(grad)
        earlier = order(0.75 * scale(mixed) + 0.25 * scale(color[:1]))[0]
        later = order(late)[0]
        points = np.zeros(1000)
        rr = 1.0 / (60 + np.arange(1, 101))
        points[later] = rr
        first = earlier[np.lexsort((earlier, -(0.5 * rr + 0.5 * points[earlier])))]
        return np.stack(
            [first, *(order(v)[0] for v in (average(color[:1], color[1:]), grad, large))]
        )

    def tables(self, blob):
        with Image.open(BytesIO(blob)) as image:
            rgb = image.convert("RGB")
        rect = window((0.175, 0.175, 0.825, 0.825), rgb.size)
        return self.margins(blob), self.margins(scaled_view(rgb, rect))


SPECTRUM = ASSETS + "full-train-thumbnail-spectrum/gaussians.npz"
ARBITER = ASSETS + "disagreement-arbiter/coefficients.npz"


class Ranks(Fields):
    def __init__(self, cp, db):
        self.photos = Photos(cp, db)
        super().__init__(cp, self.photos.encoder)
        self.cp = cp
        self.views = Views(cp, self.encoder)
        self.spectrum = cp.arrays(SPECTRUM)
        self.coef = None

    def sources(self, blob, projection):
        fields = np.concatenate([self.ordering(m) for m in self.tables(blob)])
        base, cov = fused(fields, self.weights["rank_coefficients"])
        vote, affine = self.photos.scores(projection)
        scores = base + 0.125 * standardize(vote)
        combined = scores + 0.5 * standardize(affine)
        return (order(combined), order(scores), cov), (combined[0], affine[0])

    def measure(self, blob, query, streams):
        margin = streams[0]
        if self.coef is None:
            self.coef = self.cp.arrays(ARBITER)["photo_and_ranks"]
        front = proposals(blob, streams, self.spectrum, self.coef)
        v = self.views.measure(blob, margin, front)
        hundred = base_order(margin, np.argsort(-v, kind="stable")[:5][None])[0]
        matches = self.photos.verify(blob, query, hundred)
        return v, hundred, matches
