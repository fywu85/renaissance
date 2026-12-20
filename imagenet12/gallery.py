"""Training-gallery measurements used in the final Cohort classifier."""

from functools import lru_cache

import numpy as np
from scipy.special import comb

SAMPLE, WIDTH = 32, 65536


@lru_cache(maxsize=128)
def prefix(m):
    """Given inclusion, probability that fewer than k higher scores were drawn."""
    rank = np.arange(m)[:, None]
    j = np.arange(SAMPLE - 1)
    p = comb(rank, j) * comb(m - 1 - rank, SAMPLE - 1 - j) / comb(m - 1, SAMPLE - 1)
    return p.cumsum(axis=1)


def profile(responses, groups):
    """Scaled class means and the 31 expected splits of a 32-view random sample."""
    rows = [responses[ix] for ix in groups]
    rms = (sum(np.sum((v - v.mean()) ** 2) for v in rows) / len(responses)) ** 0.5
    k = np.arange(1, SAMPLE)
    normalizer = np.sqrt(k * (SAMPLE - k) / SAMPLE)
    values = np.empty((len(groups), SAMPLE))
    for i, v in enumerate(rows):
        m = len(v)
        if m < SAMPLE:
            raise ValueError("Too few reference images")
        values[i, 0] = SAMPLE * v.mean()
        ranked = np.sort(v)[::-1] / (rms or 1.0)
        total = (ranked @ prefix(m)) * (SAMPLE / m)
        values[i, 1:] = (total - k * ranked.mean()) / normalizer
    return values


def shrinkage(n, m, q):
    """Least squares weight for predicting one neighbor from the others.

    After deleting one example of class j the discrepancy from training
    frequencies is a - e_j/(m-1). Sum its scalar product with e_j - q
    and its squared length with multiplicities n_j. Fractional counts
    use the same rule when a boundary passes through a tie.
    """
    h = 1.0 / (m - 1)
    a = h * n - q
    proj = n @ a
    xy = proj - m * (q @ a) - h * (m - n @ q)
    xx = m * (a @ a + h * h) - 2 * h * proj
    return float(np.clip(xy / xx, 0.0, 1.0)) if xx > 0 else 0.0


def neighbors(margin, label, sizes, depth):
    """Count neighbors and integrate their contributions between dyadic margins.

    With margins decreasing, the integral across two boundaries is the
    width times the weight already present at the upper boundary plus
    the weighted sums from arrivals strictly inside the interval.
    Each arrival j adds 1/(j+.5), starting at j=0 within a category.
    """
    c = len(sizes)
    slots = 2 ** np.arange(depth + 1)
    if (
        sizes.shape != (c,)
        or margin.shape != label.shape
        or margin.ndim != 1
        or len(label) != sizes.sum()
        or len(label) < slots[-1]
        or np.any(sizes <= 0)
        or not np.isfinite(margin).all()
    ):
        raise ValueError("Invalid gallery population")
    index = np.argsort(-margin, kind="stable")
    t, y = -margin[index], label[index]
    edge = t[slots - 1]
    lo = np.searchsorted(t, edge, "left")
    hi = np.searchsorted(t, edge, "right")
    # Assign zero-based ranks within each category in one stable pass.
    within = np.empty_like(y, dtype=np.int64)
    within[np.argsort(y, kind="stable")] = np.arange(len(y)) - np.repeat(
        sizes.cumsum() - sizes, sizes
    )
    H = np.r_[0.0, (1.0 / (np.arange(sizes.max()) + 0.5)).cumsum()]
    q = sizes / sizes.sum()
    cumulative = np.empty((c, depth))
    integral = np.zeros((c, depth))
    adjusted = np.empty((c, depth - 1))
    count = np.zeros(c, dtype=np.int64)
    last = 0
    for j, (a, b, m) in enumerate(zip(lo[:-1], hi[:-1], slots[:-1], strict=True)):
        # A large tied group can cover several consecutive cutoffs.
        if a >= last:
            count += np.bincount(y[last:a], minlength=c)
            equal = np.bincount(y[a:b], minlength=c)
            before = count.copy()
            count += equal
            last = b
        n = before + equal * ((m - a) / (b - a))
        whole = n.astype(np.int64)
        cumulative[:, j] = H[whole] + (n - whole) / (whole + 0.5)
        if j:
            w = shrinkage(n, m, q)
            adjusted[:, j - 1] = np.sqrt((1.0 - w) * q + w * n / m) - np.sqrt(q)
        if edge[j + 1] > edge[j]:
            r = lo[j + 1]
            weight = (edge[j + 1] - t[b:r]) / (within[b:r] + 0.5)
            integral[:, j] = H[count] * (edge[j + 1] - edge[j]) + np.bincount(
                y[b:r], weight, minlength=c
            )
    return np.column_stack((cumulative, integral, adjusted))


def directions(q, mean, basis, lengths, offsets):
    """Thirteen class projections and four squared distances along the leading axes."""
    dot = (basis @ (q - mean)).T
    centered = (dot[:, 1:5] - offsets) / lengths
    return np.column_stack((dot, centered**2))


def local(values, norms, groups, labels, sizes):
    margin = values / norms
    return np.column_stack(
        (
            profile(values, groups),
            profile(margin, groups)[:, 1:],
            neighbors(margin, labels, sizes, 20),
        )
    )


def support(views, global_scores, weights):
    """Four partial scores for the complete gallery, withholding the patch logit."""
    features = (views[:, :32], views, global_scores, np.column_stack((views, global_scores)))
    keys = ("complete", "adaptive", "mean", "joint")
    return np.column_stack(
        [x @ np.asarray(weights[k])[1:] for k, x in zip(keys, features, strict=True)]
    )


class Gallery:
    """Score a batch against all references, mapping a single shard at a time."""

    def __init__(self, checkpoint):
        model = checkpoint.json("results/classical-studies/prototype-fusion/model.json")
        self.weights = model["support"]
        self.words = np.asarray(model["classes"])
        self.checkpoint = checkpoint
        counts = np.asarray(model["counts"])
        # The first twenty blocks are balanced. Later blocks use the remaining examples.
        sizes = np.vstack((np.full_like(counts, SAMPLE), counts))
        self.block_sizes = sizes.sum(axis=1)
        self.sizes = sizes.sum(axis=0)
        self.labels = np.repeat(np.tile(np.arange(1000), len(sizes)), sizes.ravel())
        self.groups = np.split(np.argsort(self.labels, kind="stable"), self.sizes.cumsum()[:-1])
        if (
            counts.shape != (20, 1000)
            or np.any(counts < 1)
            or np.any(counts > SAMPLE)
            or len(self.labels) != 1231167
            or len(self.block_sizes) != 40
        ):
            raise ValueError("Invalid gallery inventory")
        factors = checkpoint.arrays("results/classical-studies/prototype-fusion/directions.npz")
        self.mean, self.basis, self.norms = (factors[k] for k in ("mean", "basis", "norms"))
        w = self.basis[1:5]
        self.lengths = np.sqrt(np.einsum("jcd,jcd->cj", w, w))
        self.offsets = np.einsum("jcd,cd->cj", w, self.basis[0])
        if (
            self.basis.shape != (13, 1000, WIDTH)
            or self.norms.shape != self.labels.shape
            or not self.norms.min() > 0
            or not self.lengths.min() > 0
        ):
            raise ValueError("Invalid gallery norms")

    def project(self, queries):
        if queries.ndim != 2 or queries.shape[1] != WIDTH or queries.dtype != np.float64:
            raise ValueError("Expected 65,536 binary64 coordinates per query")
        out = np.empty((len(queries), len(self.labels)))
        start = 0
        for i, size in enumerate(self.block_sizes):
            part = "population-transfer" if i < 20 else "inventory-transfer"
            key = f"results/classical-studies/{part}/factors/weights-{i:02d}.npy"
            block = self.checkpoint.array(key)
            if block.shape != (WIDTH + 1, size) or block.dtype != np.float64:
                raise ValueError(f"Wrong projection shape or type for {key}")
            out[:, start : start + size] = queries @ block[:-1] + block[-1]
            start += size
            del block
        if not np.isfinite(out).all():
            raise ArithmeticError("Nonfinite reference response")
        return out

    def measurements(self, q, values):
        a = local(values, self.norms, self.groups, self.labels, self.sizes)
        b = directions(q, self.mean, self.basis, self.lengths, self.offsets)
        return support(a, b, self.weights)
