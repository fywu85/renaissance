"""Minimize weighted classification loss of the *sum* of complementary edit scores."""

import numpy as np
from scipy.special import expit
from sklearn._loss.loss import HalfBinomialLoss
from sklearn.ensemble import HistGradientBoostingRegressor


def require(ok, why):
    if not ok:
        raise ValueError(why)


SEED = 1229
REPEATS = 2


def sums(a, b):
    """Total positive and negative mass of the Cartesian sum in O(n log n)."""
    v = np.sort(b)
    j = np.searchsorted(v, -a)
    integral = np.r_[0.0, np.cumsum(v)]
    return float(np.sum((len(v) - j) * a + integral[-1] - integral[j])), float(
        -np.sum(j * a + integral[j])
    )


def totals(y, delta, owner):
    left = y[delta > 0]
    right = y[delta < 0]
    m = np.array(sums(left, right))
    n = len(left) * len(right)
    require((np.abs(delta) == 1).all() and (np.diff(owner) >= 0).all(), "Only sorted variable proposals")
    for lo, hi in zip(*intervals(owner), strict=True):
        change = delta[lo:hi]
        block = y[lo:hi]
        x, z = block[change > 0], block[change < 0]
        if len(x) * len(z):
            m -= sums(x, z)
            n -= len(x) * len(z)
    require(n > 0 and min(m) > 0, "Both kinds of exchanges")
    return n, m


def intervals(owner):
    off = np.r_[0, np.flatnonzero(np.diff(owner)) + 1, len(owner)]
    return off[:-1], off[1:]


def derivatives(y, z, i, j):
    u = y[i] + y[j]
    prob = expit(z[i] + z[j])
    w = np.abs(u)
    first = w * prob - np.maximum(u, 0.0)
    # For a step a,b, (a+b)^2 <= 2(a^2+b^2). Use this upper
    # bound on the Hessian's quadratic form in the two endpoint fits.
    second = 2 * w * prob * (1.0 - prob)

    def collect(v):
        return np.bincount(i, weights=v, minlength=len(y)) + np.bincount(j, weights=v, minlength=len(y))

    return collect(first), collect(second)


class PairedLoss(HalfBinomialLoss):
    """Each round uses fresh shuffled matches between different sentences."""

    def __init__(self, delta, owner):
        super().__init__()
        self.decrease = np.flatnonzero(delta < 0)
        self.increase = np.flatnonzero(delta > 0)
        self.delta = delta
        self.owner = owner
        self.rng = np.random.default_rng(SEED)
        self.size = max(len(self.decrease), len(self.increase))
        self.rounds = self.samples = 0

    def fit_intercept_only(self, y_true, sample_weight=None):
        require(sample_weight is None, "Exchange weights are internal")
        self.n, self.m = totals(y_true, self.delta, self.owner)
        self.scale = (
            len(y_true)
            / (2 * self.size * REPEATS)
            * (len(self.increase) * len(self.decrease))
            / self.m.sum()
        )
        return np.float64(0.5 * np.log(self.m[0] / self.m[1]))

    def draw(self, ids):
        values = self.rng.permutation(ids)
        if len(ids) < self.size:
            values = np.r_[values, self.rng.choice(ids, self.size - len(ids))]
        return values

    def gradient_hessian(
        self,
        y_true,
        raw_prediction,
        sample_weight=None,
        gradient_out=None,
        hessian_out=None,
        n_threads=1,
    ):
        require(
            sample_weight is None and len(y_true) == len(self.owner),
            "No shuffling or split by the estimator",
        )
        g = gradient_out.reshape(-1)
        h = hessian_out.reshape(-1)
        g.fill(0.0)
        h.fill(0.0)
        for _ in range(REPEATS):
            i = self.draw(self.increase)
            j = self.draw(self.decrease)
            use = self.owner[i] != self.owner[j]
            u, v = derivatives(y_true, raw_prediction.ravel(), i[use], j[use])
            g += self.scale * u
            h += self.scale * v
            self.samples += int(use.sum())
        self.rounds += 1
        return gradient_out, hessian_out


class ExchangeTrees(HistGradientBoostingRegressor):
    def _get_loss(self, sample_weight):
        return self.pairs


def estimate(config, x, target, delta, owner):
    m = ExchangeTrees(**config)
    loss = PairedLoss(delta, owner)
    m.pairs = loss
    m.fit(x, target)
    require(
        loss.rounds == config["max_iter"] and loss.samples > 0, "Every boosting round paired proposals"
    )
    return m, dict(eligible=loss.n, mass=loss.m.tolist(), pairs=loss.samples, rounds=loss.rounds)
