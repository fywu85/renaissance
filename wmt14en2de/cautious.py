"""Estimate the best attainable gain at each edit site and the regret of each wording."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

NAMES = ("potential", "cost", "regret", "gain", "loss")


class Sites:
    """Partition printable edits by sentence, start, removed length and inserted length."""

    def __init__(self, batch):
        self.offset = batch["offset"]
        self.coord = batch["coord"]
        self.valid = batch["valid"]
        self.counts = batch["counts"]
        n = len(self.coord)
        if (self.offset.ndim != 1 or len(self.offset) < 2 or self.offset[0] != 0
                or self.offset[-1] != n or np.any(np.diff(self.offset) < 0)
                or self.coord.shape != (n, 3) or self.coord.dtype.kind != "i"
                or self.valid.shape != (n,) or self.valid.dtype != bool
                or self.counts.shape != (n, 2, 4) or np.any(self.counts < 0)
                or np.any(self.coord < 0)):
            raise ValueError("Inconsistent edit coordinates, offsets, flags or n-gram counts")
        self.change = self.coord[:, 2] - self.coord[:, 1]
        if np.any(abs(self.change) > 5):
            raise ValueError("An edit changes more than five tokens in length")
        if not np.any(self.valid):
            self.site = self.choice = None
            return

        sentence = np.repeat(np.arange(len(self.offset) - 1), np.diff(self.offset))
        use = np.flatnonzero(self.valid)
        keys = np.column_stack((sentence[use], self.coord[use]))
        perm = np.lexsort(keys.T[::-1])
        self.order = use[perm]
        first = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(keys[perm], axis=0), axis=1))]
        self.first = first
        self.size = np.diff(np.r_[first, len(perm)])
        self.group = np.zeros(n, dtype=np.int32)
        self.group[self.order] = np.repeat(np.arange(len(first)), self.size)
        sizes = self.size.astype("f")
        site, choice = [sizes], [sizes[self.group]]

        # Two views in the full system. The second describes local continuations.
        for shared, varying in (("shared", "varying"), ("before", "after")):
            a, b = batch[shared], batch[varying]
            if any(z.ndim != 2 or len(z) != n or z.dtype != np.float32
                   or not np.isfinite(z).all() for z in (a, b)):
                raise ValueError("Expected a finite float32 feature matrix for each view")
            fixed = a[self.order[first]]
            if not np.array_equal(a[self.order], np.repeat(fixed, self.size, axis=0)):
                raise ValueError("Shared measurements differ for wordings at one site")
            values = b[self.order]
            sums = np.add.reduceat(values, first, axis=0, dtype=np.float64)
            mean = (sums / self.size[:, None]).astype("f")
            site.extend([fixed, np.minimum.reduceat(values, first, axis=0), mean,
                         np.maximum.reduceat(values, first, axis=0)])
            choice.extend([a, b, b - mean[self.group]])
        self.site = np.column_stack(site)
        self.choice = np.column_stack(choice)

    def sample(self):
        # Pick two wordings uniformly without looking at matches. Preserve menu order for fit.
        rng = np.random.default_rng(2012)
        rank = np.lexsort((rng.random(len(self.order)), self.group[self.order]))
        within = np.arange(len(rank)) - np.repeat(self.first, self.size)
        selected = np.zeros(len(self.valid), bool)
        selected[self.order[rank[within < 2]]] = True
        return selected

    def bounds(self, price):
        removed, added = (self.counts @ price).T
        best = np.maximum.reduceat(added[self.order], self.first)
        least = np.minimum.reduceat(removed[self.order], self.first)
        return best, least, best[self.group] + removed, added, removed

    def targets(self, net):
        best = np.maximum.reduceat(net[self.order], self.first)
        return (best.clip(min=0), (-best).clip(min=0), best[self.group] - net,
                net.clip(min=0), (-net).clip(min=0))


def export(model):
    """Store numerical splits as data. No executable Python objects in the model file."""
    trees = []
    for (predictor,) in model._predictors:
        nodes = predictor.nodes
        leaf = nodes["is_leaf"].astype(bool)
        # A leaf routes to itself until all examples finish the tree.
        here = np.arange(len(nodes))
        trees.append([int(nodes["depth"].max()), nodes["feature_idx"].tolist(),
                      nodes["num_threshold"].tolist(), np.where(leaf, here, nodes["left"]).tolist(),
                      np.where(leaf, here, nodes["right"]).tolist(), nodes["value"].tolist()])
    return {"intercept": float(model._baseline_prediction.item()), "trees": trees}


def raw_score(forest, features):
    result = np.empty(len(features))
    trees = [(d, *map(np.asarray, arrays)) for d, *arrays in forest["trees"]]
    for start in range(0, len(features), 32768):
        x = features[start:start + 32768]
        rows = np.arange(len(x))
        score = np.full(len(x), forest["intercept"], dtype=float)
        for depth, field, cut, left, right, value in trees:
            node = np.zeros(len(x), dtype=np.intp)
            for _ in range(depth):
                go_left = x[rows, field[node]] <= cut[node]
                node = np.where(go_left, left[node], right[node])
            score += value[node]
        result[start:start + len(x)] = score
    return result


def predict_rate(forest, features):
    if forest is None:
        return np.zeros(len(features))
    return np.exp(np.minimum(0., raw_score(forest, features)))


def fit(batch, workers=1, leaf=120):
    sites = Sites(batch)
    if sites.site is None:
        raise ValueError("No printable training edits")
    hits = batch["base"]
    labels = batch["labels"]
    totals = hits.sum(axis=0)
    if (hits.shape != (len(sites.offset) - 1, 4) or labels.shape != (len(sites.valid), 4)
            or np.any(totals <= 0)):
        raise ValueError("Need clipped draft matches at all four orders and one label per edit")
    price = totals[0] / totals
    targets = sites.targets(labels @ price)
    caps = sites.bounds(price)
    chosen = sites.sample()
    size = sites.size[sites.group]

    def train(k):
        x = sites.site if k < 2 else sites.choice
        use = caps[k] > 0
        if k >= 2:
            use &= chosen
        if k == 2:
            use &= size > 1
        weight = caps[k][use]
        y = targets[k][use] / weight
        if np.any((y < -1e-9) | (y > 1.000001)):
            raise ValueError("Match changes exceed their possible counts")
        if not np.any(y > 0):
            return None
        if k >= 2:
            weight /= np.minimum(2, size[use])
        model = HistGradientBoostingRegressor(
            loss="poisson", max_iter=128, max_leaf_nodes=24, max_depth=5, max_bins=128,
            learning_rate=0.09, l2_regularization=4., min_samples_leaf=leaf,
            early_stopping=False, random_state=2012)
        data = np.ascontiguousarray(x[use])
        # OpenMP limits are local to each worker. Keep histogram sums in a fixed order.
        with threadpool_limits(limits=1, user_api="openmp"):
            model.fit(data, y, sample_weight=weight / weight.mean())
        forest = export(model)
        probe = data[::127]
        np.testing.assert_allclose(predict_rate(forest, probe), np.minimum(1., model.predict(probe)),
                                   rtol=1e-10, atol=1e-12)
        return forest

    with ThreadPoolExecutor(max_workers=workers) as pool:
        regression = dict(zip(NAMES, pool.map(train, range(5)), strict=True))
    return dict(schema=str(batch["schema"]), widths=[sites.site.shape[1], sites.choice.shape[1]],
                prices=price.tolist(), forests=regression)


def estimates(sites, model, workers=1):
    if [sites.site.shape[1], sites.choice.shape[1]] != model["widths"]:
        raise ValueError("Model and feature widths differ")
    caps = sites.bounds(np.array(model["prices"]))

    def predict(k):
        features = sites.site if k < 2 else sites.choice
        value = caps[k] * predict_rate(model["forests"][NAMES[k]], features)
        if k == 2:
            value[~sites.valid | (sites.size[sites.group] == 1)] = 0.
        return value[sites.group] if k < 2 else value

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.column_stack(list(pool.map(predict, range(5))))
