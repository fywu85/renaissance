"""Out-of-fit Fisher score, rank and photographic context calibration."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from photos import GLOBAL
from rankings import SPECTRUM, Fields, descriptor, rank_terms
from training.solvers import multiclass, platt
from training.store import by_class


def gaussian(count, sums, products, ncomp, shrinkages):
    total = count.sum()
    mean = sums.sum(axis=0) / total
    cov = products.sum(axis=0) / total - np.outer(mean, mean)
    scale = np.sqrt(np.maximum(np.diag(cov), 1e-10))
    eig, basis = np.linalg.eigh(cov / scale[:, None] / scale[None, :])
    projection = basis[:, -ncomp:] / scale[:, None] / np.sqrt(np.maximum(eig[-ncomp:], 1e-8))
    mu = sums / count[:, None]
    centered = products - count[:, None, None] * mu[:, :, None] * mu[:, None, :]
    within = projection.T @ (centered / (count - 1)[:, None, None]) @ projection
    pooled = projection.T @ (centered.sum(axis=0) / (total - len(count))) @ projection
    centers = (mu - mean) @ projection
    a, b = np.triu_indices(ncomp)
    readout = []
    for shrink in shrinkages:
        var = (1 - shrink) * within + shrink * pooled + 1e-6 * np.eye(ncomp)
        signs, logdet = np.linalg.slogdet(var)
        if np.any(signs != 1):
            raise ArithmeticError("Non-positive class covariance")
        precision = np.linalg.inv(var)
        linear = (precision @ centers[:, :, None])[:, :, 0]
        constant = -0.5 * (np.sum(centers * linear, axis=1) + logdet)
        quadratic = -0.5 * precision[:, a, b] * np.where(a == b, 1.0, 2.0)
        readout.append(np.column_stack((quadratic, linear, constant)).T)
    return {"mean": mean, "projection": projection, "readout": np.stack(readout)}


def binary(x, y, weights, ridge):
    wsum = weights.sum()
    mean = np.average(x, axis=0, weights=weights)
    sd = np.sqrt(np.maximum(np.average((x - mean) ** 2, axis=0, weights=weights), 1e-6))
    z = (x - mean) / sd

    def objective(beta):
        value = z @ beta[:-1] + beta[-1]
        diff = weights * (expit(value) - y) / wsum
        loss = (
            np.dot(weights, np.logaddexp(0.0, value) - y * value) / wsum
            + ridge * (beta[:-1] @ beta[:-1]) / 2
        )
        return loss, np.r_[z.T @ diff + ridge * beta[:-1], diff.sum()]

    out = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 300, "gtol": 1e-8, "ftol": 1e-12},
    )
    if not out.success or not np.isfinite(out.x).all():
        raise ArithmeticError("Pairwise logistic fit failed: " + out.message)
    w = out.x[:-1] / sd
    return np.r_[w, out.x[-1] - mean @ w], {
        "iterations": int(out.nit),
        "mean_loss_with_penalty": float(out.fun),
    }


def rank_prior(ranks):
    r = np.arange(1, 1001, dtype=np.float64)
    values = np.asarray(ranks)
    if np.any((values < 1) | (values > 1000)):
        raise ValueError("Invalid training true ranks")
    counts = np.bincount(values, minlength=1001)[1:]

    def loss(theta):
        power, offset = theta
        logp = -power * np.log(r + offset)
        return logsumexp(logp) - counts @ logp / counts.sum()

    fit = minimize(
        loss,
        (1.6, -0.35),
        bounds=[(0.05, 6.0), (-0.95, 20.0)],
        method="L-BFGS-B",
        options={"ftol": 1.0e-14, "gtol": 1.0e-9},
    )
    if not fit.success:
        raise ArithmeticError(f"Could not fit rank law: {fit.message}")
    return fit.x.tolist(), float(fit.fun)


def thumbnails(run):
    if run.cp.exists(SPECTRUM):
        return
    data = run.features(run.split + "/thumbnails", run.rows, descriptor, float, step=1024)
    x = data.get(np.arange(len(run.rows)))
    grouped = by_class(run.y)
    sums = np.stack([x[g].sum(0) for g in grouped])
    products = np.stack([x[g].T @ x[g] for g in grouped])
    model = gaussian(np.bincount(run.y), sums, products, 32, (0.3, 0.8))
    run.cp.save(SPECTRUM, model)
    data.remove()


def discriminant(x, y, shrinkage=0.1):
    """Linear discriminant on the class scores with a shared regularized covariance."""
    means = np.stack([x[g].mean(0) for g in by_class(y)])
    centered = x - means[y]
    cov = centered.T @ centered / (len(x) - len(means))
    cov.flat[:: len(cov) + 1] += shrinkage * np.trace(cov) / len(cov)
    w = np.linalg.solve(cov, means.T)
    return w, -0.5 * (means * w.T).sum(1)


def conditional(ids, x, offsets, y, ridge):
    """Fit the log likelihood conditional on the true class being nominated."""
    matches = ids == y[:, None]
    keep = matches.any(1)
    if np.any(matches.sum(1) > 1) or not keep.any():
        raise ValueError("Expected a unique nominated true class on at least one row")
    valid = ids[keep] >= 0
    return multiclass(
        x[keep],
        matches[keep].argmax(1),
        offsets[keep],
        valid,
        penalty=keep.sum() * ridge,
        standardize=False,
    )


def rank_weights(tables, y):
    # At most 100 + 7*20 distinct candidates.
    ids = np.full((len(y), 240), -1, np.int16)
    x = np.zeros((*ids.shape, 60), np.float32)
    offset = np.zeros(ids.shape)
    for i, table in enumerate(tables):
        select, b, z = rank_terms(table)
        k = len(select)
        ids[i, :k], offset[i, :k], x[i, :k] = select, b, z
    return conditional(ids, x, offset, y, 0.001)


def train(run, held):
    """Fit score transforms on whole images, then combine whole and center ranks."""
    key = GLOBAL + "small.npz"
    if "rank_coefficients" in run.cp.arrays(key):
        run.discard("rank-margins")
        return
    fields = Fields(run.cp, run.cp.arrays(GLOBAL + "global-dictionary.npz"))
    rows = held["ranks"]
    y = run.labels[rows]

    def measure(blob):
        return np.stack([np.vstack(parts) for parts in fields.tables(blob)])

    data = run.features("rank-margins", rows, measure, np.float32, step=32)
    score = data.get(np.arange(len(y)))
    w, b = discriminant(score[:, 0, 0].astype(float), y)
    cal = dict(discriminant_w=w, discriminant_b=b)
    for j, name in enumerate(("gradient", "cov"), 1):
        slope, intercept = platt(score[:, 0, j], y)
        cal[name + "_slope"] = slope
        cal[name + "_offset"] = intercept
    fields.weights.update(cal)

    def order(one):
        return fields.ordering((one[:1], one[1:2], one[2:3], one[3:5], one[5:]))

    tables = [np.concatenate([order(one) for one in pair]) for pair in score]
    cal["rank_coefficients"] = rank_weights(tables, y)
    run.work.save("global-calibration.npz", cal)
    run.cp.save(key, {**fields.weights, **cal})
    data.remove()
