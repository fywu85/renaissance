"""Training-photo votes, exemplar SVMs, opponent colour and binary discriminants."""

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp

from detectors import PAIR, PANEL, blocks, color_fields, gallery_input
from features import encode, unit_rows
from photos import AFFINE, GLOBAL, VOTE, responses
from rankings import opponent
from sift import CFG, normalize_components
from training.global_heads import covariance, fold, group, signed, ungroup
from training.sampling import color_order
from training.solvers import multiclass, platt, svm
from training.store import by_class, slices

RIDGE = 0.01
SHRINKAGE = 0.5
MARGIN, C = 0.75, 4.0
COLOR = PANEL + "colour/"
LAYOUT = (1, 512, 98)


def unit(x):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1.0e-20)


def directions(base, pool, support):
    """Solve independent positive-vs-mined-negative SVM duals by projected gradient."""
    valid = support >= 0
    num = valid.sum(1)
    d = (base[:, None, :] - pool[support.clamp_min(0)]) * valid[:, :, None]
    gram = torch.bmm(d, d.transpose(1, 2))
    penalty = num.clamp_min(1).double() / C
    linear = (MARGIN - torch.bmm(d, base[:, :, None]).squeeze(-1)) * valid
    lipschitz = gram.abs().sum(2).amax(1) + penalty
    dual = torch.zeros_like(linear)
    max_error = float("inf")
    for step in range(1, 257):
        grad = torch.bmm(gram, dual[:, :, None]).squeeze(-1) + penalty[:, None] * dual - linear
        dual = (dual - grad / lipschitz[:, None]).clamp_min(0)
        if step % 8 == 0:
            grad = torch.bmm(gram, dual[:, :, None]).squeeze(-1) + penalty[:, None] * dual - linear
            residual = (dual - (dual - grad).clamp_min(0)).abs().amax()
            max_error = float(residual.item())
            if max_error <= 1.0e-9:
                break
    if max_error > 1.0e-7:
        raise ArithmeticError(f"Per-exemplar SVM did not converge: {max_error}")
    w = base + torch.bmm(dual[:, None, :], d).squeeze(1)
    return unit(w), max_error, step, w


def mine(x, labels, queries, visitors, device, neighbors=128, negatives=16):
    """Retrieve for each visitor, then keep the strongest incorrect visits per reference."""

    def bank(z):
        return [
            unit(torch.as_tensor(block, dtype=torch.float64, device=device))
            for block in np.split(z, 2, axis=1)
        ]

    a, b = bank(x)
    s, n = bank(queries)
    ids = np.empty((len(s), neighbors), np.int32)
    cos = np.empty_like(ids, dtype=float)
    for sl in slices(len(s), 64):
        scores = s[sl] @ a.T
        scores.masked_fill_((scores >= 0.98) | ((n[sl] @ b.T) >= 0.98), -torch.inf)
        # A stable ordering also resolves identical references at the boundary.
        take = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :neighbors]
        ids[sl] = take.cpu().numpy()
        cos[sl] = scores.gather(1, take).cpu().numpy()
    row, col = np.where((visitors[:, None] != labels[ids]) & np.isfinite(cos))
    index = ids[row, col]
    order = np.lexsort((row, -cos[row, col], index))
    ref = index[order]
    starts = np.r_[0, np.cumsum(np.bincount(ref, minlength=len(x)))]
    rank = np.arange(len(ref)) - starts[ref]
    use = rank < negatives
    output = np.full((len(x), negatives), -1, np.int32)
    output[ref[use], rank[use]] = row[order[use]]
    return output


def fit_exemplars(run):
    folder = PANEL + "exemplar/directions/"
    indices = run.roles["gallery"]
    visitors = run.roles["readout"]
    x = run.work.array(run.split + "/projected.npy")
    ref = x[indices]
    query = x[visitors]
    labels = run.y[indices]
    name = run.split + "/negative-visits.npy"
    if not run.work.exists(name):
        run.work.save(name, mine(ref, labels, query, run.y[visitors], run.device))
    negative = run.work.array(name)
    base, pool = (
        unit(torch.as_tensor(z[:, :128], dtype=torch.float64, device=run.device))
        for z in (ref, query)
    )
    for sl in slices(len(ref), 8192):
        key = folder + f"{sl.start:07d}.npy"
        if run.cp.exists(key):
            continue
        result = []
        for lo in range(sl.start, sl.stop, 1024):
            h = slice(lo, min(lo + 1024, sl.stop))
            support = torch.tensor(negative[h], device=run.device, dtype=torch.long)
            w, _, _, _ = directions(base[h], pool, support)
            result.append(w.cpu().numpy())
        run.cp.save(key, np.vstack(result))
    (run.work.path / name).unlink()


def fit_affine(run):
    key = AFFINE + "heads.npz"
    if run.cp.exists(key):
        return
    x = run.work.array(run.split + "/projected.npy")
    ref = run.roles["gallery"]
    visitors = run.roles["readout"]
    ids = visitors[np.concatenate([g[:20] for g in by_class(run.y[visitors])])]
    s, n = [unit(torch.as_tensor(a, dtype=torch.double)) for a in np.split(x[ref], 2, axis=1)]
    labels = torch.as_tensor(run.y[ref])
    measure = np.empty((len(ids), len(run.words), 10))
    for i, j in enumerate(ids):
        _, a = responses(x[j].copy(), (s, n), labels)
        measure[i] = a.numpy()
    run.cp.save(
        key,
        dict(
            prefix=multiclass(
                measure, run.y[ids], penalty=0.001 * len(ids), standardize=False, iterations=150
            )
        ),
    )


def fit_statistics(x, labels, device):
    y = np.asarray(labels)
    counts = np.bincount(y)
    if len(y) != len(x) or np.any(counts < 2):
        raise ValueError("Incomplete pair populations")
    t = torch.as_tensor(x, device=device, dtype=torch.float64)
    k, dim = len(counts), t.shape[1]
    mu = t.new_empty(k, dim)
    cov = t.new_empty(k, dim, dim)
    idx = np.argsort(y, kind="stable")
    bounds = np.r_[0, counts.cumsum()]
    for i in range(k):
        z = t[torch.as_tensor(idx[bounds[i] : bounds[i + 1]], device=device)]
        mu[i] = z.mean(0)
        z -= mu[i]
        cov[i] = z.T @ z / (len(z) - 1)
    pooled = cov.mean(0)
    epsilon = float(pooled.diag().mean()) * RIDGE
    pooled.diagonal().add_(epsilon)
    eye = torch.eye(dim, dtype=t.dtype, device=device)
    lower = torch.linalg.cholesky(pooled)
    transform = torch.linalg.solve_triangular(lower, eye, upper=False).T.contiguous()
    center = mu.mean(0)
    within = transform.T @ cov @ transform
    within = (within + within.transpose(1, 2)) * 0.5
    err = float((transform.T @ pooled @ transform - eye).abs().max())
    if err > 2.0e-9 or not torch.isfinite(within).all():
        raise ArithmeticError("Invalid pooled whitening")
    return {
        "center": center.cpu().numpy(),
        "transform": transform.cpu().numpy(),
        "means": ((mu - center) @ transform).cpu().numpy(),
        "within": within.cpu().numpy(),
        "counts": counts,
        "epsilon": np.array(epsilon),
        "whitening_error": np.array(err),
    }


def coefficients(means, within, i, j, permutation=None):
    """Return a row per unordered class pair and its numerical certificates."""
    a, b = (i, j) if permutation is None else (permutation[i], permutation[j])
    metric = 0.25 * (within[a] + within[b])
    metric.diagonal(dim1=-2, dim2=-1).add_(SHRINKAGE)
    dif = means[i] - means[j]
    factor, info = torch.linalg.cholesky_ex(metric)
    if torch.any(info != 0):
        raise ArithmeticError("Pair covariance is not positive definite")
    v = torch.cholesky_solve(dif.unsqueeze(-1), factor).squeeze(-1)
    after_fold = v.float().double()
    relative = torch.linalg.vector_norm(
        (metric @ after_fold.unsqueeze(-1)).squeeze(-1) - dif, dim=1
    ) / torch.linalg.vector_norm(dif, dim=1).clamp_min(1.0e-12)
    bias = -(0.5 * (means[i] + means[j]) * v).sum(1)
    weights = torch.column_stack((v, bias)).float()
    if not torch.isfinite(weights).all():
        raise ArithmeticError("Nonfinite pair solution")
    return weights, relative


def pair_model(cp, name, x, y, device):
    stats = fit_statistics(x, y, device)
    cp.save(PAIR + name + "-statistics.npz", {k: stats[k] for k in ("center", "transform")})
    mu, cov = (torch.as_tensor(stats[k], device=device) for k in ("means", "within"))
    i, j = torch.triu_indices(len(mu), len(mu), 1, device=device)
    for sl in slices(len(i), 8192):
        key = PAIR + f"pairs/{name}/{sl.start:06d}.npy"
        if cp.exists(key):
            continue
        chunk = []
        for pos in range(sl.start, sl.stop, 128):
            sub = slice(pos, min(pos + 128, sl.stop))
            w, err = coefficients(mu, cov, i[sub], j[sub])
            if float(err.max()) > 1.0e-4:
                raise ArithmeticError("Inaccurate pairwise discriminant")
            chunk.append(w.cpu().numpy())
        cp.save(key, np.vstack(chunk))


def color_basis(means, dim=192):
    center = means.mean(0)
    z = means - center
    s, v = np.linalg.eigh(z @ z.T)
    if s[-dim] <= 1.0e-10:
        raise ArithmeticError("Insufficient colour basis rank")
    w = signed((z.T @ v[:, -dim:]) / np.sqrt(s[-dim:]))[:, ::-1]
    return dict(basis=w.astype(np.float32), offset=(-center @ w).astype(np.float32))


def opponent_rows(cache, take, labels, save_mean=False, basis=None):
    """Gather scattered training positions in one sequential pass over the shards."""
    destinations = np.full(cache.n, -1, np.int32)
    destinations[take] = np.arange(len(take))
    output = (
        np.zeros((labels.max() + 1, 100352))
        if save_mean
        else np.empty((len(take), basis["basis"].shape[1]), np.float32)
    )
    for sl in cache.blocks:
        mask = destinations[sl] >= 0
        if not mask.any():
            continue
        x = normalize_components(cache.read(sl)[mask], *LAYOUT)
        if save_mean:
            np.add.at(output, labels[sl][mask], x)
        else:
            output[destinations[sl][mask]] = x @ basis["basis"] + basis["offset"]
    if save_mean:
        output /= np.bincount(labels[take])[:, None]
    return output


def fit_temperature(margins, active):
    a = np.asarray(margins[:, :, active], np.float64)

    def objective(w):
        s = -np.einsum("nck,k->nc", a, w, optimize=False)
        l = logsumexp(s, axis=1)
        prob = np.exp(s - l[:, None])
        grad = -np.einsum("nc,nck->k", prob, a, optimize=False) / len(a) + 0.0002 * w
        return float(l.mean() + 0.0001 * w @ w), grad

    result = minimize(
        objective,
        np.full(len(active), 0.1),
        method="L-BFGS-B",
        bounds=[(0.0, None)] * len(active),
        jac=True,
        options={"gtol": 1.0e-9, "ftol": 1.0e-14, "maxiter": 200, "maxls": 45},
    )
    projected = result.jac.copy()
    projected[(result.x <= 1.0e-9) & (projected > 0)] = 0.0
    if not result.success or np.abs(projected).max() > 5.0e-6:
        raise ArithmeticError(
            ("Pair temperature did not converge", result.message, result.x, result.jac)
        )
    weights = np.zeros(2)
    weights[active] = result.x
    return weights.tolist(), {
        "loss": float(result.fun),
        "iterations": int(result.nit),
        "projected_gradient": float(abs(projected).max()),
    }


def true_margins(weights, x, y, c):
    a, b = np.triu_indices(c, k=1)
    indices = np.zeros((c, c), int)
    indices[a, b] = indices[b, a] = np.arange(len(a))
    result = np.zeros((len(x), c))
    for k, g in enumerate(by_class(y)):
        values = x[g] @ weights[indices[k]].T
        result[g] = values * np.sign(np.arange(c) - k)
    return result


def calibrate_pairs(run, order):
    rows = order.visitors
    encoder = run.cp.arrays(GLOBAL + "global-dictionary.npz")
    projection = run.cp.arrays(VOTE + "projection.npz")
    dictionary = run.cp.arrays(GLOBAL + "opponent-dictionary.npz")
    basis = run.cp.arrays(PAIR + "opponent-basis.npz")

    def coordinates(blob):
        v = (
            unit_rows(encode(blob, CFG, encoder)[None]) @ projection["matrix"]
            + projection["offset"]
        )
        x = normalize_components(opponent(blob, dictionary), *LAYOUT)
        return gallery_input(v)[0], x @ basis["basis"] + basis["offset"]

    x = [np.stack(values) for values in zip(*run.apply(coordinates, rows), strict=True)]
    terms = []
    for key, values in zip(("fisher", "opponent"), x, strict=True):
        stats = run.cp.arrays(PAIR + key + "-statistics.npz")
        z = (values.astype(float) - stats["center"]) @ stats["transform"]
        weights = blocks(run.cp, PAIR + "pairs/" + key + "/", 499500, 6).numpy()
        terms.append(
            true_margins(
                weights,
                np.column_stack((z, np.ones(len(z)))).astype(np.float32),
                run.labels[rows],
                len(run.words),
            )
        )
    beta, _ = fit_temperature(np.stack(terms, axis=2), [0, 1])
    key = PAIR + "fisher-statistics.npz"
    run.cp.save(
        key,
        dict(
            **{k: v for k, v in run.cp.arrays(key).items() if k != "temperature"},
            temperature=np.asarray(beta),
        ),
    )


def color_and_pairs(run, order, held):
    dictionary = run.cp.arrays(GLOBAL + "opponent-dictionary.npz")
    ids = color_order(run)
    y = run.labels[ids]
    cache = run.features(run.split + "/opponent", ids, lambda b: opponent(b, dictionary))
    if not run.cp.exists(COLOR + "bias.npy"):
        transform = covariance(
            cache, y, len(run.words), layout=LAYOUT, seed=22420117, pool=np.arange(90000)
        )

        def apply(x):
            z = group(normalize_components(x, *LAYOUT), *LAYOUT)
            return ungroup(z @ transform, *LAYOUT)

        restart = run.work.path / run.split / "svm-color.npz"
        w, b = svm(cache, y, len(run.words), apply, device=run.device, state=restart, seed=730637)
        run.cp.save(COLOR + "weights.npy", fold(w, transform, LAYOUT))
        run.cp.save(COLOR + "bias.npy", b)
        restart.unlink()
    if run.split == "dev":
        w = run.cp.array(COLOR + "weights.npy").astype(float)
        b = run.cp.array(COLOR + "bias.npy")

        def measurement(blob):
            return color_fields(blob, dictionary)[0] @ w + b

        rows = held["ranks"]
        scores = np.stack(list(run.apply(measurement, rows, step=16)))
        a, b = platt(scores, run.labels[rows])
        run.work.save(
            "color-calibration.npz", dict(covariance_slope=a[None], covariance_offset=b[None])
        )
    run.cp.save(COLOR + "field-calibration.npz", run.work.arrays("color-calibration.npz"))
    inverse = np.full_like(run.labels, -1)
    inverse[ids] = np.arange(len(ids))
    fit = inverse[order.visual[:90000]]
    covariance_rows = inverse[order.visual[90000:]]
    basis = color_basis(opponent_rows(cache, fit, y, save_mean=True))
    run.cp.save(PAIR + "opponent-basis.npz", basis)
    color = opponent_rows(cache, covariance_rows, y, basis=basis)
    pair_model(run.cp, "opponent", color, y[covariance_rows], run.device)
    data = run.cp.arrays(VOTE + "gallery.npz")
    x = gallery_input(np.column_stack((data["s"], data["n"])))
    pair_model(run.cp, "fisher", x, run.y[run.roles["gallery"]], run.device)
    calibrate_pairs(run, order)


def train(run, order, held):
    ready = run.split + "/pairs.json"
    if not run.work.exists(ready):
        color_and_pairs(run, order, held)
        run.work.save(ready, {"completed": True})
    run.discard(run.split + "/opponent")
    fit_affine(run)
    fit_exemplars(run)
