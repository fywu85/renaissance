"""Local descriptor sampling, PCA, diagonal mixtures and conditional visual vocabularies."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
import torch
from scipy.special import logsumexp

from detectors import PANEL
from features import CHANNELS, descriptors, project
from photos import GLOBAL
from rankings import opponent_descriptors
from sift import CFG
from specialists import gaussian_terms, logits
from texture import Wavelets, coordinates
from training.sampling import opponent_sample
from training.store import save, slices

MIX = dict(
    components=1024,
    kmeans_iterations=6,
    em_iterations=40,
    em_tolerance=1e-4,
    variance_floor_factor=1e-4,
)
KEYS = ("means", "variances", "priors")


def jobs(run, rows=None, seed=2012, per_class=5):
    """Choose photos in basename order and give each an independent site seed."""
    groups = run.groups if rows is None else None
    if rows is not None:
        from training.store import by_class

        groups = by_class(run.labels[rows])
    else:
        rows = run.rows
    ids = run.db.rows["train_ids"]
    rng = np.random.default_rng(seed)
    for g in groups:
        candidates = sorted(rows[g], key=lambda j: str(ids[j]) + ".JPEG")
        take = rng.choice(len(candidates), min(per_class, len(g)), replace=False)
        for i in take:
            yield candidates[i], int(rng.integers(2**63))


def sample(run, plan, limit, extractor):
    def one(job):
        row, seed = job
        data = extractor(run.db.training_row(row))
        n = len(data[0])
        ix = np.random.default_rng(seed).choice(n, min(n, limit), replace=False)
        return tuple(x[ix] for x in data)

    with ThreadPoolExecutor(run.jobs) as pool:
        results = list(pool.map(one, plan))
    return tuple(np.concatenate(v) for v in zip(*results, strict=True))


def pca(x, dims):
    if not 1 <= dims <= min(x.shape):
        raise ValueError(f"PCA dimension {dims} exceeds {x.shape}")
    center = x.mean(axis=0, dtype=np.float64)
    cov = np.zeros((len(center), len(center)), np.float64)
    for i in range(0, len(x), 8192):
        block = x[i : i + 8192] - center
        cov += block.T @ block
    values, basis = np.linalg.eigh(cov / len(x))
    basis = basis[:, ::-1][:, :dims]
    # Resolve the otherwise arbitrary sign choice reproducibly.
    basis *= np.sign(basis[np.abs(basis).argmax(axis=0), np.arange(dims)])
    return (
        center.astype(np.float32),
        np.ascontiguousarray(basis, dtype=np.float32),
        values[::-1][:dims],
    )


def initialize(x, cfg, rng, floor):
    k = cfg["components"]
    if len(x) < k:
        raise ValueError(f"Need at least {k} sampled descriptors, found {len(x)}")
    subset = x[rng.choice(len(x), min(len(x), 64 * k), replace=False)].astype(np.float64)
    means = subset[rng.choice(len(subset), k, replace=False)].copy()
    fallback = np.maximum(subset.var(axis=0), floor)
    for _ in range(cfg["kmeans_iterations"]):
        count = np.zeros(k)
        total = np.zeros_like(means)
        square = np.zeros_like(means)
        bias = (means**2).sum(axis=1)
        for i in range(0, len(subset), 2048):
            block = subset[i : i + 2048]
            label = (bias - 2 * (block @ means.T)).argmin(axis=1)
            count += np.bincount(label, minlength=k)
            np.add.at(total, label, block)
            np.add.at(square, label, block**2)
        live = count > 0
        means[live] = total[live] / count[live, None]
        means[~live] = subset[rng.integers(len(subset), size=(~live).sum())]
    var = np.maximum(square / np.maximum(count[:, None], 1) - means**2, floor)
    var[count < 2] = fallback
    weights = np.maximum(count, 1.0)
    return means, var, weights / weights.sum()


def mixture(x, cfg, seed, checkpoint=None):
    """Exact soft E-step, bounded B x K workspace and double-precision statistics."""
    rng = np.random.default_rng(seed)
    floor = max(1e-10, cfg["variance_floor_factor"] * x.var(axis=0, dtype=np.float64).max())
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint) as f:
            saved = dict(f)
        means, var, priors = (saved[k] for k in ("means", "var", "priors"))
        history = saved["history"].tolist()
    else:
        means, var, priors = initialize(x, cfg, rng, floor)
        history = []
    converged = False
    while len(history) < cfg["em_iterations"]:
        inv = 1 / var
        cross = (means * inv).T
        constant = np.log(priors) - 0.5 * (np.log(2 * np.pi * var) + means**2 * inv).sum(axis=1)
        count = np.zeros_like(priors)
        total, square = np.zeros_like(means), np.zeros_like(means)
        ll = 0.0
        for i in range(0, len(x), 2048):
            block = x[i : i + 2048].astype(np.float64)
            sq = block * block
            logp = block @ cross - 0.5 * (sq @ inv.T) + constant
            norm = logsumexp(logp, axis=1)
            prob = np.exp(logp - norm[:, None])
            ll += norm.sum()
            count += prob.sum(axis=0)
            total += prob.T @ block
            square += prob.T @ sq
        ll /= len(x)
        if not np.isfinite(ll):
            raise FloatingPointError("Non-finite GMM log likelihood")
        if history and 0 <= ll - history[-1] <= cfg["em_tolerance"] * max(1.0, abs(history[-1])):
            history.append(float(ll))
            converged = True
            break
        history.append(float(ll))
        # Carry the old parameters of essentially empty components; a tiny
        # positive mixture mass keeps log priors finite.
        live = count > 1e-6
        means[live] = total[live] / count[live, None]
        var[live] = np.maximum(square[live] / count[live, None] - means[live] ** 2, floor)
        priors = np.maximum(count, 1e-6)
        priors /= priors.sum()
        if checkpoint is not None:
            save(checkpoint, dict(means=means, var=var, priors=priors, history=np.array(history)))
    report = {
        "sample_count": len(x),
        "mean_log_likelihood": history,
        "variance_floor": float(floor),
        "converged": converged,
        "iterations": len(history),
    }
    return tuple(np.ascontiguousarray(v, np.float32) for v in (means, var, priors)), report


def dense(blob):
    return descriptors(BytesIO(blob), CFG)


def two_channel(site_data, dim=64, cfg=MIX, folder=None, both=True):
    out = {}
    for i, key in enumerate(CHANNELS):
        center, basis, _ = pca(site_data[i], dim)
        out[key + "_center"], out[key + "_projection"] = center, basis
        if i == 1 and not both:
            break
        x = project(site_data[i], site_data[-1], out, key)
        state = None if folder is None else folder / (key + ".npz")
        params, _ = mixture(x, cfg, 2013 + i, state)
        for name, value in zip(KEYS, params, strict=True):
            out[key + "_" + name] = value
    return out


def fit_global(run):
    key = GLOBAL + "global-dictionary.npz"
    if not run.cp.exists(key):
        data = sample(run, jobs(run), 200, dense)
        folder = run.work.path / run.split / "global"
        run.cp.save(key, two_channel(data, folder=folder))
    key = GLOBAL + "opponent-dictionary.npz"
    if not run.cp.exists(key):
        plan = [(r, [730871, i]) for i, r in enumerate(opponent_sample(run.parts))]
        x, xy = sample(run, plan, 128, lambda blob: opponent_descriptors(BytesIO(blob)))
        center, basis, _ = pca(x, 96)
        z = np.ascontiguousarray(np.column_stack(((x - center) @ basis, xy)), np.float32)
        params, _ = mixture(
            z, dict(MIX, components=512, em_iterations=20), 730872, run.work.path / "opponent.npz"
        )
        run.cp.save(key, dict(center=center, basis=basis, **dict(zip(KEYS, params))))


def init_children(mean, var, global_var):
    k, d = mean.shape
    # Coarse position coordinates are retained in both children; an appearance coordinate seeds the split.
    axis = torch.argmax(var[:, : max(1, d - 2)] / global_var[: max(1, d - 2)], dim=1)
    ks = torch.arange(k, device=mean.device)
    dev = 0.5 * torch.sqrt(var[ks, axis])
    m = mean[:, None].repeat(1, 2, 1)
    m[ks, 0, axis] -= dev
    m[ks, 1, axis] += dev
    v = var[:, None].repeat(1, 2, 1)
    v[ks, :, axis] *= 0.75
    q = torch.full((k, 2), 0.5, device=mean.device, dtype=mean.dtype)
    return m, v, q


def fit_children(x, mean, var, prior, device, sweeps=16, batch=4096):
    x, m, v, p = (
        torch.as_tensor(z, device=device, dtype=torch.float64) for z in (x, mean, var, prior)
    )
    xx = x.square()
    global_var = x.var(0, unbiased=False)
    floor = max(1.0e-10, 1.0e-4 * float(global_var.max()))
    g = gaussian_terms(m, v, p)
    coarse = torch.empty((len(x), len(m)), device=device, dtype=torch.float64)
    for lo in range(0, len(x), batch):
        sl = slice(lo, lo + batch)
        coarse[sl] = logits(x[sl], xx[sl], g).softmax(1)
    full = [coarse.sum(0)[:, None], coarse.T @ x, coarse.T @ xx]
    cm, cv, cw = init_children(m, v, global_var)
    history = []
    for iteration in range(sweeps + 1):
        zero, one = (gaussian_terms(cm[:, j], cv[:, j], cw[:, j]) for j in (0, 1))
        diff = [a - b for a, b in zip(one, zero, strict=True)]
        mass = torch.zeros_like(full[0])
        sumx = torch.zeros_like(full[1])
        sumxx = torch.zeros_like(full[2])
        likelihood = torch.zeros((), device=device, dtype=torch.float64)
        for lo in range(0, len(x), batch):
            sl = slice(lo, lo + batch)
            delta = logits(x[sl], xx[sl], diff)
            base = logits(x[sl], xx[sl], zero)
            likelihood += (coarse[sl] * (base + torch.nn.functional.softplus(delta))).sum()
            w = coarse[sl] * delta.sigmoid()
            mass += w.sum(0)[:, None]
            sumx.addmm_(w.T, x[sl])
            sumxx.addmm_(w.T, xx[sl])
        score = float(likelihood / len(x))
        if not np.isfinite(score):
            raise ArithmeticError("Nonfinite conditional Gaussian likelihood")
        history.append(score)
        if iteration == sweeps:
            break
        count, sums, squares = [
            torch.stack((total - a, a), axis=1)
            for total, a in zip(full, (mass, sumx, sumxx), strict=True)
        ]
        count = count.clamp_min(0) + 8.0
        cm = (sums + 8.0 * m[:, None]) / count
        cv = ((squares + 8.0 * (m.square() + v)[:, None]) / count - cm.square()).clamp_min(floor)
        cw = count[:, :, 0] / count[:, :, 0].sum(1, keepdim=True)
        print(
            "conditional EM update",
            iteration + 1,
            "pre-update likelihood",
            round(score, 7),
            flush=True,
        )
    result = {
        k: val.cpu().numpy()
        for k, val in (("child_means", cm), ("child_variances", cv), ("child_prob", cw))
    }
    return result, {
        "conditional_mean_log_density": history,
        "em_updates": sweeps,
        "fit_descriptors": len(x),
        "variance_floor": floor,
        "min_child_prior": float(cw.min()),
        "min_effective_parent_observations": float(full[0].min()),
    }


def lloyd(appearance, dev):
    init, _, _ = initialize(
        appearance,
        {"components": 64, "kmeans_iterations": 6},
        np.random.default_rng(22419613),
        1.0e-10,
    )
    centers = torch.as_tensor(init, device=dev, dtype=torch.float64)
    x = torch.as_tensor(appearance, device=dev, dtype=torch.float64)
    history = []
    for i in range(13):
        count = torch.zeros(len(centers), device=dev, dtype=torch.float64)
        sums = torch.zeros_like(centers)
        loss = torch.zeros((), device=dev, dtype=torch.float64)
        norm = centers.square().sum(1)
        for a in x.split(16384):
            dist, c = (norm - 2 * (a @ centers.T)).min(1)
            mass = torch.nn.functional.one_hot(c, 64).double()
            count += mass.sum(0)
            sums.addmm_(mass.T, a)
            loss += (dist + a.square().sum(1)).sum()
        history.append(float(loss / len(x)))
        if float(count.min()) < 1 or (i and history[i] > history[i - 1] + 1.0e-10):
            raise ArithmeticError("Empty directional word or increased Lloyd loss")
        if i < 12:
            centers = sums / count[:, None]
    return centers.cpu().numpy(), {
        "objective": history,
        "word_counts": count.cpu().to(torch.int64).tolist(),
    }


def conditioned_color(rows, run, route):
    """Conditional first and second RGB moments with sixteen pseudo-observations."""

    def pair(blob):
        raw, rgb, xy = dense(blob)
        words = np.frombuffer(hashlib.sha256(blob).digest()[:16], dtype="<u4")
        rng = np.random.default_rng([22419503, 11, *words.tolist()])
        ids = np.sort(rng.choice(len(raw), min(200, len(raw)), replace=False))
        grad = project(raw[ids], xy[ids], route, "sift")
        color = (rgb[ids] - route["color_center"]) @ route["color_projection"][:, :32]
        return grad, color

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float64, device=run.device)

    m, v, p = (tensor(route["sift_" + k]) for k in KEYS)
    terms = gaussian_terms(m, v, p)
    mass, sums, squares = m.new_zeros(len(m), 1), m.new_zeros(len(m), 32), m.new_zeros(len(m), 32)
    total, second, n = m.new_zeros(32), m.new_zeros(32), 0
    for sl in slices(len(rows), 16):
        g, c = [tensor(np.concatenate(a)) for a in zip(*run.apply(pair, rows[sl]), strict=True)]
        score = logits(g, g.square(), terms)
        score[:, p < 1.0e-6] = -torch.inf
        w = score.softmax(1)
        mass += w.sum(0)[:, None]
        sums.addmm_(w.T, c)
        squares.addmm_(w.T, c.square())
        total += c.sum(0)
        second += c.square().sum(0)
        n += len(c)
    center, square = total / n, second / n
    means = (sums + 16 * center) / (mass + 16)
    floor = ((square - center.square()) * 1.0e-4).clamp_min(1.0e-8)
    variance = ((squares + 16 * square) / (mass + 16) - means.square()).clamp_min(floor)
    return dict(means=means[None].cpu().numpy(), variances=variance[None].cpu().numpy())


def fit_local(run, order):
    route_key = PANEL + "binding/routing.npz"
    dictionary_key = PANEL + "gaussians/dictionary.npz"
    color_key = PANEL + "binding/conditional-color.npz"
    pair_key = PANEL + "pairs/word-centers.npz"
    if all(run.cp.exists(k) for k in (route_key, dictionary_key, color_key, pair_key)):
        return
    if run.split == "dev":
        # All three early specialists inherited the original 5,000-photo
        # global sample, including its within-image patch choices.
        plan = list(jobs(run))
        rows = [row for row, _ in plan]
        data = sample(run, plan, 200, dense)
        route = run.cp.arrays(GLOBAL + "global-dictionary.npz")
    else:
        rows = order.fisher[:5000]
        data = sample(run, jobs(run, rows), 200, dense)
        route = two_channel(data, folder=run.work.path / run.split / "split", both=False)
    run.cp.save(
        route_key, {k: v for k, v in route.items() if k.endswith(("_center", "_projection"))}
    )
    z = project(data[0], data[-1], route, "sift")
    del data
    parent = {"sift_" + k: route["sift_" + k] for k in KEYS}
    if not run.cp.exists(dictionary_key):
        child, _ = fit_children(z, *parent.values(), run.device)
        run.cp.save(dictionary_key, {**parent, **child})
    if not run.cp.exists(pair_key):
        centers, _ = lloyd(np.ascontiguousarray(z[:, :64]), run.device)
        run.cp.save(
            pair_key,
            dict(
                word_centers=centers,
                sift_center=route["sift_center"],
                sift_projection=route["sift_projection"],
            ),
        )
    if not run.cp.exists(color_key):
        run.cp.save(color_key, conditioned_color(rows, run, route))


def fit_scattering(run, order):
    key = PANEL + "scatter/dictionary.npz"
    if run.cp.exists(key):
        return
    rows = order.visual[:90000]
    y = run.labels[rows]
    rng = np.random.default_rng(22420337)
    selected = np.sort(
        np.concatenate(
            [rng.choice(np.flatnonzero(y == c), 3, replace=False) for c in range(len(run.words))]
        )
    )
    ids = np.stack([rng.choice(121, 24, replace=False) for _ in selected])
    wave = Wavelets(run.device)
    raw = []
    for sl in slices(len(selected), 16):
        batch = wave.packets([run.db.training_row(i) for i in rows[selected[sl]]])
        raw.append(batch.cpu().numpy()[np.arange(len(batch))[:, None], ids[sl]])
    x = np.concatenate(raw).reshape(-1, 960).astype(np.float32)
    center, basis, _ = pca(x, 64)
    z = np.column_stack(((x - center) @ basis, coordinates()[ids.ravel()])).astype(np.float32)
    params, _ = mixture(
        z,
        dict(MIX, components=256, em_iterations=20),
        22420338,
        run.work.path / run.split / "scattering.npz",
    )
    run.cp.save(key, dict(center=center, basis=basis, **dict(zip(KEYS, params))))
