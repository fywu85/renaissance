"""Learn the shared distance in the two-scale 512-word patch kernel."""

import math

import numpy as np
import torch

from appearance import CHANNELS, DIMS, EPS, orientation, sites
from patches import BASE, logits, moments, partial, unit, vectors
from photos import GLOBAL

SEED = 20130114
PCA = BASE + "nested-grams/dictionary.npz"
METRIC = BASE + "patch-metric/dictionary.npz"


def distance(factor):
    d = len(factor)
    ident = torch.eye(d, dtype=factor.dtype, device=factor.device)
    return 0.1 * ident + (0.9 * d / factor.square().sum()) * (factor @ factor.T)


def distance_pullback(factor, gradient):
    # M is symmetric and its trace is constant. Discard the radial component.
    weight = factor.square().sum()
    grad = (gradient + gradient.T) @ factor
    return (grad - ((grad * factor).sum() / weight) * factor) * (0.9 * len(factor) / weight)


def soft_root(v):
    return v / (v.square() + EPS**2).pow(0.25)


def deleted_logits(kernel, y, penalty=0.25):
    """Exact leave-one-out kernel ridge predictions for a fixed Gram matrix."""
    eye = torch.eye(len(y), device=y.device, dtype=y.dtype)
    h = torch.linalg.inv_ex(kernel + penalty * eye, check_errors=False).inverse
    e = (h @ y) / h.diagonal()[:, None]
    return y - e, h, e


def loss_and_kernel_gradient(z, y, penalty=0.25, scale=16.0):
    """y is a one-hot matrix. Differentiate through all of the deleted ridge fits."""
    s, h, e = deleted_logits(z @ z.T, y, penalty)
    s = scale * s
    loss = (s.logsumexp(1) - (y * s).sum(1)).mean()
    g = (s.softmax(1) - y) * (scale / len(s)) / h.diagonal()[:, None]
    dh = -(g @ y.T)
    dh.diagonal().add_((g * e).sum(1))
    dk = -(h.T @ dh @ h.T)
    return loss, (dk + dk.T) @ z, (s.argmax(1) == y.argmax(1)).to(s.dtype).mean()


def objective(x, y, a, sigma, temperature, factor, penalty=0.25, scale=16.0):
    """Training objective and analytic derivative. Each bag has the same sample size."""
    b, n, d = x.shape
    k = len(a)
    m = distance(factor)
    flat = x.reshape(b * n, d)
    q = (logits(flat, a, m) / temperature).softmax(1).reshape(b, n, k)
    r = moments(x, a, q, sigma)
    v = r - r.mean(0)
    root = soft_root(v)
    size = root.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
    z = root / size
    loss, dz, accuracy = loss_and_kernel_gradient(z, y, penalty, scale)
    du = (dz - z * (dz * z).sum(1, keepdim=True)) / size
    # d[u/(u^2+e^2)^.25]/du = (.5 u^2+e^2)/(u^2+e^2)^1.25
    square = v.square()
    dv = du * (0.5 * square + EPS**2) / (square + EPS**2).pow(1.25)
    dr = ((dv - dv.mean(0)) * (k / n)).reshape(b, k, d + 1)
    ds = dr[:, :, 1:] / sigma
    dmass = dr[:, :, 0] - (ds * a).sum(2)
    dq = x @ ds.mT + dmass[:, None, :]
    dg = (q * (dq - (dq * q).sum(2, keepdim=True)) / temperature).reshape(b * n, k)
    # Restrict the differential to symmetric matrices before passing it on.
    cross = flat.T @ dg
    dm = (cross - 0.5 * a.T * dg.sum(0)) @ a
    return loss, distance_pullback(factor, dm), accuracy


def whiten(run, prefix, pca):
    """Temper each development PCA using paired-scale training-site variance."""
    y = run.labels[prefix]
    order = np.argsort(y, kind="stable")
    chosen = np.sort(order.reshape(-1, 180)[:, :8].ravel())
    rng = np.random.default_rng(20130110)

    def gather(blob):
        fields, ix, _ = sites(blob)
        return fields[:2], ix

    energy = {k: np.zeros(64) for k in CHANNELS}
    count = 0
    for fields, ix in run.apply(gather, prefix[chosen], step=32):
        pairs = ix[rng.choice(len(ix), 32, replace=len(ix) < 32)].ravel()
        for k, block in zip(CHANNELS, fields, strict=True):
            x = block.numpy()[pairs].astype(float) - pca[k + "_center"]
            energy[k] += np.square(x @ pca[k + "_projection"].astype(float)).sum(0)
        count += len(pairs)
    params = {}
    for k in CHANNELS:
        variance = energy[k] / count
        params[k + "_axes"] = pca[k + "_projection"] / (variance + 0.01 * variance.max()) ** 0.25
        params[k + "_center"] = pca[k + "_center"].astype(float)
    return params


def centers(x, steps=30, k=512):
    rng = np.random.default_rng([SEED, k])
    a = x[rng.choice(len(x), k, replace=False)].clone()
    for step in range(steps + 1):
        sums = torch.zeros_like(a)
        counts = a.new_zeros(k)
        gaps = []
        for block in x.split(8192):
            s = block @ a.T - 0.5 * a.square().sum(1)
            if step == steps:
                near = s.topk(4, 1).values
                gaps.append(near[:, 0] - near[:, -1])
            else:
                member = torch.nn.functional.one_hot(s.argmax(1), k).double()
                counts += member.sum(0)
                sums.addmm_(member.T, block)
        if step < steps:
            a = torch.where(counts[:, None] > 0, sums / counts[:, None].clamp_min(1), a)
    temp = (torch.cat(gaps).median() / math.log(16.0)).view(1)
    if not temp[0] > 0:
        raise ArithmeticError("Zero kernel bandwidth")
    return dict(centers=a, sigma=x.square().mean(0).sqrt().clamp_min(0.001), temp=temp)


def optimize(x, ref, classes=40, each=4, epochs=8):
    """Analytic deleted-ridge derivative with a trace-constrained Mahalanobis matrix."""
    c, n, _, d = x.shape
    if c % classes or n % each:
        raise ValueError("Incomplete class batches")
    data = x.flatten(0, 1)
    a, s, temp = (ref[k].float() for k in ("centers", "sigma", "temp"))
    y = torch.eye(classes, dtype=data.dtype, device=data.device).repeat_interleave(each, 0)
    factor = torch.eye(d, dtype=data.dtype, device=data.device)
    first, second = torch.zeros_like(factor), torch.zeros_like(factor)
    count = epochs * (c // classes) * (n // each)
    rng = np.random.default_rng([SEED, 2])
    t = 0
    for epoch in range(epochs):
        order = rng.permuted(np.arange(c * n).reshape(c, n), axis=1).reshape(c, n // each, each)
        losses = []
        for j in range(n // each):
            for ids in order[rng.permutation(c), j].reshape(-1, classes * each):
                loss, g, _ = objective(data[ids], y, a, s, temp, factor)
                losses.append(loss)
                t += 1
                first.mul_(0.9).add_(g, alpha=0.1)
                second.mul_(0.999).addcmul_(g, g, value=0.001)
                lr = 0.0005 * (1 + math.cos(math.pi * (t - 1) / count))
                factor.addcdiv_(
                    first / (1 - 0.9**t), (second / (1 - 0.999**t)).sqrt() + 1e-8, value=-lr
                )
        average = float(torch.stack(losses).mean())
        if not np.isfinite(average):
            raise ArithmeticError("Patch metric diverged")
        print("Patch metric epoch", epoch + 1, "loss", average, flush=True)
    return distance(factor.double())


def learn(run, prefix, groups):
    """The basis and metric are fitted once on development training, never on calibration."""
    if run.model.exists(METRIC):
        return
    if not run.model.exists(PCA):
        basis = run.cp.arrays(GLOBAL + "global-dictionary.npz")
        run.model.save(PCA, whiten(run, prefix, basis))
    pca = run.model.arrays(PCA)
    state = {}
    for k, d in zip(CHANNELS, DIMS, strict=True):
        state[k + "_center"] = pca[k + "_center"]
        state[k + "_axes"] = pca[k + "_axes"][:, :d].copy()
    tensors = {k: torch.from_numpy(v) for k, v in state.items()}
    rng = np.random.default_rng(SEED)
    rows = groups[:, :64].ravel()
    x = torch.empty((len(rows), 256, 127), device=run.device, dtype=torch.float32)
    for i, (fields, ix, _) in enumerate(run.apply(sites, rows, step=32)):
        chosen = ix[rng.choice(len(ix), 256, replace=len(ix) < 256)]
        x[i].copy_(vectors(fields, chosen, tensors))
    x = x.view(len(groups), 64, 256, 127)
    subset = x[:, :8, :32].reshape(-1, 32, 127).double()
    ref = centers(subset.flatten(0, 1))
    matrix = optimize(x, ref)
    del x
    total = 0.0
    a = ref["centers"]
    for block in subset.split(128):
        prob = (logits(block, a, matrix) / ref["temp"]).softmax(-1)
        total = total + moments(block, a, prob, ref["sigma"]).sum(0)
    ref.update(learned_M=matrix, learned_mean=total / len(subset))
    run.model.save(METRIC, dict(**state, **{k: v.cpu().numpy() for k, v in ref.items()}))


def tensor_state(model):
    return {k: torch.as_tensor(x, dtype=torch.double) for k, x in model.arrays(METRIC).items()}


def vector(blob, state, other=False):
    """Pool both orientations before taking either the spectrum or the partial correlations."""
    fields, ix, grids = sites(blob)
    variants = [vectors(v, ix, state) for v in (fields, orientation(fields))]
    if other:
        a, b = (partial(v, grids, state).double() for v in variants)
        return unit(a + b).float()[0].numpy()
    centers = state["centers"]

    def single(x):
        probability = (logits(x, centers, state["learned_M"]) / state["temp"]).softmax(1)
        raw = moments(x[None], centers, probability[None], state["sigma"])
        return unit(soft_root(raw - state["learned_mean"]))

    a, b = map(single, variants)
    z = unit(a + b).view(len(centers), -1)
    energy, directions = torch.linalg.eigh(z.T @ z)
    inverse = (directions * (energy + 1 / z.shape[1]).rsqrt()) @ directions.T
    return unit((z @ inverse).reshape(1, -1))[0].numpy()
