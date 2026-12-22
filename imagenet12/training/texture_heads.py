"""Scattering Fisher SVMs, wavelet-tree EM and two convolutional patch metrics."""

import numpy as np
import torch
import torch.nn.functional as F

import wavelet as hmt
from detectors import PANEL
from nominations import TRANSFER
from sift import CFG
from specialists import WordGrid, gradients, ordered_pairs
from texture import Texture, patch_grid, pixels, representation, scale
from training.solvers import ridge, svm
from training.store import by_class, slices

SEED = 22420791


def filters(metric, width, stream):
    m = np.asarray(metric, np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or not np.allclose(m, m.T, atol=1.0e-10):
        raise ValueError("Invalid symmetric patch metric")
    eig, basis = np.linalg.eigh(m)
    if eig[0] < -1.0e-9 * max(1.0, float(eig[-1])):
        raise ValueError("Indefinite patch metric")
    normal = np.random.default_rng([SEED, stream]).standard_normal((width, len(m)))
    if np.array_equal(m, np.eye(len(m))):
        out = normal
    else:
        out = ((normal @ basis) * np.sqrt(np.maximum(eig, 0))) @ basis.T
    return np.ascontiguousarray(out / np.sqrt(len(m)), np.float32)


def gate_gram(patches, valid, kernel):
    """Per-cell Gram matrices of normalized patch derivatives for the exact finite kernel."""
    z = (patches @ kernel.T > 0) & valid[..., None]
    sizes = valid.sum(2).clamp_min(1).double()
    gates = (
        (z.double() * (scale(len(kernel)) / sizes)[:, :, None, None]).transpose(0, 1).flatten(1, 2)
    )
    return gates.transpose(1, 2) @ gates


def unscaled_agop(grams, kernel, coef):
    w = kernel.double()
    reg = coef.reshape(len(grams), len(w), -1).double()
    contracted = ((reg @ reg.transpose(1, 2)) * grams).sum(0)
    a = w.T @ contracted @ w
    return 0.5 * (a + a.T)


def standardize_metric(agop):
    a = np.asarray(agop, np.float64)
    e = np.linalg.eigvalsh(a)
    if not np.isfinite(e).all() or e[-1] <= 0 or e[0] < -1.0e-8 * e[-1]:
        raise ValueError("Invalid average gradient outer product")
    tr = float(np.trace(a))
    scaled = 0.99 * (len(a) / tr) * a + 0.01 * np.eye(len(a))
    return scaled, {
        "raw_trace": tr,
        "minimum_eigenvalue": float(e[0]),
        "maximum_eigenvalue": float(e[-1]),
        "effective_rank": float(tr**2 / (e @ e)),
        "shrinkage": 0.01,
    }


class Ridge:
    def __init__(self, dim, classes, device):
        self.xx = torch.zeros((dim, dim), dtype=torch.float64, device=device)
        self.xy = self.xx.new_zeros((dim, classes))
        self.sx = self.xx.new_zeros(dim)
        self.sy = self.xx.new_zeros(classes)
        self.n = 0

    def add(self, z, y):
        x = z.double()
        target = F.one_hot(y.long(), num_classes=len(self.sy)).double()
        self.xx.addmm_(x.T, x)
        self.xy.addmm_(x.T, target)
        self.sx += x.sum(0)
        self.sy += target.sum(0)
        self.n += len(y)

    def solve(self):
        self.xx.addr_(self.sx, self.sx, alpha=-1.0 / self.n)
        self.xy.addr_(self.sx, self.sy, alpha=-1.0 / self.n)
        alpha = 0.1 * float(self.xx.diagonal().mean().item())
        if alpha <= 0 or not torch.isfinite(self.xx).all():
            raise ValueError("Invalid centered kernel Gram")
        self.xx.diagonal().add_(alpha)
        chol, info = torch.linalg.cholesky_ex(self.xx)
        if info.item() != 0:
            raise ValueError("Ridge normal equations are not positive definite")
        coeff = torch.cholesky_solve(self.xy, chol)
        bias = (self.sy - self.sx @ coeff) / self.n
        norm = torch.linalg.vector_norm(self.xy).clamp_min(1.0e-20)
        residual = float((torch.linalg.vector_norm(self.xx @ coeff - self.xy) / norm).item())
        stored = coeff.float()
        after = float(
            (torch.linalg.vector_norm(self.xx @ stored.double() - self.xy) / norm).item()
        )
        if residual > 1.0e-7 or after > 2.0e-4:
            raise ValueError(f"Inaccurate kernel ridge solve {residual}, {after}")
        return (
            stored,
            bias.float(),
            {
                "penalty": alpha,
                "normal_equation_relative_error": residual,
                "stored_relative_error": after,
                "training_images": self.n,
                "balanced_counts": self.sy.cpu().tolist(),
            },
        )


def fold_ridge(stats, widths):
    dim = sum(widths)
    n = stats.n
    means = stats.sx[:dim] / n
    variances = stats.xx.diagonal()[:dim] / n - means.square()
    energies = torch.stack([v.sum() for v in variances.split(widths)])
    if not torch.isfinite(energies).all() or torch.any(energies <= 0):
        raise ValueError("Invalid training feature variance")
    dims = torch.as_tensor(widths, device=means.device)
    scale = torch.repeat_interleave(energies.rsqrt(), dims)
    scaled = Ridge(dim, len(stats.sy), means.device)
    scaled.n = n
    scaled.xx.copy_(stats.xx[:dim, :dim]).mul_(scale[:, None]).mul_(scale[None, :])
    scaled.xy.copy_(stats.xy[:dim]).mul_(scale[:, None])
    scaled.sx.copy_(stats.sx[:dim] * scale)
    scaled.sy.copy_(stats.sy)
    w, bias, proof = scaled.solve()
    stored = (w.double() * scale[:, None]).float()
    residual = torch.linalg.vector_norm(scaled.xx @ (stored.double() / scale[:, None]) - scaled.xy)
    residual /= torch.linalg.vector_norm(scaled.xy)
    if residual.item() > 3e-4:
        raise ValueError("Folded grammar readout fails the ridge normal equations")
    proof.update(
        widths=widths,
        centered_block_energy=energies.cpu().tolist(),
        folded_residual=residual.item(),
    )
    return stored.cpu().numpy(), bias.cpu().numpy(), proof


def initial(data, nstates, seed):
    rng = np.random.default_rng(seed)
    offsets = []
    scales = []
    means = []
    variances = []
    for values in data:
        n, d = values.size // values.shape[-1], values.shape[-1]
        flat = values.reshape(n, d)
        total = np.zeros(d)
        second = np.zeros(d)
        for lo in range(0, n, 65536):
            block = flat[lo : lo + 65536].astype(np.float64)
            total += block.sum(0)
            second += (block * block).sum(0)
        offset = total / n
        scale = np.sqrt(np.maximum(second / n - offset**2, 1.0e-6))
        z = (flat[rng.choice(n, min(n, 32768), replace=False)] - offset) / scale
        centers = z[rng.choice(len(z), nstates, replace=False)].copy()
        for iteration in range(12):
            dist = (z * z).sum(1)[:, None] + (centers * centers).sum(1) - 2 * z @ centers.T
            ids = dist.argmin(1)
            for k in range(nstates):
                matched = z[ids == k]
                centers[k] = matched.mean(0) if len(matched) else z[rng.integers(len(z))]
        ids = ((z * z).sum(1)[:, None] + (centers * centers).sum(1) - 2 * z @ centers.T).argmin(1)
        var = np.stack(
            [z[ids == k].var(0) if np.sum(ids == k) >= 2 else np.ones(d) for k in range(nstates)]
        )
        offsets.append(offset)
        scales.append(scale)
        means.append(centers)
        variances.append(np.maximum(var, 0.01))
    prob = np.full(nstates, 1 / nstates)
    trans = 0.65 * np.eye(nstates) + 0.35 * np.ones((nstates, nstates)) / nstates
    return {
        "offset": np.stack(offsets),
        "scale": np.stack(scales),
        "mean": np.stack(means),
        "variance": np.stack(variances),
        "prior": prob,
        "transition": np.repeat(trans[None], len(data) - 1, axis=0),
    }


def fit_tree(data, states, steps, device, batch=16):
    params = initial(data, states, 22613227)
    trace = []
    for it in range(steps + 1):
        model = hmt.Tree(params, device)
        counts = torch.zeros_like(model.mean[:, :, 0])
        first = torch.zeros_like(model.mean)
        second = torch.zeros_like(first)
        edges = torch.zeros_like(model.transition)
        likelihood = 0.0
        worst = 0.0
        for lo in range(0, len(data[0]), batch):
            ll, z, gamma, joint = model.posterior([v[lo : lo + batch] for v in data])
            likelihood += float(ll.sum())
            if it == 0 and lo == 0:
                for l, g in enumerate(gamma):
                    worst = max(worst, float((g.sum(-1) - 1).abs().max()))
                    if l:
                        worst = max(
                            worst,
                            float(
                                (joint[l].sum(-1) - hmt.expand_parent(gamma[l - 1])).abs().max()
                            ),
                        )
            if it < steps:
                for l, (x, g) in enumerate(zip(z, gamma, strict=True)):
                    g = g.reshape(-1, states)
                    x = x.reshape(-1, model.dims)
                    counts[l] += g.sum(0)
                    first[l] += g.T @ x
                    second[l] += g.T @ (x * x)
                    if l:
                        edges[l - 1] += joint[l].sum((0, 1, 2))
        objective = likelihood + np.log(params["prior"]).sum() + np.log(params["transition"]).sum()
        if trace and objective < trace[-1]["regularized_objective"] - abs(objective) * 1.0e-9:
            raise ArithmeticError("The MAP-EM objective decreased")
        if worst > 1.0e-9:
            raise ArithmeticError("Posterior probabilities fail local consistency")
        trace.append(
            {
                "iteration": it,
                "log_likelihood": likelihood,
                "regularized_objective": float(objective),
                "max_posterior_error_on_first_batch": worst,
            }
        )
        if it == steps:
            break
        if (counts <= 1.0e-20).any():
            raise ArithmeticError("An emission state lost all posterior mass")
        means = first / counts[:, :, None]
        params["mean"] = means.cpu().numpy()
        params["variance"] = (
            (second / counts[:, :, None] - means.square()).clamp_min(0.01).cpu().numpy()
        )
        params["prior"] = ((counts[0] + 1) / (counts[0].sum() + states)).cpu().numpy()
        params["transition"] = ((edges + 1) / (edges.sum(-1, keepdim=True) + states)).cpu().numpy()
    return params, trace


def wavelets(run, order):
    folder = PANEL + "wavelet/"
    if run.cp.exists(folder + "tree-head.npz"):
        return
    rows = order.tree
    key = folder + "tree.npz"
    if not run.cp.exists(key):
        data = [np.stack(v) for v in zip(*run.apply(hmt.observations, rows, step=16), strict=True)]
        params, _ = fit_tree(data, 4, 8, run.device)
        run.cp.save(key, params)
        del data
    tree = hmt.Tree(run.cp.arrays(key), run.device)
    fit = order.wavelet
    table = np.empty((len(fit), 12876))
    for sl in slices(len(fit), 16):
        batch = [np.stack(v) for v in zip(*run.apply(hmt.observations, fit[sl]), strict=True)]
        table[sl] = tree.features(batch)[0].cpu().numpy()
    w, b = ridge(table, run.labels[fit], len(run.words), 10.0, normalize=True)
    run.cp.save(folder + "tree-head.npz", dict(weight=w, bias=b))


def recursive_metric(run, order):
    target = PANEL + "convrfm/deep.npz"
    if run.cp.exists(target):
        return
    rows = order.visual[:90000]
    rng = np.random.default_rng([SEED, 77])
    labels = run.labels[rows]
    visits = np.sort(np.concatenate([rng.choice(g, 4, replace=False) for g in by_class(labels)]))
    early, late = np.eye(75), np.eye(576)
    for step in range(3):

        def tensor(x):
            return torch.as_tensor(x, device=run.device)

        embedding = tensor(filters(early, 64, 2)) if step else None
        kernel = tensor(filters(late if step else early, 512, 3 if step else 1))
        # Each pass solves a new kernel ridge problem. Only the final readout is kept.
        model = Ridge(8192, len(run.words), run.device)
        grams = torch.zeros((16, 512, 512), dtype=torch.double, device=run.device)
        chosen = np.zeros(len(rows), bool)
        chosen[visits] = True
        for sl in slices(len(rows), 32):
            rgb, bounds = (
                tensor(np.stack(q)) for q in zip(*run.apply(pixels, rows[sl]), strict=True)
            )
            x, mask = patch_grid(rgb, bounds, embedding)
            model.add(representation(x, mask, kernel), tensor(labels[sl]))
            if step < 2 and chosen[sl].any():
                valid = tensor(chosen[sl])
                grams += gate_gram(x[valid], mask[valid], kernel)
        w, b, _ = model.solve()
        del model
        if step < 2:
            agop = unscaled_agop(grams, kernel, w).cpu().numpy() / len(visits)
            metric, _ = standardize_metric(agop)
            if step == 0:
                early = metric
            else:
                late = metric
        else:
            run.cp.save(
                target,
                dict(
                    embedding=embedding.cpu().numpy(),
                    kernel=kernel.cpu().numpy(),
                    coef=w.cpu().numpy(),
                    bias=b.cpu().numpy(),
                ),
            )


def specialist_svms(run, order):
    """Fit the four 90-per-class heads and extend two to 180 examples per class."""
    cp = run.cp
    grid = WordGrid(cp.arrays(PANEL + "pairs/word-centers.npz"), CFG)
    texture = Texture(cp)
    route = cp.arrays(PANEL + "binding/routing.npz")
    color = cp.arrays(PANEL + "binding/conditional-color.npz")
    dictionary = cp.arrays(PANEL + "gaussians/dictionary.npz")

    def fit(base, name, rows, feature):
        root = base + name + "/"
        tag = f"{run.split}/{name}-{len(rows)}"
        if cp.exists(root + "bias.npy"):
            run.discard(tag)
            return
        data = run.features(tag, rows, feature)
        restart = run.work.path / (tag + ".npz")
        w, b = svm(data, run.labels[rows], len(run.words), device=run.device, state=restart)
        cp.save(root + "weights.npy", w)
        cp.save(root + "bias.npy", b)
        restart.unlink()
        data.remove()

    rows = order.visual[:90000]
    fit(PANEL, "pairs", order.fisher[:90000], lambda blob: ordered_pairs(grid(blob)))
    fit(PANEL, "scatter", rows, texture.scatter)
    for base, count in ((PANEL, 90), (TRANSFER, 180)):
        ids = order.fisher[: count * 1000]
        fit(base, "binding", ids, lambda blob: gradients(blob, route, color, dictionary)[0])
        fit(base, "gaussians", ids, lambda blob: gradients(blob, route, color, dictionary)[1])


def train(run, order):
    wavelets(run, order)
    recursive_metric(run, order)
    specialist_svms(run, order)
