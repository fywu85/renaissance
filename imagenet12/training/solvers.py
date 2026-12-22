"""Primal weights from block dual SVM updates, ridge and multiclass logistic fits."""

from collections import deque

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp

from sift import library
from training.store import save, slices


def svm(
    data,
    labels,
    classes,
    transform=lambda x: x,
    epochs=2,
    cost=1.0,
    device="cpu",
    state=None,
    snapshot=None,
    prefix=None,
    seed=2012,
    batch=128,
):
    """Hinge loss, regularized intercept. The current block owns all score updates."""
    if data.n != len(labels) or np.min(labels) < 0 or np.max(labels) >= classes:
        raise ValueError("Invalid SVM labels")
    dim = transform(data.read(data.blocks[0])).shape[1]
    start = 0
    if state is not None and state.exists():
        with np.load(state, allow_pickle=False) as a:
            w, b, alpha = (a[k] for k in ("w", "b", "alpha"))
            start = int(a["epochs"])
        if alpha.shape != (len(labels), classes) or w.shape != (dim, classes) or start > epochs:
            raise ValueError("Incompatible SVM state")
    else:
        w = np.zeros((dim, classes), np.float32)
        b = np.zeros(classes, np.float32)
        alpha = np.zeros((len(labels), classes), np.float32)
    w, b = (torch.as_tensor(t, device=device) for t in (w, b))
    y = np.asarray(labels, dtype=np.int32)
    lib = library()
    for epoch in range(start, epochs):
        rng = np.random.default_rng([seed, epoch])
        for position, k in enumerate(rng.permutation(len(data.blocks)), 1):
            sl = data.blocks[k]
            table = transform(data.read(sl))
            order = rng.permutation(len(table))
            for span in slices(len(order), batch):
                ix = order[span]
                ids = sl.start + ix
                x = torch.as_tensor(
                    np.ascontiguousarray(table[ix], dtype=np.float32), device=device
                )
                gram = (x @ x.T + 1).cpu().numpy()
                score = (x @ w + b).cpu().numpy()
                active = alpha[ids]
                change = np.empty_like(active)
                lib.dual_block(gram, score, y[ids], active, change, len(ix), classes, cost)
                alpha[ids] = active
                delta = torch.as_tensor(change, device=device)
                w.addmm_(x.T, delta)
                b.add_(delta.sum(0))
            if epoch == 0 and position == prefix and snapshot is not None:
                snapshot(0, w.cpu().numpy(), b.cpu().numpy())
        if not torch.isfinite(w).all() or not torch.isfinite(b).all():
            raise ArithmeticError("Nonfinite SVM weights")
        weights, bias = w.cpu().numpy(), b.cpu().numpy()
        if snapshot is not None:
            snapshot(epoch + 1, weights, bias)
        if state is not None:
            save(state, dict(w=weights, b=bias, alpha=alpha, epochs=epoch + 1))
        print("SVM epoch", epoch + 1, "of", epochs, "with", len(y), "photos", flush=True)
    return w.cpu().numpy(), b.cpu().numpy()


def ridge(x, y, classes, penalty, block=512, normalize=False):
    """Centered least squares on one-hot targets, with an unpenalized intercept."""
    if not (len(x) == len(y) and 0 < penalty and np.min(y) >= 0 and np.max(y) < classes):
        raise ValueError("Invalid ridge problem")
    n, d = x.shape
    gram = np.zeros((d, d))
    rhs = np.zeros((classes, d))
    for sl in slices(n, block):
        a = np.asarray(x[sl], dtype=np.float64)
        gram += a.T @ a
        np.add.at(rhs, y[sl], a)
    mean = rhs.sum(0) / n
    gram -= n * np.outer(mean, mean)
    counts = np.bincount(y, minlength=classes)
    rhs -= counts[:, None] * mean
    gram.flat[:: d + 1] += penalty * (np.trace(gram) / d if normalize else 1.0)
    coef = cho_solve(cho_factor(gram, overwrite_a=True), rhs.T)
    return coef, counts / n - mean @ coef


def multiclass(x, y, offset=None, valid=None, penalty=1.0, iterations=250, standardize=True):
    """One coefficient per evidence field. A row competes only with eligible classes."""
    if len(y) != len(x) or np.min(y) < 0 or np.max(y) >= x.shape[1]:
        raise ValueError("Invalid targets")
    if valid is not None and not valid[np.arange(len(y)), y].all():
        raise ValueError("Target excluded")
    scale = np.ones(x.shape[-1])
    if standardize:
        scale2 = np.zeros(x.shape[-1])
        for sl in slices(len(x), 128):
            block = np.asarray(x[sl], float)
            scale2 += block.var(axis=1).sum(0)
        scale = np.sqrt(scale2 / len(x))
        scale[scale < 1e-10] = 1.0

    def objective(b):
        f = 0.5 * penalty * (b @ b)
        grad = penalty * b
        for sl in slices(len(x), 128):
            a = np.asarray(x[sl], float)
            pred = a @ (b / scale)
            if offset is not None:
                pred += offset[sl]
            if valid is not None:
                pred[~valid[sl]] = -np.inf
            logp = pred - logsumexp(pred, axis=1, keepdims=True)
            hit = np.arange(len(a)), y[sl]
            f -= logp[hit].sum()
            err = np.exp(logp)
            err[hit] -= 1.0
            grad += np.einsum("nc,ncd->d", err, a) / scale
        return f, grad

    result = minimize(
        objective,
        np.zeros(x.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=iterations, ftol=1e-12, gtol=1.0e-6),
    )
    if not np.isfinite(result.fun) or not (result.success or result.status == 1):
        raise ArithmeticError(result.message)
    print("Multinomial fit", result.nit, "steps, gradient", np.max(abs(result.jac)), flush=True)
    return result.x / scale


def platt(scores, y):
    """Damped Newton fits with Platt's smoothed binary targets, one per class."""
    n, classes = scores.shape
    slopes, offsets = np.zeros(classes), np.empty(classes)
    for j in range(classes):
        s = np.asarray(scores[:, j], dtype=np.float64)
        positive = int(np.count_nonzero(y == j))
        if not 0 < positive < n or not np.isfinite(s).all():
            raise ValueError("Expected both labels and finite margins")
        t = np.where(y == j, (positive + 1) / (positive + 2), 1 / (n - positive + 2))
        offsets[j] = logit(t.mean())
        if s.max() == s.min():
            continue
        center, scale = s.mean(), s.std()
        z = (s - center) / scale
        beta = np.array([0.0, offsets[j]])

        def loss(v):
            linear = np.where(v >= 0, (1 - t) * v, -t * v)
            return float((np.logaddexp(0, -np.abs(v)) + linear).sum())

        for _ in range(100):
            logits = beta[0] * z + beta[1]
            p = expit(logits)
            error, curvature = p - t, p * expit(-logits)
            a = z * curvature
            h = np.array([[a @ z, a.sum()], [a.sum(), curvature.sum()]])
            g = np.array([error @ z, error.sum()])
            step = np.linalg.solve(h, g)
            if abs(g).max() / n <= 1e-8 and abs(step).max() <= 1e-7:
                break
            start = loss(logits)
            for attempt in range(40):
                rate = 2.0 ** (-attempt)
                trial = beta - rate * step
                if loss(trial[0] * z + trial[1]) <= start - 1e-4 * rate * (
                    g @ step
                ) + 4 * np.spacing(start):
                    beta = trial
                    break
            else:
                raise ArithmeticError(f"Sigmoid line search failed for class {j}")
        else:
            raise ArithmeticError(f"Unconverged sigmoid for class {j}")
        slopes[j] = beta[0] / scale
        offsets[j] = beta[1] - slopes[j] * center
    return slopes, offsets


def logistic(
    data,
    y,
    classes,
    device="cpu",
    penalty=10.0,
    max_steps=200,
    tolerance=0.005,
    memory=6,
    center=True,
    normalize=True,
    intercept=False,
    state=None,
):
    """Streaming L-BFGS. Strong convexity gives the gap bound ||gradient||² / 2."""
    d = data.read(data.blocks[0]).shape[1]
    mean = np.zeros(d)
    if center:
        for sl in data.blocks:
            mean += np.asarray(data.read(sl), float).sum(0)
        mean /= len(y)

    def batches():
        for sl in data.blocks:
            x = np.array(data.read(sl), dtype=np.float64) - mean
            if normalize:
                x /= np.linalg.norm(x, axis=1, keepdims=True).clip(min=1.0e-12)
            if intercept:
                x = np.column_stack((x, np.ones(len(x))))
            yield (
                torch.as_tensor(x, dtype=torch.float32, device=device),
                torch.as_tensor(y[sl], dtype=torch.long, device=device),
            )

    def fg(w):
        grad = w.clone()
        objective = 0.5 * float(w.double().square().sum())
        for x, labels in batches():
            score = (x @ w).double()
            ix = torch.arange(len(score), device=device), labels
            logp = score.log_softmax(1)
            objective -= penalty * float(logp[ix].sum())
            prob = logp.exp()
            prob[ix] -= 1
            grad.addmm_(x.T, prob.float(), alpha=penalty)
        return objective, grad

    def dot(a, b):
        return float((a * b).sum(dtype=torch.float64))

    shape = (d + int(intercept), classes)
    if state is not None and state.exists():
        with np.load(state) as f:
            w = torch.as_tensor(f["weights"], device=device)
            start = int(f["step"])
    else:
        w = torch.zeros(shape, dtype=torch.float32, device=device)
        start = 0
    history = deque(maxlen=memory)
    f, g = fg(w)
    for step in range(start, max_steps + 1):
        bound = 0.5 * dot(g, g) / f
        print("Logistic", step, "objective", f, "relative gap bound", bound, flush=True)
        if not np.isfinite(bound):
            raise ArithmeticError("Nonfinite logistic gradient")
        if bound <= tolerance:
            break
        if step == max_steps:
            raise ArithmeticError("Logistic gap tolerance was not reached")
        direction = g.clone()
        coefficients = []
        for s, t, curvature in reversed(history):
            a = dot(s, direction) / curvature
            coefficients.append(a)
            direction.add_(t, alpha=-a)
        if history:
            _, t, c = history[-1]
            direction.mul_(c / dot(t, t))
        for (s, t, c), a in zip(history, reversed(coefficients)):
            direction.add_(s, alpha=a - dot(t, direction) / c)
        descent = dot(g, direction)
        if descent <= 0:
            raise ArithmeticError("Invalid search direction")
        for backtrack in range(35):
            rate = 2.0 ** (-backtrack)
            candidate = w - rate * direction
            value, grad = fg(candidate)
            if value <= f - 1e-4 * rate * descent:
                break
        else:
            raise ArithmeticError("Logistic line search stalled")
        s, t = candidate - w, grad - g
        if dot(s, t) > 1.0e-12:
            history.append((s, t, dot(s, t)))
        w, f, g = candidate, value, grad
        if state is not None:
            save(state, dict(weights=w.cpu().numpy(), step=step + 1))
    weights = w.cpu().numpy()
    return dict(
        center=mean, weights=weights[:d], bias=weights[-1] if intercept else np.zeros(classes)
    )
