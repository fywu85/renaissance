"""Fit the 40 dual ridge maps, their shared class projections and the gallery readouts."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from gallery import Gallery, directions, local
from patches import BASE
from training.metric import tensor_state, vector
from training.sampling import projection_groups
from training.solvers import multiclass
from training.store import atomic, save, slices

WIDTH = 65536
PENALTY = 31744.0
PREFIX = BASE + "prototype-fusion/"
DIRECTIONS = PREFIX + "directions.npz"
SETTINGS = PREFIX + "model.json"


def map_name(i):
    group = "population" if i < 20 else "inventory"
    return BASE + f"{group}-transfer/factors/weights-{i:02d}.npy"


def linearize(rows, out, penalty=32000 / PENALTY, block=1024):
    """Consume rows. Write the transposed kernel ridge solution, then its intercept."""
    n, d = rows.shape
    if rows.dtype != np.float64 or out.shape != (d + 1, n):
        raise ValueError("Incorrect ridge layout")
    mean = rows.mean(0)
    rows -= mean
    scale = np.einsum("ij,ij->", rows, rows) / n
    if not scale > 0:
        raise ArithmeticError("Constant reference population")
    gram = np.empty((n, n), dtype=float, order="F")
    np.matmul(rows, rows.T, out=gram)
    gram.flat[:: n + 1] += penalty * scale
    factor = cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
    lengths = np.zeros(n)
    bias = np.zeros(n)
    for sl in slices(d, block):
        w = cho_solve(factor, rows[:, sl], check_finite=False)
        out[sl] = w.T
        bias -= w @ mean[sl]
        lengths += np.einsum("ij,ij->i", w, w)
    out[-1] = bias
    if not np.isfinite(bias).all() or not np.all(lengths > 0):
        raise ArithmeticError("Ill-conditioned reference map")
    return np.sqrt(lengths)


def prototype_basis(scatter, sums, counts, penalty_width=PENALTY):
    """Six successive ridge filters and their fixed between-class corrections.

    scatter holds uncentered second moments. A column-major input lets LAPACK
    overwrite it in place. The largest production matrix is 65,536 square.
    """
    n, d = counts.sum(), len(scatter)
    mu = sums.sum(0) / n
    proto = sums / counts[:, None] - mu
    for sl in slices(d, 1024):
        scatter[:, sl] -= mu[:, None] * (n * mu[sl])
    penalty = np.trace(scatter) / penalty_width
    if not penalty > 0:
        raise ArithmeticError("Zero centered scatter")
    scatter.flat[:: d + 1] += penalty
    factor = cho_factor(scatter, lower=True, overwrite_a=True, check_finite=False)
    basis = np.empty((13, *proto.shape), dtype=np.float64)
    basis[0] = proto
    residual = proto.copy()
    for j in range(1, 7):
        basis[j] = penalty * cho_solve(factor, residual.T, check_finite=False).T
        residual -= basis[j]
    root = np.sqrt(counts)[:, None]
    g = (root * basis[1]) @ (root * proto).T / penalty
    system = np.eye(len(root)) - 0.5 * (g + g.T)
    adjust = cho_factor(system, lower=True)
    for j in range(1, 7):
        basis[6 + j] = cho_solve(adjust, root * basis[j]) / root - basis[j]
    return mu, basis


def class_kernel(prototypes):
    """Constrained regression on the other normalized class means, minus their mean."""
    m = prototypes / np.linalg.norm(prototypes, axis=1, keepdims=True)
    c = len(m)
    system = np.ones((c + 1, c + 1))
    system[:-1, :-1] = m @ m.T + np.eye(c)
    system[-1, -1] = 0.0
    h = np.linalg.solve(system, np.eye(c + 1))[:-1, :-1]
    k = -h / np.diag(h)[:, None] - 1.0 / (c - 1)
    np.fill_diagonal(k, 0.0)
    if np.max(np.abs(k.sum(1))) > 1.0e-9:
        raise ArithmeticError("Invalid class kernel")
    return k


def build(run, groups, remaining):
    """Encode each development photo once for all forty maps and the common scatter."""
    if run.model.exists(DIRECTIONS):
        for i in range(40):
            run.discard(f"references/{i:02d}")
        return
    batches, counts = projection_groups(groups, remaining, run.labels)
    state = tensor_state(run.model)
    tables = []
    lengths = []
    for i, rows in enumerate(batches):
        name = map_name(i)
        data = run.features(
            f"references/{i:02d}", rows, lambda b: vector(b, state), np.float64, 256
        )
        tables.append(data)
        norm_file = run.work.path / "norms" / f"{i:02d}.npy"
        if not run.model.exists(name) or not norm_file.exists():
            print("Solving reference bank", i, len(rows), flush=True)
            x = data.get(np.arange(len(rows)))
            with atomic(run.model.path / name) as path:
                w = np.lib.format.open_memmap(
                    path, mode="w+", dtype=float, shape=(WIDTH + 1, len(x))
                )
                norms = linearize(x, w)
                w.flush()
                del x, w
            save(norm_file, norms)
        lengths.append(np.load(norm_file, allow_pickle=False))
    sums = np.zeros((len(run.words), WIDTH))
    scatter = np.zeros((WIDTH, WIDTH), dtype=float, order="F")
    for i, (rows, data) in enumerate(zip(batches, tables, strict=True)):
        print("Common scatter", i, flush=True)
        for sl in slices(len(rows), 4096):
            x = data.get(np.arange(sl.start, sl.stop))
            labels = run.labels[rows[sl]]
            # Sorted categories allow a grouped reduction without a one-hot array.
            start = np.r_[0, np.flatnonzero(np.diff(labels)) + 1]
            sums[labels[start]] += np.add.reduceat(x, start, axis=0)
            for cols in slices(WIDTH, 1024):
                scatter[:, cols] += x.T @ x[:, cols]
            del x
    mu, basis = prototype_basis(scatter, sums, counts.sum(0) + 640)
    del scatter
    run.model.save(SETTINGS, dict(classes=run.words.tolist(), counts=counts.tolist(), support={}))
    run.model.save(DIRECTIONS, dict(mean=mu, basis=basis, norms=np.concatenate(lengths)))
    for table in tables:
        table.remove()


def query_columns(run, rows, patch_logits, name):
    """Multiply each map once, then reduce its responses for each held photograph."""
    file = run.work.path / (name + "-gallery.npy")
    if file.exists():
        for i in range(40):
            (run.work.path / f"{name}-responses/{i:02d}.npy").unlink(missing_ok=True)
        run.discard(name + "-queries")
        return np.load(file, mmap_mode="r")
    bank = Gallery(run.model)
    state = tensor_state(run.model)
    n = len(rows)
    features = run.features(name + "-queries", rows, lambda blob: vector(blob, state), float)
    q = features.get(np.arange(n))
    chunks = []
    for i, width in enumerate(bank.block_sizes):
        dest = run.work.path / f"{name}-responses/{i:02d}.npy"
        if not dest.exists():
            w = run.model.array(map_name(i))
            with atomic(dest) as path:
                out = np.lib.format.open_memmap(path, "w+", float, (n, width))
                for sl in slices(n, 512):
                    out[sl] = q[sl] @ w[:-1] + w[-1]
                out.flush()
                del out, w
        chunks.append(dest)
    with atomic(file) as path:
        z = np.lib.format.open_memmap(path, "w+", float, (n, len(run.words), 140))
        for sl in slices(n, 128):
            # Copy each slice to avoid retaining 40 file mappings for the whole pass.
            responses = np.column_stack([np.load(d, mmap_mode="r")[sl].copy() for d in chunks])
            for j, v in enumerate(responses, sl.start):
                near = local(v, bank.norms, bank.groups, bank.labels, bank.sizes)
                far = directions(q[j], bank.mean, bank.basis, bank.lengths, bank.offsets)
                z[j] = np.column_stack((patch_logits[j], near, far))
            if not np.isfinite(z[sl]).all():
                raise ArithmeticError("Invalid gallery measurements")
        z.flush()
        del z
    for dest in chunks:
        dest.unlink()
    features.remove()
    return np.load(file, mmap_mode="r")


def fields(x):
    return dict(
        pooled=x[:, :, :1],
        complete=x[:, :, :33],
        adaptive=x[:, :, :-17],
        mean=x[:, :, [0, *range(123, 140)]],
        joint=x,
    )


def fit_support(run, roles, patch, transfer):
    """Calibrate the four alternative projections separately from the final transfer fit."""
    settings = run.model.json(SETTINGS)
    x = query_columns(run, roles["patch"], patch, "patch")
    weights = {}
    y = run.labels[roles["patch"]]
    for key, data in fields(x).items():
        weights[key] = multiclass(data, y).tolist()
    settings["support"] = weights
    run.model.save(SETTINGS, settings)
    cols = query_columns(run, roles["transfer"], transfer, "transfer")
    return np.stack(
        [data[:, :, 1:] @ weights[k][1:] for k, data in fields(cols).items() if k != "pooled"],
        axis=2,
    )
