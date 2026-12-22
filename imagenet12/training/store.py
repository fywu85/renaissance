"""Resumable numerical stages. Only the model subdirectory is needed for inference."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from export import canonical
from population import class_ids, partitions, roles
from weights import Weights


@contextmanager
def atomic(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with atomic(path) as temp, temp.open("wb") as f:
        if path.suffix == ".json":
            f.write(canonical(value))
        elif path.suffix == ".npz":
            if any(np.asarray(a).dtype.hasobject for a in value.values()):
                raise TypeError("Refusing object-valued arrays")
            np.savez(f, **value)
        elif path.suffix == ".npy":
            np.save(f, value, allow_pickle=False)
        else:
            raise ValueError(path)


def slices(n, step):
    for first in range(0, n, step):
        yield slice(first, min(first + step, n))


def by_class(labels):
    return np.split(np.argsort(labels, kind="stable"), np.bincount(labels).cumsum()[:-1])


class Parameters:
    """Reader and writer for locally calculated values. Never imports checkpoint code."""

    portable = True

    def __init__(self, directory):
        self.path = Path(directory)

    def save(self, key, value):
        save(self.path / key, value)

    def exists(self, key):
        return (self.path / key).is_file()

    def array(self, key):
        return np.load(self.path / key, mmap_mode="r", allow_pickle=False)

    def arrays(self, key):
        with np.load(self.path / key, allow_pickle=False) as f:
            return dict(f)

    def json(self, key):
        return json.loads((self.path / key).read_bytes())

    def freeze(self):
        files = {}
        for path in sorted(self.path.rglob("*")):
            if not path.is_file() or path == self.path / "MANIFEST.json":
                continue
            if path.suffix not in (".json", ".npz", ".npy") or path.is_symlink():
                raise ValueError(f"Unexpected parameter file {path}")
            files[path.relative_to(self.path).as_posix()] = dict(
                bytes=path.stat().st_size, sha256=sha(path)
            )
        self.save("MANIFEST.json", {"files": files})
        digest = sha(self.path / "MANIFEST.json")
        Weights(self.path, expected=digest)
        return digest


class Run:
    """Training images only. Row numbers refer to the local index in images.py."""

    def __init__(self, db, directory, jobs=1, device="cpu"):
        self.db = db
        self.root = Path(directory)
        self.jobs = jobs
        self.device = device
        self.words = np.asarray(db.words)
        self.labels = class_ids(db.rows, np.arange(len(db.rows["train_ids"])))
        self.parts = partitions(db.rows)
        self.model = Parameters(self.root / "model")
        self.work = Parameters(self.root / "work")
        self.cache = self.root / "features"

    def phase(self, name):
        self.split = name
        self.rows = self.parts[name]
        self.y = self.labels[self.rows]
        self.groups = by_class(self.y)
        self.roles = roles(self.y)
        self.cp = self.model if name == "full" else Parameters(self.root / "development")
        self.cp.reference_indices = self.rows[self.roles["gallery"]]
        return self

    def first(self, count, skip=0):
        return self.rows[np.concatenate([g[skip : skip + count] for g in self.groups])]

    def apply(self, func, rows, step=256):
        """Bound prefetch and return results in input order despite parallel decoding."""
        with ThreadPoolExecutor(self.jobs) as pool:
            for block in slices(len(rows), step):
                yield from pool.map(lambda r: func(self.db.training_row(r)), rows[block])

    def discard(self, name):
        """Finish interrupted cleanup without re-encoding missing shards."""
        folder = self.cache / name
        if (folder / "layout.json").is_file():
            Shards(folder).remove()

    def features(self, name, rows, encode, dtype=np.float32, step=128):
        """Resume at a shard boundary. Shards can be read repeatedly without decoding."""
        folder = self.cache / name
        specs = dict(
            rows=hashlib.sha256(np.asarray(rows, "<i4").tobytes()).hexdigest(),
            dtype=np.dtype(dtype).str,
            step=step,
            size=len(rows),
        )
        path = folder / "layout.json"
        if path.exists() and json.loads(path.read_text()) != specs:
            raise ValueError(f"Different training rows for {name}")
        save(path, specs)
        with ThreadPoolExecutor(self.jobs) as pool:
            for ix in slices(len(rows), step):
                dest = folder / f"{ix.start:07d}.npy"
                if dest.is_file():
                    continue
                values = list(pool.map(lambda i: encode(self.db.training_row(i)), rows[ix]))
                x = np.asarray(values, dtype=dtype)
                if len(x) != ix.stop - ix.start or not np.isfinite(x).all():
                    raise ArithmeticError(f"Invalid {name} feature block")
                save(dest, x)
                if ix.start % (128 * step) == 0:
                    print(name, ix.stop, "/", len(rows), flush=True)
        return Shards(folder)


class Shards:
    def __init__(self, folder):
        self.folder = Path(folder)
        spec = json.loads((self.folder / "layout.json").read_text())
        self.n = spec["size"]
        self.step = spec["step"]
        self.blocks = list(slices(self.n, self.step))

    def read(self, block):
        path = self.folder / f"{block.start:07d}.npy"
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if len(array) != block.stop - block.start:
            raise ValueError("Truncated feature block")
        return array

    def get(self, positions):
        positions = np.asarray(positions)
        if not len(positions) or np.any((positions < 0) | (positions >= self.n)):
            raise IndexError("Invalid feature positions")
        order = np.argsort(positions, kind="stable")
        group = positions[order] // self.step
        output = None
        for loc in np.split(order, np.flatnonzero(np.diff(group)) + 1):
            rows = positions[loc]
            a = self.read(self.blocks[rows[0] // self.step])
            if output is None:
                output = np.empty((len(order), *a.shape[1:]), dtype=a.dtype)
            output[loc] = a[rows % self.step]
        return output

    def remove(self):
        """Remove only intermediate shards created here, after a stage is committed."""
        for sl in self.blocks:
            (self.folder / f"{sl.start:07d}.npy").unlink(missing_ok=True)
        (self.folder / "layout.json").unlink(missing_ok=True)
        self.folder.rmdir()
