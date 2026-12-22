"""Fit Fisher vectors + patch kernels from licensed ILSVRC2012 training images."""

import argparse
import fcntl
import gc
import hashlib
import json
import resource
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from appearance import sites
from calibration import Calibration
from images import DEVKIT, Images
from predict import Classifier
from score import metadata
from training import (
    dictionaries,
    fusion,
    global_heads,
    metric,
    parts,
    patch_heads,
    photo_heads,
    ranking,
    reference,
    sampling,
    texture_heads,
    transfer,
)
from training.store import Run, save, sha
from weights import Weights

# The set of relative paths, independent of the fitted values in them.
INVENTORY = "7941bb1fc8e6cfc5deea89a103140079d62d0a3e8131947a27995df8d5156f12"


def source_digest():
    root = Path(__file__).resolve().parent
    sources = [
        *root.glob("*.py"),
        *root.glob("training/*.py"),
        *root.glob("native/*.c"),
        root / "training/sampling.npz",
        root / "requirements.txt",
    ]
    h = hashlib.sha256()
    for path in sorted(sources):
        if path.name.startswith("test_"):
            continue
        h.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


@contextmanager
def progress(directory, resume, spec):
    """Refuse to mix a partial run with a different recipe or a second writer."""
    path = directory / "progress.json"
    if resume:
        if not path.is_file():
            raise ValueError("Missing training progress file")
    else:
        directory.mkdir(parents=True, exist_ok=False)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            state = json.loads(path.read_bytes())
            if state["settings"] != spec:
                raise ValueError("The recipe, runtime or data index has changed")
        else:
            state = {"settings": spec, "completed": {}}
            save(path, state)
        yield state


def inventory(keys):
    names = sorted(keys)
    if len(names) != 350 or hashlib.sha256("\n".join(names).encode()).hexdigest() != INVENTORY:
        raise ValueError("Expected the same 350 relative parameter paths as the release")


def freeze(run):
    """Read back a complete local model with the public predictor and a training JPEG."""
    model = run.model
    inventory(
        p.relative_to(model.path).as_posix()
        for p in model.path.rglob("*")
        if p.is_file() and p.name != "MANIFEST.json"
    )
    digest = model.freeze()
    cp = Weights(model.path, expected=digest)
    head = Calibration(cp)
    model = Classifier(cp, run.db, head)
    blob = run.db.training_row(run.parts["dev"][0])
    with torch.inference_mode():
        [(_, words)] = model.batch([("check", blob)])
    if len(set(words)) != 5 or not set(words) <= set(run.words):
        raise ArithmeticError("Invalid ranking from local parameters")
    save(run.root / "model.json", {"manifest_sha256": digest, "files": len(cp.files)})
    print("Local manifest SHA-256", digest, flush=True)


class Plan(NamedTuple):
    prefix: np.ndarray
    groups: np.ndarray
    remaining: np.ndarray
    held: dict
    orders: dict


def populations(run):
    """Verify the schedules without opening a validation image."""
    prefix, groups, remaining, held = sampling.training_roles(run.parts, run.labels)
    batches, counts = sampling.projection_groups(groups, remaining, run.labels)
    expected = np.bincount(run.labels[run.parts["dev"]])
    np.testing.assert_array_equal(
        np.bincount(np.concatenate(batches), minlength=len(run.labels)),
        np.bincount(run.parts["dev"], minlength=len(run.labels)),
    )
    np.testing.assert_array_equal(counts.sum(0) + 640, expected)
    upstream = np.concatenate([v for k, v in held.items() if k != "transfer"])
    if (
        not np.isin(np.r_[upstream, held["transfer"]], run.parts["holdout"]).all()
        or np.intersect1d(upstream, held["transfer"]).size
    ):
        raise ValueError("Bad calibration partition")
    orders = {}
    for split in ("dev", "full"):
        run.phase(split)
        color = sampling.color_order(run)
        np.testing.assert_array_equal(np.bincount(run.labels[color[:90000]]), np.full(1000, 90))
        orders[split] = sampling.specialists(run)
        np.testing.assert_array_equal(
            run.labels[orders[split]], np.tile(np.arange(1000), (300, 1))
        )
        if len(np.unique(orders[split])) != 300000 or not np.isin(orders[split], run.rows).all():
            raise ValueError("Bad specialist population")
        fit = [i for i, _ in dictionaries.jobs(run)]
        visitors = sampling.pair_visitors(run, orders[split], fit)
        if len(fit) != 5000 or len(np.unique(visitors)) != 5000:
            raise ValueError("Bad dictionary sample or pair calibration")
        if np.intersect1d(visitors, run.roles["gallery"]).size:
            raise ValueError("Pair calibration overlaps the gallery")
        print(
            split,
            len(run.rows),
            "images,",
            len(run.roles["gallery"]),
            "photo references,",
            orders[split].size,
            "specialist rows",
            flush=True,
        )
    print(len(batches), "projection groups,", sum(map(len, batches)), "references")
    print("Calibration groups", {k: len(v) for k, v in held.items()}, flush=True)
    run.phase("dev")
    for i in (0, len(prefix) // 2, len(prefix) - 1):
        blob = run.db.training_row(prefix[i])
        dense = dictionaries.dense(blob)
        fields, pairs, _ = sites(blob)
        if (
            [x.shape[1] for x in dense] != [128, 96, 2]
            or not len(pairs)
            or not all(np.isfinite(x).all() for x in dense)
            or not all(t.isfinite().all() for t in fields[:2])
        ):
            raise ValueError("Invalid training descriptors")
    print("Checked dense descriptors and patch pairs on three training photos", flush=True)
    return Plan(prefix, groups, remaining, held, orders)


def stages():
    """Call each operation with the selected phase and the fixed training plan."""

    def vocabulary(run, plan):
        order = plan.orders[run.split]
        dictionaries.fit_local(run, order)
        dictionaries.fit_scattering(run, order)

    visual = {
        "dictionary": lambda r, p: dictionaries.fit_global(r),
        "global": lambda r, p: global_heads.train(r),
        "photos": lambda r, p: photo_heads.train(r, p.orders[r.split], p.held),
        "vocabulary": vocabulary,
        "textures": lambda r, p: texture_heads.train(r, p.orders[r.split]),
        "parts": lambda r, p: parts.train(r, p.orders[r.split]),
        "thumbnails": lambda r, p: ranking.thumbnails(r),
    }
    dev = {
        **visual,
        "ranks": lambda r, p: ranking.train(r, p.held),
        "fusion": lambda r, p: fusion.train(r, p.held),
        "proposals": lambda r, p: transfer.proposal_measurements(r, p.held),
        "metric": lambda r, p: metric.learn(r, p.prefix, p.groups),
        "patches": lambda r, p: patch_heads.train(r),
    }
    full = {**visual, "patches": dev["patches"]}

    # Finish the large temporary Fisher caches before keeping the forty maps.
    # The gallery and the last readout use the original development state only.
    return {
        **{k: ("dev", v) for k, v in dev.items()},
        **{"refit-" + k: ("full", v) for k, v in full.items()},
        "references": ("dev", lambda r, p: reference.build(r, p.groups, p.remaining)),
        "gallery": ("dev", lambda r, p: transfer.patch_measurements(r, p.held)),
        "calibration": ("dev", lambda r, p: transfer.calibrate(r)),
        "freeze": ("full", lambda r, p: freeze(r)),
    }


def execute(run, plan, state, through):
    schedule = stages()
    completed = state["completed"]
    if set(completed) != set(list(schedule)[: len(completed)]):
        raise ValueError("Inconsistent stage sequence")
    for name, (split, func) in schedule.items():
        if name not in completed:
            run.phase(split)
            print("Starting", name, flush=True)
            t = time.monotonic()
            func(run, plan)
            gc.collect()
            if run.device == "cuda":
                torch.cuda.empty_cache()
            completed[name] = dict(
                seconds=time.monotonic() - t,
                process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            save(run.root / "progress.json", state)
            print("Finished", name, completed[name], flush=True)
        if name == through:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--output", type=Path, help="New directory, or the same directory with --resume"
    )
    group.add_argument(
        "--audit-only",
        action="store_true",
        help="Check training populations and JPEG features without fitting or writing files",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel image encoders")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device for supported tensor solvers",
    )
    parser.add_argument(
        "--through",
        default="freeze",
        choices=list(stages()),
    )
    a = parser.parse_args()
    if a.jobs < 1 or a.audit_only and a.resume:
        parser.error("Supply a positive job count and use --resume only with --output")
    if a.device == "cuda" and not torch.cuda.is_available():
        parser.error("No CUDA device available")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    words = sorted(metadata(a.archives / DEVKIT)[0])
    with closing(Images(a.archives, a.index, words)) as db:
        run = Run(db, a.output or Path("."), a.jobs, a.device)
        plan = populations(run)
        if a.audit_only:
            return
        spec = dict(
            index=sha(a.index),
            code=source_digest(),
            device=a.device,
            numpy=np.__version__,
            torch=str(torch.__version__),
        )
        with progress(a.output, a.resume, spec) as state:
            execute(run, plan, state, a.through)


if __name__ == "__main__":
    main()
