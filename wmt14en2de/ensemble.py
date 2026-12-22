"""Learn and apply the recorded length trades and incumbent decisions."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from balance import allocate
from cautious import export, raw_score
from evaluate import guard, segments
from release import checksum, replay
from bundles import verify
from paired import estimate

STAGES = ("placement", "exchanges", "paths", "survival", "restoration")
CONFIG = dict(
    max_iter=128,
    learning_rate=0.09,
    max_leaf_nodes=24,
    max_depth=5,
    min_samples_leaf=120,
    max_bins=128,
    l2_regularization=4.0,
    early_stopping=False,
    random_state=2012,
)


def source(stage):
    return "exchanges" if stage == "placement" else stage


def efficient(owner, delta, valid, english, german):
    """Keep the Pareto frontier per sentence and signed change. First exact tie wins."""
    keep = np.flatnonzero(valid & (delta != 0))
    result = np.zeros(len(valid), bool)
    if not len(keep):
        return result
    group = 11 * owner[keep] + 5 + delta[keep]
    order = np.lexsort((keep, -english[keep], -german[keep], group))
    rank = np.unique(english[keep], return_inverse=True)[1].reshape(-1)
    key = group[order] * (len(keep) + 1) + rank[order]
    result[keep[order]] = key > np.r_[-1, np.maximum.accumulate(key[:-1])]
    return result


def read(folder, stage, train):
    with np.load(folder / (source(stage) + ".npz"), allow_pickle=False) as f:
        if train != ("labels" in f) or train != ("base" in f):
            raise ValueError("Only earlier news may carry labels")
        d = {k: f[k] for k in f.files}
    x, offset = d["x"], d["offset"]
    d["owner"] = np.repeat(np.arange(len(offset) - 1), np.diff(offset))
    columns = list(d["columns"])
    if (
        x.shape != (offset[-1], len(columns))
        or offset[0]
        or len(d["valid"]) != len(x)
        or not np.isfinite(x).all()
        or len(columns) != len(set(columns))
    ):
        raise ValueError("Inconsistent ensemble batch")

    def col(k):
        return x[:, columns.index(k)]

    if stage == "survival":
        d.update(delta=np.zeros(len(x), np.int64), endorsed=col("donor_new_positive") > 0)
    else:
        delta = col("change")
        d["delta"] = delta.astype(np.int64)
        if np.any(abs(delta) > 5) or not np.array_equal(delta, d["delta"]):
            raise ValueError("Expected integral word-count changes up to five")
        if stage in ("exchanges", "paths"):
            d["english"] = col("mutual_src_gain") + col("mutual_src_loss")
            if stage == "paths":
                d["german"] = col("news_corrected")
    return d


def fit_target(d, stage, key):
    use, delta, owner = d["valid"].copy(), d["delta"], d["owner"]
    total = d["base"].sum(axis=0)
    y = d["labels"] @ (total[0] / total)
    if stage in ("placement", "restoration"):
        denom = np.maximum(d["sizes"][:, None] - np.arange(4), 0).sum(axis=0)
        charge = total[0] / denom[0] + total[0] * np.sum(1.0 / denom[1:])
        y -= charge * delta
    if stage in ("placement", "survival"):
        use &= abs(y) > 1.0e-9
    if stage in ("exchanges", "paths"):
        use &= delta != 0
    if stage == "paths":
        y /= np.maximum(abs(delta), 1)
        if key == "frontier":
            use &= efficient(owner, delta, use, d["english"], d["german"])
    return y[use], use


def fit_stage(root, stage, dest):
    folder = root / "ensemble/fit"
    d = read(folder, stage, True)
    if stage == "placement":
        d["sizes"] = np.load(folder / "sizes.npy", allow_pickle=False)
    views = json.loads(Path(__file__).with_name("views.json").read_bytes())[stage]
    models = {}
    for key, fields in views.items():
        y, use = fit_target(d, stage, key)
        x = np.ascontiguousarray(d["x"][np.ix_(use, fields)])
        print("Training", stage, key, x.shape, flush=True)
        with threadpool_limits(limits=1):
            if stage in ("exchanges", "paths"):
                model, _ = estimate(CONFIG, x, y, np.sign(d["delta"][use]), d["owner"][use])
            elif stage == "restoration":
                model = HistGradientBoostingRegressor(**CONFIG).fit(x, y)
            else:
                weight = np.abs(y)
                if stage == "survival":
                    size = np.bincount(d["owner"][d["valid"]])
                    weight /= size[d["owner"][use]]
                model = HistGradientBoostingClassifier(**CONFIG).fit(
                    x, y > 0, sample_weight=weight / weight.mean()
                )
            fitted = export(model)
            fitted["columns"] = fields
            probe = x[::113]
            np.testing.assert_allclose(
                raw_score(fitted, probe), model._raw_predict(probe).ravel(), atol=1.0e-9, rtol=1.0e-11
            )
            models[key] = fitted
        del x
    dest.mkdir(exist_ok=True, parents=True)
    (dest / (stage + ".json")).write_text(
        json.dumps(models, separators=(",", ":"), allow_nan=False) + "\n"
    )


def decide(d, stage, models, active):
    owner, delta = d["owner"], d["delta"]
    keep = d["valid"] & active[owner]
    if stage == "survival":
        keep &= d["endorsed"]
    elif stage == "exchanges":
        keep &= (delta != 0) & (d["english"] >= 0)
    elif stage == "paths":
        keep &= efficient(owner, delta, keep, d["english"], d["german"]) & (abs(delta) > 1)
    bids = np.zeros(len(keep))
    # All views have to favor an edit under the same length constraint.
    bids[keep] = np.minimum.reduce(
        [
            raw_score(tree, np.ascontiguousarray(d["x"][np.ix_(keep, tree["columns"])]))
            for tree in models.values()
        ]
    )
    if stage == "placement":
        keep &= bids > 0
    if stage == "paths":
        bids *= abs(delta)
    return allocate(d["offset"], delta, keep, bids)


def generate(root, split, output, weights, final_eval=False):
    guard(split, final_eval)
    folder = root / "ensemble" / split
    output.mkdir(exist_ok=True, parents=True)
    for stage in STAGES:
        d = read(folder, stage, False)
        prior = {"exchanges": "placement", "paths": "exchanges", "restoration": "survival"}.get(stage)
        previous = segments((output / (prior + ".de")).read_bytes()) if prior else None
        menu = folder / (source(stage) + ".gz")
        with gzip.open(menu, "rt", encoding="utf-8") as rows:
            first = [json.loads(row)[0][0] for row in rows]
        if len(first) + 1 != len(d["offset"]):
            raise ValueError("Sentence and option counts differ")
        active = np.ones(len(first), bool)
        if previous is not None:
            active = np.array([a == b for a, b in zip(first, previous, strict=True)])
            if stage == "restoration" and not active.all():
                raise ValueError("Gap choices require the same upstream replacement decisions")
        models = json.loads((weights / (stage + ".json")).read_bytes())
        chosen = decide(d, stage, models, active)
        with (
            gzip.open(menu, "rt", encoding="utf-8") as rows,
            (output / (stage + ".de")).open("wb") as dst,
        ):
            for i, (row, idx) in enumerate(zip(rows, chosen, strict=True)):
                alternatives = json.loads(row)
                a, b = d["offset"][i : i + 2]
                if len(alternatives) != b - a + 1 or (idx >= 0 and not a <= idx < b):
                    raise ValueError("Misaligned alternatives")
                if idx < 0:
                    text = previous[i] if previous is not None else first[i]
                else:
                    text = alternatives[1 + idx - a][0]
                dst.write((text + "\n").encode())
        print(stage, int(np.sum(chosen >= 0)), "changes", flush=True)
        del d
    return output / "paths.de", output / "restoration.de"


def finish(root, split, output, cache, workers, model, final_eval):
    """Attach the recalculated incumbent to the matching selector features."""
    guard(split, final_eval)
    folder = output / "replay"
    batch = folder / "selector" / split
    batch.mkdir(parents=True)
    for name in ("options.gz", "features.npz"):
        (batch / name).symlink_to((root / "selector" / split / name).resolve(strict=True))
    (batch / "prior.de").symlink_to((output / "restoration.de").resolve(strict=True))
    if model is None:
        (folder / "selector.json").symlink_to((root / "selector.json").resolve(strict=True))
    replay(folder, split, output / "cautious.de", cache, workers, model, True, final_eval)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=["fit", "validation", "test"])
    p.add_argument("output", type=Path)
    p.add_argument("--stage", choices=STAGES, help="Fit one stage")
    p.add_argument("--models", type=Path)
    p.add_argument("--final-eval", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--finish", action="store_true", help="Also run Cautious using the new incumbent")
    p.add_argument("--selector", type=Path, help="An optional refitted Cautious model")
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--workers", type=int, choices=range(1, 6), default=1)
    a = p.parse_args()
    guard(a.split, a.final_eval)
    verify(a.root, "ensemble", a.split, a.final_eval)
    if a.check_only:
        raise SystemExit()
    if a.split == "fit":
        if a.finish or a.selector:
            p.error("--finish and --selector are inference options")
        if a.models:
            p.error("Do not supply trained weights at fit time")
        for k in [a.stage] if a.stage else STAGES:
            fit_stage(a.root, k, a.output)
    else:
        if a.stage:
            p.error("--stage is for training")
        draft, prior = generate(a.root, a.split, a.output, a.models or a.root / "ensemble", a.final_eval)
        benchmark = json.loads(Path(__file__).with_name("reference.json").read_bytes())["inputs"][
            a.split
        ]
        for kind, path in (("draft.de", draft), ("prior.de", prior)):
            if checksum(path) != benchmark[kind]:
                raise ValueError(f"Different {kind} from ensemble")
            print(f"Verified {kind} SHA-256 {benchmark[kind]}")
        if a.finish:
            finish(a.root, a.split, a.output, a.cache, a.workers, a.selector, a.final_eval)
