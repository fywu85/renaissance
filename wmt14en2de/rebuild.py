"""Reconstruct selector batches from five rankings, earlier decisions and model resources."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from compare_search import compare
from evaluate import evaluate, guard, raw, SPLITS
from measure import check_native
from release import EXPECTED, check_data, checksum, verify as verify_files
from verify import verify

HERE = Path(__file__).resolve().parent


def call(script, *args):
    print("Running", script, flush=True)
    subprocess.run([sys.executable, HERE / script, *map(str, args)], check=True)


def prepare(a):
    root, work, split = a.root, a.work, a.split
    archive = root / "search" / split
    ranks = a.rankings or archive
    if split != "input":
        check_data(root, split, a.final_eval, search=True)
        if a.rankings:
            compare(archive, ranks)
        verify("printed", ranks / "printed.jsonl.gz", split, a.final_eval)
    inference = work / "decisions" / split
    if split == "fit":
        en = work / "earlier/input.en"
        extra = ["--draft", archive / "draft.de", "--answers", work / "earlier/answers.de"]
    elif split == "input":
        en = a.source
        extra = []
        for key, filename in (("--draft", a.draft), ("--prior", a.prior)):
            if filename:
                extra.extend([key, filename])
    else:
        en = raw(a.cache, split, "en")
        call("ensemble.py", root, split, inference, "--models", a.weights / "ensemble", *a.flags)
        extra = ["--draft", inference / "paths.de", "--prior", inference / "restoration.de"]
    call(
        "ranks.py",
        split,
        en,
        a.inputs,
        "--printed",
        ranks / "printed.jsonl.gz",
        "--cache",
        a.cache,
        "--jobs",
        a.jobs,
        *extra,
        *a.flags,
    )


def measure(a):
    common = ["--native", a.native, "--cache", a.cache, "--jobs", a.jobs, *a.flags]
    call("propose.py", a.split, a.inputs, a.models, a.batch, "--historical-compounds", *common)
    call("measure.py", a.split, a.models, a.batch, *common)


def finish(a):
    model = a.weights / "selector.json"
    if a.split == "fit":
        a.weights.mkdir(parents=True, exist_ok=True)
        call("run.py", "--workers", a.workers, "fit", a.batch, model)
        return
    if a.published:
        verify_files(a.root, ["selector.json"])
    out = a.work / (a.split + ".de")
    call(
        "run.py",
        "--workers",
        a.workers,
        "translate",
        a.batch,
        model,
        out,
        "--split",
        a.split,
        "--cache",
        a.cache,
        *a.flags,
    )
    if a.split in EXPECTED:
        if checksum(out) != EXPECTED[a.split]:
            raise ValueError("Final translation differs from the recorded output")
        print(json.dumps(evaluate(out.read_bytes(), a.cache, a.split, a.final_eval), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Checkpoint root")
    p.add_argument("split", choices=["fit", "validation", "test", "input"])
    p.add_argument(
        "work", type=Path, help="Reconstruction workspace with models/ and earlier/ for fitting"
    )
    p.add_argument(
        "--rankings", type=Path, help="Directory from search.py. Defaults to the released rankings"
    )
    p.add_argument("--models", type=Path, help="Location of the native feature models")
    p.add_argument(
        "--published", action="store_true", help="Use the published forests instead of fitting first"
    )
    p.add_argument("--source", type=Path, help="New English text for the input split")
    p.add_argument("--draft", type=Path, help="Initial translation for new text")
    p.add_argument("--prior", type=Path, help="Optional later incumbent for new text")
    p.add_argument(
        "--stage", choices=["ensemble", "inputs", "measure", "finish"], help="Run one stage in isolation"
    )
    p.add_argument("--jobs", type=int, default=4, help="Feature preparation threads")
    p.add_argument(
        "--workers", type=int, choices=range(1, 6), default=1, help="Concurrent selector fits"
    )
    p.add_argument("--native", type=Path, default=Path("work/native"))
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--final-eval", action="store_true")
    a = p.parse_args()
    guard(a.split, a.final_eval)
    if a.split == "input":
        if not a.source or not a.rankings:
            p.error("Provide --source and --rankings for the input split")
        if checksum(a.source) in {v[3] for v in SPLITS.values()}:
            p.error("Use the appropriate benchmark split for evaluation")
    elif a.source or a.draft or a.prior:
        p.error("Custom sentence files are for input only")
    if a.jobs < 1:
        p.error("Choose a positive worker count")
    if a.split == "fit" and a.published:
        p.error("The fit split always trains new weights")
    if a.stage == "ensemble" and a.split != "fit":
        p.error("The ensemble training stage is only for fit")
    if a.stage in (None, "measure"):
        check_native(a.native)
    a.work.mkdir(parents=True, exist_ok=True)
    a.weights = a.root if a.published else a.work / "trained"
    a.inputs = a.work / "inputs" / a.split
    a.batch = a.work / "batch" / a.split
    a.flags = ["--final-eval"] if a.final_eval else []
    if not a.models:
        a.models = a.work / "models"
    if a.split == "fit" and a.stage in (None, "ensemble"):
        call("ensemble.py", a.root, "fit", a.weights / "ensemble")
    if a.stage in (None, "inputs"):
        prepare(a)
    if a.stage in (None, "inputs", "measure") and a.split != "input":
        verify("inputs", a.inputs, a.split, a.final_eval)
    if a.stage in (None, "measure"):
        measure(a)
    if a.stage in (None, "measure", "finish") and a.split != "input":
        verify("batch", a.batch, a.split, a.final_eval)
    if a.stage in (None, "finish"):
        finish(a)


if __name__ == "__main__":
    main()
