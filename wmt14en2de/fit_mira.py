"""Fit both batch-MIRA models and extract the selected decoder weight sets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

from decoder import factored
from decoder.parallel_mira import make_launcher

NAMES = (
    "WordPenalty0",
    "PhrasePenalty0",
    "TranslationModel0",
    "LexicalReordering0",
    "Distortion0",
    "LM0",
    "OpSequenceModel0",
    "ClassLM",
    "ClassOSM",
    "POSLM",
    "InflectionLM",
    "GrammaticalOSM",
)
TRANSFER = ("ClassLM", "ClassOSM")


def initial(models, omit):
    base = (factored.HERE / "factored.ini").read_text().split("[s]\n")[0]
    header = base.replace("@M@", str(models))
    if omit:
        header = "".join(
            line
            for line in header.splitlines(True)
            if not any("name=" + k + " " in line for k in TRANSFER)
        )
    initial = json.loads((factored.HERE / "factored.json").read_bytes())["1"]["fit"]
    return (
        header
        + "[weight]\nUnknownWordPenalty0= 1\n"
        + "".join(
            key + "= " + " ".join(format(n, "g") for n in initial[key]) + "\n"
            for key in NAMES
            if not (omit and key in TRANSFER)
        )
    )


def prepare(period, models, earlier, output):
    output.mkdir(exist_ok=True, parents=True)
    model = models / "factored"
    raw = (earlier / "tune.en").read_bytes()
    (output / "tuning.en").write_bytes(factored.source(period, model, raw))
    tgt = (earlier / "tune.de").read_bytes()
    tok = factored.run(
        ["perl", period / "scripts/tokenizer/tokenizer.perl", "-a", "-q", "-l", "de"], tgt
    )
    ref = factored.run(
        ["perl", period / "scripts/recaser/truecase.perl", "--model", model / "truecase.de"], tok
    )
    if len(raw.splitlines()) != len(ref.splitlines()):
        raise ValueError("Unpaired tuning data")
    (output / "tuning.de").write_bytes(ref)


def optimize(period, models, output, variant, workers, max_rounds):
    session = output / variant
    session.mkdir()
    ini = session / "initial.ini"
    ini.write_text(initial(models, variant == "reduced"))
    launcher = make_launcher(session, period / "bin/moses-2014", workers)
    flags = "-minlexr-memory true -search-algorithm 1 -s 1000 -cube-pruning-pop-limit 1000"
    # kbmira's native default is 60 inner passes. The outer driver saves each pass.
    cmd = [
        "perl",
        period / "scripts/training/mert-moses.pl",
        output / "tuning.en",
        output / "tuning.de",
        launcher,
        ini,
        "--rootdir",
        period / "scripts",
        "--mertdir",
        period / "bin",
        "--working-dir",
        session / "run",
        "--batch-mira",
        "--no-filter-phrase-table",
        "--return-best-dev",
        "--use-config-weights-for-first-run",
        "--threads",
        str(workers),
        "--nbest",
        "100",
        "--decoder-flags",
        flags,
        "--batch-mira-args",
        "--cparam 0.01 --random-seed 2014",
        "--maximum-iterations",
        str(max_rounds),
    ]
    subprocess.run(cmd, cwd=session, check=True)


def read(folder, step, rounded):
    stem = folder / f"run{step}"
    groups = defaultdict(list)
    for row in stem.with_suffix(".dense").read_text().splitlines():
        label, val = row.split()
        value = float(val)
        groups[label.removesuffix("=")].append(float(format(value, ".6f")) if rounded else value)
    for row in stem.with_suffix(".sparse-weights").read_text().splitlines():
        label, val = row.split()
        groups[label] = [float(val)]
    # The driver drops individual zero-weight sparse coordinates after the first pass.
    for row in (folder / "run1.sparse-weights").read_text().splitlines():
        groups.setdefault(row.split()[0], [0.0])
    return dict(groups)


def extract(full, reduced):
    weights = {}
    for step in factored.STEPS:
        weights[step] = dict(fit=read(full, step, True), production=read(full, step, False))
    selected = read(reduced, "3", False)
    if set(selected).intersection(TRANSFER):
        raise ValueError("Expected an independent run without the two class scores")
    selected.update({k: weights["5"]["production"][k] for k in TRANSFER})
    weights["transfer"] = selected
    return weights


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("earlier", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--period", type=Path, default=Path("work/tools/period"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--check-weights",
        action="store_true",
        help="At extraction check weights against the published settings",
    )
    p.add_argument("--stage", choices=["prepare", "full", "reduced", "extract"])
    p.add_argument("--rounds", type=int, default=8, help="Include the donor searches through pass seven")
    a = p.parse_args()
    period = a.period.resolve()
    output = a.output.resolve()
    models = a.root.resolve() / "decoders"
    for stage in [a.stage] if a.stage else ("prepare", "full", "reduced", "extract"):
        if stage == "prepare":
            prepare(period, models, a.earlier, output)
        elif stage == "extract":
            result = extract(output / "full/run", output / "reduced/run")
            (output / "weights.json").write_text(json.dumps(result, indent=1) + "\n")
            if a.check_weights:
                if result != json.loads((factored.HERE / "factored.json").read_bytes()):
                    raise ValueError(f"MIRA weights differ, retained in {output}")
                print("Verified all MIRA weights")
        else:
            optimize(period, models, output, stage, a.workers, a.rounds)
