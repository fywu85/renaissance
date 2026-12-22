"""Refit the four later searches with native MERT on newstest2013."""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from evaluate import raw, released, segments, tokenize, token_bleu
from search import (
    HERE,
    SEARCH,
    configuration,
    decoding_flags,
    parse_weights,
    prepare_words,
    replace_weights,
    restore,
)

# maximum passes, native workers, stack size, cube pops
TUNING = {
    "forward": (4, 32, 1000, 1000),
    "reverse": (7, 18, 200, 400),
    "chart": (5, 20, 200, 400),
    "pieces": (7, 16, 200, 0),
}


def start(name, root, folder):
    # Tune with the bilingual German language models before the newswire substitution.
    models = root / "decoders"
    path = configuration(name, models, models / "parallel", folder)
    text = path.read_text()
    if name == "pieces":
        text = text.replace(" table-limit=60", "").split("[s]\n")[0]
    elif name == "chart":
        text = text.split("[threads]\n")[0]
    else:
        n = 20 if name == "forward" else 18
        text = (
            text.split("[cube-pruning-deterministic-search]\n")[0]
            + f"[s]\n200\n[threads]\n{n}\n[v]\n0\n"
        )
    path.write_text(text + "\n[weight]\n" + path.read_text().split("[weight]\n")[1])
    replace_weights(path, json.loads((HERE / "initial.json").read_bytes())[name])
    return path


def render(name, data, detok, cache):
    if name == "pieces":
        data = restore(data)
    if name == "reverse":
        data = b"".join(b" ".join(line.split()[::-1]) + b"\n" for line in data.splitlines())
    decoded = subprocess.check_output(["perl", detok, "-q", "-l", "de"], input=data)
    return tokenize(decoded, cache)


def transform(name, detok, cache, stream, output):
    while batch := list(islice(stream, 4096)):
        fields = [row.removesuffix(b"\n").split(b" ||| ", 2) for row in batch]
        if any(len(row) != 3 for row in fields):
            raise ValueError("Expected Moses hypotheses and feature values")
        words = b"".join(row[1] + b"\n" for row in fields)
        scored = segments(render(name, words, detok, cache))
        for (prefix, _, suffix), hyp in zip(fields, scored, strict=True):
            output.write(b" ||| ".join((prefix, hyp.encode(), suffix)) + b"\n")


def best(name, folder, detok, cache, reference):
    # Evaluate the first path printed by each completed pass. Keep the earliest exact tie.
    results = []
    for step in range(1, 1 + len(list(folder.glob("run*.scores.dat")))):
        tokens = render(name, (folder / f"run{step}.out").read_bytes(), detok, cache)
        score = token_bleu(tokens, reference)["score"]
        results.append((score, step))
    if not results:
        raise ValueError("MERT did not complete a pass")
    score, step = max(results, key=lambda pair: pair[0])
    print(name, "selected pass", step, "development BLEU", score, flush=True)
    return parse_weights(folder / f"run{step}.moses.ini")


def optimize(name, root, output, tools, cache, english, reference, threads=None, limit=None):
    rounds, workers, stack, pops = TUNING[name]
    folder = output / name
    folder.mkdir(parents=True)
    config = start(name, root, folder)
    data, detok = prepare_words(name, tools, root / "decoders", cache, english)
    src = folder / "source.en"
    src.write_bytes(data)
    flags = decoding_flags(config, threads or workers, stack, pops, name in ("forward", "reverse"))
    working = folder / "mert"
    process = shlex.join(
        [sys.executable, str(Path(__file__).resolve()), "filter", name, str(detok), str(cache)]
    )
    cmd = [
        "perl",
        tools / "moses/scripts/training/mert-moses.pl",
        src,
        reference,
        tools / SEARCH[name][0],
        config,
        "--mertdir",
        tools / "moses/bin",
        "--working-dir",
        working,
        "--no-filter-phrase-table",
        "--predictable-seeds",
        "--return-best-dev",
        "--use-config-weights-for-first-run",
        "--threads",
        str(threads or workers),
        "--maximum-iterations",
        str(limit or rounds),
        "--nbest",
        "100",
        "--decoder-flags",
        shlex.join(flags),
        "--transform-decoded-file",
        process,
    ]
    if name == "chart":
        cmd.extend(["--inputtype", "3"])
    env = dict(os.environ, LC_ALL="C", PERL_HASH_SEED="0", PERL_PERTURB_KEYS="0", PYTHONUTF8="1")
    subprocess.run(cmd, env=env, cwd=folder, check=True)
    fitted = best(name, working, detok, cache, reference.read_bytes())
    (output / (name + ".json")).write_text(json.dumps(fitted, indent=1, allow_nan=False) + "\n")


def main():
    if sys.argv[1:2] == ["filter"]:
        _, _, name, detok, cache = sys.argv
        transform(name, Path(detok), Path(cache), sys.stdin.buffer, sys.stdout.buffer)
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--family", choices=TUNING)
    p.add_argument(
        "--check-weights",
        action="store_true",
        help="Require the recorded final coefficients after each fit",
    )
    p.add_argument("--threads", type=int, help="Override original worker counts")
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--tools", type=Path, default=Path("work/tools"))
    a = p.parse_args()
    cache = a.cache.resolve()
    english = raw(cache, "validation", "en").read_bytes()
    ref = released(cache, "validation")
    for name in [a.family] if a.family else TUNING:
        optimize(
            name, a.root.resolve(), a.output.resolve(), a.tools.resolve(), cache, english, ref, a.threads
        )
        if a.check_weights:
            result = json.loads((a.output / (name + ".json")).read_bytes())
            if result != parse_weights(HERE / (name + ".ini")):
                raise ValueError(f"Different {name} MERT weights, retained in {a.output}")
            print("Verified", name, "weights")


if __name__ == "__main__":
    main()
