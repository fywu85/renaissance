"""Reconstruct the Edinburgh-style search and pool its 70-feature path scores."""

import gzip
import html
from itertools import groupby
import os
from pathlib import Path
import re
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
STEPS = ("5", "1", "2", "3", "4", "7")
DENSE = (
    "LexicalReordering0",
    "Distortion0",
    "LM0",
    "OpSequenceModel0",
    "ClassLM",
    "ClassOSM",
    "POSLM",
    "InflectionLM",
    "GrammaticalOSM",
    "WordPenalty0",
    "PhrasePenalty0",
    "TranslationModel0",
)


def run(command, raw):
    return subprocess.run(command, input=raw, stdout=subprocess.PIPE, check=True).stdout


def tags(period, prepared):
    """Reproduce the March 2014 make-factor-en-pos.mxpost.perl stream."""
    mx = period / "mxpost"
    tokenizer = period / "scripts/tokenizer"
    words = run(["perl", tokenizer / "deescape-special-chars.perl"], prepared)
    words = re.sub(rb"[^\x20-\x7f\n]", b"?", words)
    java = mx / "java8/bin/java"
    tagged = run(
        [
            os.getenv("MXPOST_JAVA", str(java)),
            "-Xmx160m",
            "-cp",
            mx / "mxpost.jar",
            "tagger.TestTagger",
            mx / "tagger.project",
        ],
        words,
    )
    rows = []
    for line in tagged.splitlines():
        pos = []
        for pair in line.split():
            pair = re.sub(rb"/([^/]+)$", rb"_\1", pair)
            if pair == b"//":
                pair = b"//_:"
            if b"_" not in pair or not pair.split(b"_")[-1]:
                raise ValueError("Malformed MXPOST result")
            pos.append(pair.rsplit(b"_", 1)[1])
        rows.append(b" ".join(pos))
    escaped = run(["perl", tokenizer / "escape-special-chars.perl"], b"\n".join(rows) + b"\n")
    return [
        [html.unescape(t).lower().encode() for t in row.split()] for row in escaped.decode().splitlines()
    ]


def source(period, model, raw):
    scripts = period / "scripts"
    tok = run(["perl", scripts / "tokenizer/tokenizer.perl", "-a", "-q", "-l", "en"], raw)
    prepared = run(["perl", scripts / "recaser/truecase.perl", "--model", model / "truecase.en"], tok)
    labels = tags(period, prepared)
    mapping = {}
    with (model / "en.vcb.classes").open("rb") as rows:
        for row in rows:
            word, label = row.split()
            mapping[word] = label
    out = []
    for text, pos in zip(prepared.splitlines(), labels, strict=True):
        row = []
        for word, tag in zip(text.split(), pos, strict=True):
            if b"|" in tag or not tag:
                raise ValueError("Invalid POS factor")
            row.append(b"|".join([word, mapping.get(word, b"<unk>"), tag]))
        out.append(b" ".join(row))
    return b"\n".join(out) + b"\n"


def detokenize(period, data):
    scripts = period / "scripts"
    uncased = run(["perl", scripts / "recaser/detruecase.perl"], data)
    return run(["perl", scripts / "tokenizer/detokenizer.perl", "-q", "-l", "de"], uncased)


def coordinates(own, common):
    cols, pairs = {}, []
    for name in sorted(own.keys() | common.keys()):
        start = len(pairs)
        pairs.extend(zip(own.get(name, [0.0]), common.get(name, [0.0]), strict=True))
        cols[name] = range(start, len(pairs))
    return cols, np.array(pairs)


def ordered(rows, table, earlier):
    cols, scoring = table
    x, printed, words = np.zeros((len(rows), len(scoring))), [], []
    for i, row in enumerate(rows):
        text, fields, total = row.rstrip("\n").split(" ||| ")
        printed.append(float(total))
        words.append(text.strip())
        parts = iter(fields.split())
        for k in parts:
            if not k.endswith("="):
                raise ValueError(f"Malformed n-best field {k}")
            for j in cols[k[:-1]]:
                x[i, j] = float(next(parts))
    score = x @ scoring
    # Untranslated words are charged in the printed total but omitted in the feature vector.
    penalty = -100.0 * np.rint((printed - score[:, 0]) / -100.0)
    score += penalty[:, None]
    if np.any(penalty > 0) or not np.allclose(score[:, 0], printed, atol=0.003, rtol=2.0e-5):
        raise ValueError("Decoder total disagrees with dense and sparse weights")
    ranked = np.argsort(-score[:, 1], kind="stable").tolist()
    if not earlier:
        ranked.remove(0)
        ranked.insert(0, 0)
    result = {}
    for i in ranked:
        result.setdefault(words[i], score[i, 1])
    return result


def pool(groups, limit=200):
    """Retain the first path. Keep the best common score for every other spelling."""
    best = {}
    for choices in groups:
        for name, score in choices.items():
            if name not in best or (name != next(iter(best)) and score > best[name]):
                best[name] = score
    first = next(iter(best))
    return [
        first,
        *sorted((name for name in best if name != first), key=lambda name: -best[name])[: limit - 1],
    ]


def groups(path, own, common, earlier=False, select=None):
    table = coordinates(own, common)
    with (
        gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")
    ) as stream:
        for i, (sid, items) in enumerate(groupby(stream, lambda row: int(row.partition(" ")[0]))):
            if sid != i:
                raise ValueError(f"Expected segment {i}, found {sid}")
            if select is None or sid in select:
                yield ordered([row.split(" ||| ", 1)[1] for row in items], table, earlier)


def materialize(folder, step, weights, base, sparse):
    if step == "transfer":
        return base
    dense = "\n".join(name + "= " + " ".join(map(str, weights[name])) for name in DENSE)
    features = folder / (step + ".sparse")
    features.write_text("".join(f"{k} {v[0]}\n" for k, v in weights.items() if k not in DENSE))
    conf = base.read_text().split("[weight]\n")[0].replace(str(sparse), str(features))
    cfg = folder / (step + ".ini")
    cfg.write_text(conf + "[weight]\n" + dense + "\n")
    return cfg


def paths(period, models, folder, cfg, raw, weights, earlier=None, indices=None):
    streams = []
    if earlier:
        if not indices:
            raise ValueError("Select earlier news IDs for the MIRA searches")
        for k in STEPS:
            path = earlier / f"run{k}.best100.out.gz"
            streams.append(groups(path, weights[k]["fit"], weights["transfer"], True, indices))
    else:
        incoming = source(period, models / "factored", raw)
        for k in ("transfer", *STEPS):
            own = weights[k]["production"] if k != "transfer" else weights[k]
            settings = materialize(folder, k, own, cfg, models / "factored/main.sparse")
            ranking = folder / (k + ".nbest")
            cmd = [
                period / "bin/moses-2014",
                "-f",
                settings,
                "-threads",
                "1",
                "-minlexr-memory",
                "true",
                "-search-algorithm",
                "1",
                "-s",
                "5000",
                "-cube-pruning-pop-limit",
                "5000",
                "-mbr",
                "-mbr-size",
                "200",
                "-n-best-list",
                ranking,
                "200",
                "distinct",
            ]
            with (folder / (k + ".log")).open("wb") as log:
                subprocess.run(cmd, input=incoming, stdout=subprocess.DEVNULL, stderr=log, check=True)
            streams.append(groups(ranking, own, weights["transfer"]))
    for entries in zip(*streams, strict=True):
        yield pool(entries), []
