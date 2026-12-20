"""Compose alternatives from a bilingual dictionary and count clipped votes on five lists."""

import argparse
import ctypes
import gzip
import json
import shutil
import subprocess
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from evaluate import english_tokenizer, guard, segments, tokenize
from menus import spans, splice

EDIT = np.dtype([("sid", "<u4"), ("start", "<u4"), ("remove", "<u4"), ("insert", "<u4"),
                 ("mask", "<u4"), ("ways", "<u4"), ("words", "<u4", 12), ("values", "<f4", 57)])


def compose(args):
    models, inputs, dest = args.models, args.inputs, args.folder
    english = subprocess.check_output(["perl", english_tokenizer(args.cache), "-q", "-l", "en"],
                                      input=(inputs / "input.en").read_bytes())
    (dest / "source.tok.en").write_bytes(english)
    raw = (inputs / "draft.de").read_bytes()
    drafts = list(zip(segments(raw), segments(tokenize(raw, args.cache)), strict=True))
    vocab = [""] + (models / "bitext/german.words").read_text(encoding="utf-8").splitlines()
    (dest / "flags").write_bytes(bytes(1 + int(w[0].isupper()) if w.isalpha() else 0 for w in vocab))
    with (dest / "pairs").open("w", encoding="utf-8") as out:
        for line, (_, translated) in zip(segments(english), drafts, strict=True):
            print(line, translated, sep="\n", file=out)
    subprocess.run([args.native / "compose", models / "projection", models / "blocks",
                    models / "inversions", models / "bitext", dest / "flags", dest / "pairs",
                    dest / "edits", str(args.jobs)], check=True, stdout=subprocess.DEVNULL)
    return drafts, vocab


def init(bin_dir, vocab):
    global WORDS, EXPECTED, RISK
    WORDS = vocab
    EXPECTED = ctypes.CDLL(str(bin_dir / "ballots.so")).expectations
    RISK = ctypes.CDLL(str(bin_dir / "risk.so")).account
    ptr = np.ctypeslib.ndpointer
    u = ptr(np.uint32, flags="C_CONTIGUOUS")
    d = ptr(np.float64, flags="C_CONTIGUOUS")
    i = ctypes.c_int
    EXPECTED.argtypes = [i, i, u, u, d, d]
    RISK.argtypes = [i, i, i, u, u, d, ptr(np.float32, flags="C_CONTIGUOUS"),
                     ptr(np.int32, flags="C_CONTIGUOUS")]


def clipped(options, forms, ranks, answer):
    """Give every search unit mass and every rank within a search weight proportional to 1/r."""
    if len(ranks) != 5 or any(not ids for ids in ranks):
        raise ValueError("Expected five nonempty lists")
    n, k = len(options), len(forms)
    text = [s for _, s in options] + forms + ([] if answer is None else [answer])
    weights = np.zeros((len(text), 5 + int(answer is not None)))
    for j, ids in enumerate(ranks):
        if min(ids) < 0 or max(ids) >= k:
            raise ValueError("Rank references a missing translation")
        p = 1. / np.arange(1, len(ids) + 1)
        np.add.at(weights[n:n + k, j], ids, p / p.sum())
    if answer is not None:
        weights[-1, -1] = 1.
    vocab, tokens, starts = {}, [], [0]
    for s in text:
        tokens.extend(vocab.setdefault(w, len(vocab) + 1) for w in s.split())
        starts.append(len(tokens))
    starts, tokens = np.array(starts, np.uint32), np.array(tokens, np.uint32)
    counts = np.zeros((*weights.shape, 4))
    risk = np.empty((n - 1, 2, 4, 8), "f")
    sides = np.zeros((n - 1, 2, 4), "i")
    if EXPECTED(len(text), weights.shape[1], starts, tokens, weights, counts) <= 0:
        raise ValueError("Empty or invalid ranked translation")
    if RISK(len(text), n - 1, int(answer is not None), starts, tokens,
            weights[n:n + k, :5].mean(1), risk, sides) <= 0:
        raise ValueError("Invalid occurrence counts")

    def view(y):
        diff = y[1:] - y[0]
        return np.column_stack((diff.sum(1), (diff / (y[0] + 1)).sum(1),
                                diff, diff.min(1), diff.max(1)))

    forecast = counts[:n, :5]
    votes = [view(forecast.mean(1)), view(forecast[:, 0]), view(forecast[:, 1:].mean(1))]
    hits = counts[:n, -1].astype("i") if answer is not None else None
    if hits is not None:
        np.testing.assert_array_equal(hits[1:] - hits[0], sides[:, 1] - sides[:, 0])
    return votes, risk, hits


def make_row(job):
    (text, line), edits, packed, answer, historical_compounds = job
    forms, ranks = json.loads(packed)
    known = {w for s in forms for w in s.split()}
    words = line.split()
    places = spans(text, words)
    count = Counter(words)
    menu = [(text, line)]
    table = {}
    for edit in edits:
        i, m, n = (int(edit[k]) for k in ("start", "remove", "insert"))
        part = [WORDS[v] for v in edit["words"][:n]]
        raw = splice(text, words, places, i, m, part, historical_compounds=historical_compounds)
        if raw is None:
            continue
        new = " ".join(words[:i] + part + words[i + m:])
        if new in table:
            table[new][22] += 1
            continue
        menu.append((raw, new))
        old = words[i:i + m]
        overlap = sum((Counter(old) & Counter(part)).values())
        f = edit["values"]
        before, after = f[13:35], f[35:]
        relative = [float(after[k]) / (float(after[k]) + float(before[k]) + 1e-12)
                    for k in (0, 2, 3, 4, 5, 6, 7)]
        table[new] = [
            len(words), i, len(words) - i - m, m, n, n - m, sum(map(len, old)), sum(map(len, part)),
            sum(w[0].isupper() for w in old), sum(w[0].isupper() for w in part), not m, not n,
            not i, i + m == len(words), sum(count[w] > 1 for w in old), sum(count[w] > 0 for w in part),
            overlap == m == n, sum(w not in count for w in part), sum(w not in known for w in part),
            overlap, f[5] > m, int(edit["ways"]), 1, *f, *relative]
    votes, risk, hits = clipped(menu, forms, ranks, answer)
    block = np.asarray(list(table.values()), "f").reshape(-1, 87)
    return menu, np.column_stack([block, *votes]).astype("f"), risk, hits


def generate(args):
    guard(args.split, args.final_eval)
    if args.jobs < 1:
        raise ValueError("At least one worker required")
    inputs, dest = args.inputs, args.folder
    fit = args.split == "fit"
    labels = inputs / "answers.tok.de"
    if fit != labels.is_file():
        raise ValueError("Provide answers.tok.de for fit only")
    dest.mkdir(parents=True, exist_ok=False)
    drafts, vocab = compose(args)
    file = dest / "edits"
    edits = np.memmap(file, dtype=EDIT, mode="r") if file.stat().st_size else np.empty(0, EDIT)
    ends = np.searchsorted(edits["sid"], np.arange(len(drafts) + 1))
    if ends[-1] != len(edits):
        raise ValueError("Inconsistent draft indices")
    answers = segments(labels.read_bytes()) if fit else [None] * len(drafts)
    offsets, measurements, risks, base, targets = [0], [], [], [], []

    def tasks(edits):
        with gzip.open(inputs / "lists.jsonl.gz", "rb") as f:
            for i, (draft, item, answer) in enumerate(zip(drafts, f, answers, strict=True)):
                yield draft, edits[ends[i]:ends[i + 1]], item, answer, args.historical_compounds

    with gzip.open(dest / "options.gz", "wt", compresslevel=1, encoding="utf-8") as f:
        with get_context("fork").Pool(args.jobs, init, (args.native, vocab)) as pool:
            for menu, values, risk, hits in pool.imap(make_row, tasks(edits), chunksize=4):
                f.write(json.dumps(menu, ensure_ascii=False, separators=(",", ":")) + "\n")
                measurements.append(values)
                risks.append(risk)
                offsets.append(offsets[-1] + len(values))
                if fit:
                    base.append(hits[0])
                    targets.append(hits[1:] - hits[0])
    np.save(dest / "offset.npy", np.asarray(offsets, np.int64))
    np.save(dest / "votes.npy", np.vstack(measurements))
    np.save(dest / "risk.npy", np.vstack(risks))
    if fit:
        np.save(dest / "base.npy", np.stack(base))
        np.save(dest / "labels.npy", np.vstack(targets))
    elif (inputs / "prior.de").is_file():
        shutil.copyfile(inputs / "prior.de", dest / "prior.de")
    del edits
    for name in ("pairs", "flags", "edits"):
        (dest / name).unlink()
    print(json.dumps({"rows": len(drafts), "proposals": offsets[-1]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["fit", "input", "validation", "test"])
    p.add_argument("inputs", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--native", type=Path, default=Path("work/native"))
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--historical-compounds", action="store_true",
                   help="Reproduce the published menus, including deletions before hyphens")
    p.add_argument("--final-eval", action="store_true")
    generate(p.parse_args())
