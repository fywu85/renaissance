"""Run the five original CPU searches on one source file and render German rankings."""

import argparse
import gzip
from itertools import groupby, islice
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from decoder import factored
from evaluate import OLD, SPLITS, cached, download, english_tokenizer, guard, segments
from release import checksum

HERE = Path(__file__).resolve().parent / "decoder"
# Executable, CPU threads, stack, cube pops, distinct list size, MBR, sentences per process.
SEARCH = {
    "factored": ("period/bin/moses-2014", 1, 5000, 5000, 200, True, 96),
    "forward": ("bin/moses-class-operations", 3, 5000, 5000, 200, True, 40),
    "reverse": ("bin/moses-class", 3, 200, 400, 64, False, 120),
    "chart": ("bin/moses-word-class", 8, 200, 400, 64, False, 240),
    "pieces": ("moses/bin/moses", 3, 1200, 1200, 128, True, 48),
}
ESCAPES = {b"~A": b"@", b"~T": b"~", b"~L": b"<"}
DETOK = "867cfed1b3fdceefe6a1485a99866ee592065efb60d51c7418ba304166f8962c"


def escape(raw):
    return raw.replace(b"~", b"~T").replace(b"@", b"~A").replace(b"<", b"~L")


def restore(data):
    joined = re.sub(rb"@@(?: |(?=\n|$))", b"", data)
    return re.sub(rb"~[ATL]", lambda m: ESCAPES[m[0]], joined)


def decoding_flags(config, threads, stack, pops, deterministic_cube=False):
    flags = ["-threads", str(threads), "-v", "0"]
    chart = "[search-algorithm]\n3" in config.read_text()
    if deterministic_cube and (chart or not pops):
        raise ValueError("Deterministic cube tie breaking requires a phrase cube decoder")
    if not chart:
        flags.extend(["-s", str(stack)])
        if pops:
            flags.extend(["-search-algorithm", "1"])
    if pops:
        flags.extend(["-cube-pruning-pop-limit", str(pops)])
    if deterministic_cube:
        flags.extend(["-cube-pruning-deterministic-search", "true"])
    return flags


def encode(rows):
    return ("\n".join(rows) + "\n").encode()


def encode_pieces(tools, codes, raw):
    data = factored.run([tools / "bin/fastbpe", "applybpe_stream", codes], escape(raw))
    if restore(data).splitlines() != [b" ".join(k.split()) for k in raw.splitlines()]:
        raise ValueError("Subword encoding changed the sequence of words")
    return data


def surface(name, pairs):
    choices = {}
    for text, score in pairs:
        if name == "pieces":
            text = restore(text.strip().encode()).decode()
        text = " ".join(reversed(text.split()) if name == "reverse" else text.split())
        if name == "pieces" and text in choices:
            score = float(np.logaddexp(choices[text], score))
        choices[text] = max(score, choices.get(text, -float("inf")))
    order = sorted(choices, key=lambda key: -choices[key])
    scores = np.asarray([choices[k] for k in order], float)
    mass = np.exp(scores - scores.max())
    return order, (mass / mass.sum()).tolist()


def standard(name, tools, cfg, folder, data):
    program, threads, stack, pops, count, mbr, _ = SEARCH[name]
    cmd = [tools / program, "-f", cfg, *decoding_flags(cfg, threads, stack, pops, name != "chart")]
    nbest = folder / "nbest"
    if mbr:
        cmd.extend(["-minimum-bayes-risk", "true", "-mbr-size", str(count), "-mbr-scale", "1"])
    cmd.extend(["-n-best-list", nbest, str(count), "distinct"])
    with (folder / "moses.log").open("wb") as log:
        subprocess.run(cmd, input=data, stderr=log, stdout=subprocess.DEVNULL, check=True)
    with nbest.open(encoding="utf-8") as entries:
        grouped = groupby(entries, lambda row: int(row.partition(" ")[0]))
        for i, (j, rows) in enumerate(grouped):
            if i != j:
                raise ValueError(f"Moses omitted segment {i}")
            yield surface(name, ((t, float(s)) for _, t, _, s in (r.split("|||") for r in rows)))


def configuration(name, models, lm, folder):
    src = (HERE / (name + ".ini")).read_text()
    if name == "reverse":
        # Both directions use the same surface word mapping. Keep the download read-only.
        model = folder / "german.class.klm"
        model.symlink_to(models / "reverse-word-classes/german.class.klm")
        (folder / "german.class.klm.classes.tsv").symlink_to(
            models / "classes/german.class.klm.classes.tsv"
        )
        src = src.replace("@M@/reverse-word-classes/german.class.klm", str(model))
    cfg = folder / (name + ".ini")
    cfg.write_text(src.replace("@M@", str(models)).replace("@L@", str(lm)))
    return cfg


def render(groups, detok):
    rows = list(groups)
    text = encode(s for choices, _ in rows for s in choices)
    printed = iter(segments(detok(text)))
    for choices, mass in rows:
        out = list(islice(printed, len(choices)))
        if not choices or len(out) != len(choices) or not all(out):
            raise ValueError("Lost translations in detokenization")
        yield out, mass
    if next(printed, None) is not None:
        raise ValueError("Extra translation in detokenization")


def prepare_words(name, tools, models, cache, raw):
    tokenizer = english_tokenizer(cache)
    detokenizer = tokenizer.with_name("detokenizer.perl")
    url = f"https://raw.githubusercontent.com/moses-smt/mosesdecoder/{OLD}/scripts/tokenizer/detokenizer.perl"
    cached(detokenizer, DETOK, lambda: download(url))
    raw = factored.run(["perl", tokenizer, "-q", "-l", "en"], raw)
    if name == "reverse":
        raw = encode(" ".join(reversed(row.split())) for row in segments(raw))
    if name == "pieces":
        raw = encode_pieces(tools, models / "phrase-subwords/joint.codes", raw)
    return raw, detokenizer


def parse_weights(config):
    lines = config.read_text().split("[weight]\n")[1].splitlines()
    values = {}
    for line in lines:
        if line and not line.startswith("#"):
            name, fields = line.split("=", 1)
            values[name.strip()] = [float(v) for v in fields.split()]
    return values


def replace_weights(config, weights):
    expected = parse_weights(config)
    if weights.keys() != expected.keys() or any(
        len(v) != len(expected[k]) or not np.isfinite(v).all() for k, v in weights.items()
    ):
        raise ValueError("MERT weights and decoder features differ")
    header = config.read_text().split("[weight]\n")[0]
    config.write_text(
        header
        + "[weight]\n"
        + "".join(name + "= " + " ".join(map(str, v)) + "\n" for name, v in weights.items())
    )


def generate(a, name, raw, folder):
    tools = a.tools
    models = a.root / "decoders"
    period = tools / "period"
    cfg = configuration(name, models, a.news or models / "parallel", folder)
    width = SEARCH[name][-1]
    indices = None
    if name == "factored":
        weights = json.loads(a.weights.read_bytes())
        if a.mira:
            indices = set(map(int, (a.source.parent / "indices.txt").read_text().splitlines()))
            width = len(indices)
            if len(segments(raw)) != width:
                raise ValueError("MIRA selection and earlier sources have different sizes")

        def detok(batch):
            return factored.detokenize(period, batch)
    else:
        raw, detokenizer = prepare_words(name, tools, models, a.cache, raw)
        if a.mert:
            fitted = json.loads((a.mert / (name + ".json")).read_bytes())
            replace_weights(cfg, fitted)

        def detok(batch):
            return factored.run(["perl", detokenizer, "-q", "-l", "de"], batch)

    words = segments(raw)
    for start in range(0, len(words), width):
        batch = words[start : start + width]
        block = encode(batch)
        print(name, start + 1, start + len(batch), flush=True)
        try:
            if name == "factored":
                groups = factored.paths(period, models, folder, cfg, block, weights, a.mira, indices)
            else:
                groups = standard(name, tools, cfg, folder, block)
            for _, row in zip(batch, render(groups, detok), strict=True):
                yield row
        except subprocess.CalledProcessError:
            for log in folder.glob("*.log"):
                if log.stat().st_size:
                    print(log.name, log.read_bytes()[-1000:].decode(errors="replace"))
            raise


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def anchors(path, size, split):
    if path is None:
        return [None] * size
    if path.name.endswith(".jsonl.gz"):
        if split == "custom":
            raise ValueError("Supply one draft translation per line for new text")
        # Recorded menus interned the earlier translation before counting any votes.
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            items = [json.loads(row)[0] for row in stream]
    else:
        items = segments(path.read_bytes())
    if len(items) != size or any(
        not isinstance(v, str) or not v.strip() or "\n" in v or "\r" in v for v in items
    ):
        raise ValueError("Expected one earlier translation per input")
    return items


def export(a, raw):
    # Keep only ranked translations and their mass. Discard native derivations after each block.
    files = []
    baseline = anchors(a.anchor, len(segments(raw)), a.split)
    a.output.mkdir(parents=True, exist_ok=False)
    families = [a.family] if a.family else list(SEARCH)
    with TemporaryDirectory(dir=a.output) as tmp:
        for name in families:
            with TemporaryDirectory(dir=tmp) as sub:
                dest = Path(tmp) / (name + ".gz")
                with gzip.open(dest, "wt", encoding="utf-8", compresslevel=2) as out:
                    for row in generate(a, name, raw, Path(sub)):
                        out.write(compact(row))
                files.append(gzip.open(dest, "rt", encoding="utf-8"))
        paths = a.output / "printed.jsonl.gz"
        masses = a.output / "mass.jsonl.gz"
        counts = np.zeros(len(families), np.int64)
        with gzip.open(paths, "wt", encoding="utf-8") as out, gzip.open(masses, "wt") as posterior:
            for _, anchor, *lines in zip(segments(raw), baseline, *files, strict=True):
                texts, prob = zip(*(json.loads(v) for v in lines))
                out.write(compact([anchor if anchor is not None else texts[0][0], texts]))
                posterior.write(compact(prob))
                counts += list(map(len, texts))
        for stream in files:
            stream.close()
        print(dict(zip(families, counts.tolist())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Checkpoint root containing decoders/")
    p.add_argument("split", choices=["fit", "validation", "test", "custom"])
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--tools", type=Path, default=Path("work/tools"))
    p.add_argument(
        "--news", type=Path, help="Use locally estimated words.klm, backward.klm and pieces.klm"
    )
    p.add_argument("--require-original-news", action="store_true")
    p.add_argument(
        "--anchor", type=Path, help="Earlier machine translations to intern first in ranks.py"
    )
    p.add_argument("--mert", type=Path, help="Use freshly tuned weights for the four later searches")
    p.add_argument("--weights", type=Path, default=HERE / "factored.json")
    p.add_argument("--mira", type=Path, help="Retained earlier-news MIRA run directory")
    p.add_argument("--family", choices=SEARCH, help="Exercise one search in isolation")
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("--final-eval", action="store_true")
    a = p.parse_args()
    guard(a.split, a.final_eval)
    if a.mira and a.split != "fit":
        p.error("Earlier MIRA candidates are only for fitting")
    a.tools = a.tools.resolve()
    a.root = a.root.resolve()
    a.output = a.output.resolve()
    if a.news:
        a.news = a.news.resolve()
    if a.require_original_news:
        for name, (size, expected) in json.loads((HERE / "expanded.json").read_bytes()).items():
            if (
                not a.news
                or (a.news / name).stat().st_size != size
                or checksum(a.news / name) != expected
            ):
                p.error(f"Missing or changed original expanded model {name}")
    digest = checksum(a.source)
    if a.split in SPLITS and digest != SPLITS[a.split][3]:
        p.error("Wrong source for this evaluation split")
    if a.split not in SPLITS and digest in {s[3] for s in SPLITS.values()}:
        p.error("Select the corresponding benchmark split for these inputs")
    raw = a.source.read_bytes()
    if any(not x.strip() for x in segments(raw)):
        p.error("Nonempty source sentences required")
    export(a, raw)


if __name__ == "__main__":
    main()
