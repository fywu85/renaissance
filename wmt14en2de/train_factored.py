"""Build the factored phrase search from bilingual and domain training data."""

import argparse
import gzip
from itertools import accumulate
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
import subprocess

from decoder import factors
from train_search import count_lines

PREFIX = {"en": b"E", "de": b"D"}
GDFA = "grow-diag-final-and"
DOMAINS = ("europarl", "commoncrawl", "news-commentary")
SCHEME = "0,1-0,1,2,3"
STAGES = ("align", "annotate", "phrases", "reorder", "operations", "grammar", "classes", "assemble")


def numeric_token(token, lang):
    fields = token.split(b"|")
    if len(fields) == 1 and lang == "de" and token.startswith((b"cb_", b"dom_")):
        return token
    if (
        len(fields) != (2 if lang == "en" else 4)
        or not fields[1].startswith(PREFIX[lang])
        or not fields[1][1:].isdigit()
    ):
        raise ValueError(f"Unexpected class field in the {lang} phrase vocabulary: {token!r}")
    fields[1] = fields[1][1:]
    return b"|".join(fields)


def rename_vocabulary(original, destination, lang):
    with original.open("rb") as source, destination.open("wb") as output:
        for line in source:
            index, term = line.rstrip(b"\n").split(b" ", 1)
            output.write(index + b" " + numeric_token(term, lang) + b"\n")


def estimate_categorical(source, arpa, order, scratch):
    # Some closed-class discounts do not have sufficient count-of-count statistics.
    params = scratch / "discounts"
    params.write_text("discount1 0.5\ndiscount2 1\ndiscount3+ 1.5\n")
    cmd = [
        "ngram-count",
        "-order",
        str(order),
        "-interpolate",
        "-kndiscount",
        "-unk",
        "-text",
        source,
        "-lm",
        arpa,
    ]
    fixed = set()
    for _ in range(order + 1):
        proc = subprocess.run(cmd, stderr=subprocess.PIPE)
        if not proc.returncode:
            return
        m = re.search(rb"error in discount estimator for order (\d+)", proc.stderr)
        if not m or m[1] in fixed or not 1 <= int(m[1]) <= order:
            raise RuntimeError(proc.stderr[-1024:].decode(errors="replace"))
        fixed.add(m[1])
        cmd.extend(["-kn" + m[1].decode(), params])
    raise ValueError("Could not fit closed-class model")


def operation_model(period, src, tgt, links, dest, scratch):
    scripts = period / "scripts/OSM"
    rev, singletons, seq, arpa = [scratch / key for key in ("reversed", "singletons", "seq", "lm.arpa")]
    for cmd, out in (
        (["perl", scripts / "flipAlignment.perl", links], rev),
        (["perl", scripts / "extract-singletons.perl", "-q", tgt, src, rev], singletons),
        ([period / "bin/generateSequences", tgt, src, rev, singletons], seq),
    ):
        with out.open("wb") as f:
            subprocess.run(cmd, stdout=f, check=True)
    if count_lines(seq) != count_lines(src):
        raise ValueError("Operation sequence count mismatch")
    subprocess.run(
        ["ngram-count", "-kndiscount", "-order", "5", "-unk", "-text", seq, "-lm", arpa], check=True
    )
    subprocess.run([period / "bin/build_binary", "probing", arpa, dest], check=True)


def map_words(inputs, mapping, dest):
    with dest.open("wb") as out:
        for path in inputs:
            with path.open("rb") as src:
                for row in src:
                    out.write(b" ".join(mapping.get(w, b"<unk>") for w in row.split()) + b"\n")


def class_mixture(period, data, classes, work, dest):
    components = [
        [data / "europarl.de", data / "europarl-extra.de"],
        [data / "commoncrawl.de"],
        [data / "news-commentary.de", data / "news-commentary-extra.de"],
        [data / f"news-{year}.de" for year in range(2007, 2014)],
    ]
    words = factors.read_map(classes / "de.vcb.classes")
    names = {w: b"D" + c for w, c in words.items()}
    models = []
    for i, inputs in enumerate(components):
        text = work / "projected"
        map_words(inputs, names, text)
        arpa = work / f"{i}.arpa.gz"
        estimate_categorical(text, arpa, 5, work)
        models.append(arpa)
        text.unlink()
    packed = work / "class.arpa.gz"
    # SRILM assigns the remaining mass to Common Crawl.
    subprocess.run(
        [
            "ngram",
            "-unk",
            "-order",
            "5",
            "-write-lm",
            packed,
            "-lm",
            models[0],
            "-lambda",
            "0.156448",
            "-mix-lm",
            models[1],
            "-mix-lm2",
            models[2],
            "-mix-lambda2",
            "0.0865928",
            "-mix-lm3",
            models[3],
            "-mix-lambda3",
            "0.691029",
        ],
        check=True,
    )
    arpa = work / "numeric.arpa"
    pattern = re.compile(rb"(?<!\S)D(?=[0-9]+(?:\s|$))")
    with gzip.open(packed, "rb") as f, arpa.open("wb") as sink:
        for line in f:
            sink.write(pattern.sub(b"", line))
    subprocess.run(
        [period / "bin/build_binary", "probing", arpa, dest / "class-mixture.klm"], check=True
    )


def pack_phrases(bin_dir, phrase_table, work, dest):
    # The four factors were estimated using disjoint identifiers. Collapse E/D prefixes
    # only in the packed vocabulary for numeric decoding and class OSM scoring.
    with (
        gzip.open(phrase_table, "rb") as rows,
        subprocess.Popen(
            [
                bin_dir / "processPhraseTable",
                "-ttable",
                *SCHEME.split("-"),
                "-",
                "-nscores",
                "4",
                "-out",
                work / "phrase",
            ],
            stdin=subprocess.PIPE,
        ) as proc,
    ):
        with proc.stdin as out:
            for row in rows:
                if float(row.split(b" ||| ", 3)[2].split()[0]) >= 0.0001:
                    out.write(row)
        if proc.wait():
            raise RuntimeError("Binary phrase packing failed")
    for suffix in ("idx", "srctree.wa", "srcvoc", "tgtdata.wa", "tgtvoc"):
        src = work / ("phrase.binphr." + suffix)
        if suffix.endswith("voc"):
            rename_vocabulary(src, dest / src.name, "en" if suffix == "srcvoc" else "de")
        else:
            src.rename(dest / src.name)


def common(period, prefix):
    return [
        "perl",
        period / "scripts/training/train-model.perl",
        "--corpus",
        prefix,
        "--f",
        "en",
        "--e",
        "de",
        "--external-bin-dir",
        period / "bin",
        "--alignment",
        GDFA,
    ]


def align(period, corpus, work):
    args = [
        *common(period, corpus / "clean"),
        "--root-dir",
        work,
        "--final-alignment-model",
        "4",
        "--parallel",
    ]
    for steps in ("1", "2,3"):
        subprocess.run([*args, "--do-steps", steps], cwd=work, check=True)


def tables(period, corpus, work, lm, dest, counts, phase, threads, mem):
    b = period / "bin"
    with TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp)
        model = stage / "model"
        model.mkdir()
        orient = phase == "reorder"
        order = "hier-mslr-bidirectional-fe"
        prefix = corpus / "clean" if orient else work / "annotated/bitext"
        common_args = [
            *common(period, prefix),
            "--root-dir",
            stage,
            "--model-dir",
            model,
            "--alignment-file",
            work / "model/aligned",
            "--max-phrase-length",
            "5",
            "--cores",
            str(threads),
            "--sort-buffer-size",
            mem,
            "--sort-parallel",
            "2",
            "--temp-dir",
            stage,
            "--lm",
            f"0:5:{lm}:8",
        ]
        if orient:
            args = ["--reordering", order, "--extract-options=--NoTTable"]
        else:
            ends = stage / "domain-ends"
            ends.write_text(
                "".join(f"{n} {d}\n" for n, d in zip(accumulate(counts), DOMAINS, strict=True))
            )
            opts = "--GoodTuring --SparseCountBinFeature 1 2 3 5 9 --SparseDomainIndicator " + str(ends)
            args = [
                "--alignment-stem",
                stage / "projected",
                "--alignment-factors",
                "0-0",
                "--translation-factors",
                SCHEME,
                "--extract-options=--IncludeSentenceId",
                "--score-options=" + opts,
            ]
        for step in [5, 7] if orient else [4, 5, 6]:
            subprocess.run([*common_args, *args, "--do-steps", str(step)], check=True, cwd=stage)
        if orient:
            subprocess.run(
                [
                    b / "processLexicalTableMin",
                    "-in",
                    model / ("reordering-table." + order + ".gz"),
                    "-out",
                    dest / "reordering.minlexr",
                    "-T",
                    str(stage) + "/",
                    "-threads",
                    "1",
                ],
                check=True,
            )
        else:
            pack_phrases(b, model / f"phrase-table.{SCHEME}.gz", stage, dest)


def train(a):
    period, data, work = a.period.resolve(), a.domains.resolve(), a.work.resolve()
    word_lm = a.lm.resolve(strict=True)
    dest = a.root.resolve() / "decoders/factored"
    work.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    obs = work / "annotated"
    counts = [count_lines(data / (name + ".de")) for name in DOMAINS]
    if sum(counts) != count_lines(data / "clean.en") or sum(counts) != count_lines(data / "clean.de"):
        raise ValueError("Bilingual streams do not cover the same ordered pairs")
    links = work / ("model/aligned." + GDFA)
    for name in [a.stage] if a.stage else STAGES:
        print("Starting", name, flush=True)
        if name == "align":
            align(period, data, work)
            if count_lines(links) != sum(counts):
                raise ValueError("Incomplete GIZA alignments")
        elif name == "annotate":
            obs.mkdir(exist_ok=True)
            factors.annotate(period, data, work / "corpus", obs, sum(counts[:2]))
        elif name in ("phrases", "reorder"):
            tables(period, data, work, word_lm, dest, counts, name, a.jobs, a.memory)
        elif name == "operations":
            for prefix, target in [
                (data / "clean", "operationLM.bin"),
                (obs / "classes", "class-operations.bin"),
                (obs / "operations", "grammatical-operations.bin"),
            ]:
                with TemporaryDirectory(dir=work) as tmp:
                    operation_model(
                        period,
                        prefix.with_suffix(".en"),
                        prefix.with_suffix(".de"),
                        links,
                        dest / target,
                        Path(tmp),
                    )
        elif name == "grammar":
            for key, output in [("pos.de", "part-of-speech.klm"), ("inflection.de", "inflection.klm")]:
                with TemporaryDirectory(dir=work) as tmp:
                    arpa = Path(tmp) / "model.arpa"
                    estimate_categorical(obs / key, arpa, 7, Path(tmp))
                    subprocess.run(
                        [period / "bin/build_binary", "probing", arpa, dest / output], check=True
                    )
        elif name == "classes":
            with TemporaryDirectory(dir=work) as tmp:
                class_mixture(period, data, work / "corpus", Path(tmp), dest)
        else:
            for src, key in [
                (word_lm, "parallel-German.klm"),
                (work / "corpus/en.vcb.classes", "en.vcb.classes"),
                (data / "truecase.en", "truecase.en"),
                (data / "truecase.de", "truecase.de"),
            ]:
                (dest / key).symlink_to(src)
            import json

            weights = json.loads((Path(__file__).parent / "decoder/factored.json").read_bytes())[
                "transfer"
            ]
            from decoder.factored import DENSE

            (dest / "main.sparse").write_text(
                "".join(f"{k} {v[0]:.17g}\n" for k, v in weights.items() if k not in DENSE)
            )
        print("Finished", name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domains", type=Path, help="Aligned domain text, including en and de and truecasers")
    p.add_argument("lm", type=Path, help="Mixed surface news.klm")
    p.add_argument("work", type=Path, help="Keep the alignments and annotated corpora here")
    p.add_argument("root", type=Path, help="Output checkpoint root")
    p.add_argument("--period", type=Path, default=Path("work/tools/period"))
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--memory", default="2G")
    args = p.parse_args()
    os.environ.update(LC_ALL="C", PERL_HASH_SEED="0", PERL_PERTURB_KEYS="0")
    train(args)
