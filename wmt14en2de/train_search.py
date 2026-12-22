"""Estimate four Moses searches from word-aligned English and German text."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
import shutil
import subprocess

from decoder import classes
from search import escape, restore

GDFA = "grow-diag-final-and"
STAGES = ("forward", "reverse", "pieces", "chart", "operations", "classes")


def count_lines(path):
    with path.open("rb") as f:
        return sum(1 for _ in f)


def mirror_links(links, source_length, target_length):
    positions = []
    for pair in links.split():
        i, j = map(int, pair.split(b"-"))
        if not (0 <= i < source_length and 0 <= j < target_length):
            raise ValueError("Word link outside the original aligned sentence")
        positions.append((source_length - i - 1, target_length - j - 1))
    if len(positions) != len(set(positions)):
        raise ValueError("Repeated word link in training alignment")
    return b" ".join(b"%d-%d" % pos for pos in sorted(positions))


def reverse(corpus, work):
    links = work / ("aligned." + GDFA)
    with (
        (corpus / "clean.en").open("rb") as en,
        (corpus / "clean.de").open("rb") as de,
        (corpus / "aligned.gdfa").open("rb") as a,
        (work / "clean.en").open("wb") as e,
        (work / "clean.de").open("wb") as d,
        links.open("wb") as out,
    ):
        for s, t, x in zip(en, de, a, strict=True):
            left, right = s.split(), t.split()
            e.write(b" ".join(reversed(left)) + b"\n")
            d.write(b" ".join(reversed(right)) + b"\n")
            out.write(mirror_links(x, len(left), len(right)) + b"\n")
    return links


def alignment(tools, prefix, stage, rows, threads):
    stem = stage / "aligned"
    merged = stem.with_suffix("." + GDFA)
    if merged.exists():
        if count_lines(merged) != rows:
            raise ValueError("Incomplete published symmetrized alignment")
        return stem
    joined = stage / "parallel.txt"
    if not joined.exists():
        temp = joined.with_suffix(".part")
        with (
            prefix.with_suffix(".en").open("rb") as en,
            prefix.with_suffix(".de").open("rb") as de,
            temp.open("wb") as output,
        ):
            for s, t in zip(en, de, strict=True):
                output.write(s.rstrip(b"\n") + b" ||| " + t)
        os.replace(temp, joined)

    def estimate(reverse):
        name = "reverse" if reverse else "forward"
        path = stage / (name + ".align")
        if path.exists() and count_lines(path) == rows:
            return path
        temp = path.with_suffix(".part")
        command = [tools / "fast_align", "-i", joined, "-d", "-o", "-v", "-I", "5"]
        if reverse:
            command.append("-r")
        with temp.open("wb") as out:
            subprocess.run(
                command, stdout=out, check=True, env={**os.environ, "OMP_NUM_THREADS": str(threads)}
            )
        if count_lines(temp) != rows:
            raise ValueError(f"Alignment in {name} direction lost sentences")
        os.replace(temp, path)
        return path

    with ThreadPoolExecutor(2) as pool:
        fwd, rev = list(pool.map(estimate, (False, True)))
    temp = stage / "symmetrized.part"
    with temp.open("wb") as out:
        subprocess.run([tools / "atools", "-i", fwd, "-j", rev, "-c", GDFA], check=True, stdout=out)
    if count_lines(temp) != rows:
        raise ValueError("Symmetrization lost sentences")
    os.replace(temp, merged)
    for path in (fwd, rev, joined):
        path.unlink()
    print(f"Symmetrized {rows} sentence alignments", flush=True)
    return stem


def segment(corpus, work, program, codes):
    paths = []
    for lang in ("en", "de"):
        path = work / ("escaped." + lang)
        with (corpus / ("clean." + lang)).open("rb") as src, path.open("wb") as out:
            for block in iter(lambda: src.read(4 << 20), b""):
                out.write(escape(block))
        paths.append(path)
    with codes.open("wb") as out:
        subprocess.run([program, "learnbpe", "32000", *paths], stdout=out, check=True)
    for data in paths:
        dest = work / ("clean" + data.suffix)
        subprocess.run([program, "applybpe", dest, data, codes], check=True)
        with (corpus / dest.name).open("rb") as src, dest.open("rb") as out:
            for original, encoded in zip(src, out, strict=True):
                if restore(encoded).split() != original.split():
                    raise ValueError("BPE changed a training sentence")
        data.unlink()


def most_frequent(counter, limit):
    return sorted(counter, key=lambda key: (-counter[key], key))[:limit]


def frequent_keys(train):
    words = Counter()
    with train.open("rb") as stream:
        for line in stream:
            words.update(line.split())
    frequent = most_frequent(words, 1024)
    eligible = set(frequent[:256])
    adjacent = Counter()

    with train.open("rb") as stream:
        for line in stream:
            tokens = line.split()

            adjacent.update(
                (a, b) for a, b in zip(tokens, tokens[1:]) if a in eligible and b in eligible
            )
    bigrams = most_frequent(adjacent, 512)
    phrases = sorted(frequent + [b" ".join(pair) for pair in bigrams])
    return sorted(b" ".join(reversed(k.split())) for k in phrases)


def create_table(probe, config, keys, target, keep, workers, scratch, *, require_options=True):
    compact = next(line for line in config.splitlines() if line.startswith("PhraseDictionaryCompact "))
    if "table-limit=" in compact:
        line = re.sub(r"\btable-limit=\d+", f"table-limit={keep}", compact)
    else:
        line = compact + f" table-limit={keep}"
    inspection = scratch / "inspect.ini"
    inspection.write_text(config.replace(compact, line))
    block = max(1, (len(keys) + workers - 1) // workers)
    batches = [keys[i : i + block] for i in range(0, len(keys), block)]

    def export(item):
        i, phrases = item
        part = scratch / f"options-{i}"
        with part.open("wb") as output, (scratch / f"diagnostic-{i}").open("wb") as errors:
            subprocess.run(
                [probe, inspection],
                input=b"\n".join(phrases) + b"\n",
                stdout=output,
                stderr=errors,
                check=True,
            )
        return part

    with ThreadPoolExecutor(max(1, len(batches))) as pool:
        parts = list(pool.map(export, enumerate(batches)))
    counts = Counter()
    pending = scratch / "common.pt"
    with pending.open("wb") as merged:
        for part in parts:
            with part.open("rb") as stream:
                for line in stream:
                    fields = line.rstrip().split(b" ||| ")
                    if len(fields) < 3 or not fields[1]:
                        raise ValueError("Malformed phrase option from native decoder")
                    counts[fields[0]] += 1
                    merged.write(line)
    if (
        (require_options and not counts)
        or set(counts) - set(keys)
        or max(counts.values(), default=0) > keep
    ):
        raise ValueError("Inspected options differ from the requested training keys or table limit")
    os.replace(pending, target)
    return {
        "input_keys": len(keys),
        "keys_with_options": len(counts),
        "retained_options": sum(counts.values()),
    }


class Trainer:
    def __init__(self, tools, root, corpus, work, jobs, mem):
        self.tools, self.m, self.b, self.c, self.w = (
            tools,
            root / "decoders",
            tools / "moses/bin",
            corpus,
            work,
        )
        self.jobs, self.mem = jobs, mem

    def lm(self, source, output, order=5):
        arpa = self.w / "estimated.arpa"
        args = [
            self.b / "lmplz",
            "-o",
            str(order),
            "-S",
            self.mem,
            "-T",
            self.w,
            "--prune",
            "0",
            "0",
            "1",
            "--text",
            source,
            "--arpa",
            arpa,
            "--discount_fallback",
        ]
        subprocess.run(args, check=True)
        subprocess.run(
            [self.b / "build_binary", "-S", self.mem, "-T", self.w, "trie", arpa, output], check=True
        )
        arpa.unlink()

    def osm(self, en, de, links, model):
        scripts = self.tools / "moses/scripts/OSM"
        flipped = self.w / "reversed"
        singles = self.w / "singletons"
        seq = self.w / "operations"
        for cmd, path in (
            (["perl", scripts / "flipAlignment.perl", links], flipped),
            (["perl", scripts / "extract-singletons.perl", "-q", de, en, flipped], singles),
            ([self.b / "generateSequences", de, en, flipped, singles], seq),
        ):
            with path.open("wb") as out:
                subprocess.run(cmd, stdout=out, check=True)
        if count_lines(seq) != count_lines(en):
            raise ValueError("Operation sequence count differs from source")
        self.lm(seq, model)

    def compact(self, src, dst, phrase=False):
        op = "processPhraseTableMin" if phrase else "processLexicalTableMin"
        subprocess.run(
            [
                self.b / op,
                "-in",
                src,
                "-out",
                dst,
                "-T",
                str(self.w) + "/",
                "-threads",
                str(self.jobs),
                *(["-nscores", "4"] if phrase else []),
            ],
            check=True,
        )
        if dst.stat().st_size < 32:
            raise ValueError("Missing compact dictionary")

    def orientation(self):
        events = self.w / "events"
        subprocess.run(
            [
                self.tools / "bin/extract-orientation",
                self.c / "clean.de",
                self.c / "clean.en",
                self.c / "aligned.gdfa",
                events,
                "5",
                "--NoTTable",
                "--Orientation",
                "--model",
                "wbe-mslr",
                "--model",
                "phrase-mslr",
                "--model",
                "hier-mslr",
                "--GZOutput",
            ],
            check=True,
        )
        sorted_file = self.w / "events.o.sorted.gz"
        subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                'gzip -dc "$1" | sort -S "$2" --parallel="$3" -T "$4" | gzip -1c > "$5"',
                "sort",
                self.w / "events.o.gz",
                self.mem,
                str(self.jobs),
                self.w,
                sorted_file,
            ],
            check=True,
        )
        subprocess.run(
            [
                self.b / "lexical-reordering-score",
                sorted_file,
                "0.5",
                self.w / "table.",
                "--model",
                "wbe mslr wbe-mslr-bidirectional-fe",
                "--model",
                "hier mslr hier-mslr-bidirectional-fe",
            ],
            check=True,
        )
        self.compact(
            self.w / "table.hier-mslr-bidirectional-fe.gz",
            self.m / "phrase-hier-mslr/orientation.minlexr",
        )

    def tables(self, name):
        chart = name == "chart"
        model = (
            self.m
            / {
                "forward": "phrase",
                "reverse": "phrase-reverse",
                "pieces": "phrase-subwords",
                "chart": "hiero",
            }[name]
        )
        lm = (
            self.m
            / "parallel"
            / {
                "forward": "words.klm",
                "reverse": "backward.klm",
                "chart": "words.klm",
                "pieces": "pieces.klm",
            }[name]
        )
        if name == "reverse":
            reverse(self.c, self.w)
            data = self.w
        elif name == "pieces":
            segment(self.c, self.w, self.tools / "bin/fastbpe", model / "joint.codes")
            alignment(
                self.tools / "align/build",
                self.w / "clean",
                self.w,
                count_lines(self.c / "clean.en"),
                max(1, self.jobs // 2),
            )
            data = self.w
        else:
            (self.w / ("aligned." + GDFA)).symlink_to(self.c / "aligned.gdfa")
            data = self.c
        if not chart:
            self.lm(data / "clean.de", lm)
        out = self.w / "model"
        out.mkdir()
        options = (
            [
                "--hierarchical",
                "--glue-grammar",
                "--extract-options",
                "--MaxSpan 10 --MaxNonTerm 2 --MaxSymbolsSource 5 --MaxSymbolsTarget 5 --MinHoleSource 2 --MinHoleTarget 1",
                "--score-options",
                "--MinCountHierarchical 2",
            ]
            if chart
            else [
                "--reordering",
                "msd-bidirectional-fe",
                "--max-phrase-length",
                "5",
                "--distortion-limit",
                "6",
            ]
        )
        base = [
            "perl",
            self.tools / "moses/scripts/training/train-model.perl",
            "--root-dir",
            self.w,
            "--model-dir",
            out,
            "--corpus",
            data / "clean",
            "--f",
            "en",
            "--e",
            "de",
            "--alignment-file",
            self.w / "aligned",
            "--alignment",
            GDFA,
            *options,
            "--lm",
            f"0:5:{lm}:8",
            "--cores",
            str(self.jobs),
            "--temp-dir",
            self.w,
            "--sort-buffer-size",
            self.mem,
            "--sort-parallel",
            "2",
            "--external-bin-dir",
            self.tools / "align/build",
        ]
        for step in (4, 5, 6) if chart else (4, 5, 6, 7, 9):
            subprocess.run([*base, "--do-steps", str(step)], check=True)
            if step == 6:
                for file in ("extract.sorted.gz", "extract.inv.sorted.gz", "lex.f2e", "lex.e2f"):
                    (out / file).unlink(missing_ok=True)
        if chart:
            subprocess.run(
                [
                    self.b / "CreateOnDiskPt",
                    "1",
                    "1",
                    "4",
                    "100",
                    "2",
                    out / "rule-table.gz",
                    model / "rules",
                ],
                check=True,
            )
            shutil.copyfile(out / "glue-grammar", model / "glue-grammar")
            return
        phrase = out / "phrase-table.gz"
        self.compact(phrase, model / "phrase-table.minphr", True)
        if name == "forward":
            self.orientation()
            return
        (order,) = out.glob("reordering-table.*.gz")
        self.compact(order, model / "reordering.minlexr")
        if name == "reverse":
            # Precompute the most frequent reverse options under Moses' initial weights.
            config = (
                (out / "moses.ini")
                .read_text()
                .replace("PhraseDictionaryMemory", "PhraseDictionaryCompact")
            )
            config = config.replace(str(phrase), str(model / "phrase-table.minphr")).replace(
                str(order), str(model / "reordering")
            )
            keys = frequent_keys(self.c / "clean.en")
            print(
                create_table(
                    self.tools / "bin/phrase_options",
                    config,
                    keys,
                    self.m / "phrase-reverse-operations/common.pt",
                    100,
                    min(8, self.jobs),
                    self.w,
                )
            )

    def stage(self, name):
        if name == "operations":
            self.osm(
                self.c / "clean.en",
                self.c / "clean.de",
                self.c / "aligned.gdfa",
                self.m / "osm/operations.klm",
            )
            links = reverse(self.c, self.w)
            self.osm(
                self.w / "clean.en",
                self.w / "clean.de",
                links,
                self.m / "reverse-operations/operations.klm",
            )
        elif name == "classes":
            classes.fit(self.c, self.m, self.w, self.lm, self.osm)
        else:
            self.tables(name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path, help="clean.en, clean.de and aligned.gdfa")
    p.add_argument("root", type=Path, help="Fresh checkpoint root for the fitted searches")
    p.add_argument("--tools", type=Path, default=Path("work/tools"))
    p.add_argument("--scratch", type=Path)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--memory", default="3G", help="Per sort and KenLM invocation")
    a = p.parse_args()
    os.environ.update(LC_ALL="C", OMP_NUM_THREADS=str(a.jobs))
    root = a.root.resolve()
    models = root / "decoders"
    for subdir in (
        "phrase",
        "phrase-reverse",
        "phrase-subwords",
        "phrase-reverse-operations",
        "phrase-hier-mslr",
        "hiero",
        "parallel",
        "classes",
        "distributional",
        "reverse-word-classes",
        "within-class",
        "class-operations",
        "osm",
        "reverse-operations",
    ):
        (models / subdir).mkdir(parents=True, exist_ok=True)
    scratch = a.scratch or root / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    for name in [a.stage] if a.stage else STAGES:
        print(f"Starting {name}", flush=True)
        with TemporaryDirectory(dir=scratch.resolve(), prefix=name + "-") as folder:
            trainer = Trainer(
                a.tools.resolve(), root, a.corpus.resolve(), Path(folder), a.jobs, a.memory
            )
            trainer.stage(name)
        print(f"Finished {name}", flush=True)


if __name__ == "__main__":
    main()
