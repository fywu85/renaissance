"""Estimate surface and piece LMs with separately licensed German newswire."""

import argparse
import hashlib
import html
from itertools import islice
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unicodedata
import zlib

from corpus import check
from earlier import records, ROWS
from evaluate import OLD, scripts
from search import escape

SOURCES = ("2012.de", "2009-2011.de", "1996-2008.de")
HASHES = [
    "b1d0cdc667ac3b9490d98aa0a46ea19454e51203ef9b2824e2231268fdda3cfd",
    "f77d303b8fe93e5076c8ccc73370462648b415fda06f17792d242dc75bd34ee7",
    "d77299e98579f346ceab35bb4b5c77cc470b755e3b11fcc644c8de60953645a6",
    "0dd7eb66f1e96a143fb829a44c2fd751d22a898dbaca9f1201633c8083c39427",
]
RESERVED = {
    "newstest2013.de": "026f4fd1fe147ece7eb201ef46063482990554d342e05db9480b1258d71d3d4f",
    "older.de": "9d3260b8d8756220998295cd3fca6a6d9d5349f1894cf3d059ee436745e05cac",
    "wmt14.de": "48fad9e043d7e8e89c06fa8203283501166e4f4a059f6cf08d9a4d6674a19fd8",
    "wmt14_full.de": "ae5d110486bc33d7175e9e28c7d0051eb3e5fcd2166dd93371089852c091a20e",
    "wmt15.de": "796cce52ab248469187b60f60715a738a0b92944dc010a69a0083de7fae1b513",
    "wmt24pp.de": "3f4634ebbd5b6caec963e7364f35d10bd68ef5fb15156b493931283376ffe1a8",
}
HISTORY = "f921715925628a29d624f510ca484fc259021c0ae942808af55d76e33fad47e2"
# Row numbers removed by the original training-only filtering pass, zero based.
DROP = set(
    [
        161,
        465,
        717,
        931,
        1020,
        1024,
        1242,
        1247,
        1252,
        1274,
        1992,
        2402,
        3245,
        3246,
        3296,
        3321,
        3322,
        3372,
        3866,
        4052,
        4053,
        4264,
        4266,
        4273,
        4427,
        4449,
        4466,
        4498,
        4516,
        4895,
        5260,
        6498,
        6542,
        6783,
        6815,
        6943,
        8315,
        8413,
        9169,
        9342,
        9350,
        9360,
        9370,
        9371,
        9996,
        10036,
        10488,
        11934,
        12004,
        12005,
        12021,
        12127,
        12160,
        12176,
        12358,
        12382,
        12641,
    ]
)
WIDTH, RADIX, MASK = 12, 1000003, (1 << 64) - 1
REMOVE = pow(RADIX, WIDTH - 1, MASK + 1)
LANG = re.compile(rb'"language"\s*:\s*"de"')
WORDS = re.compile(r"[^\W_]+")


def fingerprint(value):
    # Ignore typography, token boundaries and case for conservative exact-content exclusions.
    normalized = unicodedata.normalize("NFKC", html.unescape(value)).casefold()
    return hashlib.sha256("".join(c for c in normalized if c.isalnum()).encode()).digest()


def word_id(w):
    return zlib.crc32(w.encode()) + 1


def windows(text):
    words = WORDS.findall(unicodedata.normalize("NFKC", html.unescape(text)).casefold())
    if len(words) < WIDTH:
        return
    sequence = [word_id(w) for w in words]
    h = 0
    for value in sequence[:WIDTH]:
        h = (h * RADIX + value) & MASK
    yield h
    for a, b in zip(sequence, sequence[WIDTH:]):
        h = ((h - a * REMOVE) * RADIX + b) & MASK
        yield h


def paragraphs(story):
    raw = [story.get("headline") or "", *re.split(r"\n\s*\n", story.get("body") or "")]
    for chunk in raw:
        line = " ".join(html.unescape(chunk).split())
        line = re.sub(r"^.{0,100}?\(Reuters\)\s*[-–—]\s*", "", line, flags=re.I)
        line = re.sub(r"<[\w.:-]{1,24}>", "", line)
        if line and not line.startswith("((") and "@" not in line:
            yield line


def protected(archive, folder, tokenizer, work):
    """Use protected text solely to discard overlap. Never output text or labels."""
    check(archive, HISTORY)
    history = []
    with tarfile.open(archive) as f:
        for year in ROWS:
            name = "dev/" + ("news-test" if year == 2008 else "newstest") + f"{year}-ref.de.sgm"
            history.extend(s for _, s in records(f.extractfile(name).read()).values())
    text = "".join(s + "\n" for i, s in enumerate(history) if i not in DROP).encode()
    with (work / "older.de").open("wb") as out:
        subprocess.run(["perl", tokenizer, "-q", "-l", "de"], input=text, stdout=out, check=True)
    block, exact = set(), set()
    for name, digest in RESERVED.items():
        path = (work if name == "older.de" else folder) / name
        check(path, digest)
        with path.open(encoding="utf-8") as inp:
            for row in inp:
                block.update(windows(row))
                exact.add(fingerprint(row))
    return block, exact


def stories(path, date, block, exact):
    # The first release used publication year. Later imports used month and altId.
    first = date.startswith("2012-")
    seen = set()
    with path.open("rb") as f:
        release = json.loads(f.readline().rstrip() + b"]}")
        if release["RIC"] != "MRN_STORY" or release["Start"][:7] != date:
            raise ValueError("Wrong story export or publication month")
        ended = False
        for line in f:
            row = line.strip()
            if row.endswith(b"]}"):
                ended = True
                row = row[:-2].rstrip()
            if not row or not LANG.search(row):
                continue
            story = json.loads(row.removesuffix(b","))["data"]
            if (
                story["language"] != "de"
                or story["provider"] != "NS:RTRS"
                or story["pubStatus"] != "stat:usable"
                or story["mimeType"] != "text/plain"
                or story["firstCreated"][: 4 if first else 7] != date[: 4 if first else 7]
            ):
                continue
            if not first and (not story["altId"] or story["altId"] in seen):
                continue
            parts = list(paragraphs(story))
            if any(w in block for part in parts for w in windows(part)):
                continue
            if not first:
                seen.add(story["altId"])
            for part in parts:
                if fingerprint(part) not in exact:
                    yield part
        if not ended:
            raise ValueError("Incomplete Reuters month")


def month(archive, year, m, block, exact, splitter, work):
    file = archive / str(year) / f"News.RTRS.{year}{m:02d}.0214.txt"
    raw = work / "raw"
    with raw.open("w", encoding="utf-8") as out:
        for p in stories(file, f"{year}-{m:02d}", block, exact):
            out.write(p + "\n")
    dest = work / "segmented"
    with raw.open("rb") as src, dest.open("wb") as out:
        subprocess.run(
            ["perl", splitter, "-q", "-l", "de", "-k", "-n"], stdin=src, stdout=out, check=True
        )
    seen = set()
    with dest.open(encoding="utf-8") as rows:
        for row in rows:
            text = " ".join(row.split())
            letters = sum(c.isalpha() for c in text)
            if (
                not 3 <= len(text.split()) <= 80
                or letters < 0.42 * len(text)
                or sum(c.isupper() for c in text) > 0.60 * letters
            ):
                continue
            key = fingerprint(text)
            if key in exact or key in seen:
                continue
            seen.add(key)
            yield text + "\n"


def tokenize(src, dest, tokenizer):
    with src.open("rb") as inp, dest.open("wb") as out:
        subprocess.run(["perl", tokenizer, "-q", "-l", "de"], stdin=inp, stdout=out, check=True)


def prepare(a, work):
    check(a.parallel, HASHES[0])
    splitter = a.tools / "moses/scripts/ems/support/split-sentences.perl"
    check(splitter, "e0a91de29605734cec0ef0d996d32f101066d3737f0826f74b2834e768e9486a")
    tok = scripts(a.cache, OLD) / "tokenizer/tokenizer.perl"
    block, exact = protected(a.history, a.reserved, tok, work)
    parts = [a.parallel]
    for name, years in zip(SOURCES, [(2012,), range(2009, 2012), range(1996, 2009)], strict=True):
        dest = a.streams / name
        first = name == SOURCES[0]
        if not dest.exists():
            seen = set()
            if not first:
                for previous in parts:
                    with previous.open(encoding="utf-8") as f:
                        seen.update(fingerprint(row) for row in f)
            combined = work / "combined"
            with combined.open("w", encoding="utf-8") as out:
                for y in years:
                    for m in range(1, 13):
                        src = month(a.archive, y, m, block, exact, splitter, work)
                        if not first:
                            with (work / "month").open("w", encoding="utf-8") as inp:
                                inp.writelines(src)
                            tokenize(work / "month", work / "tokens", tok)
                            src = (work / "tokens").open(encoding="utf-8")
                        for row in src:
                            key = fingerprint(row)
                            if key not in seen:
                                seen.add(key)
                                out.write(row)
                        src.close()
                    print("Prepared", y, flush=True)
            if first:
                tokenize(combined, dest, tok)
            else:
                combined.rename(dest)
        check(dest, HASHES[len(parts)])
        parts.append(dest)


def backwards(stream, dest):
    while True:
        lines = list(islice(stream, 16384))
        if not lines:
            break
        dest.write(b"".join(b" ".join(line.split()[::-1]) + b"\n" for line in lines))


def train(a, work):
    parts = [a.parallel, *(a.streams / name for name in SOURCES)]
    if a.original:
        for path, digest in zip(parts, HASHES, strict=True):
            check(path, digest)
    a.output.mkdir(parents=True, exist_ok=True)
    for key in (a.only,) if a.only else ("words", "backward", "pieces"):
        arpa = work / "model.arpa"
        output = a.output / (key + ".klm")
        b = a.tools / "moses/bin"
        cmd = [
            b / "lmplz",
            "-o",
            "5",
            "-S",
            a.memory,
            "-T",
            work,
            "--prune",
            "0",
            "0",
            "1",
            "--arpa",
            arpa,
        ]
        if not a.original:
            cmd.append("--discount_fallback")
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            with process.stdin as pipe:
                for path in parts:
                    with path.open("rb") as src:
                        if key == "words":
                            shutil.copyfileobj(src, pipe, 1 << 20)
                        elif key == "backward":
                            backwards(src, pipe)
                        else:
                            data = work / "input"
                            with data.open("wb") as out:
                                for block in iter(lambda: src.read(1 << 20), b""):
                                    out.write(escape(block))
                            subprocess.run(
                                [a.tools / "bin/fastbpe", "applybpe", work / "pieces", data, a.codes],
                                check=True,
                            )
                            with (work / "pieces").open("rb") as p:
                                shutil.copyfileobj(p, pipe, 1 << 20)
                            (work / "pieces").unlink()
            if process.wait():
                raise RuntimeError("KenLM estimation failed")
        subprocess.run([b / "build_binary", "trie", arpa, output], check=True)
        arpa.unlink()
        if a.original:
            expected = json.loads((Path(__file__).parent / "decoder/expanded.json").read_bytes())
            check(output, expected[output.name][1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tools", type=Path, default=Path("work/tools"))
    p.add_argument("--cache", type=Path, default=Path("work/scorer"))
    p.add_argument("parallel", type=Path, help="The 4,500,966 parallel German targets, tokenized")
    p.add_argument("streams", type=Path)
    commands = p.add_subparsers(dest="command", required=True)
    spec = commands.add_parser("prepare")
    spec.add_argument("archive", type=Path, help="Authorized monthly story exports by year")
    spec.add_argument("history", type=Path, help="WMT16 dev archive for overlap filtering")
    spec.add_argument(
        "reserved", type=Path, help="Files to screen for overlap. Used only for exclusions"
    )
    run = commands.add_parser("train")
    run.add_argument("codes", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--only", choices=["words", "backward", "pieces"])
    run.add_argument("--original", action="store_true", help="Check exact input and output hashes")
    run.add_argument("--memory", default="12G")
    a = p.parse_args()
    a.streams.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.streams) as d:
        (prepare if a.command == "prepare" else train)(a, Path(d))


if __name__ == "__main__":
    main()
