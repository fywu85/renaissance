"""Recover the expanded evidence bitext and exclude the auxiliary ranking sample."""

import argparse
import hashlib
import html
import re
import shutil
import subprocess
import tarfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import english_tokenizer

# Local archive, member stem and SHA-256 of the original download, in concatenation order.
ARCHIVES = (
    ("europarl.tgz", "europarl-v7.de-en",
     "001422cc6911fe7fa7fd37b321a2d40670ea0b562e2de3d17e229a90efa52f8a"),
    ("commoncrawl.tgz", "commoncrawl.de-en",
     "c7a74e2ea01ac6c920123108627e35278d4ccb5701e15428ffa34de86fa3a9e5"),
    ("news-commentary.tgz", "training-parallel-nc-v11/news-commentary-v11.de-en",
     "cfe8ab047e05043476e498ee765c98e939c7b7d6d294e856344c84476b619d6a"),
)
CLEAN = {
    "en": "68f99a69422d37756e642352db12f69a1a065ff70a10acd768eeb86ef396700b",
    "de": "b1d0cdc667ac3b9490d98aa0a46ea19454e51203ef9b2824e2231268fdda3cfd",
}
NEWS_START = 4_500_966 - 238_843
PUNCT = re.compile(r"[\W_]+")


def check(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    if sha.hexdigest() != expected:
        raise ValueError(f"Unexpected {path.name} digest {sha.hexdigest()}")


def unpack(folder, temp, archives):
    for name, stem, digest in archives:
        archive = folder / name
        check(archive, digest)
        wanted = {Path(stem).name + "." + lang: temp / (name + "." + lang) for lang in ("en", "de")}
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                key = Path(member.name).name
                if key in wanted and member.isfile():
                    with tar.extractfile(member) as inp, wanted.pop(key).open("wb") as out:
                        shutil.copyfileobj(inp, out, 1 << 20)
        if wanted:
            raise ValueError(f"Missing {list(wanted)}")


def prepare(args, temp):
    # Fetch the historical English and German nonbreaking prefixes and tokenizer.
    script = english_tokenizer(args.cache)
    langs = ("en", "de")
    unpack(args.archives, temp, ARCHIVES)

    def tokenize(lang):
        command = ["perl", script, "-q", "-l", lang, "-threads", str(args.jobs)]
        with (temp / f"tok.{lang}").open("wb") as out:
            with subprocess.Popen(command, stdout=out, stdin=subprocess.PIPE) as proc:
                with proc.stdin as pipe:
                    for name, _, _ in ARCHIVES:
                        with (temp / (name + "." + lang)).open("rb") as inp:
                            shutil.copyfileobj(inp, pipe, 1 << 20)
                if proc.wait():
                    raise RuntimeError(f"Could not tokenize {lang}")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(tokenize, langs))
    subprocess.run(["perl", args.tools / "moses/scripts/training/clean-corpus-n.perl",
                    temp / "tok", "de", "en", temp / "clean", "1", "80"], check=True)


def key(line):
    text = unicodedata.normalize("NFKC", html.unescape(line.decode("utf-8"))).casefold()
    return PUNCT.sub("", text)


def pairs(root):
    with (root / "clean.en").open("rb") as en, (root / "clean.de").open("rb") as de:
        yield from zip(en, de, strict=True)


def select(root):
    excluded = set(), set()
    options = []
    for i, (en, de) in enumerate(pairs(root)):
        if i >= NEWS_START or i % 20 == 0:
            excluded[0].add(key(en))
            excluded[1].add(key(de))
        elif i % 97 == 0:
            n, m = len(en.split()), len(de.split())
            if 5 <= n <= 65 and 5 <= m <= 65 and 0.6 <= m / n <= 1.7:
                options.append((hashlib.sha256(en + b"\0" + de).digest(), i, en, de))
    held = set(), set()
    for _, _, en, de in sorted(options):
        a, b = key(en), key(de)
        if a in excluded[0] or b in excluded[1] or a in held[0] or b in held[1]:
            continue
        held[0].add(a)
        held[1].add(b)
        if len(held[0]) == 8192:
            return held
    raise ValueError("Too few disjoint examples")


def partition(root, output):
    for lang, digest in CLEAN.items():
        check(root / ("clean." + lang), digest)
    sources_held, targets_held = select(root)
    count = 0
    with (output / "clean.en").open("xb") as src, (output / "clean.de").open("xb") as tgt:
        for en, de in pairs(root):
            if key(en) not in sources_held and key(de) not in targets_held:
                src.write(en)
                tgt.write(de)
                count += 1
    if count != 4_492_261:
        raise ValueError(f"Unexpected retained count {count}")
    print(f"Retained {count} sentence pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--full", action="store_true", help="Retain all 4,500,966 pairs for decoder training")
    parser.add_argument("--tools", type=Path, default=Path("work/tools"))
    parser.add_argument("--cache", type=Path, default=Path("work/scorer"))
    parser.add_argument("--jobs", type=int, default=8, help="Tokenizer threads per language")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    with TemporaryDirectory(dir=args.output) as folder:
        prepare(args, Path(folder))
        if args.full:
            for lang, digest in CLEAN.items():
                path = Path(folder) / ("clean." + lang)
                check(path, digest)
                path.rename(args.output / path.name)
        else:
            partition(Path(folder), args.output)


if __name__ == "__main__":
    main()
