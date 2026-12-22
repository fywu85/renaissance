"""Rebuild the historical truecaser and the three parallel German domain texts."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from corpus import ARCHIVES, check, unpack

REVISION = "4ea250e1fe419e12d1dc82dad9993db7548e9dca"
RELEASE = (
    (
        "training-parallel-europarl-v7.tgz",
        "europarl-v7.de-en",
        "0224c7c710c8a063dfd893b0cc0830202d61f4c75c17eb8e31836103d27d96e7",
    ),
    ARCHIVES[1],
    (
        "training-parallel-nc-v9.tgz",
        "news-commentary-v9.de-en",
        "cb8953f292298e6877ae433c98912b927cb0766b303f4540512ddd286c748485",
    ),
)
ENV = {**os.environ, "LC_ALL": "C", "PERL_HASH_SEED": "0", "PERL_PERTURB_KEYS": "0"}


def prepare(args, temp):
    tip = subprocess.check_output(["git", "-C", args.moses, "rev-parse", "HEAD"], text=True)
    if tip.strip() != REVISION:
        raise ValueError(f"Use Moses {REVISION}")
    scripts = args.moses / "scripts"
    skip = json.loads(Path(__file__).with_name("training_exclusions.json").read_bytes())
    unpack(args.archives, temp, RELEASE)

    def process(lang):
        raw, tok, pairs = [temp / (name + "." + lang) for name in ("raw", "tok", "pairs")]
        case = (args.output if lang == "de" or args.bilingual else temp) / ("truecase." + lang)
        with raw.open("wb") as out:
            for name, stem, _ in RELEASE:
                dropped = set(skip[stem])
                with (temp / (name + "." + lang)).open("rb") as data:
                    for i, line in enumerate(data):
                        if i not in dropped:
                            out.write(line.rstrip(b"\r\n") + b"\n")
        if lang == "de":
            check(raw, "82858dd8800dee534373c2a9fe766be9d563553f9f50053b1207b44b3c468c47")
        with raw.open("rb") as src, tok.open("wb") as out:
            subprocess.run(
                [
                    "perl",
                    scripts / "tokenizer/tokenizer.perl",
                    "-a",
                    "-q",
                    "-l",
                    lang,
                    "-threads",
                    str(args.jobs),
                    "-lines",
                    "2000",
                ],
                stdin=src,
                stdout=out,
                env=ENV,
                check=True,
            )
        subprocess.run(
            ["perl", scripts / "recaser/train-truecaser.perl", "--model", case, "--corpus", tok],
            check=True,
            env=ENV,
        )
        with tok.open("rb") as src, pairs.open("wb") as out:
            subprocess.run(
                ["perl", scripts / "recaser/truecase.perl", "--model", case],
                stdin=src,
                stdout=out,
                check=True,
                env=ENV,
            )

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(process, ("en", "de")))
    subprocess.run(
        [
            "perl",
            scripts / "training/clean-corpus-n.perl",
            temp / "pairs",
            "en",
            "de",
            temp / "clean",
            "1",
            "80",
            temp / "retained.ids",
        ],
        check=True,
        env=ENV,
    )
    if args.bilingual:
        # Tag the original cased words on precisely the lines accepted after truecasing.
        with (
            (temp / "retained.ids").open() as ids,
            (temp / "tok.de").open("rb") as tok,
            (args.output / "cased.de").open("wb") as out,
        ):
            wanted = int(next(ids))
            for i, row in enumerate(tok, 1):
                if i == wanted:
                    out.write(row)
                    wanted = int(next(ids, "-1"))
            if wanted != -1:
                raise ValueError("Cased German and retained lines differ")
        (temp / "clean.en").rename(args.output / "clean.en")
    # Cleaning preserves order, so split the accepted stream at the recorded domain counts.
    counts = {"europarl": 1884032, "commoncrawl": 2374428, "news-commentary": 200010}
    hashes = json.loads(Path(__file__).with_name("reference.json").read_bytes())
    check(args.output / "truecase.de", hashes["models"]["truecase.de"])
    with (temp / "clean.de").open("rb") as lines:
        for domain, n in counts.items():
            name = domain + ".de"
            with (args.output / name).open("wb") as out:
                for _ in range(n):
                    out.write(next(lines))
            check(args.output / name, hashes["domains"][name])
        if lines.read(1):
            raise ValueError("More German sentences than expected")
    if args.bilingual:
        (temp / "clean.de").rename(args.output / "clean.de")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--bilingual",
        action="store_true",
        help="Retain both sides, truecasers and cased German for the factored search",
    )
    p.add_argument("--moses", type=Path, default=Path("work/tools/period"))
    p.add_argument("--jobs", type=int, default=4, help="Tokenizer threads per language")
    args = p.parse_args()
    args.output.mkdir(parents=True)
    with TemporaryDirectory(dir=args.output) as scratch:
        prepare(args, Path(scratch))
