"""Rebuild bidirectional eflomal links from case-preserving Moses word sequences."""

import argparse
import hashlib
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

REVISION = "1fe2a43e3667fb2461736ddb48783ab0cf98a171"
SOURCE_SHA = "252d55819ed2767d7211d975942d6e5166f9f179ec17b8ce294e56b65cc521fa"


def build(tools):
    repo = tools / "eflomal"
    if not repo.exists():
        subprocess.run(["git", "init", "-q", repo], check=True)
        subprocess.run(["git", "-C", repo, "fetch", "--depth", "1",
                        "https://github.com/robertostling/eflomal.git", REVISION], check=True)
        subprocess.run(["git", "-C", repo, "checkout", "--detach", REVISION], check=True)
    tip = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    source = (repo / "src/eflomal.c").read_bytes()
    if tip != REVISION or hashlib.sha256(source).hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected eflomal source")
    # One Markov chain per direction, with random streams independent of scheduling.
    seeded = tools / "seeded.c"
    seeded.write_bytes(source.replace(b"random_system_state(&state);",
                                      b"state = UINT64_C(1729) + (uint64_t)reverse;"))
    binary = tools / "seeded"
    subprocess.run(["gcc", "-O3", "-march=x86-64-v3", "-std=gnu99", "-fopenmp", "-I",
                    repo / "src", seeded, "-lm", "-o", binary], check=True)
    return binary


def encode(source, dest):
    vocab = {}
    count = 0
    with source.open("rb") as inp, dest.open("wb") as out:
        out.write(b" " * 29 + b"\n")
        for count, line in enumerate(inp, 1):
            words = line.split()
            if not 1 <= len(words) <= 80:
                raise ValueError(f"Bad length on line {count}")
            ids = []
            for word in words:
                if word not in vocab:
                    vocab[word] = str(len(vocab)).encode()
                ids.append(vocab[word])
            out.write(str(len(ids)).encode() + b" " + b" ".join(ids) + b"\n")
        out.seek(0)
        out.write(f"{count:14d} {len(vocab):14d}\n".encode())
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="Directory containing clean.en and clean.de")
    parser.add_argument("--tools", type=Path, default=Path("work/tools"))
    args = parser.parse_args()
    dest = args.corpus / "aligned.gdfa"
    if dest.exists():
        raise FileExistsError(dest)
    binary = build(args.tools)
    with TemporaryDirectory(dir=args.corpus) as scratch:
        temp = Path(scratch)
        with ProcessPoolExecutor(max_workers=2) as pool:
            lengths = list(pool.map(encode, [args.corpus / f"clean.{x}" for x in ("en", "de")],
                                    [temp / "en", temp / "de"]))
        if not lengths[0] or lengths[0] != lengths[1]:
            raise ValueError("Empty or unpaired corpus")
        fwd, rev = temp / "forward", temp / "reverse"
        subprocess.run([binary, "-s", temp / "en", "-t", temp / "de", "-m", "3", "-n", "1",
                        "-1", "2", "-2", "1", "-3", "2", "-N", "0.2", "-f", fwd, "-r", rev],
                       env={**os.environ, "OMP_NUM_THREADS": "2", "OMP_MAX_ACTIVE_LEVELS": "1"},
                       check=True)
        links = temp / "links"
        with links.open("wb") as out:
            subprocess.run([args.tools / "align/build/atools", "-i", fwd, "-j", rev,
                            "-c", "grow-diag-final-and"], stdout=out, check=True)
        with links.open("rb") as result:
            if sum(1 for _ in result) != lengths[0]:
                raise ValueError("Unexpected alignment count")
        links.rename(dest)


if __name__ == "__main__":
    main()
