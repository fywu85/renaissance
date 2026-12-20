"""Export only the pinned WMT14 training split and separate decoder and selector examples."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
from urllib.request import urlopen


REV = "b199e406369ec1b7634206d3ded5ba45de2fe696"
SHARDS = [
    "2bbe0f0c7d53a71dc9e22b8f5406b058da3bc0f587ebd1b04b0675020ec14dcb",
    "94d02ee1d27bd31654e28676a0fb9c0beb485180edecc4a93bb8403919de70df",
    "5192553dd3f9ec0ccb73387784ce2a3be0c407f539d61a30abecd692433dfed0",
]
TEXT = {
    "en": "f6e013e057b65084362e635dedb5e79cc6dcd1f7e3db76b7ae648c554c74baa8",
    "de": "2080bc2b4aef96dc62003d4ec2f3c4710af75852385800d430b17f01d9b64e6f",
}


def verify(path, digest):
    actual = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            actual.update(block)
    if actual.hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def export(folder):
    import pyarrow.parquet as parquet

    folder.mkdir(exist_ok=True, parents=True)
    paths = []
    for i, digest in enumerate(SHARDS):
        path = folder / f"train-{i:05d}-of-00003.parquet"
        if not path.exists():
            url = f"https://huggingface.co/datasets/wmt/wmt14/resolve/{REV}/de-en/{path.name}"
            part = path.with_suffix(".part")
            with urlopen(url, timeout=120) as source, part.open("wb") as output:
                shutil.copyfileobj(source, output, 1 << 20)
            verify(part, digest)
            part.replace(path)
        else:
            verify(path, digest)
        paths.append(path)
    with (folder / "train.en").open("wb") as en, (folder / "train.de").open("wb") as de:
        for path in paths:
            for batch in parquet.ParquetFile(path).iter_batches(8192, columns=["translation"]):
                for language, out in (("en", en), ("de", de)):
                    values = batch.column(0).field(language).to_pylist()
                    out.writelines((re.sub(r"\r\n?|\n", " ", s) + "\n").encode() for s in values)


def pairs(folder):
    with (folder / "train.en").open("rb") as en, (folder / "train.de").open("rb") as de:
        yield from enumerate(zip(en, de, strict=True))


def key(s):
    return " ".join(s.decode().casefold().split())


def usable(en, de):
    return all(0 < len(s.split()) <= 80 and b"|||" not in s for s in (en, de))


def prepare(raw, dest, stride):
    if stride < 1:
        raise ValueError("Expected a positive sampling stride")
    for language, digest in TEXT.items():
        verify(raw / ("train." + language), digest)
    dest.mkdir(parents=True, exist_ok=True)
    earlier = [(a, b) for i, (a, b) in pairs(raw) if i % 1000 == 1 and usable(a, b)]
    used_en, used_de = ({key(row[i]) for row in earlier} for i in (0, 1))

    def save(prefix, samples):
        count = 0
        with (dest / (prefix + ".en")).open("wb") as en, (dest / (prefix + ".de")).open("wb") as de:
            for source, target in samples:
                en.write(source)
                de.write(target)
                count += 1
        print(prefix, count)

    save("fit", earlier)
    save("bitext", ((a, b) for i, (a, b) in pairs(raw)
                    if i % stride == 0 and usable(a, b)
                    and key(a) not in used_en and key(b) not in used_de))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--raw", type=Path, help="Directory of pinned train.en and train.de to reuse")
    p.add_argument("--stride", type=int, default=1)
    args = p.parse_args()
    if args.raw is None:
        args.raw = args.dest / "raw"
        export(args.raw)
    prepare(args.raw, args.dest, args.stride)
