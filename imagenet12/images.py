"""Verify and index the unmodified training and validation tar files without unpacking them."""

import argparse
import hashlib
import os
import re
import tarfile
from pathlib import Path

import numpy as np

from score import metadata

DEVKIT = "ILSVRC2012_devkit_t12.tar.gz"
ARCHIVES = {
    "train": ("ILSVRC2012_img_train.tar", "1d675b47d978889d74fa0da5fadfb00e"),
    "val": ("ILSVRC2012_img_val.tar", "29b22e2961454d5413ddabcf34fc5622"),
}


def members(tar, expression, end):
    """Absolute byte ranges of JPEGs, sorted by their numeric IDs."""
    rows = []
    pattern = re.compile(expression)
    for member in tar:
        if member.isdir():
            continue
        match = pattern.fullmatch(Path(member.name).name)
        if (
            not member.isfile()
            or not match
            or member.size <= 0
            or member.offset_data + member.size > end
        ):
            raise ValueError(f"Unexpected tar member {member.name}")
        rows.append((int(match[1]), member.offset_data, member.size))
    rows = np.asarray(sorted(rows), dtype=np.int64).reshape(-1, 3)
    if not len(rows) or np.any(np.diff(rows[:, 0]) == 0):
        raise ValueError("Missing or duplicate image IDs")
    return rows


def training(path, counts):
    with tarfile.open(path, "r:") as outer:
        files = [m for m in outer if m.isfile()]
    nested = {m.name.removeprefix("./"): m for m in files}
    if len(files) != len(nested) or set(nested) != {w + ".tar" for w in counts}:
        raise ValueError("Training classes disagree with devkit")
    # Opening a tar at the current position keeps offsets absolute in the outer file.
    groups = []
    with path.open("rb", buffering=4 << 20) as stream:
        for wnid in sorted(counts):
            part = nested[wnid + ".tar"]
            stream.seek(part.offset_data)
            with tarfile.open(fileobj=stream, mode="r:") as inner:
                block = members(inner, wnid + r"_(\d+)\.JPEG", part.offset_data + part.size)
            if len(block) != counts[wnid]:
                raise ValueError(f"Incorrect training count for {wnid}")
            groups.append(block)
    return np.concatenate(groups)


def prepare(root):
    _, counts, truth = metadata(root / DEVKIT)
    for filename, expected in ARCHIVES.values():
        print(f"Checking {filename}", flush=True)
        with (root / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != expected:
                raise ValueError(f"Original archive checksum mismatch for {filename}")
    train = training(root / ARCHIVES["train"][0], counts)
    path = root / ARCHIVES["val"][0]
    with tarfile.open(path, "r:") as val:
        rows = members(val, r"ILSVRC2012_val_(\d{8})\.JPEG", path.stat().st_size)
    if not np.array_equal(rows[:, 0], np.arange(1, len(truth) + 1)):
        raise ValueError("Missing validation IDs")
    return dict(
        train_ids=train[:, 0],
        indptr=np.cumsum([0] + [counts[w] for w in sorted(counts)]),
        train_offset=train[:, 1],
        train_size=train[:, 2],
        val_offset=rows[:, 1],
        val_size=rows[:, 2],
    )


class Images:
    """Random access by the model's training names or one-based validation number."""

    def __init__(self, root, index, words, validation=False):
        self.words = list(words)
        self.number = {w: i for i, w in enumerate(self.words)}
        with np.load(index, allow_pickle=False) as f:
            self.rows = {k: f[k] for k in f.files}
        # Pin the devkit-verified class order and byte index. Inference never reads the devkit.
        expected = "0238cd4e860aec66e9ff7df72ce4d01667e78e99545876ca40478be6a5563f7e"
        digest = hashlib.sha256("\n".join(self.words).encode("ascii"))
        for key in sorted(self.rows):
            a = self.rows[key]
            if a.ndim != 1 or a.dtype.kind != "i" or a.dtype.itemsize != 8:
                raise ValueError("Expected signed int64 index vectors")
            digest.update(np.ascontiguousarray(a, dtype="<i8").tobytes())
        if digest.hexdigest() != expected:
            raise ValueError("Unexpected class order or archive index. Run images.py again.")
        self.streams = {}
        try:
            for split, (filename, _) in ARCHIVES.items():
                if split == "val" and not validation:
                    continue
                path = root / filename
                offsets, sizes = self.rows[split + "_offset"], self.rows[split + "_size"]
                if (
                    offsets.shape != (1281167 if split == "train" else 50000,)
                    or offsets.shape != sizes.shape
                    or offsets.min() < 0
                    or sizes.min() < 1
                    or np.any(offsets + sizes > path.stat().st_size)
                ):
                    raise ValueError(f"Invalid byte ranges in {split}")
                self.streams[split] = path.open("rb")
        except BaseException:
            self.close()
            raise

    def _read(self, split, row):
        size = int(self.rows[split + "_size"][row])
        offset = int(self.rows[split + "_offset"][row])
        data = os.pread(self.streams[split].fileno(), size, offset)
        if len(data) != size:
            raise OSError(f"Short read for {split} row {row}")
        return data

    def training_row(self, i):
        if not 0 <= i < len(self.rows["train_ids"]):
            raise IndexError(i)
        return self._read("train", i)

    def train(self, name):
        match = re.fullmatch(r"train/(n\d{8})/\1_(\d+)\.JPEG", name)
        if not match:
            raise KeyError(name)
        i = self.number[match[1]]
        first, last = self.rows["indptr"][i : i + 2]
        ids = self.rows["train_ids"][first:last]
        value = int(match[2])
        pos = ids.searchsorted(value)
        if pos >= len(ids) or ids[pos] != value:
            raise KeyError(name)
        return self._read("train", first + pos)

    def validation(self, number):
        if not 1 <= number <= 50000:
            raise IndexError(number)
        return self._read("val", number - 1)

    def close(self):
        for stream in self.streams.values():
            stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    if args.index.exists():
        parser.error("Use a new index path")
    result = prepare(args.archives)
    with args.index.open("xb") as out:
        np.savez(out, **result)
    print("Indexed 1,281,167 training and 50,000 validation images in 1,000 synsets.")
