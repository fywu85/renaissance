"""Score an ordered five-synset TSV independently of the classifier."""

import argparse
import csv
import json
import tarfile
from collections import Counter
from hashlib import file_digest, sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path

from scipy.io import loadmat

META = "meta.mat"
TRUTH = "ILSVRC2012_validation_ground_truth.txt"
EXPECTED = {
    META: "e159ee2fe4bcc4d03e7429e7ff35e6ec553b2a901018b559f400a2b0ae117a30",
    TRUTH: "88d44095bd81cb785618db8e72eeb025fa1f646adf359d9b0efbf625244e0df3",
}


def contents(kit):
    if kit.is_dir():
        directory = next(
            (
                p
                for p in (kit, kit / "data", kit / "ILSVRC2012_devkit_t12/data")
                if (p / META).is_file()
            ),
            None,
        )
        if directory is None:
            raise ValueError("Missing extracted validation devkit")
        files = {name: (directory / name).read_bytes() for name in EXPECTED}
    else:
        with kit.open("rb") as f:
            if file_digest(f, "md5").hexdigest() != "fa75699e90414af021442c21a62c3abf":
                raise ValueError("Incorrect official devkit archive")
        with tarfile.open(kit) as tar:
            files = {
                name: tar.extractfile("ILSVRC2012_devkit_t12/data/" + name).read()
                for name in EXPECTED
            }
    if any(sha256(value).hexdigest() != EXPECTED[name] for name, value in files.items()):
        raise ValueError("Incorrect official metadata or validation labels")
    return files


def count_rows(stream, classes, truth):
    reader = csv.reader(stream, delimiter="\t")
    if next(reader, []) != ["image", "top1", "top2", "top3", "top4", "top5"]:
        raise ValueError("Expected the five ordered WNID columns")
    first = fifth = count = 0
    for i, (row, label) in enumerate(zip(reader, truth, strict=True), 1):
        if len(row) != 6 or row[0] != f"ILSVRC2012_val_{i:08d}.JPEG":
            raise ValueError("Missing, reordered, or malformed validation row " + str(i))
        if len(set(row[1:])) != 5 or any(w not in classes for w in row[1:]):
            raise ValueError("Unknown or repeated WNID in row " + str(i))
        correct = [classes[w] == label for w in row[1:]]
        first += correct[0]
        fifth += any(correct)
        count += 1
    return count, first, fifth


def metadata(kit):
    files = contents(kit)
    synsets = loadmat(BytesIO(files[META]), simplify_cells=True)["synsets"]
    leaves = [entry for entry in synsets if not int(entry["num_children"])]
    classes = {x["WNID"]: int(x["ILSVRC2012_ID"]) for x in leaves}
    counts = {x["WNID"]: int(x["num_train_images"]) for x in leaves}
    truth = list(map(int, files[TRUTH].splitlines()))
    if (
        len(leaves) != 1000
        or len(classes) != 1000
        or sum(counts.values()) != 1281167
        or set(classes.values()) != set(range(1, 1001))
        or Counter(truth) != Counter({i: 50 for i in range(1, 1001)})
    ):
        raise ValueError("Invalid validation synsets or image population")
    return classes, counts, truth


def recount(predictions, kit):
    classes, _, truth = metadata(kit)
    with predictions.open("rb") as f:
        checksum = file_digest(f, "sha256").hexdigest()
        f.seek(0)
        with TextIOWrapper(f, encoding="ascii", newline="") as stream:
            n, first, fifth = count_rows(stream, classes, truth)
    return {
        "split": "official ILSVRC2012 validation",
        "images": n,
        "top1_hits": first,
        "top5_hits": fifth,
        "top1_percent": 100 * first / n,
        "top5_percent": 100 * fifth / n,
        "export": checksum,
        "validated_devkit_file_sha256": EXPECTED,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("devkit", type=Path)
    args = p.parse_args()
    print(json.dumps(recount(args.predictions, args.devkit), sort_keys=True))
