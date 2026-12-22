"""Classify images with Fisher vectors + patch kernels."""

import argparse
import sys
import time
from contextlib import closing, nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from calibration import Calibration, evidence
from front import Front
from gallery import Gallery
from images import Images
from weights import Weights


class Classifier:
    def __init__(self, checkpoint, db, head):
        self.head = head
        self.gallery = Gallery(checkpoint)
        if list(self.head.words) != list(db.words) or not np.array_equal(
            self.gallery.words, self.head.words
        ):
            raise ValueError("Different class orders")
        self.front = Front(checkpoint, db)

    def batch(self, photos):
        """Extract each query independently and share one pass over the reference bank."""
        records = [self.front(blob) for _, blob in photos]
        responses = self.gallery.project(np.stack([row[0] for row in records]))
        for (name, _), (q, v, h, s, p), values in zip(photos, records, responses, strict=True):
            support = self.gallery.measurements(q, values)
            features = evidence(v, h, s, p, support, self.gallery.weights)
            yield name, self.head.predict(features)


def batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def run(args):
    start = time.monotonic()
    weights = Weights(args.weights, expected=args.manifest_sha256)
    head = Calibration(weights, args.refit)
    output = args.output.open("x", encoding="utf8") if args.output else nullcontext(sys.stdout)
    with (
        output as stream,
        closing(Images(args.archives, args.index, head.words, args.validation)) as db,
    ):
        if args.validation:
            source = (
                (f"ILSVRC2012_val_{i:08d}.JPEG", db.validation(i))
                for i in range(args.first, args.last + 1)
            )
        else:
            source = ((p.name, p.read_bytes()) for p in args.images)
        model = Classifier(weights, db, head)
        print("image", "top1", "top2", "top3", "top4", "top5", sep="\t", file=stream)
        n = 0
        for batch in batches(source, args.batch):
            for name, predictions in model.batch(batch):
                print(name, *predictions, sep="\t", file=stream)
                n += 1
            stream.flush()
            print(f"{n} images in {time.monotonic() - start:.1f}s", file=sys.stderr, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-sha256", help="Digest printed by train.py for a local fit")
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--archives", required=True, type=Path)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--refit", type=Path)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--validation", action="store_true")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--last", type=int, default=50000)
    p.add_argument("--output", type=Path)
    p.add_argument("images", nargs="*", type=Path)
    a = p.parse_args()
    if a.batch < 1 or bool(a.images) == a.validation or not 1 <= a.first <= a.last <= 50000:
        p.error("Choose image files or --validation, with a positive batch size and valid range")
    if not a.validation and (
        (a.first, a.last) != (1, 50000) or any(set("\r\n\t") & set(p.name) for p in a.images)
    ):
        p.error("Ranges are for validation. Image names must be single TSV fields.")
    torch.set_num_threads(1)
    with torch.inference_mode(), threadpool_limits(1):
        run(a)


if __name__ == "__main__":
    main()
