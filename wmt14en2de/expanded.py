"""Pack the large ensemble's named measurements in the order used by the selector."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import guard

SHARED = """
length index end_gap old new change old_chars old_upper insert delete first last repeat_old
""".split()
VARYING = """
new_chars new_upper repeat_new reordered introduced unseen overlap ways duplicates
block_strength block_source_size block_old_score block_new_score block_after_count
relative_direct relative_inverse relative_joint mean_gain mean_metric_gain mean_unigram
mean_bigram mean_trigram mean_fourgram static_relative conditional_relative conditional_reverse
conditional_smallest conditional_covered slot_english_odds slot_german_odds slot_relaxed_src_gain
slot_relaxed_src_loss mutual_mass mutual_odds mutual_src_gain mutual_src_loss mutual_rest_gain
mutual_rest_loss historical_metric_gain historical_unigram historical_fourgram
other_metric_gain other_unigram other_fourgram
""".split()
for direction in ("forward", "reverse", "small", "news"):
    SHARED.extend(f"{direction}_{s}" for s in ("old_sum", "old_lowest", "unknown"))
    VARYING.extend(f"{direction}_{s}" for s in ("change", "corrected", "new_lowest", "following"))


def pack(folder, split, final_eval=False):
    guard(split, final_eval)

    def load(name):
        return np.load(folder / (name + ".npy"), mmap_mode="r", allow_pickle=False)

    names = json.loads((folder / "columns.json").read_text())
    evidence = load("measurements")
    n = len(evidence)
    risk = load("risk").reshape(n, 2, 4, 8)
    local = load("local").reshape(n, 2, 4, 8)
    if len(names) != len(set(names)) or len(names) != evidence.shape[1]:
        raise ValueError("Each measurement needs a unique name")

    def select(columns):
        return np.ascontiguousarray(evidence[:, [names.index(k) for k in columns]], "f")

    coord = select(["index", "old", "new"])
    if not np.array_equal(coord, coord.astype("i")):
        raise ValueError("Noninteger coordinates")
    # Risk columns 0, 1 and 4 are count, expected support and unanimous support.
    votes = risk[:, :, :, [0, 1, 4]].reshape(n, 24)
    values = dict(schema=np.array("expanded-25-84-28-28"), offset=load("offset"),
                  coord=coord.astype("i"), valid=load("valid"), counts=risk[:, :, :, 0].astype("i"),
                  shared=select(SHARED), varying=np.column_stack((select(VARYING), votes)),
                  before=np.ascontiguousarray(local[:, 0, :, 1:].reshape(n, 28)),
                  after=np.ascontiguousarray(local[:, 1, :, 1:].reshape(n, 28)))
    if split == "fit":
        values.update(base=load("base"), labels=load("labels"))
    elif any((folder / (name + ".npy")).exists() for name in ("base", "labels")):
        raise ValueError("Unexpected supervision in prediction input")
    np.savez(folder / "features.npz", **values)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=["fit", "validation", "test", "input"])
    p.add_argument("folder", type=Path)
    p.add_argument("--final-eval", action="store_true")
    args = p.parse_args()
    pack(args.folder, args.split, args.final_eval)
