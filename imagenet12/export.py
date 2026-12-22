"""Extract a data-only subset of the pinned CPU checkpoint and verify its contents."""

import argparse
import hashlib
import json
import os
import shutil
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np

import calibration
from weights import EXPORT_SHA256, Weights

A = "artifacts/classical-studies/"
R = "results/classical-studies/"
P = A + "official-decision-profiles/"
T = A + "conditional-full-score-margin-transfer/"

# NPZ members used in prediction. Files used in full are copied byte for byte.
MEMBERS = {
    T + "margin-weights.npz": "width genuine",
    T + "templates/reference-profiles.npz": "order labels",
    A + "disagreement-arbiter/coefficients.npz": "photo_and_ranks",
    P + "binary-fisher/fisher-statistics.npz": "center transform",
    P + "binary-fisher/opponent-statistics.npz": "center transform",
    P + "binary-fisher/opponent-basis.npz": "basis offset",
    P + "binding/conditional-color.npz": "means variances",
    P + "binding/routing.npz": "sift_center sift_projection color_center color_projection",
    P
    + "gaussians/dictionary.npz": "sift_means sift_variances sift_priors child_means child_variances child_prob",
    P + "reference-profiles.npz": "order labels",
    P + "sketch/normalization.npz": "mean scale",
    A + "official-direct-photo-vote/gallery.npz": "s n",
    R + "nested-grams/dictionary.npz": "sift_axes sift_center color_axes color_center",
    R
    + "patch-metric/dictionary.npz": "sift_axes sift_center color_axes color_center centers sigma temp learned_M learned_mean",
}
OMIT = {
    P + "convrfm/deep_first.npz",
    P + "convrfm/one_fixed.npz",
    P + "pairs/pair-distribution.npz",
    R + "pooled-orientations/working/base.npz",
}
SETTINGS = {R + k + "/model.json" for k in ("prototype-fusion", "full-directions")}


def inventory(cp):
    # Membership is fixed by the signed-off source manifest digest in weights.py.
    return sorted(({k for k in cp.files if k.endswith((".npy", ".npz"))} - OMIT) | SETTINGS)


def canonical(data):
    return (
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def settings(key, d):
    if key == R + "full-directions/model.json":
        return {"scales": d["scales"], "head": {k: d["head"][k] for k in ("arm", "weights")}}
    if key != R + "prototype-fusion/model.json":
        raise ValueError("Unexpected settings")
    support = {k: d["support"][k] for k in ("pooled", "complete", "adaptive", "mean", "joint")}
    return dict(classes=d["classes"], counts=d["counts"], support=support)


def select(source, names):
    """Copy only the named NPY payloads. Fix metadata for a reproducible ZIP."""
    buf = BytesIO()
    with ZipFile(source) as old, ZipFile(buf, "w") as new:
        for name in names.split():
            z = ZipInfo(name + ".npy")
            z.create_system = 3
            z.external_attr = 0o600 << 16
            new.writestr(z, old.read(z.filename))
    return buf.getvalue()


def converted(cp):
    """Yield a canonical catalog entry and optional replacement content."""
    for key in inventory(cp):
        data = None
        if cp.files[key]["sha256"] == calibration.FIT_SHA256:
            key = "calibration.npz"
            buf = BytesIO()
            np.savez(buf, **calibration.parameters(cp))
            data = buf.getvalue()
        elif key in SETTINGS:
            data = canonical(settings(key, cp.json(key)))
        elif key in MEMBERS:
            data = select(cp.file(key), MEMBERS[key])
        if data is None:
            entry = cp.files[key]
        else:
            entry = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        yield key, entry, data
        del data


def verify(cp):
    keys = sorted(cp.files) if cp.portable else inventory(cp)
    for i, key in enumerate(keys, 1):
        cp.file(key)
        if i % 25 == 0 or i == len(keys):
            print(f"Verified {i}/{len(keys)}", flush=True)
    catalog = cp.files if cp.portable else {k: r for k, r, _ in converted(cp)}
    expected = cp.checksum if cp.portable else EXPORT_SHA256
    if hashlib.sha256(canonical({"files": catalog})).hexdigest() != expected:
        raise ValueError("Different data-only inventory")
    print(f"{sum(t['bytes'] for t in catalog.values()):,} parameter bytes")


def export(cp, dest, link):
    """A partial directory has no manifest and cannot be used for prediction."""
    if cp.portable:
        raise ValueError("Expected the original CPU checkpoint as input")
    dest.mkdir(parents=True, exist_ok=False)
    files = {}
    for key, record, data in converted(cp):
        path = dest / key
        path.parent.mkdir(parents=True, exist_ok=True)
        if data is not None:
            path.write_bytes(data)
        elif link:
            # Check these immutable files on first use at the destination.
            os.link(cp.source(key)[0], path)
        else:
            shutil.copyfile(cp.file(key), path)
        files[key] = record
        if len(files) % 25 == 0:
            print(f"Exported {len(files)} files", flush=True)
    manifest = canonical({"files": files})
    if hashlib.sha256(manifest).hexdigest() != EXPORT_SHA256:
        raise ValueError("Different portable parameter inventory")
    (dest / "MANIFEST.json").write_bytes(manifest)
    print(f"{len(files)} files + manifest. Run the check command on the destination.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("export")
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--link",
        action="store_true",
        help="Hard-link unmodified files. Both trees must stay read-only.",
    )
    p = sub.add_parser("check")
    p.add_argument("source", type=Path)
    p.add_argument("--manifest-sha256", help="Digest printed by train.py for a local fit")
    args = parser.parse_args()
    cp = Weights(args.source, expected=getattr(args, "manifest_sha256", None))
    if args.action == "check":
        verify(cp)
    else:
        export(cp, args.destination, args.link)


if __name__ == "__main__":
    main()
