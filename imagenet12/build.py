"""Build the CPU operators with the original VLFeat 0.9.21 sources on Linux x86-64."""

import argparse
import hashlib
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIGEST = "8cbf686fd008e3d119c3a0986ffd06e4c3d9448b6f4721a9cc9bb4964c82ff55"


def build(archive):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the original VLFeat 0.9.21 source distribution")
    folder = ROOT / ".build"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as stage:
        tmp = Path(stage)
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        src = tmp / "vlfeat-0.9.21"
        subprocess.run(
            [
                "make",
                "-s",
                "-j4",
                "dll",
                "ARCH=glnxa64",
                "DISABLE_OPENMP=yes",
                "MEX=",
                "MKOCTFILE=",
            ],
            cwd=src,
            check=True,
        )
        lib = src / "bin/glnxa64"
        so = tmp / "image.so"
        subprocess.run(
            [
                os.environ.get("CC", "cc"),
                "-std=c11",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                "-I",
                src,
                ROOT / "native/dense.c",
                ROOT / "native/dual.c",
                ROOT / "native/keypoint_sift.c",
                ROOT / "native/batched_fisher.c",
                ROOT / "native/component_normalization.c",
                "-L",
                lib,
                "-lvl",
                "-lm",
                "-Wl,-rpath,$ORIGIN",
                "-o",
                so,
            ],
            check=True,
        )
        for path in (lib / "libvl.so", so):
            os.replace(path, folder / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    build(parser.parse_args().archive)
