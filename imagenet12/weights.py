"""Read a pinned numerical model or an explicitly identified local training result. No pickles or model code."""

import hashlib
import json
from pathlib import Path

import numpy as np

MANIFEST_SHA256 = "ae99a77e2848b6b45c20c7d6704f79bdab3468680fc0e6d847c4e51b11fb98e8"

EARLIER_SHA256 = "2c83a8606ec5f554b9fc9a4d81b3a7be22ccc3180f54d918eaab6fe7723f9ca6"
EXPORT_SHA256 = "5680c068ee448f748ee56a6945ba8005ca6f0e0315091632bede51a9444c4023"


class Weights:
    def __init__(self, folder, expected=None):
        self.path = Path(folder).resolve()
        manifest = (self.path / "MANIFEST.json").read_bytes()
        checksum = hashlib.sha256(manifest).hexdigest()
        self.checksum = checksum
        if expected is not None and checksum != expected:
            raise ValueError("Local manifest SHA-256 mismatch")
        self.portable = checksum != MANIFEST_SHA256
        if self.portable and checksum not in (EXPORT_SHA256, EARLIER_SHA256, expected):
            raise ValueError("Expected the frozen ImageNet model manifest")
        self.files = json.loads(manifest)["files"]
        self.checked = {}

    def source(self, key):
        """Validate the path and size. Hard links share verification with their destination."""
        if Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError("Unexpected parameter path")
        path = self.path / key
        record = self.files[key]
        st = path.stat()
        signature = st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns
        if (
            path.suffix not in (".npy", ".npz", ".json", ".gz", ".tsv")
            or path.is_symlink()
            or not path.resolve().is_relative_to(self.path)
            or st.st_size != record["bytes"]
            or signature != self.checked.get(key, signature)
        ):
            raise ValueError(f"Invalid or changed parameter file {key}")
        return path, record, signature

    def file(self, key):
        path, record, signature = self.source(key)
        if key not in self.checked:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError(f"Checksum mismatch in {key}")
            self.checked[key] = signature
        return path

    def json(self, key):
        return json.loads(self.file(key).read_bytes())

    def array(self, key):
        return np.load(self.file(key), mmap_mode="r", allow_pickle=False)

    def arrays(self, key):
        with np.load(self.file(key), allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
