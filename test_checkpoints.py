"""Exercise interruption and integrity handling with tiny offline checkpoints."""

import hashlib
import io
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from checkpoints import fetch, install


def record(data):
    return [len(data), hashlib.sha256(data).hexdigest()]


class CheckpointTest(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()

    def test_resume_after_network_failure(self):
        blobs = [b"abc", b"defghi", b"789"]
        data = b"".join(blobs)
        pieces = [[str(i), *record(b), i] for i, b in enumerate(blobs)]
        entry = dict(
            path="a/model", size=len(data), sha256=record(data)[1], parts=pieces
        )
        writes = []

        def download(asset, target):
            i = asset[-1]
            writes.append(i)
            if writes == [0, 1]:
                raise ConnectionError("interrupted")
            target.write_bytes(blobs[i])

        with self.assertRaises(ConnectionError):
            install(self.root, [entry], download, 1)
        path = self.root / entry["path"]
        self.assertFalse(path.exists())
        partial = path.with_name("model.partial")
        partial.write_bytes(partial.read_bytes() + b"xxxxxx")
        install(self.root, [entry], download, 1)
        install(self.root, [entry], download, 1)
        self.assertEqual(writes, [0, 1, 1, 2])
        self.assertEqual(path.read_bytes(), data)
        self.assertFalse(partial.exists())
        install(self.root, [entry], None, 1)
        path.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            install(self.root, [entry], download, 1)
        self.assertEqual(path.read_bytes(), b"changed")

    def test_retry_part_and_discard_truncated_reply(self):
        replies = [TimeoutError(), io.BytesIO(b"x"), io.BytesIO(b"abc")]
        with (
            patch("checkpoints.urlopen", side_effect=replies),
            patch("checkpoints.time.sleep"),
        ):
            fetch(["part", *record(b"abc"), 1], self.root / "part", "v1", False)
        self.assertEqual((self.root / "part").read_bytes(), b"abc")

    def test_hash_mismatch_in_download(self):
        with patch("checkpoints.urlopen", return_value=io.BytesIO(b"xxx")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                fetch(["weights", *record(b"abc"), 1], self.root / "chunk", "v1", False)

    def test_archives_accept_only_expected_regular_files(self):
        def archive(asset, dest):
            with tarfile.open(dest, "w") as tar:
                info = tarfile.TarInfo("sub/file")
                if asset == "link":
                    info.type = tarfile.SYMTYPE
                    info.linkname = "../alien"
                else:
                    info.size = 3
                tar.addfile(info, io.BytesIO(b"abc"))

        files = {"sub/file": record(b"abc")}
        for names in (files, {"../outside": record(b"abc")}):
            with self.assertRaises(ValueError):
                install(self.root, [{"tar": "link", "files": names}], archive, 1)
        self.assertFalse((self.root / "sub/file").exists())
        entry = {"tar": "regular", "files": files}
        install(self.root, [entry], archive, 1)
        install(self.root, [entry], None, 1)
        self.assertEqual((self.root / "sub/file").read_bytes(), b"abc")
