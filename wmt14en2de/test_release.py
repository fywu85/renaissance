"""Integrity checks that never need an evaluation set or an installed decoder."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import release


class Checkpoint(unittest.TestCase):
    def test_reference_access(self):
        with patch.object(release, "verify", side_effect=AssertionError("read before guard")):
            for s, flag in (("test", False), ("validation", True), ("fit", True)):
                with self.assertRaises(ValueError):
                    release.check_data(None, s, flag)

    def test_contents_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "a"
            wanted = b"model parameters"
            digest = hashlib.sha256(wanted).hexdigest()
            index = {"a": [len(wanted), digest]}
            with patch.object(release.json, "loads", return_value=index):
                with self.assertRaisesRegex(ValueError, "Missing or changed"):
                    release.verify(root, ["a"])
                path.write_bytes(wanted)
                release.verify(root, ["a"])
                for corrupt in (wanted[:-1], wanted.upper()):
                    path.write_bytes(corrupt)
                    with self.assertRaisesRegex(ValueError, "Missing or changed"):
                        release.verify(root, ["a"])


if __name__ == "__main__":
    unittest.main()
