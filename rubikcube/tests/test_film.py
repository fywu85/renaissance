"""Optional smoke test for the separate camera and encoder."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from shadow.physics import ForwardModel
from shadow.release import release
from shadow.scene import build_scene


@unittest.skipUnless(
    importlib.util.find_spec("mitsuba") and importlib.util.find_spec("imageio_ffmpeg"),
    "requires optional video dependencies",
)
class VideoTest(unittest.TestCase):
    def test_render_and_decode(self):
        from shadow.film.__main__ import ShadowCamera, chapters, encode

        model = ForwardModel(build_scene())
        data = release(model)
        initial = data.qpos.copy()
        camera = ShadowCamera(model.m, 320, 180, samples=1, threads=2)
        rgb = camera.render(data)
        self.assertEqual(rgb.shape, (180, 320, 3))
        self.assertGreater(rgb.std(), 20)
        turns = [{"move": "L'", "start": 3}]
        self.assertIn("START=1\nEND=3\ntitle=Turn 01 · L'", chapters(turns, 3))
        with tempfile.TemporaryDirectory() as folder:
            movie = Path(folder) / "solve.mp4"
            encode(movie, [data] * 3, camera, turns)
            self.assertGreater(movie.stat().st_size, 1000)
        np.testing.assert_array_equal(data.qpos, initial)
