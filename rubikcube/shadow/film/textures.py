"""Optional surface colours from a local copy of the original uncut clip."""

import hashlib
import subprocess

import imageio_ffmpeg
import numpy as np

VIDEO_SHA256 = "9b4d59e4d5945477700dd88d5c1dcc463f94260dba3df07fb85c3d146831a659"


def first_frame(path):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != VIDEO_SHA256:
            raise ValueError("expected the measured 1920x1080 uncut source")
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(1080, 1920, 3)


def housing_reference(path):
    """Read the additional fixed-surface samples after first_frame checks the source."""
    from .housing import BOTTOM, LEFT, RIGHT, TOP, housing_survey

    width, height = RIGHT - LEFT, BOTTOM - TOP

    def read(seconds):
        result = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-v",
                "error",
                "-ss",
                str(seconds),
                "-threads",
                "3",
                "-i",
                str(path),
                "-vf",
                f"crop={width}:{height}:{LEFT}:{TOP}",
                "-frames:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            check=True,
            capture_output=True,
        )
        return np.frombuffer(result.stdout, dtype=np.uint8).reshape(height, width, 3)

    return housing_survey(read)
