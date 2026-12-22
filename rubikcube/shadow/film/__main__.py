"""Render the verified 24-stroke solve at its original speed."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np

from ..__main__ import run
from ..scene import build_scene
from .camera import ShadowCamera

FPS = 25


def verified_frames(recording):
    frames = []

    def sample(tick, data):
        # Read poses only on the independent replay. Never set a simulated pose.
        if tick % 2 == 0:
            frames.append(SimpleNamespace(xpos=data.xpos.copy(), xmat=data.xmat.copy()))

    report = run(recording, verify=True, strokes=None, capture=sample)
    if not report["solved"] or not report["matches_demo"]:
        raise ValueError("the recording does not match the complete reference solve")
    if len(frames) != 5386:
        raise ValueError(
            "expected release and every other command through the last hold"
        )
    return frames, report


def chapters(turns, count):
    """Seek to the last frame before each physical stroke begins."""
    labels = [(0, "Opening Grip")]
    for i, turn in enumerate(turns, 1):
        labels.append((turn["start"] // 2, f"Turn {i:02d} · {turn['move']}"))
    lines = [";FFMETADATA1"]
    for (start, label), (end, _) in zip(labels, labels[1:] + [(count, "")]):
        lines.extend(
            (
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={start}",
                f"END={end}",
                f"title={label}",
            )
        )
    return "\n".join(lines) + "\n"


def encode(output, frames, camera, turns):
    """Keep an interrupted encode separate from the final file."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with TemporaryDirectory(dir=output.parent) as work:
        movie = Path(work) / "solve.mp4"
        metadata = Path(work) / "chapters.txt"
        metadata.write_text(chapters(turns, len(frames)), encoding="utf8")
        cmd = [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{camera.width}x{camera.height}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-f",
            "ffmetadata",
            "-i",
            str(metadata),
            "-map",
            "0:v:0",
            "-map_chapters",
            "1",
            "-an",
            "-metadata",
            "title=Shadow Hand Opening Solve (Assisted Cube)",
            "-threads",
            "4",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(movie),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i, pose in enumerate(frames):
                image = camera.render(pose, running=i > 0)
                if image.dtype != np.uint8 or image.shape != (
                    camera.height,
                    camera.width,
                    3,
                ):
                    raise ValueError("unexpected RGB frame")
                encoder.stdin.write(image.tobytes())
                if i % 100 == 0:
                    print(f"Rendered {i + 1}/{len(frames)}", flush=True)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg could not encode the video")
        decoded = subprocess.run(
            [ffmpeg, "-v", "error", "-xerror", "-i", str(movie), "-f", "framemd5", "-"],
            check=True,
            capture_output=True,
            text=True,
        )
        if sum(line.startswith("0,") for line in decoded.stdout.splitlines()) != len(
            frames
        ):
            raise RuntimeError("decoded frame count differs from the verified replay")
        movie.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="directory containing motors.npz")
    parser.add_argument(
        "--width", type=int, default=1920, help="multiple of 32, aspect ratio 16:9"
    )
    parser.add_argument(
        "--samples", type=int, default=16, help="lens samples per pixel"
    )
    parser.add_argument("--threads", type=int, default=8, help="CPU rendering threads")
    parser.add_argument("--device", help="optional Warp device such as cuda:0")
    parser.add_argument(
        "--textures",
        type=Path,
        help="optional local uncut clip for hardware surface colours",
    )
    args = parser.parse_args()
    if args.width % 32 or min(args.width, args.samples, args.threads) < 1:
        parser.error(
            "use a positive multiple of 32 for width and positive sample and thread counts"
        )
    output = args.recording / "solve.mp4"
    if output.exists():
        parser.error(f"move the existing {output} before rendering again")
    paint = housing = None
    if args.textures:
        from .textures import first_frame, housing_reference

        paint = first_frame(args.textures)
        housing = housing_reference(args.textures)
    frames, report = verified_frames(args.recording)
    camera = ShadowCamera(
        build_scene().model,
        args.width,
        args.width * 9 // 16,
        samples=args.samples,
        threads=args.threads,
        device=args.device,
        reference=frames[0],
        paint=paint,
        housing=housing,
    )
    encode(output, frames, camera, report["turns"])
    print(f"Wrote {len(frames)} frames at {FPS} fps to {output}")


if __name__ == "__main__":
    main()
