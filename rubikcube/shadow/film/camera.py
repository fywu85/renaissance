"""Headless CPU ray tracing of a Shadow Hand recording, using Embree 3."""

import ctypes
import subprocess
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .geometry import CAMERA, projection
from .hardware import ShadowGeometry


@lru_cache(maxsize=1)
def _library():
    module = find_spec("mitsuba")
    if not module:
        raise RuntimeError("Install mitsuba==3.7.1 for Embree 3.")
    libdir = Path(module.origin).parent
    source = Path(__file__).with_name("studio_cpu.cpp")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "studio.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fopenmp",
                "-fPIC",
                "-shared",
                "-I",
                str(libdir / "include"),
                str(source),
                "-L",
                str(libdir),
                "-lembree3",
                f"-Wl,-rpath,{libdir}",
                "-o",
                str(path),
            ],
            check=True,
        )
        render = ctypes.CDLL(str(path)).studio
    field = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    pixels = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    render.argtypes = [
        field,
        ctypes.c_int,
        field,
        *([ctypes.c_int] * 4),
        pixels,
        field,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        *([ctypes.c_int] * 6),
    ]
    render.restype = ctypes.c_int
    return render


class ShadowCamera:
    def __init__(
        self,
        model,
        width=1920,
        height=1080,
        *,
        lab=True,
        paint=None,
        housing=None,
        reference=None,
        device=None,
        samples=4,
        threads=8,
        shift_down=0,
        extra_rows=0,
    ):
        if min(width, height, samples, threads) < 1:
            raise ValueError("image dimensions, samples and threads must be positive")
        if extra_rows < 0:
            raise ValueError("extra rows cannot be negative")
        self.scene = ShadowGeometry(model, lab)
        self.width, self.height = width, height + extra_rows
        self.sensor_height = height
        self.samples, self.threads = samples, threads
        # Sensor offset in output rows. Lens, focus plane and reference
        # texture coordinates stay fixed when a different solve needs space.
        self.shift_down = shift_down
        self.projection = projection(CAMERA)
        self.uv = np.ascontiguousarray(self.projection, dtype=np.float32)
        self.paint = None
        if paint is not None:
            self.paint = np.ascontiguousarray(paint, dtype=np.uint8)
            if self.paint.shape != (1080, 1920, 3):
                raise ValueError("paint reference must be a 1920x1080 RGB frame")
        self.depth = None
        if self.paint is not None:
            if reference is None:
                raise ValueError("a calibrated pose is required for link textures")
            self.depth = np.zeros((1080, 1920, 3), dtype=np.float32)
            self.origins = reference.xpos.copy()
            self.frames = reference.xmat.reshape(-1, 3, 3).copy()
            self._trace(reference, 1920, 1080, 1, self.uv, bake=True)
        self.colors, self.visibility = self.paint, self.depth
        if housing is not None:
            if self.paint is None or not lab:
                raise ValueError("the measured housing requires the painted lab scene")
            self.colors, self.visibility = housing.apply(self.paint, self.depth)
        self.aperture = 0.0049 if lab else 0.0

        self.gpu = None
        if device is not None:
            from .gpu import WarpCamera

            self.gpu = WarpCamera(device, self.colors, self.visibility)

    def render(self, data, *, running=False, window=None):
        """Render a frame or the half-open pixel bounds (left, top, right, bottom)."""
        if window is not None:
            x0, y0, x1, y1 = window
            if not (0 <= x0 < x1 <= self.width and 0 <= y0 < y1 <= self.height):
                raise ValueError("window must lie inside the frame")
        uv = self.uv
        if self.depth is not None:
            transform = np.tile(np.eye(4), (len(self.origins), 1, 1))
            rot = self.frames @ data.xmat.reshape(-1, 3, 3).transpose(0, 2, 1)
            transform[:, :3, :3] = rot
            transform[:, :3, 3] = self.origins - (rot @ data.xpos[..., None])[..., 0]
            uv = np.ascontiguousarray(self.uv @ transform, dtype=np.float32)
        return self._trace(
            data,
            self.width,
            self.height,
            self.samples,
            uv,
            running=running,
            window=window,
        )

    def _trace(
        self, data, width, height, samples, uv, bake=False, running=False, window=None
    ):
        vertices = np.ascontiguousarray(
            self.scene.vertices(data, running=running), dtype=np.float32
        )
        inverse = np.ascontiguousarray(np.linalg.inv(self.projection), dtype=np.float32)
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        if (
            vertices.shape[1] != 9
            or len(vertices) % 3
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("invalid hardware geometry")
        # Trace the additional rows beyond the original image plane. Normalizing
        # by the taller buffer would stretch the image and change the rays.
        sensor_height = height if bake else self.sensor_height
        if not bake and self.gpu is not None:
            return self.gpu.render(
                vertices,
                inverse,
                width,
                height,
                uv,
                samples,
                self.aperture,
                self.shift_down,
                sensor_height,
                window=window,
            )
        code = _library()(
            vertices,
            len(vertices),
            inverse,
            width,
            height,
            samples,
            self.threads,
            rgb,
            uv,
            None if bake or self.colors is None else self.colors.ctypes.data,
            0 if bake else self.aperture,
            None if bake or self.visibility is None else self.visibility.ctypes.data,
            self.depth.ctypes.data if bake else None,
            0 if bake else self.shift_down,
            sensor_height,
            *(window or (0, 0, width, height)),
        )
        if code:
            raise RuntimeError(f"Embree failed to render with status {code}")
        if window is not None:
            x0, y0, x1, y1 = window
            return rgb[y0:y1, x0:x1]
        return rgb
