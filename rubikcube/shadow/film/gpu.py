"""CUDA acceleration of the same camera and material evaluation via Warp."""

from pathlib import Path

import numpy as np
import warp as wp

# Native snippets let both backends share the calibrated optics and shading.
# Mesh queries use a BVH kept close to the current articulated pose.
_SHADER = (
    "#define SHADOW_CUDA\n"
    + Path(__file__).with_name("studio_light.h").read_text()
    + "\n#undef SHADOW_CUDA\n"
)


@wp.func_native(
    _SHADER
    + """
    Studio tracer{scene};
    Studio::Camera camera{inverse.data};
    Studio::Capture paint{uv.data, textured ? colors.data : nullptr, visibility.data, nullptr};
    const auto* v=reinterpret_cast<const Studio::Vertex*>(vertices.data);
    auto c=tracer.render(v,camera,paint,x,y,width,height,samples,aperture);
    return wp::vec3(c.x,c.y,c.z);
"""
)
def _pixel(
    scene: wp.uint64,
    vertices: wp.array(dtype=float),
    inverse: wp.array(dtype=float),
    uv: wp.array(dtype=float),
    colors: wp.array(dtype=wp.uint8),
    visibility: wp.array(dtype=float),
    x: int,
    y: int,
    width: int,
    height: int,
    samples: int,
    aperture: float,
    textured: int,
) -> wp.vec3: ...


@wp.func_native(
    _SHADER
    + """
    Studio::develop(x,y,width,height,aperture,reinterpret_cast<Studio::V*>(image.data),pixels.data);
"""
)
def _encode(
    image: wp.array(dtype=wp.vec3),
    pixels: wp.array(dtype=wp.uint8),
    x: int,
    y: int,
    width: int,
    height: int,
    aperture: float,
): ...


@wp.kernel(enable_backward=False)
def _trace(
    scene: wp.uint64,
    vertices: wp.array(dtype=float),
    inverse: wp.array(dtype=float),
    uv: wp.array(dtype=float),
    colors: wp.array(dtype=wp.uint8),
    visibility: wp.array(dtype=float),
    width: int,
    height: int,
    samples: int,
    aperture: float,
    textured: int,
    shift_down: int,
    left: int,
    top: int,
    film: wp.array(dtype=wp.vec3),
):
    row, col = wp.tid()
    y = top + row
    x = left + col
    film[y * width + x] = _pixel(
        scene,
        vertices,
        inverse,
        uv,
        colors,
        visibility,
        x,
        y + shift_down,
        width,
        height,
        samples,
        aperture,
        textured,
    )


@wp.kernel(enable_backward=False)
def _develop(
    image: wp.array(dtype=wp.vec3),
    width: int,
    height: int,
    aperture: float,
    left: int,
    top: int,
    pixels: wp.array(dtype=wp.uint8),
):
    y, x = wp.tid()
    _encode(image, pixels, left + x, top + y, width, height, aperture)


class WarpCamera:
    def __init__(self, device, pixels, depth):
        self.device = wp.get_device(device)
        self.colors = wp.array(
            pixels.ravel() if pixels is not None else np.zeros(1, np.uint8),
            dtype=wp.uint8,
            device=self.device,
        )
        self.textured = int(pixels is not None)
        self.visibility = wp.array(
            depth.ravel() if depth is not None else np.zeros(1, np.float32),
            dtype=float,
            device=self.device,
        )
        self.mesh = None

    def render(
        self,
        vertices,
        inverse,
        width,
        height,
        uv,
        samples,
        aperture,
        shift_down,
        sensor_height,
        *,
        window=None,
    ):
        # Trace in full sensor coordinates so lens rays and sample seeds
        # match a complete frame. Include the 12 px lens scatter kernel.
        x0, y0, x1, y1 = window if window is not None else (0, 0, width, height)
        left, top = max(0, x0 - 12), max(0, y0 - 12)
        right, bottom = min(width, x1 + 12), min(height, y1 + 12)
        with wp.ScopedDevice(self.device):
            pos = np.ascontiguousarray(vertices[:, :3], dtype=np.float32)
            if self.mesh is None:
                self.points = wp.array(pos, dtype=wp.vec3)
                self.indices = wp.array(
                    np.arange(len(pos), dtype=np.int32), dtype=wp.int32
                )
            elif len(pos) != len(self.points):
                raise ValueError("hardware topology changed")
            else:
                self.points.assign(pos)
            # A full-cube roll separates triangles that were neighbours in
            # the opening grasp. Refitting their old tree then makes each ray
            # visit many overlapping boxes. Repartition after ~1 cm of motion.
            # The subsample decides only when to rebuild. Every vertex is
            # uploaded and every bounding box is updated on every frame.
            sample = pos[::32]
            if self.mesh is None or np.max(np.abs(sample - self.reference)) > 0.010:
                self.mesh = wp.Mesh(points=self.points, indices=self.indices)
                self.reference = sample.copy()
            else:
                self.mesh.refit()
            field = wp.array(vertices.ravel(), dtype=float)
            view = wp.array(inverse.ravel(), dtype=float)
            projection = wp.array(uv.ravel(), dtype=float)
            film = wp.empty(width * height, dtype=wp.vec3)
            rgb = wp.empty(3 * width * height, dtype=wp.uint8)
            wp.launch(
                _trace,
                (bottom - top, right - left),
                inputs=[
                    self.mesh.id,
                    field,
                    view,
                    projection,
                    self.colors,
                    self.visibility,
                    width,
                    sensor_height,
                    samples,
                    aperture,
                    self.textured,
                    shift_down,
                    left,
                    top,
                    film,
                ],
            )
            wp.launch(
                _develop,
                (y1 - y0, x1 - x0),
                inputs=[film, width, height, aperture, x0, y0, rgb],
            )
            return rgb.numpy().reshape(height, width, 3)[y0:y1, x0:x1]
