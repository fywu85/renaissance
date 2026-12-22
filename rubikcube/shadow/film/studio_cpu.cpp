// Offline CPU camera for machines without an EGL device. Build against Embree 3.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <embree3/rtcore.h>
#include <vector>

RTC_NAMESPACE_USE
#include "studio_light.h"
using V = Studio::V;
using Vertex = Studio::Vertex;
using Camera = Studio::Camera;
using Capture = Studio::Capture;

extern "C" int studio(const Vertex *verts, int count, const float *inverse, int width, int height, int spp,
                      int threads, uint8_t *pixels, const float *uv, const uint8_t *decal, float aperture,
                      const float *visibility, float *depth, int shift_down, int sensor_height,
                      int left, int top, int right, int bottom) {
    static RTCDevice dev = rtcNewDevice("threads=4");
    if (!dev)
        return 1;
    RTCScene scene = rtcNewScene(dev);
    RTCGeometry geom = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
    rtcSetSharedGeometryBuffer(geom, RTC_BUFFER_TYPE_VERTEX, 0, RTC_FORMAT_FLOAT3, verts, 0, sizeof(Vertex),
                               count);
    auto indices = static_cast<unsigned *>(rtcSetNewGeometryBuffer(
        geom, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 3 * sizeof(unsigned), count / 3));
    for (int i = 0; i < count; ++i)
        indices[i] = i;
    rtcCommitGeometry(geom);
    rtcAttachGeometry(scene, geom);
    rtcReleaseGeometry(geom);
    rtcCommitScene(scene);
    if (rtcGetDeviceError(dev) != RTC_ERROR_NONE) {
        rtcReleaseScene(scene);
        return 2;
    }
    Camera camera{inverse};
    Capture paint{uv, decal, visibility, depth};
    std::vector<V> film(width * height);
    // Keep the full camera coordinates and sample phase when inspecting
    // a detail. The outermost taps of the glow filter reach 12 pixels.
    const int pad = aperture > 0 ? 12 : 1;
    const int y0 = std::max(0, top - pad), y1 = std::min(height, bottom + pad);
    const int x0 = std::max(0, left - pad), x1 = std::min(width, right + pad);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 4)
    for (int y = y0; y < y1; ++y) {
        RTCIntersectContext ctx;
        rtcInitIntersectContext(&ctx);
        for (int x = x0; x < x1; ++x) {
            film[y * width + x] = Studio{scene, ctx}.render(
                verts, camera, paint, x, y + shift_down, width, sensor_height, spp, aperture);
        }
    }
// Mild optical low-pass filter and diffuse glow from small LEDs.
#pragma omp parallel for num_threads(threads)
    for (int y = top; y < bottom; ++y) {
        for (int x = left; x < right; ++x) {
            Studio::develop(x, y, width, height, aperture, film.data(), pixels);
        }
    }
    rtcReleaseScene(scene);
    return 0;
}
