// Shared camera, materials and lighting for Embree and Warp.
struct Studio {
    static float clamp_value(float x, float lo, float hi) { return fminf(hi, fmaxf(lo, x)); }
    struct V {
        float x, y, z;
        V operator+(V a) const { return {x + a.x, y + a.y, z + a.z}; }
        V operator-(V a) const { return {x - a.x, y - a.y, z - a.z}; }
        V operator*(V a) const { return {x * a.x, y * a.y, z * a.z}; }
        V operator*(float a) const { return {x * a, y * a, z * a}; }
        V unit() const { return *this * (1.f / sqrtf(fmaxf(1e-25f, x * x + y * y + z * z))); }
    };

    static float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
    static float square(float x) { return x * x; }
    struct Vertex {
        V point, normal;
        float body, material, ambient;
    };
    struct Camera {
        const float *m;
        V point(float x, float y, float z) const {
            auto row = [&](int i) { return m[i] * x + m[i + 1] * y + m[i + 2] * z + m[i + 3]; };
            return V{row(0), row(4), row(8)} * (1.f / row(12));
        }
    };

    static V light(V albedo, V normal, V view, V direction, V energy, float spec, float rough) {
        const float nl = fmaxf(0.f, dot(normal, direction));
        if (nl <= 0.f)
            return {0, 0, 0};
        V half = (view + direction).unit();
        float nv = fmaxf(.05f, dot(normal, view)), nh = fmaxf(0.f, dot(normal, half));
        float a2 = square(rough), k = .22f;
        float brdf = a2 / (square(1.f + (a2 - 1.f) * nh * nh) * (nv * (1.f - k) + k) * (nl * (1.f - k) + k));
        float reflection = spec * brdf * .23f;
        return (albedo + V{reflection, reflection, reflection}) * energy * nl;
    }

    // One calibrated texture projection per rigid link. Bake visibility with a
    // separate depth pass in the reference camera. New and occluded surfaces
    // use the material shader, including the entire cube and flexible wiring.
    struct Capture {
        const float *transforms;
        const unsigned char *colors;
        const float *visibility;
        float *depth;

        V uvw(V p, int link) const {
            auto row = [&](int i) {
                auto m = transforms + 16 * link + i;
                return m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3];
            };
            float w = row(12);
            return {960 * (1 + row(0) / w) - .5f, 540 * (1 - row(4) / w) - .5f, w};
        }

        V reflectance(V p, int body, int mat, V base) const {
            if (!colors || body < 0 || (mat >= 4 && mat <= 10) || mat == 25)
                return base;
            V t = uvw(p, body);
            if (!(t.x > 1 && t.x < 1918 && t.y > 1 && t.y < 1078))
                return base;
            int x = static_cast<int>(t.x), y = static_cast<int>(t.y);
            if (body == 0) {
                // Untextured zones cover moving cables and occlusion by the hand.
                if (t.x > 920 && t.y > 307 && t.y < 779)
                    return base;
                if (t.x > 925 && t.y > 765 && t.x < 1390)
                    return base;
            }
            V sum{};
            float w = 0;
            for (int j = 0; j <= 1; j++)
                for (int i = 0; i <= 1; i++) {
                    int id = 1920 * (y + j) + x + i;
                    const float *s = visibility + 3 * id;
                    // At a measured disocclusion the fixed surface has
                    // a second texel in the atlas. The foreground link
                    // still samples the original photograph.
                    bool under = body == 0 && s[2] < 0.f;
                    if (!under && (static_cast<int>(s[1]) != body || (body > 0 && fabsf(s[0] - t.z) > .003f)))
                        continue;
                    int texel = under ? -static_cast<int>(s[2]) : id;
                    const unsigned char *px = colors + 3 * texel;
                    V rgb = {px[0] / 255.f, px[1] / 255.f, px[2] / 255.f};
                    if (body > 0) {
                        float sat = fmaxf(rgb.x, fmaxf(rgb.y, rgb.z)) - fminf(rgb.x, fminf(rgb.y, rgb.z));
                        // Exclude the thin red thumb lead from the baked surface.
                        if (rgb.x - rgb.y > .075f && rgb.y < .49f)
                            continue;
                        if ((sat > .18f && mat != 16) || (rgb.y > .58f && mat != 2 && mat != 11))
                            continue;
                    }
                    float fit = (1 - fabsf(x + i - t.x)) * (1 - fabsf(y + j - t.y));
                    sum = sum + rgb * rgb * fit;
                    w += fit;
                }
            if (w < .05f)
                return base;
            // On a fixed shell, the reference includes the entire paint finish.
            // A second layer of diffuse paint produces a rim around the flange.
            if (body == 0)
                return sum * (1.f / w);
            // A bright specular lobe added along an already painted metal
            // edge appears as a second edge, especially next to black ABS.
            float opacity = mat == 2 ? 1.f : .93f;
            if (body > 0) {
                // Reduce view-dependent highlights when the link turns away.
                const float *m = transforms + 16 * body;
                opacity *= clamp_value(
                    1.50f * (m[12] * transforms[12] + m[13] * transforms[13] + m[14] * transforms[14]), 0.f,
                    1.f);
            }
            return base * (1 - opacity * w) + sum * opacity;
        }
    };

#ifdef SHADOW_CUDA
    wp::uint64 scene;
    bool trace(V p, V d, float dist, float &t, float &a, float &b, int &face) {
        float sign;
        wp::vec3 normal;
        return wp::mesh_query_ray(scene, wp::vec3(p.x, p.y, p.z), wp::vec3(d.x, d.y, d.z), dist, t, a, b,
                                  sign, normal, face);
    }
    float visible_ray(V origin, V direction, float dist) {
        float t, u, v;
        int face;
        return static_cast<float>(!trace(origin, direction, dist, t, u, v, face));
    }
#else
    RTCScene scene;
    RTCIntersectContext &ctx;
    bool trace(V p, V d, float dist, float &t, float &a, float &b, int &face) {
        RTCRayHit hit{};
        hit.ray = {p.x, p.y, p.z, 0.f, d.x, d.y, d.z, 0.f, dist, ~0u, 0, 0};
        hit.hit.geomID = RTC_INVALID_GEOMETRY_ID;
        rtcIntersect1(scene, &ctx, &hit);
        if (hit.hit.geomID == RTC_INVALID_GEOMETRY_ID)
            return false;
        t = hit.ray.tfar;
        a = 1.f - hit.hit.u - hit.hit.v;
        b = hit.hit.u;
        face = hit.hit.primID;
        return true;
    }
    float visible_ray(V p, V d, float dist) {
        RTCRay ray = {p.x, p.y, p.z, 0.f, d.x, d.y, d.z, 0.f, dist, ~0u, 0, 0};
        rtcOccluded1(scene, &ctx, &ray);
        return static_cast<float>(ray.tfar >= 0.f);
    }
#endif

    V sample(const Vertex *vertices, V eye, V dir, int index, const Capture &paint, int pixel, V focus) {
        // Diffuse reflectance in linear light. Sticker order is URFDLB.
        constexpr V palette[] = {
            {.69, .72, .76},    {.039, .047, .059}, {.36, .408, .46},   {.020, .024, .03},
            {.012, .014, .017}, {.94, .98, 1.},     {.78, .004, .024},  {.002, .406, .253},
            {1., .78, .001},    {1., .148, .002},   {.022, .115, .71},  {.47, .50, .54},
            {.112, .123, .139}, {.052, .06, .072},  {.6, .4, .4},       {.94, .72, .51},
            {1, .002, .05},     {.38, .1, .035},    {.64, .014, .054},  {.022, .027, .035},
            {.015, .02, .02},   {.53, .56, .6},     {.073, .075, .082}, {.007, .008, .01},
            {1, 1, 1},          {.93, .94, .94},    {.25, .26, .29},    {.125, .128, .15},
            {.46, .46, .46},    {.28, .28, .30},    {.404, .398, .414}, {.151, .157, .16},
            {.005, .064, .145}, {.025, .031, .043}, {.69, .067, .095},  {.025, .024, .031},
            {.029, .029, .037}, {.025, .025, .033}, {.55, .57, .64},    {.041, .044, .061},
            {.039, .047, .059}};

        float t, a, b;
        int face;
        if (!trace(eye, dir, 10.f, t, a, b, face))
            return palette[0];
        float c = 1.f - a - b;
        V p = eye + dir * t;
        auto v = vertices + 3 * face;
        int mat = static_cast<int>(v->material);
        const int body = static_cast<int>(v->body);
        if (paint.depth) {
            float *z = paint.depth + 3 * pixel;
            z[0] = paint.uvw(p, 0).z;
            z[1] = static_cast<float>(body);
            z[2] = static_cast<float>(mat);
            return {0, 0, 0};
        }
        if (mat == 0) {
            // Broad pool of ambient light on the studio floor.
            float radius = square(p.x + .065f) + square(p.y - .035f);
            return palette[0] * (1.08f - .19f * expf(-radius * 9.f));
        }

        V n = (v[0].normal * a + v[1].normal * b + v[2].normal * c).unit();
        V view = dir * (-1.f);
        if (dot(n, view) < 0.f)
            n = n * (-1.f);
        float exposure = v[0].ambient * a + v[1].ambient * b + v[2].ambient * c;
        if (mat == 40) {
            mat = exposure < 0.f ? 2 : 1;
            exposure = 1.f;
        }
        if (mat == 41)
            return {.91f, .13f, .24f};
        if (mat == 42) {
            float cosine = clamp_value(dot(n, view), 0.f, 1.f);
            float edge = square(1.f - cosine);
            // The indicator sits behind a smoked cover on the raised cap.
            // Its specular rim follows the normal of the window as it turns.
            return V{.054f, .049f, .062f} + V{.075f, .075f, .088f} * edge;
        }
        // The thumb pivot has a polished dark finish. Retain the bright
        // reflection on its sleeve and let the metal show through as it rolls.
        bool sleeve = mat == 43;
        if (sleeve)
            mat = 2;
        V base = sleeve ? V{.081f, .091f, .100f} : palette[mat];
        if (mat >= 5 && mat <= 10)
            base = base * (mat == 6 || mat == 7 ? .64f : .77f);
        if (mat == 1 || mat == 3)
            base = base * .81f;
        if (mat == 16 || mat == 24) {
            float axis = clamp_value((dot(n, view) - .201f) * 8.5f, 0.f, 1.f);
            V light = mat == 16 ? V{12.f, .002f, .38f} : V{4, 3, .16f};
            return V{.21f, .093f, .029f} * (1.f - axis) + light * (exposure * square(axis));
        }
        if (mat >= 29 && mat <= 31) {
            // Brushed metal on the cross member fades toward the right post.
            auto q = paint.uvw(p, 0);
            return base * clamp_value(1.22f - (q.x - 1020.f) * .00125f, .69f, 1.35f);
        }
        if (mat == 28) {
            // Longitudinal aluminium finish on the rear rails. Use the measured
            // clear strip below the fingers so the rail is clean on disocclusion.
            auto q = paint.uvw(p, 0);
            if (paint.colors && q.x > 0 && q.x < 1920) {
                // Follow the slight lean of the posts, blending unobstructed
                // cross sections measured above and below the moving hand.
                auto strip = [&](int y) {
                    float slope = q.x < 1150 ? .013f : .003f;
                    int x = static_cast<int>(clamp_value(q.x + slope * (y - q.y), 0.f, 1919.f));
                    auto px = paint.colors + 3 * (y * 1920 + x);
                    V color = {px[0] / 255.f, px[1] / 255.f, px[2] / 255.f};
                    return color * color;
                };
                float w = clamp_value((q.y - 60.f) / 935.f, 0.f, 1.f);
                if (q.x < 1150)
                    return strip(60) * (1.f - w) + strip(1003) * w;
                return strip(258) * (1.f - w) + strip(949) * w;
            }
        }
        if (mat > 25 && mat < 32)
            return paint.reflectance(p, body, mat, palette[mat] * (.91f + .22f * n.z - .28f * p.y));
        if (mat == 25) {
            auto q = paint.uvw(p, 0);
            float x = q.x * .001f, y = q.y * .001f;
            float g = (247.f - 11.7f * square(x - 1.17f) - square(y) * (10.f + 23.f * x) + 4.f * y) / 255.f;
            return V{g * g, g * g, square(g + .008f * y)};
        }
        // Static surfaces with complete calibrated paint need no second light pass.
        if (body == 0 && paint.colors) {
            // The registered plate already carries the source lens footprint.
            // Intersect the full aperture but sample the plate through its centre.
            V sensor = paint.uvw(focus, body);
            V pos = p;
            if (sensor.x >= 0.f && sensor.x < 1920.f && sensor.y >= 0.f && sensor.y < 1080.f) {
                int id = static_cast<int>(sensor.y) * 1920 + static_cast<int>(sensor.x);
                if (paint.visibility[3 * id + 2] < 0.f)
                    pos = focus;
            }
            V fixed = paint.reflectance(pos, body, mat, {-1, -1, -1});
            if (fixed.x >= 0.f)
                return fixed;
        }
        auto mix = [](V a, V b, float t) { return a + (b - a) * clamp_value(t, 0.f, 1.f); };
        float fleck = sinf(17691 * p.y + 51072 * p.z) * sinf(41214 * p.y - 7261 * p.x);
        if (mat == 14) {
            float u = (p.y + .16f) * 7.65f + .033f * fleck;
            float v = (p.z - .106f) * 14;
            V blue = mix({.101, .58, .91}, {.17, .095, .305}, u * 4 + .38f);
            V gold = mix({.96, .35, .084}, {1, .195, .05}, u * 2 - 1);
            base = mix(blue, gold, u * 1.64f + .19f * v - .15f);
            base = mix(base, {.10, .6, .92}, (v - .64f) * 4.f - u * 2.1f);
            base = base * (1.f + .13f * fleck * (1.f - u));
        }
        if (mat == 15)
            base = base * (1 + .018f * fleck + .009f * sinf(p.z * 1540 + sinf(p.x * 400)));
        if (mat == 22) {
            float wear = sinf(3173 * p.x + 2803 * p.y) * cosf(1136 * p.z - 746 * p.x);
            base = base * (1.35f + 1.1f * fleck + .57f * wear);
        }
        V key = {.62f, .32f, .715f}, fill = {-.770f, .601f, .213f}, rim = {-.12f, -.88f, .46f};
        float visible = 0, unblocked = 0;
        constexpr V disk[] = {{.076f, .24f, 0}, {-.54f, -.12f, 0}, {.82f, -.22f, 0}, {-.21f, .71f, 0},
                              {.39f, -.69f, 0}, {-.75f, .45f, 0},  {.51f, .47f, 0},  {-.15f, -.42f, 0}};
        V origin = p + n * .000035f;
        auto open = [&](V l, float dist) { return visible_ray(origin, l, dist); };
        // Stratified finite sources and contact shadows, fixed in world coordinates.
        for (int j = 0; j < 4; ++j) {
            V d = disk[(index + 2 * j) & 7];
            visible += open(key + d * .37f, .56f);
            unblocked += open(n + d * .82f, .013f);
        }
        visible *= .25f;
        float ambient = .71f + .22f * unblocked;
        bool metal = mat == 2 || mat == 11;
        float spec = sleeve ? .115f : metal ? .48f : (mat > 4 ? .011f : .034f);
        float rough = metal ? .20f : (mat > 4 ? .40f : .22f);
        V col = base * (.35f + .075f * n.z) +
                light(base, n, view, key, V{.73, .712, .68} * (.19f + .81f * visible), spec, rough) +
                light(base, n, view, fill, {.22, .25, .29}, spec, rough) +
                light(base, n, view, rim, {.265, .28, .313}, spec, rough);
        if (mat == 1 || mat == 2 || mat == 3 || mat == 4 || mat == 13 || mat == 22) {
            V ref = n * (2 * dot(n, view)) - view;
            // Softbox strips and a rectangular kicker in the lab ceiling.
            float section = expf(-square((ref.z - .66f) * 18)) * fmaxf(0.f, ref.x + .2f);
            float strip = expf(-square((ref.y + .72f) * 32)) * fmaxf(0.f, ref.z);
            float sky = expf(-square((ref.z - .88f) * 8)) * fmaxf(0.f, ref.y + .45f);
            float reflectivity = sleeve ? .38f : metal ? .98f : (mat == 3 ? .065f : mat == 22 ? .038f : .137f);
            col = col + V{.8f, .88f, 1.f} * ((section + strip + .4f * sky) * reflectivity * unblocked);
        }
        if (mat == 1 || mat == 3 || mat == 22) {
            // The dark mouldings have a broad satin response, even under a softbox.
            col = V{.28f * (1.f - expf(-col.x / .28f)), .29f * (1.f - expf(-col.y / .29f)),
                    .32f * (1.f - expf(-col.z / .32f))};
        }
        if (mat == 35 || mat == 37) {
            V reflection = n * (2.f * dot(n, view)) - view;
            float strip = expf(-square((reflection.z - .68f) * 11.f));
            float luster = mat == 35 ? .006f : .156f;
            col = col * .6f + V{.009f, .009f, .014f} * (1.f + .17f * fleck) +
                  V{1.f, .93f, .84f} * (luster * strip * unblocked);
        }
        if (mat == 39) {
            // The wrapped conductors below the wrist have a continuous
            // glossy jacket. Its folds pick up the long studio strip.
            V ref = n * (2.f * dot(n, view)) - view;
            float strip = expf(-square((ref.z - .70f) * 16.f));
            float bounce = expf(-square((ref.y + .61f) * 7.f));
            col = col * .65f + V{.018f, .021f, .03f} * (1.f + .36f * fleck) +
                  V{.9f, .94f, 1.f} * ((.055f * strip + .023f * bounce) * unblocked);
        }
        if (mat == 38) {
            // Polished machined lip. Preserve a bright reflection on the chamfer.
            return V{.29f, .30f, .36f} + col * .47f;
        }
        if (mat == 36) {
            // The long edge of each triangle follows the yarn. Scattering
            // is narrower along a filament than across the bundle.
            V fiber = (v[1].point - v[0].point).unit();
            auto lobe = [&](V light) {
                V half = (view + light).unit();
                return expf(-17.f * (1.f - dot(half, n)) - 21.f * square(dot(half, fiber)));
            };
            constexpr V strip = {-.842f, .502f, -.176f};
            float openness = .24f;
            for (int j = 0; j < 4; ++j)
                openness += .19f * open(strip + disk[(index + 2 * j) & 7] * .31f, .06f);
            // The strip light falls off below the wrist plate. The taper
            // catches much less light than the loose section above the fork.
            float spill = clamp_value((.097f - p.z) / .013f, .115f, 1.f);
            float sheen = .16f * spill * openness * lobe(strip) + .014f * lobe({.30f, -.93f, .21f});
            float raised = ambient * (.47f + .53f * exposure);
            V yarn = V{.028f, .030f, .041f} * raised;
            return yarn + V{.85f, .94f, 1.f} * (sheen * exposure * exposure * unblocked);
        }
        V shaded = col * (ambient * exposure);
        if (mat == 4) {
            // Moulded ABS catches the edge of the softbox along the rounded rim.
            V r = n * (2.f * dot(n, view)) - view;
            float strip = expf(-square((r.z - .49f) * 10.f));
            float gloss = 1.f - clamp_value(dot(view, n), 0.f, 1.f);
            float gleam = (.010f + .061f * square(gloss)) * strip * unblocked;
            shaded = shaded * .62f + V{.002f, .003f, .005f} + V{.89f, .94f, 1.f} * gleam;
        }
        if (mat >= 5 && mat <= 10) {
            float gloss = clamp_value(1.f - dot(view, n), 0.f, 1.f);
            float falloff = clamp_value(1.f + (p.z - .15f) * 4.f, .79f, 1.08f);
            float edge = clamp_value((n.z - .72f) / .28f, 0.f, 1.f);
            float catchlight = .115f * edge * clamp_value(dot(view, n) * 8, 0.f, 1.f);
            shaded = shaded * (.98f * falloff) + V{.14f, .16f, .23f} * (gloss * gloss * gloss);
            shaded = mix(shaded, V{.92f, .92f, .98f}, catchlight);
            // Test the environment reflected by the sticker. A nearby finger
            // occludes both the sky and the softbox, particularly at grazing
            // angles on the side faces.
            V reflected = n * (2.f * dot(n, view)) - view;
            float sky = 0.f, outward = 0.f, fillLight = 0.f;
            // Repeating the same disk samples across an entire sticker
            // casts several distinct silhouettes of the thumb. Rotate a
            // pair of opposite rays per lens sample with a fixed pixel seed.
            unsigned seed = static_cast<unsigned>(pixel) * 747796405u + 2891336453u;
            seed = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
            seed ^= seed >> 22u;
            float azimuth = 4.742867f * index + (seed >> 16) * .000095874f;
            float z = fmodf(.5698403f * index + (seed & 65535u) / 65536.f, 1.f);
            float radial = sqrtf(1 - z * z);
            V cone{radial * cosf(azimuth), radial * sinf(azimuth), z};
            for (int j = 0; j < 2; ++j) {
                V d = cone * (j ? .90f : -.90f);
                sky += .5f * open((reflected + n * .15f + d * .23f).unit(), .065f);
                outward += .5f * open((n + d * .79f).unit(), .042f);
                fillLight += .5f * open((n + V{0, 0, .52f} + d * .51f).unit(), .04f);
            }
            float indirect = .028f + .073f * unblocked + .285f * outward + .265f * fillLight + .13f * sky;
            float side = clamp_value((gloss - .43f) * 2.5f, 0.f, 1.f) * clamp_value(1.f - n.z, 0.f, 1.f);
            shaded = shaded * (.11f + .89f * indirect) * (.32f + .68f * outward) *
                     (1.f - .67f * side * (1.f - sky));
            shaded = shaded + V{.012f, .012f, .024f} * (sky * square(gloss));
            if (mat == 6)
                shaded = shaded * V{1.16f, 1.0f, 1.11f};
            if (mat == 5)
                shaded = shaded * V{.966f, .951f, 1.063f};
            if (mat == 7)
                shaded = shaded * V{.010f, 1.092f, 1.206f};
            if (mat == 8)
                shaded = shaded * V{.83f, .80f, .86f};
            if (mat == 9)
                shaded = shaded * V{1.14f, 1.17f, 1.08f};
            // A broad light just above the back of the rig grazes the
            // glossy film. Its reflection sweeps off a sticker as it turns.
            if (reflected.x < -.2f) {
                V hit = p + reflected * ((-.50f - p.x) / reflected.x);
                float panel = .5f - .5f * tanhf((hit.y + .140f) / .015f);
                panel *= expf(-square((hit.z - .304f) / .142f) - square((hit.y + .21f) / .18f));
                float fresnel = .035f + .965f * square(square(gloss)) * gloss;
                shaded = mix(shaded, V{1.0f, .994f, .99f}, .77f * fresnel * panel * sky);
            }
        }
        if (mat == 14) {
            V end = mix({.95f, .35f, .138f}, {.99f, .20f, .073f}, .6f + fleck * .08f);
            V cap = mix(V{.215f, .15f, .32f}, V{.046f, .57f, .90f}, 4.f * (p.z - .031f));
            V primer = mix(cap, end, (p.y + .157f) * 12.9f);
            shaded = mix(shaded, primer, .72f);
        }
        if (mat == 15)
            shaded = mix(shaded, base, .84f) * .895f;
        return paint.reflectance(p, body, mat, shaded);
    }

    static unsigned char encode(float x) {
        return static_cast<unsigned char>(255.f * fminf(1.f, sqrtf(fmaxf(0.f, x))) + .5f);
    }

    // Uniform disk lens focused through the hand. The near clip plane also
    // works with the weak-perspective camera used for the studio view.
    static V expose(V c) {
        auto shoulder = [](float v) {
            if (v < .82f)
                return v;
            return .82f + .18f * (1.f - expf((.82f - v) / .18f));
        };
        return V{shoulder(c.x), shoulder(c.y), shoulder(c.z)};
    }

    V render(const Vertex *verts, const Camera &camera, const Capture &paint, int x, int y, int width,
             int height, int spp, float aperture) {
        V dx = (camera.point(1, 0, -1) - camera.point(-1, 0, -1)).unit();
        V dy = (camera.point(0, 1, -1) - camera.point(0, -1, -1)).unit();
        V center = (camera.point(0, 0, 1) - camera.point(0, 0, -1)).unit();
        V col{};
        for (int j = 0; j < spp; ++j) {
            float sx = (j + .5f) / spp, sy = fmodf(.5f + (j - spp * .5f + .5f) * .618034f + 50.f, 1.f);
            float u = (x + sx) * (2.f / width) - 1.f, v = 1.f - (y + sy) * (2.f / height);
            V eye = camera.point(u, v, -1.f);
            V ray = (camera.point(u, v, 1.f) - eye).unit();
            V to_focus = ray * (.96f / dot(ray, center));
            V focus = eye + to_focus;
            if (aperture > 0.f && spp > 1) {
                float angle = 2.399963f * j + ((x * 10993u + y * 39983u) % 2657) * .002365f;
                V offset = (dx * cosf(angle) + dy * sinf(angle)) * (aperture * sqrtf(sx));
                // Focus between the near thumb (0.94 m) and middle finger
                // (1.00 m). Rays start on the 40 mm near plane.
                ray = (to_focus - offset).unit();
                eye = eye + offset;
            }
            col = col + sample(verts, eye, ray, x + y + j, paint, y * width + x, focus);
        }
        return col * (1.f / spp);
    }
    static void develop(int x, int y, int width, int height, float aperture, V *film, unsigned char *pixels) {
        int i = y * width + x;
        V c = film[i];
        if (aperture > 0 && x > 2 && x < width - 3 && y > 2 && y < height - 3) {
            V axis = film[i - 1] + film[i + 1] + film[i - width] + film[i + width];
            V diag = film[i - width - 1] + film[i - width + 1] + film[i + width - 1] + film[i + width + 1];
            // Preserve the screw heads and individual signal wires. The
            // aperture already integrates most of the optical footprint.
            c = c * .48f + axis * .094f + diag * .036f;
            if (x >= 12 && x < width - 12 && y >= 12 && y < height - 12) {
                // Only emitters exceed the exposure threshold. Approximate
                // light scattered by the lens with a radial Gaussian. Sampling
                // two axial strips instead produces crosses on the LED covers.
                constexpr float scatter[] = {1.f, .92312f, .72615f, .48675f, .27804f, .13534f, .05613f};
                float glare = 0;
                for (int dy = -6; dy <= 6; ++dy) {
                    float row = 0;
                    for (int dx = -6; dx <= 6; ++dx) {
                        float s = film[i + 2 * (dx + dy * width)].x;
                        row += scatter[dx < 0 ? -dx : dx] * fmaxf(0.f, s - 2.5f);
                    }
                    glare += scatter[dy < 0 ? -dy : dy] * row;
                }
                c = c + V{.0058f, .00005f, .00062f} * glare;
            }
        }
        c = expose(c);
        auto out = pixels + 3 * i;
        out[0] = encode(c.x);
        out[1] = encode(c.y);
        out[2] = encode(c.z);
    }
};
