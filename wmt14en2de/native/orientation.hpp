#pragma once
#include "brackets.hpp"

namespace inversion {
constexpr int Parts = 8;
constexpr int Views = 3;
constexpr Id Slots = 1u << 22;
constexpr int Reserve = 128;
constexpr double Rate = .09;
using Prior = std::array<double, Width * Width>;
using Scores = std::array<double, Views + 1>;
inline Hash mix(Hash v) {
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    return v ^ (v >> 31);
}
inline Hash pairKey(Id x, Id y) {
    return (Hash(x) << 32) | y;
}
inline double likelihood(double logOdds) {
    return 1. / (1. + std::exp(-logOdds));
}

struct Context {
    // The two German children are always supplied in source order.
    // Do not use their absolute target positions or their observed orientation.
    Hash code[72]{};
    int end[Views]{};
    int used = 0;
    void add(Hash a) {
        code[used] = a + 0x9e3779b97f4a7c15ULL * (used + 1);
        ++used;
    }
    void edges(const Id* x, int a, const Id* y, int b) {
        Id i = x[0], j = x[a - 1], k = y[0], l = y[b - 1];
        Id shape = a * Width + b;
        add(i);
        add(j);
        add(k);
        add(l);
        add(pairKey(i, shape));
        add(pairKey(j, shape));
        add(pairKey(k, shape));
        add(pairKey(l, shape));
        add(pairKey(i, j));
        add(pairKey(k, l));
        add(pairKey(j, k));
        add(pairKey(i, l));
        add(pairKey(i, k));
        add(pairKey(j, l));
        Hash left = address(x, a, 0), right = address(y, b, 0);
        add(left);
        add(right);
        add(left ^ mix(right));
    }
    Context(const Id* x, const Id* g, const Id* h, int a, int b, int c, int d) {
        const Id* y = x + a;
        add(0);
        add(a * Width + b);
        add(a);
        add(b);
        edges(x, a, y, b);
        end[0] = used;
        Id u = x[-1], v = y[b];
        add(u);
        add(v);
        add(pairKey(u, v));
        for (auto key : {x[0], x[a - 1], y[0], y[b - 1]}) {
            add(pairKey(u, key));
            add(pairKey(key, v));
        }
        add(address(x - 1, a + 1, 0));
        add(address(y, b + 1, 0));
        add(address(x - 1, a + b + 2, 0));
        end[1] = used;
        add(c);
        add(d);
        add(c * Width + d);
        edges(g, c, h, d);
        add(pairKey(x[0], g[0]));
        add(pairKey(x[a - 1], g[c - 1]));
        add(pairKey(y[0], h[0]));
        add(pairKey(y[b - 1], h[d - 1]));
        add(pairKey(x[a - 1], h[0]));
        add(pairKey(y[0], g[c - 1]));
        end[2] = used;
    }
    Context(const Tape& en, const Tape& de, const Event& q)
        : Context(en.data() + q.source, de.data() + q.left, de.data() + q.right, q.a, q.b, q.c, q.d) {}
};

struct Projection {
    Id slot[72];
    float sign[72];
    Projection(const Context& ctx, Id part) {
        Hash seed = 0xdaba0b6eb09322e3ULL * (part + 1);
        for (int i = 0; i < ctx.used; ++i) {
            auto key = mix(seed ^ ctx.code[i]);
            slot[i] = key & (Slots - 1);
            sign[i] = key >> 63 ? 1.f : -1.f;
        }
    }
    double dot(const float* w, int n) const {
        double score = 0;
        for (int i = 0; i < n; ++i)
            score += sign[i] * w[slot[i]];
        return score;
    }
};

struct Estimator {
    std::vector<Prior> offset;
    std::vector<float> weights;
    void read(const std::string& root) {
        offset = load<Prior>(root + "/offset");
        weights = load<float>(root + "/weights");
        check(offset.size() == 1 && weights.size() == Slots * Parts * Views, "Invalid order model");
    }
    Scores predict(const Context& ctx, Id shape) const {
        Scores out{};
        out.fill(offset[0][shape]);
        for (Id k = 0; k < Parts; ++k) {
            Projection p(ctx, k);
            for (int v = 0; v < Views; ++v)
                out[v + 1] += p.dot(&weights[(k * Views + v) * Slots], ctx.end[v]) / Parts;
        }
        return out;
    }
};
} // namespace inversion
