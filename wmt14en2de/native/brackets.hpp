#pragma once
#include "span.hpp"
#include <cstdlib>

namespace inversion {
using namespace spans;
constexpr int Width = 8;
struct Event {
    Id source, left, right, sentence;
    std::uint8_t a, b, c, d;
    bool inverted() const { return left > right; }
    Id type() const { return a * Width + b; }
};
static_assert(sizeof(Event) == 20, "Contiguous event tape");
struct SpanBox {
    int lo = 100000, hi = -1;
    void add(int j) {
        lo = std::min(lo, j);
        hi = std::max(hi, j);
    }
    int size() const { return hi - lo + 1; }
    bool empty() const { return hi < 0; }
};

using Projections = std::vector<std::array<SpanBox, Width>>;

// Tight phrase pairs have links at each end of the source, and no link
// enters or leaves the bilingual rectangle. Interior unaligned words are legal.
inline Projections aligned(int n, int m, const std::string& links) {
    std::vector<SpanBox> source(n), target(m);
    for (const char* p = links.c_str(); *p;) {
        if (*p == ' ' || *p == '\t' || *p == '\r') {
            ++p;
            continue;
        }
        char* q;
        long a = std::strtol(p, &q, 10);
        check(q != p && *q == '-', "Missing alignment separator");
        p = q + 1;
        long b = std::strtol(p, &q, 10);
        check(q != p && a >= 0 && a < n && b >= 0 && b < m, "Alignment coordinate");
        p = q;
        source[a].add(b);
        target[b].add(a);
    }
    Projections spans(n);
    for (int i = 0; i < n; ++i) {
        if (source[i].empty())
            continue;
        SpanBox de;
        for (int j = i; j < std::min(n, i + MaxEnglish); ++j) {
            if (source[j].empty())
                continue;
            de.add(source[j].lo);
            de.add(source[j].hi);
            if (de.size() > MaxGerman)
                break;
            bool ok = true;
            for (int l = de.lo; l <= de.hi; ++l) {
                if (target[l].lo < i || target[l].hi > j) {
                    ok = false;
                    break;
                }
            }
            if (ok)
                spans[i][j - i + 1] = de;
        }
    }
    return spans;
}

template <class F> void licensed(const Projections& spans, Id origin, Id de, Id sentence, F out) {
    int n = int(spans.size());
    for (int i = 0; i < n; ++i) {
        for (int k = i + 1; k < std::min(n, i + Width); ++k) {
            auto a = spans[i][k - i];
            if (a.empty())
                continue;
            for (int j = k + 1; j <= std::min(n, i + Width); ++j) {
                auto b = spans[k][j - k];
                if (b.empty() || !(a.hi + 1 == b.lo || b.hi + 1 == a.lo))
                    continue;
                out(Event{origin + Id(i), de + Id(a.lo), de + Id(b.lo), sentence, std::uint8_t(k - i),
                          std::uint8_t(j - k), std::uint8_t(a.size()), std::uint8_t(b.size())});
            }
        }
    }
}
} // namespace inversion
