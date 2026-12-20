#pragma once
#include "bernoulli.hpp"
#include <utility>
#include <omp.h>
namespace branches {
using namespace bilingual;
using Tape = std::vector<Id>;
constexpr int Capacity = 12;
struct Fit {
    Id parent = 0, used = 0;
    float bias = 0, gain = 0;
    Id cues[Capacity]{};
    float weights[Capacity]{};
};
static_assert(sizeof(Fit) == 112, "Unexpected model layout");
constexpr Id ROOT = Id(-1);

inline int width(const Phrase& p) {
    return 4 - std::count(p.begin(), p.end(), 0);
}
inline Phrase parent(Phrase a, int dir) {
    if (dir == 0)
        a[width(a) - 1] = 0;
    else
        a = {a[1], a[2], a[3], 0};
    return a;
}
inline double contribution(double k, double mean) {
    return k > 0 ? k * std::log(k / mean) : 0.;
}
inline double evidence(Id joint, Id hx, Id yes, Id total) {
    // Log likelihood ratio for independence within sentences containing the shorter string.
    const double p = double(yes) / total;
    return contribution(joint, hx * p) + contribution(hx - joint, hx * (1 - p)) +
           contribution(yes - joint, (total - hx) * p) +
           contribution(total - hx - (yes - joint), (total - hx) * (1 - p));
}
inline uint64_t mix(uint64_t v) {
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    return v ^ (v >> 31);
}
struct Evidence {
    double value;
    Id word;
    bool operator<(const Evidence& b) const { return value != b.value ? value > b.value : word < b.word; }
};
} // namespace branches
