#pragma once
#include "dictionary.hpp"

namespace matching {
using namespace lexical;
// Absolute midpoint separation in tokens at the harmonic mean length, with a pooled tail.
constexpr int Bins = 21;
inline int bucket(Id i, Id j, Id n, Id m) {
    int diff = std::abs(int((2 * i + 1) * m) - int((2 * j + 1) * n));
    return std::min(Bins - 1, (2 * diff + int(n + m)) / int(2 * (n + m)));
}
inline double share(const Tape& from, const Tape& to) {
    check(!from.empty() && !to.empty(), "Two nonempty link sets");
    return 1. / std::max(from.size(), to.size());
}
inline double fraction(double mass, Id tokens) {
    return (mass + .5) / (tokens + 1.);
}
} // namespace matching
