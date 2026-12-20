#pragma once
#include "dictionary.hpp"
#include <cstdint>
#include <numeric>
#include <tuple>
#include <omp.h>

namespace sense {
using namespace lexical;
struct Example {
    Id at, word;
};
static_assert(sizeof(Example) == 8);
inline Tape boundaries(const std::vector<Marginal>& src) {
    Tape v{0};
    v.reserve(src.size() + 1);
    for (const auto& s : src) {
        check(v.back() <= std::numeric_limits<Id>::max() - s.links, "Link index exceeds its range");
        v.push_back(v.back() + s.links);
    }
    return v;
}
} // namespace sense
