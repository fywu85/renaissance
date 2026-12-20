#pragma once
#include "word.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sense {
using Key = std::uint64_t;
constexpr int Views = 8;
constexpr int Specific = 32;
constexpr Id MinHead = 16, MinLabel = 3, MinCue = 6;
constexpr int Passes = 12;
constexpr Id Empty = 0;
constexpr Key Mask = (Key(1) << 28) - 1;
using Keys = std::array<Key, Views>;
using Scores = std::array<double, Specific + 1>;

inline Key encode_key(int feature, Id a = 0, Id b = 0) {
    return (Key(feature + 1) << 56) | ((Key(a) & Mask) << 28) | (b & Mask);
}

// The first and last tape entries are zero. Unknown query words are not boundaries.
inline Keys context(const Tape& words, Id p, const std::vector<Marginal>& src, Id cutoff) {
    auto x = words[p - 1], y = words[p + 1];
    Id left = x ? words[p - 2] : 0, right = y ? words[p + 2] : 0;
    auto neighbor = [&](int dir) -> Id {
        if (!words[p + dir])
            return 0;
        for (int m = 2; m <= 8; ++m) {
            Id id = words[p + m * dir];
            if (!id)
                break;
            if (id < src.size() && src[id].tokens <= cutoff)
                return id;
        }
        return 0;
    };
    return {encode_key(0),
            encode_key(1, x),
            encode_key(2, y),
            encode_key(3, left, x),
            encode_key(4, y, right),
            encode_key(5, x, y),
            encode_key(6, neighbor(-1)),
            encode_key(7, neighbor(1))};
}

inline Id threshold(const std::vector<Marginal>& src) {
    std::uint64_t total = 0;
    for (auto m : src)
        total += m.tokens;
    return Id(std::max<std::uint64_t>(1, total / 1000));
}

struct Feature {
    Key cue;
    Id label;
    float weight;
};
static_assert(sizeof(Feature) == 16);

struct Class {
    Id word, count;
};
struct Labels {
    Id total = 0;
    std::vector<Class> targets;
    std::size_t explicit_count = 0;
    Scores prior{}, bias{};
    Labels(Id e, const std::vector<Cell>& table) {
        auto it = std::lower_bound(table.begin(), table.end(), Link{e, 0},
                                   [](const Cell& x, Link k) { return x.link < k; });
        for (; it != table.end() && it->link.en == e; ++it) {
            auto h = it->count;
            total += h;
            if (h >= MinLabel)
                targets.push_back({it->link.de, h});
        }
        auto cmp = [](Class a, Class b) {
            return a.count == b.count ? a.word < b.word : a.count > b.count;
        };
        if (targets.size() > Specific) {
            std::partial_sort(targets.begin(), targets.begin() + Specific, targets.end(), cmp);
            targets.resize(Specific);
        } else
            std::sort(targets.begin(), targets.end(), cmp);
        explicit_count = targets.size();
        Id left = total;
        for (auto c : targets)
            left -= c.count;
        if (left)
            targets.push_back({0, left});
        for (std::size_t j = 0; j < targets.size(); ++j) {
            prior[j] = double(targets[j].count) / total;
            bias[j] = std::log(prior[j]);
        }
    }
    bool active() const { return total >= MinHead && explicit_count >= 2; }
};

inline double normalize(Scores& x, int classes) {
    // Stable softmax for a classical conditional log-linear model.
    auto stop = x.begin() + classes;
    double largest = *std::max_element(x.begin(), stop), sum = 0.;
    for (int j = 0; j < classes; ++j)
        sum += (x[j] = std::exp(x[j] - largest));
    double inv = 1. / sum;
    for (int j = 0; j < classes; ++j)
        x[j] *= inv;
    return largest + std::log(sum);
}
} // namespace sense
