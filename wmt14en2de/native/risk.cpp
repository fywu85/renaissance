// A claimed occurrence is one particular copy of an n-gram. The unchanged copies
// use up their matches before either side of the disputed phrase receives credit.
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
using Id = std::uint32_t;
using Key = std::array<Id, 4>;
struct Hash {
    std::size_t operator()(const Key& k) const {
        std::size_t x = 0;
        for (auto word : k)
            x = x * 1000003u + word;
        return x;
    }
};
struct Entry {
    int last = -1;
    Id used = 0;
    std::vector<Id> events;
};
struct Copy {
    int order;
    Id repeat;
    double prob = 0.;
    int hit = 0;
    int shared = 0;
};
constexpr int Channels = 8;
using Stats = std::array<double, Channels>;
void add(Stats& values, const Copy& q) {
    const auto p = q.prob;
    values[0] += 1;
    values[1] += p;
    values[2] += p * p;
    values[3] += p == 0.;
    values[4] += p >= 1. - 1.e-12;
    values[5] += q.repeat > 0;
    values[6] = std::max(values[6], p);
    values[7] = values[0] == 1 ? p : std::min(values[7], p);
}
} // namespace

// Inputs consist of the starting translation, edits, voters and an optional
// training answer. Labels occupy a separate output array. They cannot vote.
extern "C" int account(int n, int edits, int labels, const Id* start, const Id* tokens,
                       const double* weights, float* x, std::int32_t* y) {
    if (n <= edits + 1 + labels || edits < 0 || (labels != 0 && labels != 1) || start[0])
        return -1;
    std::vector<Copy> copies;
    std::vector<std::vector<Id>> changed(edits);
    std::unordered_map<Key, Entry, Hash> store;
    Id old = 0;
    for (int i = 0; i < n; ++i) {
        const bool voter = i > edits && i < n - labels;
        if (start[i] >= start[i + 1])
            return -2;
        for (Id j = start[i]; j < start[i + 1]; ++j) {
            Key key{};
            for (int k = 0; k < 4 && j + k < start[i + 1]; ++k) {
                if (!tokens[j + k])
                    return -3;
                key[k] = tokens[j + k];
                auto& entry = store[key];
                if (entry.last != i) {
                    entry.last = i;
                    entry.used = 0;
                }
                auto r = entry.used++;
                if (r == entry.events.size()) {
                    entry.events.push_back(copies.size());
                    copies.push_back({k, r});
                }
                auto id = entry.events[r];
                if (i > 0 && i <= edits)
                    changed[i - 1].push_back(id);
                if (voter)
                    copies[id].prob += weights[i - edits - 1];
                if (i >= n - labels)
                    copies[id].hit = 1;
            }
        }
        if (i == 0)
            old = copies.size();
    }
    for (int i = 0; i < edits; ++i) {
        Stats values[8]{};
        std::int32_t counts[8]{};
        for (auto id : changed[i]) {
            auto& q = copies[id];
            if (id < old) {
                q.shared = i + 1;
                continue;
            }
            add(values[4 + q.order], q);
            counts[4 + q.order] += q.hit;
        }
        for (Id id = 0; id < old; ++id) {
            const auto& q = copies[id];
            if (q.shared == i + 1)
                continue;
            add(values[q.order], q);
            counts[q.order] += q.hit;
        }
        for (int j = 0; j < 8; ++j) {
            std::copy(values[j].begin(), values[j].end(), x + (8 * i + j) * Channels);
            if (labels)
                y[i * 8 + j] = counts[j];
        }
    }
    return int(copies.size());
}
