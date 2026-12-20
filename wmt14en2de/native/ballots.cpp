// Exact expectation of clipped n-gram matches for every translation and independent list.
// No model output is counted twice within a list for a repeated occurrence.
#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
using Word = std::uint32_t;
using Key = std::array<Word, 4>;

struct Hash {
    std::size_t operator()(const Key& a) const {
        std::size_t h = 0;
        for (Word x : a)
            h = h * 1000003u + x;
        return h;
    }
};

struct Entry {
    int last = -1;
    unsigned size = 0;
    std::vector<int> events;
};

struct Event {
    int order;
    std::array<double, 16> vote{};
};
} // namespace

// Score all lengths. Zero is reserved for the empty suffix of a key.
extern "C" int expectations(int n, int columns, const Word* starts, const Word* text,
                            const double* weight, double* matches) {
    if (n <= 0 || columns <= 0 || columns > 16 || starts[0])
        return -1;
    std::vector<Event> events;
    std::unordered_map<Key, Entry, Hash> seen;
    std::vector<std::vector<int>> strings(n);
    for (int i = 0; i < n; ++i) {
        if (starts[i] >= starts[i + 1])
            return -2;
        for (Word j = starts[i]; j < starts[i + 1]; ++j) {
            Key key{};
            for (int k = 0; k < 4 && j + k < starts[i + 1]; ++k) {
                if (text[j + k] == 0)
                    return -3;
                key[k] = text[j + k];
                auto& ref = seen[key];
                if (ref.last != i) {
                    ref.last = i;
                    ref.size = 0;
                }
                if (ref.events.size() <= ref.size) {
                    ref.events.push_back(events.size());
                    events.push_back(Event{k});
                }
                int id = ref.events[ref.size++];
                for (int c = 0; c < columns; ++c)
                    events[id].vote[c] += weight[i * columns + c];
                strings[i].push_back(id);
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int id : strings[i]) {
            const auto& e = events[id];
            for (int c = 0; c < columns; ++c)
                matches[(i * columns + c) * 4 + e.order] += e.vote[c];
        }
    }
    return events.size();
}
