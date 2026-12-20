#pragma once
#include "brackets.hpp"

namespace blocks {
using namespace inversion;
constexpr Id Buckets = 1u << 22;
constexpr Id Depth = 20;
constexpr Id MaxTape = 1u << 29;
constexpr Id pack(Id start, Id n) {
    return start | (n << 29);
}
constexpr Id pos(Id z) {
    return z & (MaxTape - 1);
}
constexpr Id len(Id z) {
    return z >> 29;
}
inline Id bucket(const Id* sentence, Id n) {
    return address(sentence, n, 0) >> 42;
}
inline bool equal(const Tape& tokens, Id a, Id b) {
    return len(a) == len(b) && std::equal(&tokens[pos(a)], &tokens[pos(a)] + len(a), &tokens[pos(b)]);
}
inline bool less(const Tape& tokens, Id a, Id b) {
    if (len(a) != len(b))
        return len(a) < len(b);
    auto x = &tokens[pos(a)];
    auto y = &tokens[pos(b)];
    return std::lexicographical_compare(x, x + len(a), y, y + len(b));
}
struct Record {
    Id en, de, freq, total;
};
static_assert(sizeof(Record) == 16, "Compact phrase probabilities");
struct Table {
    Tape start, source, target;
    std::vector<Record> rows;
    void read(const std::string& tape, const std::string& path) {
        source = load<Id>(tape + "/sources");
        target = load<Id>(tape + "/targets");
        start = load<Id>(path + "/index");
        rows = load<Record>(path + "/ranked");
        check(start.size() == Buckets + 1 && start[0] == 0 && start.back() == rows.size(),
              "Phrase bucket bounds");
    }
    std::pair<Id, Id> lookup(const Id* x, Id n) const {
        Id group = bucket(x, n);
        Id i = start[group], stop = start[group + 1];
        for (; i < stop;) {
            Id q = rows[i].en;
            Id j = i + 1;
            while (j < stop && rows[j].en == q)
                ++j;
            if (n == len(q) && std::equal(x, x + n, &source[pos(q)]))
                return {i, j};
            i = j;
        }
        return {stop, stop};
    }
};
} // namespace blocks
