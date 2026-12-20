#pragma once
#include "table.hpp"
#include "orientation.hpp"
namespace blocks {
using Slice = std::pair<Id, Id>;
struct Atom {
    const Id* text;
    Id size, rank;
    Record origin;
    double probability() const { return double(origin.freq) / origin.total; }
};
inline Atom get(const Table& t, Id index, Id start) {
    auto row = t.rows[index];
    return {&t.target[pos(row.de)], len(row.de), index - start + 1, row};
}
struct Choice {
    Id start, middle, end;
    Atom a, b;
    Scores score;
};
struct Size {
    std::uint64_t direct = 0, splits = 0, combinations = 0;
};
template <class Direct, class Pair>
Size search(const Table& t, const Estimator& model, const Tape& x, Id top, Direct single, Pair paired) {
    // Only the English sentence, its two boundary markers and the trained models are inputs.
    check(x.size() >= 2 && !x.front() && !x.back() && top > 0 && top <= Depth, "Sentence-level search");
    Id n = x.size() - 2;
    std::vector<std::array<Slice, Width>> spans(n);
    Size count{};
    for (Id i = 0; i < n; ++i)
        for (Id a = 1; a <= std::min<Id>(n - i, MaxEnglish); ++a) {
            auto range = t.lookup(x.data() + 1 + i, a);
            spans[i][a] = range;
            for (Id r = range.first; r < range.second; ++r) {
                single(i, a, get(t, r, range.first));
                ++count.direct;
            }
        }
    for (Id i = 0; i < n; ++i)
        for (Id k = i + 1; k < std::min<Id>(n, i + Width); ++k) {
            Id a = k - i;
            auto left = spans[i][a];
            if (left.first == left.second)
                continue;
            for (Id j = k + 1; j <= std::min<Id>(n, i + Width); ++j) {
                Id b = j - k;
                auto right = spans[k][b];
                if (right.first == right.second)
                    continue;
                ++count.splits;
                for (Id y = left.first; y < std::min(left.second, left.first + top); ++y) {
                    Atom u = get(t, y, left.first);
                    for (Id z = right.first; z < std::min(right.second, right.first + top); ++z) {
                        Atom v = get(t, z, right.first);
                        Context q(x.data() + 1 + i, u.text, v.text, a, b, u.size, v.size);
                        Scores p = model.predict(q, a * Width + b);
                        paired(Choice{i, k, j, u, v, p});
                        ++count.combinations;
                    }
                }
            }
        }
    return count;
}
} // namespace blocks
