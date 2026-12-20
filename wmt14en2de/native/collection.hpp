#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace bilingual {
using Id = std::uint32_t;
using Phrase = std::array<Id, 4>;

inline void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}
inline std::string lower(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z')
            c += 'a' - 'A';
    return s;
}
template <class T> void save(const std::string& file, const std::vector<T>& v) {
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
    check(out.good(), "Cannot save " + file);
}
template <class T> std::vector<T> load(const std::string& file) {
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    check(in.good(), "Cannot open " + file);
    const auto n = static_cast<std::size_t>(in.tellg());
    check(n % sizeof(T) == 0, "Invalid extent " + file);
    std::vector<T> v(n / sizeof(T));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(v.data()), n);
    check(in.good(), "Incomplete input " + file);
    return v;
}
struct Sparse {
    std::vector<Id> ends{0};
    std::vector<Id> values;
    void close() {
        check(values.size() <= std::numeric_limits<Id>::max(), "Too many events for the file format");
        ends.push_back(values.size());
    }
    void save_as(const std::string& base) const {
        save(base + ".pos", ends);
        save(base + ".rows", values);
    }
    std::size_t size() const { return ends.size() - 1; }
    Id count(Id i) const { return ends[i + 1] - ends[i]; }
    auto begin(Id i) const { return values.data() + ends[i]; }
    auto end(Id i) const { return values.data() + ends[i + 1]; }
    void read(const std::string& base) {
        ends = load<Id>(base + ".pos");
        values = load<Id>(base + ".rows");
        check(!ends.empty() && !ends.front() && ends.back() == values.size() &&
                  std::is_sorted(ends.begin(), ends.end()),
              "Invalid boundaries " + base);
    }
    Sparse transpose(Id rows) const {
        Sparse out;
        out.ends.resize(rows + 1);
        for (Id i : values) {
            check(i < rows, "Row index error");
            ++out.ends[i + 1];
        }
        for (Id i = 1; i <= rows; ++i)
            out.ends[i] += out.ends[i - 1];
        auto offsets = out.ends;
        out.values.resize(values.size());
        for (Id i = 0; i < size(); ++i)
            for (auto p = begin(i); p != end(i); ++p)
                out.values[offsets[*p]++] = i;
        return out;
    }
};
} // namespace bilingual
