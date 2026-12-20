#pragma once
#include "collection.hpp"
#include <sstream>
#include <algorithm>
#include <utility>
#include <string>
#include <array>

namespace spans {
using namespace bilingual;
using Hash = std::uint64_t;
constexpr int MaxEnglish = 7, MaxGerman = 6;
using Tape = std::vector<Id>;
using Lexicon = std::unordered_map<std::string, Id>;
inline Lexicon lexicon(const std::string& path) {
    Lexicon words;
    words.reserve(2000000);
    std::ifstream file(path);
    check(file.good(), "Missing token inventory");
    std::string item;
    while (std::getline(file, item)) {
        check(words.try_emplace(item, words.size() + 1).second, "Repeated token");
    }
    return words;
}
inline void encode(const Lexicon& lookup, Tape& line, const std::string& text, bool source, bool exact) {
    std::size_t offset = 0;
    while (offset < text.size()) {
        auto i = text.find_first_not_of(" \t\r", offset);
        if (i == text.npos)
            break;
        auto j = text.find_first_of(" \t\r", i);
        auto token = text.substr(i, j - i);
        auto it = lookup.find(source ? lower(token) : token);
        if (it == lookup.end()) {
            check(!exact, "Unknown word in training");
            line.push_back(std::numeric_limits<Id>::max());
        } else
            line.push_back(it->second);
        offset = j;
    }
}
// Low byte stores both span lengths. Every query checks all the word IDs as well.
inline Hash address(const Id* x, int en, int de) {
    Hash h = 1469598103934665603ULL;
    for (int i = 0; i < en; ++i)
        h = (h ^ x[i]) * 1099511628211ULL;
    h ^= h >> 29;
    h *= 0x9e3779b97f4a7c15ULL;
    h ^= h >> 31;
    return (h << 8) | (en << 4) | de;
}
struct Span {
    Hash key;
    Id source, target;
    int english() const { return (key >> 4) & 15; }
    int german() const { return key & 15; }
    bool operator<(const Span& rhs) const {
        if (key != rhs.key)
            return key < rhs.key;
        if (source != rhs.source)
            return source < rhs.source;
        return target < rhs.target;
    }
};
static_assert(sizeof(Span) == 16, "Unexpected padding");
} // namespace spans
