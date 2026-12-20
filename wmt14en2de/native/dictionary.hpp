#pragma once
#include "span.hpp"
namespace lexical {
using namespace spans;
struct Link {
    Id en, de;
    bool operator<(const Link& b) const { return en != b.en ? en < b.en : de < b.de; }
    bool operator==(const Link& b) const { return en == b.en && de == b.de; }
};
struct Cell {
    Link link;
    Id count;
};
struct Marginal {
    Id tokens = 0, empty = 0, links = 0;
};
} // namespace lexical
