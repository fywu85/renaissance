// Make each aligned English occurrence and the German word it predicts addressable by headword.
#include "word.hpp"
#include <cstdlib>
using namespace sense;

int main(int argc, char** argv) {
    check(argc == 6, "Projection, lexical counts, uncompressed alignment, output, threads");
    const std::string path = argv[1], lex = argv[2];
    auto en = load<Id>(path + "/sources"), de = load<Id>(path + "/targets");
    auto src = load<Marginal>(lex + "/en");
    auto links = load<Cell>(lex + "/joint");
    auto start = boundaries(src);
    auto write = start;
    std::vector<Example> examples(start.back());
    Id x = 1, y = 1, n = 0;
    std::ifstream input(argv[3]);
    std::string row;
    while (std::getline(input, row)) {
        Id i = x, j = y;
        while (x < en.size() && en[x])
            ++x;
        while (y < de.size() && de[y])
            ++y;
        check(x < en.size() && y < de.size(), "Missing sentence boundary");
        for (const char* p = row.c_str(); *p;) {
            while (*p == ' ' || *p == '\r' || *p == '\t')
                ++p;
            if (!*p)
                break;
            char* q = nullptr;
            long a = std::strtol(p, &q, 10);
            check(q != p && *q == '-', "Alignment pair expected");
            p = q + 1;
            long b = std::strtol(p, &q, 10);
            check(q != p && a >= 0 && b >= 0 && a < x - i && b < y - j,
                  "Alignment coordinate outside sentence");
            p = q;
            Id head = en[i + a];
            check(head + 1 < start.size() && write[head] < start[head + 1],
                  "Changed alignment frequency");
            examples[write[head]++] = {Id(i + a), de[j + b]};
        }
        ++x;
        ++y;
        ++n;
    }
    check(x == en.size() && y == de.size(), "Unequal text and alignment sizes");
    omp_set_num_threads(std::stoi(argv[5]));
    std::uint64_t verified = 0, active = 0;
// Cross-check against all previously estimated pairs, independently of link order.
#pragma omp parallel for schedule(dynamic, 32) reduction(+ : verified, active)
    for (Id e = 1; e < src.size(); ++e) {
        if (write[e] != start[e + 1])
            std::abort();
        if (!src[e].links)
            continue;
        auto first = std::lower_bound(links.begin(), links.end(), Link{e, 0},
                                      [](const Cell& a, Link b) { return a.link < b; });
        std::unordered_map<Id, Id> count;
        for (Id p = start[e]; p < start[e + 1]; ++p) {
            auto v = examples[p];
            if (!v.at || en[v.at] != e || !v.word)
                std::abort();
            ++count[v.word];
        }
        for (auto it = first; it != links.end() && it->link.en == e; ++it) {
            if (count[it->link.de] != it->count)
                std::abort();
            ++verified;
        }
        ++active;
    }
    check(verified == links.size() && active > 0, "Compare every lexical entry");
    save(argv[4], examples);
    std::cout << n << " " << examples.size() << " " << active << " " << verified << "\n";
}
