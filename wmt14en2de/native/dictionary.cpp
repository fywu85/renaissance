// Count null events, link frequencies, and observed lexical pairs in the excluded partition.
#include "dictionary.hpp"
#include <omp.h>
#include <parallel/algorithm>
#include <cstdlib>
using namespace lexical;
int main(int argc, char** argv) {
    if (argc != 5)
        throw std::runtime_error("projection, alignment, output, worker count");
    const std::string path = argv[1], dest = argv[3];
    std::ifstream f(argv[2]);
    Tape en = load<Id>(path + "/sources"), de = load<Id>(path + "/targets");
    std::vector<Marginal> s(*std::max_element(en.begin(), en.end()) + 1),
        t(*std::max_element(de.begin(), de.end()) + 1);
    std::vector<Link> keys;
    keys.reserve(en.size());
    Id x = 1, y = 1, rows = 0;
    std::string line;
    while (std::getline(f, line)) {
        Id a = x, b = y;
        while (x < en.size() && en[x]) {
            ++s[en[x]].tokens;
            ++x;
        }
        while (y < de.size() && de[y]) {
            ++t[de[y]].tokens;
            ++y;
        }
        check(x < en.size() && y < de.size(), "Parallel text shorter than the links");
        std::vector<bool> covered(x - a), used(y - b);
        const char* p = line.c_str();
        while (*p) {
            if (*p == ' ' || *p == '\r' || *p == '\t') {
                ++p;
                continue;
            }
            char* q;
            long i = std::strtol(p, &q, 10);
            if (q == p || *q != '-')
                throw std::runtime_error("Invalid source link");
            p = q + 1;
            long j = std::strtol(p, &q, 10);
            if (q == p || i < 0 || j < 0 || i >= x - a || j >= y - b)
                throw std::runtime_error("Invalid target link");
            p = q;
            auto e = en[a + i], d = de[b + j];
            ++s[e].links;
            ++t[d].links;
            covered[i] = true;
            used[j] = true;
            keys.push_back({e, d});
        }
        for (Id j = a; j < x; ++j)
            if (!covered[j - a])
                ++s[en[j]].empty;
        for (Id j = b; j < y; ++j)
            if (!used[j - b])
                ++t[de[j]].empty;
        ++x;
        ++y;
        ++rows;
    }
    check(x == en.size() && y == de.size(), "Alignment shorter than parallel text");
    omp_set_num_threads(std::stoi(argv[4]));
    __gnu_parallel::sort(keys.begin(), keys.end());
    std::vector<Cell> counts;
    for (std::size_t i = 0, j; i < keys.size(); i = j) {
        for (j = i + 1; j < keys.size() && keys[j] == keys[i]; ++j) {
        }
        counts.push_back({keys[i], Id(j - i)});
    }
    save(dest + "/en", s);
    save(dest + "/de", t);
    save(dest + "/joint", counts);
    std::cout << rows << " " << s.size() - 1 << " " << t.size() - 1 << " " << keys.size() << " "
              << counts.size() << "\n";
}
