// Estimate fractional coverage of each word and positional likelihood ratios.
#include "link.hpp"
#include <cstdlib>
#include <iomanip>
#include <map>
namespace matching {

struct Trainer {
    std::vector<Marginal> words;
    std::vector<double> occupancy;
    explicit Trainer(const std::string& path) : words(load<Marginal>(path)), occupancy(words.size()) {}
    void finish(std::uint64_t links, double expected, const std::string& path) {
        std::uint64_t tokens = 0, total = 0, covered = 0;
        double mass = 0.;
        for (Id w = 0; w < words.size(); ++w) {
            auto v = words[w];
            tokens += v.tokens;
            total += v.links;
            covered += v.tokens - v.empty;
            check(occupancy[w] <= v.tokens - v.empty + 1.e-5, "Unit capacity on every token");
            mass += occupancy[w];
            occupancy[w] = fraction(occupancy[w], v.tokens);
        }
        check(total == links && std::abs(expected - mass) < .01,
              "Distribute the link mass in both directions");
        save(path, occupancy);
        std::cout << tokens << " " << total << " " << covered << " " << words.size() << " " << mass
                  << "\n";
    }
};

void fit(const std::string& root, const std::string& dict, const std::string& path,
         const std::string& dest) {
    auto en = load<Id>(root + "/sources"), de = load<Id>(root + "/targets");
    Trainer english(dict + "/en"), german(dict + "/de");
    std::map<std::pair<Id, Id>, double> lengths;
    std::vector<double> observed(Bins), random(Bins);
    std::uint64_t links = 0;
    double total = 0.;
    std::ifstream f(path);
    check(bool(f), "Original links missing");
    std::string text;
    Id x = 1, y = 1, n = 0;
    std::vector<Tape> heads, targets;
    while (std::getline(f, text)) {
        Id s = x, t = y;
        while (x < en.size() && en[x])
            ++x;
        while (y < de.size() && de[y])
            ++y;
        check(x < en.size() && y < de.size(), "Missing boundaries");
        heads.resize(y - t);
        targets.resize(x - s);
        for (auto& h : heads)
            h.clear();
        for (auto& h : targets)
            h.clear();
        for (const char* p = text.c_str(); *p;) {
            while (*p == ' ' || *p == '\r' || *p == '\t')
                ++p;
            if (!*p)
                break;
            char* q;
            long a = std::strtol(p, &q, 10);
            check(q != p && *q == '-', "Expected alignment pair");
            p = q + 1;
            long b = std::strtol(p, &q, 10);
            check(q != p && a >= 0 && b >= 0 && a < x - s && b < y - t,
                  "Alignment points inside both tapes");
            p = q;
            heads[b].push_back(Id(a));
            targets[a].push_back(Id(b));
        }
        double count = 0.;
        for (Id i = 0; i < targets.size(); ++i)
            for (Id j : targets[i]) {
                double w = share(targets[i], heads[j]);
                english.occupancy[en[s + i]] += w;
                german.occupancy[de[t + j]] += w;
                observed[bucket(i, j, x - s, y - t)] += w;
                count += w;
                ++links;
            }
        if (count > 0)
            lengths[{x - s, y - t}] += count;
        total += count;
        ++x;
        ++y;
        ++n;
    }
    check(x == en.size() && y == de.size(), "All parallel sentences accounted for");
    std::cout << std::setprecision(16) << n << "\n";
    english.finish(links, total, dest + "/en");
    german.finish(links, total, dest + "/de");
    for (auto [lens, count] : lengths) {
        auto [a, b] = lens;
        for (Id i = 0; i < a; ++i)
            for (Id j = 0; j < b; ++j)
                random[bucket(i, j, a, b)] += count / (a * b);
    }
    for (int i = 0; i < Bins; ++i) {
        observed[i] = (observed[i] + 1.) / (random[i] + 1.);
        std::cout << observed[i] << "\n";
    }
    save(dest + "/position", observed);
}
} // namespace matching

int main(int argc, char** argv) {
    matching::check(argc == 5, "Training tapes, prior counts, GDFA, estimated capacity");
    matching::fit(argv[1], argv[2], argv[3], argv[4]);
}
