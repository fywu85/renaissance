// Full rescoring for additions and removals. A longer German sentence dilutes the
// reverse lexical probabilities unless it provides additional support for the source.
#include "translate.hpp"
namespace shifts {
using namespace channel;
struct Item {
    Id begin, stop;
    Tape part;
};
struct Row {
    Tape en, de;
    std::vector<Item> edits;
    std::size_t at;
};
struct Cost {
    double forward = 0., relative = 0., reverse = 0., numerator = 0., largest = 0., smallest = 0.;
    double wins = 0., losses = 0., lift = 0., drop = 0., covered = 0., uncovered = 0.;
    void target(double p, double q, double n) {
        forward += std::log(p / n);
        relative += std::log(p / (n * q));
    }
    void source(double before, double after, double m, double n, double q) {
        double change = std::log(after / before);
        numerator += change;
        reverse += change + std::log(m / n);
        largest = std::max(largest, change);
        smallest = std::min(smallest, change);
        wins += change > 1.e-10;
        losses += change < -1.e-10;
        lift += std::max(change, 0.);
        drop += std::min(change, 0.);
        covered += before / m <= q && after / n > q;
        uncovered += after / n <= q && before / m > q;
    }
    void output(const Cost& base, float* p) const {
        for (double v : {forward - base.forward, relative - base.relative, reverse, numerator, largest,
                         smallest, wins, losses, lift, drop, covered, uncovered}) {
            check(std::isfinite(v), "Finite change");
            *p++ = std::abs(v) < 1.e-10 ? 0.f : float(v);
        }
    }
};
using Result = std::array<float, 24>;
void change(const Row& r, const Table& forward, const Table& reverse, Result* dest) {
    if (r.edits.empty())
        return;
    Sentence english(forward, r.en);
    Sentence german(reverse, r.de);
    std::vector<Probability> old(r.en.size());
    for (Id p = 1; p + 1 < r.en.size(); ++p)
        old[p] = german.sum(r.en[p]);
    auto cost = [&](const Tape& t) {
        std::array<Cost, 2> values{};
        for (Id j = 1; j + 1 < t.size(); ++j) {
            auto p = english.sum(t[j]);
            auto q = forward.background(t[j]);
            values[0].target(p.prior, q, r.en.size() - 1.);
            values[1].target(p.conditional, q, r.en.size() - 1.);
        }
        return values;
    };
    auto before = cost(r.de);
    for (auto& option : r.edits) {
        check(option.begin > 0 && option.begin <= option.stop && option.stop < r.de.size(),
              "Known boundaries");
        Tape next(r.de.begin(), r.de.begin() + option.begin);
        next.insert(next.end(), option.part.begin(), option.part.end());
        next.insert(next.end(), r.de.begin() + option.stop, r.de.end());
        check(next.size() >= 3 && (next.size() >= 5 || next.size() == r.de.size()) &&
                  std::abs(int(next.size()) - int(r.de.size())) <= 5,
              "Whole translation");
        auto now = cost(next);
        Sentence revised(reverse, next);
        for (Id j = 1; j + 1 < r.en.size(); ++j) {
            auto p = revised.sum(r.en[j]);
            auto q = reverse.background(r.en[j]);
            now[0].source(old[j].prior, p.prior, r.de.size() - 1., next.size() - 1., q);
            now[1].source(old[j].conditional, p.conditional, r.de.size() - 1., next.size() - 1., q);
        }
        now[0].output(before[0], dest->data());
        now[1].output(before[1], dest->data() + 12);
        ++dest;
    }
}
} // namespace shifts

int main(int argc, char** argv) {
    using namespace shifts;
    check(argc == 8,
          "Need vocabularies, counts, forward and inverse estimates, input, output and workers");
    std::string path = argv[1];
    auto en = lexicon(path + "/english.words"), de = lexicon(path + "/german.words");
    Table forward(argv[2], argv[3], false), reverse(argv[2], argv[4], true);
    std::ifstream in(argv[5]);
    check(in.good(), "Read changes");
    std::string line;
    std::size_t n = 0;
    std::vector<Row> docs;
    while (std::getline(in, line)) {
        Row r;
        r.at = n;
        int k = std::stoi(line);
        check(bool(std::getline(in, line)) && k >= 0, "English source");
        r.en = tokens(line, en, true);
        check(bool(std::getline(in, line)), "German text");
        r.de = tokens(line, de, false);
        while (k--) {
            check(bool(std::getline(in, line)), "One alternative");
            std::istringstream parts(line);
            Id j, width;
            check(bool(parts >> j >> width), "Start position and width");
            std::string text;
            std::getline(parts, text);
            Tape ids;
            encode(de, ids, text, false, false);
            r.edits.push_back({j + 1, j + width + 1, std::move(ids)});
            ++n;
        }
        docs.emplace_back(std::move(r));
    }
    check(in.eof() && n > 0, "Complete changes");
    std::vector<Result> out(n);
    const int workers = std::stoi(argv[7]);
#pragma omp parallel for num_threads(workers) schedule(dynamic)
    for (std::size_t i = 0; i < docs.size(); ++i)
        change(docs[i], forward, reverse, out.data() + docs[i].at);
    save(argv[6], out);
    std::cout << docs.size() << " " << n << " " << out[0].size() << "\n";
}
