// Each English and German token has a single slot in a sentence-wide
// matching. Unchanged German words also compete for English partners.
#include "competition.hpp"
#include "translate.hpp"
#include <omp.h>
#include <iomanip>
namespace matching {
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
struct Scores {
    double null = 0.;
    Independent left, right;
    Posterior fit;
};
struct Priors {
    std::vector<double> source, target, positions;
    explicit Priors(std::string root)
        : source(load<double>(root + "/en")), target(load<double>(root + "/de")),
          positions(load<double>(root + "/position")) {
        check(positions.size() == Bins, "All relative position bins");
    }
    double prob(Id w, bool german) const {
        const auto& q = german ? target : source;
        return w < q.size() ? q[w] : .5;
    }
    Scores evaluate(const Sentence& e, const Sentence& d) const {
        Id n = Id(e.words.size() - 2), m = Id(d.words.size() - 2);
        double scale = 1. / std::sqrt(double(n) * m);
        std::vector<Edge> edges;
        Scores p;
        std::vector<double> a(n), b(m);
        auto coefficient = [&](Id w, bool german, double background) {
            double q = prob(w, german);
            p.null += std::log1p(-q);
            return std::sqrt(q / background) / (1. - q);
        };
        for (Id i = 0; i < n; ++i)
            a[i] = coefficient(e.words[i + 1], false, d.model.background(e.words[i + 1]));
        for (Id j = 0; j < m; ++j)
            b[j] = coefficient(d.words[j + 1], true, e.model.background(d.words[j + 1]));
        // Relative to independent word frequencies, the two directions give
        // q_E * p(D|E)/p(D) and q_D * p(E|D)/p(E). Take their geometric mean,
        // then divide by both unmatched probabilities and the length scale.
        for (Id i = 0; i < n; ++i)
            for (Id j = 0; j < m; ++j) {
                double u = e.get(i + 1, d.words[j + 1]).conditional;
                if (u <= 0.)
                    continue;
                double v = d.get(j + 1, e.words[i + 1]).conditional;
                if (v <= 0.)
                    continue;
                double w = std::sqrt(u * v) * a[i] * b[j] * scale * positions[bucket(i, j, n, m)];
                check(w > 0. && std::isfinite(w), "Positive finite edge");
                edges.push_back({i, j, w});
            }
        p.left = relax(n, m, edges, false);
        p.right = relax(m, n, edges, true);
        p.fit = solve(n, m, edges);
        if (p.fit.residual > 1.e-4)
            p.fit = solve(n, m, edges, 192);
        return p;
    }
};

struct Comparison {
    double improvement = 0., damage = 0., best = 0., worst = 0.;
    void add(double d) {
        improvement += std::max(0., d);
        damage += std::min(0., d);
        best = std::max(best, d);
        worst = std::min(worst, d);
    }
    void compare(const std::vector<double>& a, const std::vector<double>& b) {
        check(a.size() == b.size(), "Align the same English words");
        for (Id i = 0; i < a.size(); ++i)
            add(b[i] - a[i]);
    }
};
struct Target {
    double old = 0., now = 0.;
    Comparison rest;
    void compare(const std::vector<double>& a, const std::vector<double>& b, const Item& x) {
        Id i = x.begin - 1, j = x.stop - 1, k = i + x.part.size();
        check(i <= j && j <= a.size() && k <= b.size() && a.size() - j == b.size() - k, "Same flanks");
        for (Id p = 0; p < i; ++p)
            rest.add(b[p] - a[p]);
        for (Id p = 0; p < a.size() - j; ++p)
            rest.add(b[k + p] - a[j + p]);
        for (Id p = i; p < j; ++p)
            old += a[p];
        for (Id p = i; p < k; ++p)
            now += b[p];
    }
};

using Result = std::array<float, 52>;
Result difference(const Scores& a, const Scores& b, const Item& edit) {
    Result values;
    Id k = 0;
    auto put = [&](std::initializer_list<double> fields) {
        for (double v : fields) {
            check(k < values.size() && std::isfinite(v), "All features finite");
            values[k++] = std::abs(v) < 1.e-10 ? 0.f : float(v);
        }
    };
    auto compare = [&](const std::vector<double>& x, const std::vector<double>& y,
                       const std::vector<double>& u, const std::vector<double>& v) {
        Comparison english;
        english.compare(x, y);
        Target german;
        german.compare(u, v, edit);
        put({english.improvement, english.damage, english.best, english.worst, german.old, german.now,
             german.now - german.old, german.rest.improvement, german.rest.damage, german.rest.best,
             german.rest.worst});
    };
    double null = b.null - a.null;
    double left = b.left.partition - a.left.partition, right = b.right.partition - a.right.partition;
    put({null});
    for (bool reverse : {false, true}) {
        auto& x = reverse ? a.right : a.left;
        auto& y = reverse ? b.right : b.left;
        put({y.partition - x.partition, null + (y.partition - x.partition), y.expected - x.expected,
             y.certainty - x.certainty, y.excess - x.excess, y.collisions - x.collisions});
    }
    compare(a.left.cover, b.left.cover, a.right.cover, b.right.cover);
    compare(a.right.visits, b.right.visits, a.left.visits, b.left.visits);
    double z = b.fit.partition - a.fit.partition;
    put({z, z + null, z - .5 * (left + right), b.fit.expected - a.fit.expected,
         b.fit.certainty - a.fit.certainty, b.fit.entropy - a.fit.entropy});
    compare(a.fit.source, b.fit.source, a.fit.target, b.fit.target);
    check(k == values.size(), "Expected feature count");
    return values;
}

struct Quality {
    double largest = 0.;
    std::uint64_t total = 0, warning = 0, failure = 0;
    void add(const Scores& y) {
        double error = y.fit.residual;
        largest = std::max(error, largest);
        ++total;
        warning += error > 1.e-4;
        failure += error > 1.e-2;
    }
};
Quality change(const Row& r, const Table& forward, const Table& reverse, const Priors& priors,
               Result* dest) {
    Quality q;
    if (r.edits.empty())
        return q;
    Sentence english(forward, r.en);
    auto base = priors.evaluate(english, Sentence(reverse, r.de));
    q.add(base);
    for (auto& x : r.edits) {
        check(x.begin > 0 && x.begin <= x.stop && x.stop < r.de.size(), "Known boundaries");
        Tape next(r.de.begin(), r.de.begin() + x.begin);
        next.insert(next.end(), x.part.begin(), x.part.end());
        next.insert(next.end(), r.de.begin() + x.stop, r.de.end());
        check(next.size() >= 3 && (next.size() >= 5 || next.size() == r.de.size()) &&
                  std::abs(int(next.size()) - int(r.de.size())) <= 5,
              "Whole translation");
        auto candidate = priors.evaluate(english, Sentence(reverse, next));
        q.add(candidate);
        *dest++ = difference(base, candidate, x);
    }
    return q;
}
} // namespace matching

int main(int argc, char** argv) {
    using namespace matching;
    check(argc == 9,
          "Need vocabularies, counts, forward and inverse estimates, input, output and workers");
    std::string path = argv[1];
    auto en = lexicon(path + "/english.words"), de = lexicon(path + "/german.words");
    Table forward(argv[2], argv[3], false), reverse(argv[2], argv[4], true);
    Priors prior(argv[8]);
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
    std::uint64_t total = 0, warning = 0, failure = 0;
    double largest = 0.;
#pragma omp parallel for num_threads(workers) schedule(dynamic) reduction(+ : total, warning, failure)   \
    reduction(max : largest)
    for (std::size_t i = 0; i < docs.size(); ++i) {
        auto q = change(docs[i], forward, reverse, prior, out.data() + docs[i].at);
        total += q.total;
        warning += q.warning;
        failure += q.failure;
        largest = std::max(largest, q.largest);
    }
    save(argv[6], out);
    std::cout << docs.size() << " " << n << " " << out[0].size() << " " << total << " " << warning << " "
              << failure << " " << std::setprecision(12) << largest << "\n";
}
