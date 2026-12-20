// For each German prefix (or suffix), learn only from sentences containing it.
// The empty parent supplies the one-word models shared by both factorizations.
#include "model.hpp"
#include <iomanip>
using namespace branches;

struct Corpus {
    Sparse en, sources, de;
    std::vector<Phrase> ekeys, gkeys;
    Tape ends{0};
    Corpus(std::string src, std::string tar) {
        en.read(src + "/english");
        sources.read(src + "/sentences");
        de.read(tar + "/de");
        ekeys = load<Phrase>(src + "/english.grams");
        gkeys = load<Phrase>(tar + "/de.grams");
        check(en.size() == ekeys.size() && de.size() == gkeys.size() &&
                  en.values.size() == sources.values.size(),
              "Wrong posting lists");
        int n = 1;
        for (Id i = 0; i < gkeys.size(); ++i) {
            if (width(gkeys[i]) != n) {
                ends.push_back(i);
                n++;
            }
            check(n == width(gkeys[i]) && (ends.back() == i || gkeys[i - 1] < gkeys[i]),
                  "Unsorted German keys");
        }
        ends.push_back(gkeys.size());
        check(ends.size() == 5, "Need all orders");
    }
    Id parent_id(Id i, int dir) const {
        Phrase h = parent(gkeys[i], dir);
        auto p = gkeys.begin() + ends[width(h) - 1], q = gkeys.begin() + ends[width(h)];
        auto a = std::lower_bound(p, q, h);
        check(a != q && *a == h, "Missing German parent");
        return a - gkeys.begin();
    }
};

struct Learner {
    const Corpus& c;
    std::vector<Tape> history;
    Tape active, used, joint, bit, positives;
    std::vector<Evidence> candidates[2];
    std::vector<Sample> cases;
    std::vector<std::pair<Id, Id>> draws;
    Id h = ROOT, total = 0;
    explicit Learner(const Corpus& data)
        : c(data), history(c.en.size()), joint(c.en.size()), bit(c.en.size()),
          positives(c.sources.size()) {}
    void open(Id head) {
        for (Id x : active)
            history[x].clear();
        active.clear();
        h = head;
        total = h == ROOT ? c.sources.size() : c.de.count(h);
        if (h == ROOT || total < 8)
            return;
        for (auto i = c.de.begin(h); i != c.de.end(h); ++i) {
            for (auto a = c.sources.begin(*i); a != c.sources.end(*i); ++a) {
                if (history[*a].empty())
                    active.push_back(*a);
                history[*a].push_back(*i);
            }
        }
    }
    Id occurrences(Id x) const { return h == ROOT ? c.en.count(x) : history[x].size(); }
    const Id* locations(Id x) const { return h == ROOT ? c.en.begin(x) : history[x].data(); }

    void select(Id g, Fit& model) {
        used.clear();
        const Id yes = c.de.count(g);
        for (auto s = c.de.begin(g); s != c.de.end(g); ++s) {
            positives[*s] = g + 1;
            for (auto x = c.sources.begin(*s); x != c.sources.end(*s); ++x)
                if (joint[*x]++ == 0)
                    used.push_back(*x);
        }
        for (auto& v : candidates)
            v.clear();
        for (Id x : used) {
            Id both = joint[x];
            joint[x] = 0;
            Id hx = occurrences(x);
            check(both <= hx && hx - both <= total - yes, "Child must imply parent");
            if (hx == total || hx < 3)
                continue;
            // Conditioning can reverse the unconditional association.
            const bool excess = uint64_t(total) * both > uint64_t(yes) * hx;
            if ((excess ? both : hx - both) < 3)
                continue;
            double val = evidence(both, hx, yes, total);
            if (val >= 2.)
                candidates[bool(c.ekeys[x][1])].push_back({val, x});
        }
        for (auto& list : candidates) {
            auto n = std::min<size_t>(Capacity / 2, list.size());
            std::partial_sort(list.begin(), list.begin() + n, list.end());
            for (Id k = 0; k < n; k++) {
                Id x = list[k].word;
                bit[x] = Id(1) << (1 + model.used);
                model.cues[model.used++] = x;
            }
        }
    }

    // Stratified systematic draws on the parent, the child, and each enabled
    // cue in the parent. Correct for multiplicity, then restore exact class mass.
    void sample(Id g, Id layer, Id count, Id number, const Id* list) {
        uint64_t offset = number == count ? 0 : mix((uint64_t(g + 1) << 32) | layer) % count;
        for (Id i = 0; i < number; ++i) {
            Id k = number == count ? i : Id((offset + uint64_t(i) * count / number) % count);
            Id s = list ? list[k] : k;
            Id mask = 1;
            for (auto x = c.sources.begin(s); x != c.sources.end(s); ++x)
                mask |= bit[*x];
            draws.emplace_back(mask, positives[s] == g + 1);
        }
    }
    uint64_t fit(Id g, Fit& m) {
        const Id yes = c.de.count(g);
        check(yes <= total, "Subset invariant");
        m.parent = h;
        m.bias = std::log((yes + .5) / (total - yes + .5));
        if (yes < 4 || total - yes < 4)
            return 0;
        select(g, m);
        if (!m.used)
            return 0;
        draws.clear();
        Vector exposure{};
        const Id uniform =
            (total <= 256 || 2 * yes >= total) ? total : std::min<Id>(total, 96 + std::min<Id>(yes, 512));
        sample(g, 0, total, uniform, h == ROOT ? nullptr : c.de.begin(h));
        exposure[0] = double(uniform) / total;
        double extra = 0;
        if (uniform < total) {
            Id positive = std::min<Id>(yes, 768);
            sample(g, 1, yes, positive, c.de.begin(g));
            extra = double(positive) / yes;
            for (Id j = 0; j < m.used; ++j) {
                Id x = m.cues[j], n = occurrences(x);
                Id k = std::min<Id>(n, 16 + std::min<Id>(yes / 4, 80));
                sample(g, j + 2, n, k, locations(x));
                exposure[j + 1] = double(k) / n;
            }
        }
        for (Id j = 0; j < m.used; ++j)
            bit[m.cues[j]] = 0;
        std::sort(draws.begin(), draws.end());
        cases.clear();
        double n0 = 0, n1 = 0;
        for (size_t i = 0, j; i < draws.size(); i = j) {
            Id mask = draws[i].first, matches = 0;
            for (j = i; j < draws.size() && draws[j].first == mask; ++j)
                matches += draws[j].second;
            double mu = dot(mask, exposure);
            double a = (j - i - matches) / mu, b = matches / (mu + extra);
            cases.push_back({mask, a, b});
            n0 += a;
            n1 += b;
        }
        check(n0 > 0 && n1 > 0, "Both outcomes required");
        for (auto& cell : cases) {
            cell.no *= (total - yes) / n0;
            cell.yes *= yes / n1;
        }
        Vector solution{};
        solution[0] = std::log(double(yes) / (total - yes));
        m.gain = maximize(cases, solution, 1 + m.used);
        m.bias = solution[0];
        for (Id j = 0; j < m.used; ++j)
            m.weights[j] = solution[j + 1];
        return draws.size();
    }
};

int main(int argc, char** argv) {
    check(argc == 5, "English postings, German postings, destination, workers");
    omp_set_num_threads(std::stoi(argv[4]));
    Corpus c(argv[1], argv[2]);
    std::vector<Fit> fits(c.de.size());
    for (int dir = 0; dir < 2; dir++) {
        for (int n = dir + 1; n <= 4; n++) {
            Id l = c.ends[n - 1], r = c.ends[n];
            uint64_t draws = 0, trained = 0, terms = 0;
            Sparse todo;
            Id base = 0;
            if (n > 1) {
                base = c.ends[n - 2];
                Sparse parent;
                parent.values.resize(r - l);
                parent.ends.resize(r - l + 1);
#pragma omp parallel for schedule(static)
                for (Id i = l; i < r; i++) {
                    parent.values[i - l] = c.parent_id(i, dir) - base;
                    parent.ends[i - l + 1] = i - l + 1;
                }
                todo = parent.transpose(l - base);
            }
#pragma omp parallel reduction(+ : draws)
            {
                Learner learner(c);
                if (n == 1) {
                    learner.open(ROOT);
#pragma omp for schedule(dynamic, 64)
                    for (Id i = l; i < r; i++)
                        draws += learner.fit(i, fits[i]);
                } else {
#pragma omp for schedule(dynamic, 1)
                    for (Id j = 0; j < todo.size(); j++) {
                        if (!todo.count(j))
                            continue;
                        learner.open(base + j);
                        for (auto f = todo.begin(j); f != todo.end(j); ++f) {
                            auto i = l + *f;
                            fits[i] = Fit{};
                            draws += learner.fit(i, fits[i]);
                        }
                    }
                }
            }
            double gain = 0;
            for (Id i = l; i < r; i++) {
                const Fit& m = fits[i];
                check(m.used <= Capacity && m.gain >= 0 && std::isfinite(m.gain) && std::isfinite(m.bias),
                      "Bad conditional model");
                for (Id j = 0; j < m.used; ++j)
                    check(std::isfinite(m.weights[j]), "Invalid coefficient");
                trained += bool(m.used);
                terms += m.used;
                gain += m.gain;
            }
            std::cout << dir << " " << n << " " << r - l << " " << trained << " " << terms << " " << draws
                      << " " << std::setprecision(14) << gain << std::endl;
        }
        save(std::string(argv[3]) + (dir ? "/right.bin" : "/left.bin"), fits);
    }
}
