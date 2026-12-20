// Translate the same English interval in two ways. Hold all other output fixed.
#include "search.hpp"
#include <omp.h>
#include <limits>
#include <map>
#include <set>
#include <tuple>

namespace assembly {
using namespace blocks;
constexpr Id Target = 2 * MaxGerman;
constexpr Id MaxChange = 5;
constexpr Id Keep = 5;
constexpr int Menus = 5;
struct Surface {
    // Direct mass, direct count, straight and inverse mass, then mass under
    // order priors based on widths, English content, context and both languages.
    float direct = 0, count = 0, straight = 0, inverse = 0;
    float shape = 0, inside = 0, outside = 0, joint = 0;
    float combinations = 0, peak = 0, inverted = 0, cut = 0;
    float near_length = 0, far_length = 0, rank_first = 0, rank_last = 0;
    float p_first = 0, p_last = 0;
    float logshape = 0, loginside = 0, logoutside = 0, logjoint = 0;
    float value(Id view) const {
        switch (view) {
        case 0:
            return direct;
        case 1:
            return straight;
        case 2:
            return inverse;
        case 3:
            return outside;
        case 4:
            return joint;
        }
        return 0;
    }
    void add(const Choice& c, bool flip) {
        auto d = c.score;
        double s = flip ? 1. : -1.;
        double u = c.a.probability(), v = c.b.probability();
        double p = u * v, weight = p * likelihood(s * d[3]);
        (flip ? inverse : straight) += p;
        shape += p * likelihood(s * d[0]);
        inside += p * likelihood(s * d[1]);
        outside += p * likelihood(s * d[2]);
        joint += weight;
        ++combinations;
        if (weight > peak) {
            peak = weight;
            inverted = flip;
            cut = c.middle - c.start;
            near_length = c.a.size;
            far_length = c.b.size;
            rank_first = c.a.rank;
            rank_last = c.b.rank;
            p_first = u;
            p_last = v;
            logshape = s * d[0];
            loginside = s * d[1];
            logoutside = s * d[2];
            logjoint = s * d[3];
        }
    }
    double score(int splits) const { return direct + joint / std::max(1, splits); }
};
static_assert(sizeof(Surface) == 22 * 4, "Feature fields");
struct Entry {
    Surface value;
    Id mask = 0;
    std::set<Tape> opposite;
};
struct Family {
    std::map<Tape, Entry> options;
    Id splits = 0, previous = 0;
    void shortlist() {
        using Item = std::pair<const Tape, Entry>;
        std::vector<Item*> v;
        for (Id j = 0; j < Menus; ++j) {
            v.clear();
            for (auto& q : options)
                if (q.second.value.value(j) > 0)
                    v.push_back(&q);
            auto best = [&](Item* a, Item* b) {
                auto p = a->second.value.value(j), q = b->second.value.value(j);
                if (p != q)
                    return p > q;
                if (a->first.size() != b->first.size())
                    return a->first.size() < b->first.size();
                return a->first < b->first;
            };
            auto k = std::min<std::size_t>(Keep, v.size());
            std::partial_sort(v.begin(), v.begin() + k, v.end(), best);
            for (std::size_t i = 0; i < k; ++i)
                v[i]->second.mask |= 1u << j;
        }
    }
};
struct Edit {
    Id sentence, start, remove, insert, mask, ways;
    std::array<Id, Target> words{};
    float source, source_size, relative, splits, options, before_size, after_size, left_trim, right_trim,
        moved, strength, old_score, new_score;
    Surface old, next;
};
static_assert(sizeof(Edit) == (18 + 13 + 44) * 4, "Packed output");
struct Input {
    Tape x, y;
};
struct Summary {
    Size searched{};
    std::uint64_t intervals = 0, aligned = 0, hits = 0, rivals = 0;
};
using Key = std::tuple<Id, Id, Tape>;

void add(std::map<Key, Edit>& seen, const Tape& y, const Tape& old, const Tape& next,
         const std::vector<unsigned char>& valid, Id sid, Id j, Id start, Id end, Id n, const Family& g,
         const Entry& a, const Entry& b, Id mask) {
    Id u = old.size(), v = next.size();
    if (std::abs(int(v) - int(u)) > int(MaxChange) || y.size() + v - u < 5 || y.size() < 5)
        return;
    Id l = 0, r = 0;
    while (l < std::min(u, v) && old[l] == next[l])
        ++l;
    while (l + r < std::min(u, v) && old[u - r - 1] == next[v - r - 1])
        ++r;
    Id remove = u - l - r, insert = v - l - r;
    if (!remove && !insert)
        return;
    auto alpha = [&](Id w) { return w < valid.size() && valid[w]; };
    if (!std::all_of(old.begin() + l, old.end() - r, alpha) ||
        !std::all_of(next.begin() + l, next.end() - r, alpha))
        return;
    if (j + l == 0 && (!insert || !remove || valid[next[l]] != 2))
        return;
    auto key = Key{j + l, remove, Tape(next.begin() + l, next.end() - r)};
    auto [it, fresh] = seen.try_emplace(key);
    Edit& out = it->second;
    out.mask |= mask;
    ++out.ways;
    double p = a.value.score(g.splits), q = b.value.score(g.splits);
    // Identify the best-supported common explanation independent of the German answer.
    // A proposal can survive on word order alone when its joint mass underflows.
    constexpr double floor = std::numeric_limits<float>::denorm_min();
    double strength = (std::log(std::max(p, floor)) + std::log(std::max(q, floor))) / (end - start);
    if (!fresh && strength <= out.strength)
        return;
    out.sentence = sid;
    out.start = j + l;
    out.remove = remove;
    out.insert = insert;
    std::copy(next.begin() + l, next.end() - r, out.words.begin());
    out.source = start;
    out.source_size = end - start;
    out.relative = std::abs((2. * start + (end - start)) / n - (2. * j + u) / y.size());
    out.splits = g.splits;
    out.options = g.options.size();
    out.before_size = u;
    out.after_size = v;
    out.left_trim = l;
    out.right_trim = r;
    out.moved = bool(mask & (1u << Menus));
    out.strength = strength;
    out.old_score = p;
    out.new_score = q;
    out.old = a.value;
    out.next = b.value;
}

void generate(const Table& t, const Estimator& model, const Input& row,
              const std::vector<unsigned char>& valid, Id sid, std::vector<Edit>& output,
              Summary& stats) {
    std::map<std::pair<Id, Id>, Family> groups;
    const Tape& y = row.y;
    std::map<Tape, Tape> locations;
    for (Id i = 0; i < y.size(); ++i) {
        Tape piece;
        for (Id j = i; j < std::min<Id>(y.size(), i + Target); ++j) {
            if (y[j] >= valid.size())
                break;
            piece.push_back(y[j]);
            locations[piece].push_back(i);
        }
    }
    auto direct = [&](Id i, Id m, const Atom& term) {
        if (m < 2)
            return;
        auto& value = groups[{i, i + m}].options[Tape(term.text, term.text + term.size)].value;
        value.direct = term.probability();
        value.count = term.origin.freq;
    };
    auto pair = [&](const Choice& c) {
        auto& g = groups[{c.start, c.end}];
        if (c.middle != g.previous) {
            g.previous = c.middle;
            ++g.splits;
        }
        Tape l(c.a.text, c.a.text + c.a.size), r(c.b.text, c.b.text + c.b.size);
        Tape ab = l, ba = r;
        ab.insert(ab.end(), r.begin(), r.end());
        ba.insert(ba.end(), l.begin(), l.end());
        g.options[ab].value.add(c, false);
        g.options[ba].value.add(c, true);
        if (ab != ba) {
            if (locations.count(ab))
                g.options[ba].opposite.insert(ab);
            if (locations.count(ba))
                g.options[ab].opposite.insert(ba);
        }
    };
    stats.searched = search(t, model, row.x, 5, direct, pair);
    stats.intervals = groups.size();
    std::map<Key, Edit> seen;
    for (auto& [span, g] : groups) {
        bool any = false;
        for (const auto& [old, a] : g.options) {
            auto group = locations.find(old);
            if (group == locations.end())
                continue;
            if (!any) {
                g.shortlist();
                ++stats.aligned;
                any = true;
            }
            ++stats.hits;
            for (auto& [next, b] : g.options) {
                Id mask = b.mask;
                if (b.opposite.count(old))
                    mask |= 1u << Menus;
                if (!mask || old == next)
                    continue;
                for (auto j : group->second) {
                    ++stats.rivals;
                    add(seen, y, old, next, valid, sid, j, span.first, span.second, row.x.size() - 2, g,
                        a, b, mask);
                }
            }
        }
    }
    for (const auto& q : seen)
        output.push_back(q.second);
}

void run(char** argv) {
    Table t;
    t.read(argv[1], argv[2]);
    Estimator model;
    model.read(argv[3]);
    std::string root = argv[4];
    auto en = lexicon(root + "/english.words"), de = lexicon(root + "/german.words");
    auto flags = load<unsigned char>(argv[5]);
    check(flags.size() == de.size() + 1, "German eligibility");
    std::ifstream f(argv[6]);
    std::string line;
    check(bool(f), "English inputs and drafts");
    std::vector<Input> batch;
    while (std::getline(f, line)) {
        Input w;
        w.x.push_back(0);
        encode(en, w.x, line, true, false);
        w.x.push_back(0);
        check(bool(std::getline(f, line)), "One draft per source");
        encode(de, w.y, line, false, false);
        batch.push_back(std::move(w));
    }
    int workers = std::stoi(argv[8]);
    std::vector<std::vector<Edit>> editions(batch.size());
    std::vector<Summary> reports(batch.size());
#pragma omp parallel for num_threads(workers) schedule(dynamic, 4)
    for (Id i = 0; i < batch.size(); ++i)
        generate(t, model, batch[i], flags, i, editions[i], reports[i]);
    std::ofstream out(argv[7], std::ios::binary);
    for (Id i = 0; i < batch.size(); ++i) {
        const auto& v = editions[i];
        auto& z = reports[i];
        if (v.size())
            out.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(Edit));
        std::cout << v.size() << " " << z.searched.direct << " " << z.searched.splits << " "
                  << z.searched.combinations << " " << z.intervals << " " << z.aligned << " " << z.hits
                  << " " << z.rivals << "\n";
    }
    out.close();
    check(out.good(), "Packed proposals");
}
} // namespace assembly
int main(int argc, char** argv) {
    assembly::check(argc == 9,
                    "Projection, dictionary, order, vocabulary, flags, drafts, output, threads");
    assembly::run(argv);
}
