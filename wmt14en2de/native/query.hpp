#pragma once
#include "model.hpp"
#include "span.hpp"
#include <cmath>
#include <unordered_map>

namespace branches {
struct KeyHash {
    size_t operator()(const Phrase& p) const {
        return mix(((uint64_t(p[0]) * 1000003 + p[1]) * 1000003 + p[2]) * 1000003 + p[3]);
    }
};
using Map = std::unordered_map<Phrase, Id, KeyHash>;
inline void lookup(Map& out, const std::string& path) {
    auto phrases = load<Phrase>(path);
    out.reserve(phrases.size());
    for (Id i = 0; i < phrases.size(); i++)
        out.emplace(phrases[i], i);
    check(out.size() == phrases.size(), "Distinct keys");
}

struct Database {
    Map english, german;
    spans::Lexicon en, de;
    std::vector<Fit> tables[2];
    Tape counts;
    Id total = 0;
    void read(std::string source, std::string root) {
        en = spans::lexicon(source + "/english.words");
        de = spans::lexicon(source + "/german.words");
        lookup(english, source + "/english.grams");
        lookup(german, root + "/de.grams");
        tables[0] = load<Fit>(root + "/left.bin");
        tables[1] = load<Fit>(root + "/right.bin");
        counts = load<Id>(root + "/de.pos");
        total = load<Id>(source + "/sentences.pos").size() - 1;
        check(counts.size() == german.size() + 1 && tables[0].size() == german.size() &&
                  tables[1].size() == german.size(),
              "Registered model sizes");
    }
    Id id(const Phrase& key) const {
        if (!key[0])
            return ROOT;
        auto f = german.find(key);
        return f == german.end() ? ROOT : f->second;
    }
    Id count(Id i) const { return i == ROOT ? total : counts[i + 1] - counts[i]; }
};

struct Prob {
    double base, conditioned;
    bool fitted;
};

struct Prediction {
    double prior = 1., left = 1., right = 1., independent = 1., word_prior = 1.;
    Id observed = 0, modeled = 0;
};

struct Source {
    const Database& db;
    Tape on;
    Id serial = 0;
    std::unordered_map<Phrase, Prediction, KeyHash> cache;
    explicit Source(const Database& d) : db(d), on(db.english.size()) {}
    void activate(const std::string& line) {
        cache.clear();
        ++serial;
        Tape words;
        spans::encode(db.en, words, line, true, false);
        for (Id i = 0; i < words.size(); i++) {
            Phrase p{};
            for (Id j = 0; j < 2 && j + i < words.size(); j++) {
                p[j] = words[i + j];
                auto loc = db.english.find(p);
                if (loc != db.english.end())
                    on[loc->second] = serial;
            }
        }
    }
    Prob conditional(Phrase p, int dir) const {
        const Id i = db.id(p);
        if (i == ROOT) {
            if (!p[1])
                return {.5 / db.total, .5 / db.total, false};
            // Drop the farthest word. Cap the inferred background probability
            // by the largest count that could have missed the four-row cutoff.
            auto back = conditional(parent(p, 1 - dir), dir);
            const Id h = db.id(parent(p, dir));
            if (h != ROOT) {
                double ratio = std::min(1., 3.5 / (db.count(h) * back.base));
                back.base *= ratio;
                back.conditioned *= ratio;
            }
            back.fitted = false;
            return back;
        }
        const auto& m = db.tables[dir][i];
        const double base = double(db.count(i)) / db.count(m.parent);
        if (!m.used)
            return {base, base, false};
        double logit = m.bias;
        for (Id j = 0; j < m.used; j++)
            if (on[m.cues[j]] == serial)
                logit += m.weights[j];
        return {base, sigmoid(logit), true};
    }
    Prediction compute(Phrase p) const {
        int n = width(p);
        Prediction out;
        double right_prior = 1;
        for (int i = 0; i < n; ++i) {
            auto one = conditional({p[i], 0, 0, 0}, 0);
            out.independent *= one.conditioned;
            out.word_prior *= one.base;
            Phrase a{}, b{};
            for (int j = 0; j <= i; ++j) {
                a[j] = p[j];
                b[j] = p[n - i - 1 + j];
            }
            auto l = conditional(a, 0), r = conditional(b, 1);
            out.left *= l.conditioned;
            out.right *= r.conditioned;
            out.prior *= l.base;
            right_prior *= r.base;
            if (i == n - 1)
                out.modeled = int(l.fitted) + int(r.fitted);
        }
        Id key = db.id(p);
        out.observed = key != ROOT;
        if (out.observed) {
            const double actual = double(db.count(key)) / db.total;
            check(std::abs(out.prior - actual) < 1e-10 && std::abs(right_prior - actual) < 1e-10,
                  "Both unconditional products must reproduce sentence frequency");
        }
        out.prior = std::sqrt(out.prior * right_prior);
        return out;
    }
    Prediction query(const Phrase& p) {
        auto it = cache.find(p);
        if (it == cache.end())
            it = cache.emplace(p, compute(p)).first;
        return it->second;
    }
};
} // namespace branches
