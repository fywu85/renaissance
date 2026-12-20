#pragma once
#include "context.hpp"
#include <cstdlib>
#include <iterator>

// A class held in the estimator's residual label retains its empirical share within that label.
namespace channel {
using namespace sense;
constexpr Id Unknown = std::numeric_limits<Id>::max();
struct Probability {
    double prior = 0., conditional = 0.;
    Probability& operator+=(Probability x) {
        prior += x.prior;
        conditional += x.conditional;
        return *this;
    }
};
inline Probability operator-(const Probability& a, const Probability& b) {
    return {a.prior - b.prior, a.conditional - b.conditional};
}
inline Probability operator+(const Probability& a, const Probability& b) {
    return {a.prior + b.prior, a.conditional + b.conditional};
}
struct Aligned {
    Id other;
    Id count;
    unsigned char label;
};

struct Table {
    std::vector<Marginal> from, to;
    std::vector<Id> start;
    std::vector<Aligned> cells;
    std::vector<Id> labels;
    std::vector<Labels> trained;
    std::vector<Key> left;
    std::vector<Feature> features;
    Id cutoff;
    double mass;
    Table(const std::string& root, const std::string& conditional, bool reverse) {
        from = load<Marginal>(root + (reverse ? "/de" : "/en"));
        to = load<Marginal>(root + (reverse ? "/en" : "/de"));
        auto joint = load<Cell>((reverse ? conditional : root) + "/joint");
        left = load<Key>(conditional + "/index");
        features = load<Feature>(conditional + "/weights");
        cutoff = threshold(from);
        mass = double(to.size());
        for (auto& w : to)
            mass += w.tokens;
        check(left.back() == features.size() && left.size() == from.size() + 1, "Forecast index");
        start.resize(left.size());
        labels.resize(from.size(), Unknown);
        cells.reserve(joint.size());
        for (Id e = 0; e < from.size(); ++e) {
            start[e] = Id(cells.size());
            bool seen = left[e] != left[e + 1];
            if (seen) {
                labels[e] = Id(trained.size());
                trained.emplace_back(e, joint);
                check(trained.back().active() && trained.back().total == from[e].links,
                      "Conditional distribution");
            }
            while (cells.size() < joint.size() && joint[cells.size()].link.en == e) {
                auto rec = joint[cells.size()];
                int label = 0;
                if (seen) {
                    const auto& d = trained.back();
                    while (label < int(d.explicit_count) && d.targets[label].word != rec.link.de)
                        ++label;
                    check(label < int(d.targets.size()), "Translation class");
                }
                cells.push_back({rec.link.de, rec.count, static_cast<unsigned char>(label)});
            }
        }
        start.back() = Id(cells.size());
        check(cells.size() == joint.size(), "All lexical probabilities");
    }

    double background(Id target) const {
        return (target < to.size() ? 1. + to[target].tokens : 1.) / mass;
    }

    Scores factors(const Tape& input, Id p) const {
        Scores result{};
        Id e = input[p];
        if (e >= labels.size() || labels[e] == Unknown)
            return result;
        const auto& table = trained[labels[e]];
        auto keys = context(input, p, from, cutoff);
        result = table.bias;
        for (auto k : keys) {
            auto end = features.begin() + left[e + 1];
            auto it = std::lower_bound(features.begin() + left[e], end, k,
                                       [](const Feature& v, Key query) { return v.cue < query; });
            for (; it != end && it->cue == k; ++it)
                result[it->label] += it->weight;
        }
        normalize(result, table.targets.size());
        for (std::size_t j = 0; j < table.targets.size(); ++j)
            result[j] /= table.prior[j];
        return result;
    }
    Probability probability(Id head, const Scores& multiplier, Id target) const {
        if (head >= from.size() || target >= to.size() || !head || !target)
            return {};
        auto end = cells.begin() + start[head + 1];
        auto it = std::lower_bound(cells.begin() + start[head], end, target,
                                   [](const Aligned& v, Id w) { return v.other < w; });
        if (it == end || it->other != target)
            return {};
        double q = double(it->count) / from[head].links;
        return {q, labels[head] == Unknown ? q : q * multiplier[it->label]};
    }
};
struct Sentence {
    const Table& model;
    Tape words;
    std::vector<Scores> ratios;
    Sentence(const Table& m, Tape raw) : model(m), words(std::move(raw)), ratios(words.size()) {
        check(words.size() >= 3 && words.front() == 0 && words.back() == 0, "Nonempty bounded word tape");
        for (Id p = 1; p + 1 < words.size(); ++p)
            ratios[p] = model.factors(words, p);
    }
    Probability get(Id p, Id target) const { return model.probability(words[p], ratios[p], target); }
    Probability sum(Id target) const {
        double q = model.background(target);
        Probability prob{q, q};
        for (Id p = 1; p + 1 < words.size(); ++p)
            prob += get(p, target);
        return prob;
    }
};
inline Tape tokens(const std::string& line, const Lexicon& lookup, bool source) {
    Tape v{0};
    encode(lookup, v, line, source, false);
    v.push_back(0);
    return v;
}
} // namespace channel
