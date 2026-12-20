#pragma once
#include "link.hpp"
#include <cmath>
#include <vector>
namespace matching {

// One unmatched choice with weight 1 per word. Each positive edge has an odds
// ratio relative to leaving both words unmatched. Work in odds, never in Z.
struct Edge {
    Id i, j;
    double weight, source = 1., target = 1., posterior = 0.;
};
struct Total {
    double largest = 0., rest = 1.;
    void add(double w) {
        if (w > largest) {
            rest += largest;
            largest = w;
        } else
            rest += w;
    }
    double sum() const { return rest + largest; }
    double excluding(double w) const { return w == largest ? rest : largest + std::max(1., rest - w); }
};
struct Posterior {
    double partition = 0., expected = 0., certainty = 0., entropy = 0., residual = 0.;
    int sweeps = 0;
    std::vector<double> source, target;
};

// Sum-product on the matching graph. A message is the probability of being
// available to this edge if that edge is absent. Exact on trees at convergence.
// Averaging in log space avoids oscillation at sites with two strong neighbors.
inline Posterior solve(Id n, Id m, std::vector<Edge>& edges, int limit = 64) {
    std::vector<Total> from(n), to(m);
    auto collect = [&] {
        std::fill(from.begin(), from.end(), Total{});
        std::fill(to.begin(), to.end(), Total{});
        for (const auto& e : edges) {
            from[e.i].add(e.weight * e.target);
            to[e.j].add(e.weight * e.source);
        }
    };
    Posterior fit;
    collect();
    for (int iter = 0; iter < limit; ++iter) {
        double error = 0.;
        for (auto& e : edges) {
            double a = 1. / from[e.i].excluding(e.weight * e.target);
            double b = 1. / to[e.j].excluding(e.weight * e.source);
            error = std::max({error, std::abs(e.source - a) / (a + e.source),
                              std::abs(e.target - b) / (b + e.target)});
            e.source = std::sqrt(e.source * a);
            e.target = std::sqrt(e.target * b);
        }
        ++fit.sweeps;
        collect();
        if (error < 1.e-8)
            break;
    }
    // Bethe log partition. Check the mass incident to each word against its
    // chance of being covered computed directly from the incoming messages.
    fit.source.resize(n);
    fit.target.resize(m);
    double energy = 0.;
    for (auto& e : edges) {
        double odds = e.weight * e.source * e.target;
        e.posterior = odds / (1. + odds);
        fit.expected += e.posterior;
        fit.certainty += e.posterior * e.posterior;
        energy += e.posterior * std::log(e.weight);
        fit.partition -= std::log1p(odds);
        fit.source[e.i] += e.posterior;
        fit.target[e.j] += e.posterior;
    }
    auto add = [&](const std::vector<Total>& sums, std::vector<double>& cover) {
        for (Id i = 0; i < sums.size(); ++i) {
            double den = sums[i].sum();
            double mass = 1. - 1. / den;
            fit.partition += std::log(den);
            fit.residual = std::max(fit.residual, std::abs(cover[i] - mass));
            cover[i] = mass;
        }
    };
    add(from, fit.source);
    add(to, fit.target);
    fit.entropy = fit.partition - energy;
    return fit;
}

// In each independent direction the destination is free to be used multiple
// times. Compare the expected number of duplicate claims to the joint fit.
struct Independent {
    double partition = 0., expected = 0., certainty = 0., excess = 0., collisions = 0.;
    std::vector<double> visits, cover;
};
inline Independent relax(Id n, Id m, const std::vector<Edge>& edges, bool reverse) {
    Independent p;
    p.cover.resize(n);
    p.visits.resize(m);
    std::vector<double> sums(n, 1.);
    for (const auto& e : edges)
        sums[reverse ? e.j : e.i] += e.weight;
    for (Id i = 0; i < n; ++i) {
        p.partition += std::log(sums[i]);
        p.cover[i] = 1. - 1. / sums[i];
        p.expected += p.cover[i];
    }
    for (const auto& e : edges) {
        double q = e.weight / sums[reverse ? e.j : e.i];
        p.certainty += q * q;
        double& total = p.visits[reverse ? e.i : e.j];
        p.collisions += total * q;
        total += q;
    }
    for (double v : p.visits)
        p.excess += std::max(0., v - 1.);
    return p;
}
} // namespace matching
