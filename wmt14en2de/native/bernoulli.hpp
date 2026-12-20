#pragma once
#include "collection.hpp"
namespace bilingual {
constexpr int K = 24;
constexpr int D = K + 1;
using Vector = std::array<double, D>;
using Matrix = std::array<Vector, D>;
struct Cue {
    Id type = 0;
    Id count = 0;
    float coefficient = 0;
};
struct Model {
    float bias = 0;
    Id used = 0;
    Id count = 0;
    float objective = 0;
    Cue cues[K]{};
};
inline double sigmoid(double value) {
    if (value >= 0)
        return 1. / (1. + std::exp(-value));
    double t = std::exp(value);
    return t / (1. + t);
}
struct Sample {
    // Bit zero is the intercept. Remaining bits denote English unigrams and bigrams.
    Id mask;
    double no, yes;
};
inline double dot(Id mask, const Vector& x) {
    double total = 0;
    for (; mask; mask &= mask - 1)
        total += x[__builtin_ctz(mask)];
    return total;
}
inline double risk(const std::vector<Sample>& counts, const Vector& x) {
    double total = 0;
    for (const auto& row : counts) {
        double z = dot(row.mask, x);
        total += std::max(0., z) * row.no + std::max(0., -z) * row.yes +
                 (row.yes + row.no) * std::log1p(std::exp(-std::abs(z)));
    }
    for (int j = 1; j < D; ++j)
        total += .5 * x[j] * x[j];
    return total;
}

// Solve the positive-definite, regularized Bernoulli scoring equations by Cholesky.
inline Vector direction(const std::vector<Sample>& counts, const Vector& x, int n) {
    Vector grad{};
    Matrix h{};
    h[0][0] = 1.e-8;
    for (int j = 1; j < n; ++j) {
        grad[j] = -x[j];
        h[j][j] = 1.;
    }
    for (const auto& row : counts) {
        double p = sigmoid(dot(row.mask, x));
        double value = row.yes - (row.yes + row.no) * p;
        double w = (row.yes + row.no) * p * (1 - p);
        for (Id q = row.mask; q; q &= q - 1) {
            auto j = __builtin_ctz(q);
            grad[j] += value;
            for (Id t = q; t; t &= t - 1)
                h[__builtin_ctz(t)][j] += w;
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double a = h[i][j];
            for (int k = 0; k < j; ++k)
                a -= h[i][k] * h[j][k];
            if (j == i)
                h[i][i] = std::sqrt(std::max(a, 1.e-12));
            else
                h[i][j] = a / h[j][j];
        }
        for (int j = 0; j < i; ++j)
            grad[i] -= h[i][j] * grad[j];
        grad[i] /= h[i][i];
    }
    for (int i = n - 1; i >= 0; --i) {
        for (int j = i + 1; j < n; ++j)
            grad[i] -= h[j][i] * grad[j];
        grad[i] /= h[i][i];
    }
    return grad;
}
inline double maximize(const std::vector<Sample>& counts, Vector& x, int n) {
    double current = risk(counts, x), initial = current;
    for (int step = 0; step < 12; ++step) {
        auto move = direction(counts, x, n);
        double largest = 0;
        for (int j = 0; j < n; ++j)
            largest = std::max(largest, std::abs(move[j]));
        if (largest < 1.e-5)
            break;
        Vector proposal{};
        double rate = largest > 4 ? 4. / largest : 1.;
        double next = current;
        for (int k = 0; k < 14; ++k) {
            for (int j = 0; j < n; ++j)
                proposal[j] = x[j] + rate * move[j];
            next = risk(counts, proposal);
            if (next < current)
                break;
            rate *= .5;
        }
        if (next >= current)
            break;
        x = proposal;
        if (current - next < 1.e-9 * (1 + current)) {
            current = next;
            break;
        }
        current = next;
    }
    return initial - current;
}
} // namespace bilingual
