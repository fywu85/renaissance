// Learn the order of neighboring phrase pairs from the disjoint bilingual training portion.
#include "orientation.hpp"
#include <omp.h>
#include <iomanip>

namespace inversion {
using Count = std::uint64_t;
using Cases = std::vector<Event>;
constexpr int Types = Width * Width;
struct Sample {
    std::array<Cases, Parts> train;
};
struct Example {
    std::string text;
    Id en, de;
};

void extract(const std::vector<Example>& rows, std::vector<Sample>& chunks, int workers) {
    constexpr int Batch = 16384;
    Id n = rows.size() - 1;
    chunks.resize((n + Batch - 1) / Batch);
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (Id b = 0; b < chunks.size(); ++b) {
        auto& group = chunks[b];
        for (Id i = b * Batch; i < std::min(n, (b + 1) * Batch); ++i) {
            if (i % Reserve == 0)
                continue;
            auto& row = rows[i];
            auto en = rows[i + 1].en - row.en - 1, de = rows[i + 1].de - row.de - 1;
            auto options = aligned(en, de, row.text);
            Cases& out = group.train[(i / Reserve + i % Reserve) % Parts];
            licensed(options, row.en, row.de, i, [&](const Event& e) { out.push_back(e); });
        }
    }
}
struct CountPair {
    Count straight = 0, inv = 0;
};
using Frequency = std::array<CountPair, Types>;

void learn(const std::string& root, const std::string& links, const std::string& dest, int workers) {
    auto en = load<Id>(root + "/sources"), de = load<Id>(root + "/targets");
    std::vector<Sample> chunks;
    {
        std::ifstream f(links);
        check(bool(f), "Missing GDFA file");
        std::vector<Example> rows;
        Id x = 1, y = 1;
        std::string text;
        while (std::getline(f, text)) {
            rows.push_back({text, x, y});
            while (x < en.size() && en[x])
                ++x;
            while (y < de.size() && de[y])
                ++y;
            ++x;
            ++y;
        }
        check(x == en.size() && y == de.size(), "Aligned sentences on both tapes");
        std::cout << rows.size() << "\n";
        std::cerr << "Read " << rows.size() << " aligned sentences\n";
        rows.push_back({{}, x, y});
        extract(rows, chunks, workers);
    }
    Frequency n{};
    std::array<Count, Parts> sizes{};
    for (const auto& chunk : chunks) {
        for (int k = 0; k < Parts; ++k) {
            sizes[k] += chunk.train[k].size();
            for (const auto& ev : chunk.train[k]) {
                auto& cell = n[ev.type()];
                if (ev.inverted())
                    ++cell.inv;
                else
                    ++cell.straight;
            }
        }
    }
    for (auto z : sizes)
        std::cout << z << " ";
    std::cout << "\n";
    Estimator fit;
    fit.offset.resize(1);
    std::cerr << "Fitting three feature sets on eight disjoint parts\n";
    for (int j = 0; j < Types; ++j) {
        auto d = n[j];
        fit.offset[0][j] = std::log((d.inv + .5) / (d.straight + .5));
    }
    fit.weights.resize(Parts * Views * Slots);
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
    for (int job = 0; job < Parts * Views; ++job) {
        int k = job / Views, v = job % Views;
        float* w = &fit.weights[job * Slots];
        std::vector<float> squares(Slots, 1.f);
        for (const auto& block : chunks)
            for (const Event& q : block.train[k]) {
                Context x(en, de, q);
                Projection f(x, k);
                int count = x.end[v];
                double score = fit.offset[0][q.type()] + f.dot(w, count);
                float change = q.inverted() - likelihood(score);
                for (int i = 0; i < count; ++i) {
                    auto col = f.slot[i];
                    squares[col] += change * change;
                    w[col] += Rate * change * f.sign[i] / std::sqrt(squares[col]);
                }
            }
#pragma omp critical
        std::cerr << "Trained " << job << " on " << sizes[k] << " adjacent phrases\n";
    }
    chunks.clear();
    save(dest + "/weights", fit.weights);
    save(dest + "/offset", fit.offset);
}
} // namespace inversion

int main(int argc, char** argv) {
    inversion::check(argc == 5, "Training tapes, word links, destination and threads");
    inversion::learn(argv[1], argv[2], argv[3], std::stoi(argv[4]));
}
