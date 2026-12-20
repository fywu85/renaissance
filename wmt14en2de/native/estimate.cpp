// Translation preferences with fixed frequency offsets and regularized generalized iterative scaling.
// The per-headword models are independent. A head's training order never depends on scheduling.
#include "context.hpp"
#include <iomanip>
using namespace sense;

struct Bin {
    Id begin, end;
};
struct Weight {
    Key cue;
    Id target, count;
    double expected = 0., value = 0.;
};
struct State {
    std::vector<Feature> trained;
    double initial = 0., final = 0.;
    Id cues = 0, n = 0, classes = 0;
    bool monotone = true;
};
struct Row {
    Key cue;
    Id id;
};

constexpr double Lambda = 1.0;
// A GIS minorizer has derivative observed - expected*exp(Views*d) - lambda*(w+d).
// This is strictly decreasing. Safeguard the Newton steps when a rare target is overpredicted.
double change(double observed, double expected, double w) {
    double rhs = observed - Lambda * w;
    double d = rhs > 0 ? std::log(rhs / std::max(expected, 1.e-100)) / Views : 0.;
    d = std::clamp(d, -4., 4.);
    double lo = -100., hi = 100.;
    for (int i = 0; i < 24; ++i) {
        double mean = expected * std::exp(Views * d);
        double value = mean + Lambda * d - rhs;
        if (std::abs(value) < 1.e-9 * (1. + std::abs(rhs)))
            break;
        if (value > 0)
            hi = d;
        else
            lo = d;
        double next = d - value / (Lambda + Views * mean);
        d = next > lo && next < hi ? next : (lo + hi) * .5;
    }
    return d;
}

State fit(const Labels& y, const Example* items, const Tape& text, const std::vector<Marginal>& src,
          Id limit) {
    State out;
    const Id n = y.total;
    int classes = int(y.targets.size());
    out.n = n;
    out.classes = classes;
    std::vector<unsigned char> label(n);
    std::vector<Keys> cues(n);
    for (Id i = 0; i < n; ++i) {
        auto v = items[i];
        int id = 0;
        while (id < int(y.explicit_count) && v.word != y.targets[id].word)
            ++id;
        if (id >= classes)
            std::abort();
        label[i] = id;
        cues[i] = context(text, v.at, src, limit);
    }
    std::vector<std::array<Id, Views>> active(n);
    std::vector<Bin> bins{{0, 0}};
    std::vector<Weight> weights;
    std::vector<Row> col(n);
    for (int m = 0; m < Views; ++m) {
        for (Id i = 0; i < n; ++i)
            col[i] = {cues[i][m], i};
        if (m)
            std::sort(col.begin(), col.end(), [](const Row& x, const Row& b) { return x.cue < b.cue; });
        for (Id a = 0, b; a < n; a = b) {
            b = a + 1;
            while (b < n && col[b].cue == col[a].cue)
                ++b;
            if (b - a < MinCue || (m && b - a == n))
                continue;
            std::array<Id, Specific + 1> count{};
            for (Id k = a; k < b; ++k)
                ++count[label[col[k].id]];
            auto start = Id(weights.size());
            for (int j = 0; j < classes; ++j) {
                // Retain observed alternatives, and frequent expected alternatives missing in this
                // context.
                if (!m || count[j] >= 2 || (b - a) * y.prior[j] >= 2.)
                    weights.push_back({col[a].cue, Id(j), count[j]});
            }
            if (weights.size() == start)
                continue;
            auto group = Id(bins.size());
            bins.push_back({start, Id(weights.size())});
            for (Id k = a; k < b; ++k)
                active[col[k].id][m] = group;
        }
    }
    std::vector<Keys>().swap(cues);
    std::vector<Row>().swap(col);
    out.cues = Id(bins.size() - 1);
    double previous = std::numeric_limits<double>::infinity();
    for (int pass = 0; pass <= Passes; ++pass) {
        double cost = 0.;
        for (Id i = 0; i < n; ++i) {
            Scores val = y.bias;
            const auto& features = active[i];
            for (auto group : features) {
                auto b = bins[group];
                for (Id j = b.begin; j < b.end; ++j) {
                    const auto& f = weights[j];
                    val[f.target] += f.value;
                }
            }
            double point = val[label[i]];
            cost += normalize(val, classes) - point;
            if (pass != Passes) {
                for (auto group : features) {
                    auto b = bins[group];
                    for (Id j = b.begin; j < b.end; ++j) {
                        auto& f = weights[j];
                        f.expected += val[f.target];
                    }
                }
            }
        }
        for (auto& f : weights) {
            cost += Lambda * .5 * f.value * f.value;
            if (pass != Passes)
                f.value += change(f.count, f.expected, f.value);
            f.expected = 0.;
        }
        if (!std::isfinite(cost) || cost > previous + 1.e-8 * (1. + previous))
            out.monotone = false;
        if (!pass)
            out.initial = cost;
        previous = out.final = cost;
    }
    out.trained.reserve(weights.size());
    for (auto f : weights)
        out.trained.push_back({f.cue, f.target, float(f.value)});
    return out;
}

int main(int argc, char** argv) {
    check(argc == 6, "English source tape, lexical directory, links by head, output directory, threads");
    auto tokens = load<Id>(argv[1]);
    const std::string dir = argv[2], dest = argv[4];
    auto src = load<Marginal>(dir + "/en");
    auto pairs = load<Cell>(dir + "/joint");
    auto all = load<Example>(argv[3]);
    auto ptr = boundaries(src);
    check(ptr.back() == all.size() && !tokens.front() && !tokens.back() && src.size() < Mask,
          "Model inventory");
    auto cutoff = threshold(src);
    Tape queue;
    for (Id e = 1; e < src.size(); ++e)
        if (src[e].links >= MinHead)
            queue.push_back(e);
    std::sort(queue.begin(), queue.end(), [&](Id a, Id b) { return src[a].links > src[b].links; });
    std::vector<State> fitted(src.size());
    omp_set_num_threads(std::stoi(argv[5]));
    std::cerr << "Inspect " << queue.size() << " heads for " << all.size() << " aligned occurrences\n";
#pragma omp parallel for schedule(dynamic, 1)
    for (std::size_t i = 0; i < queue.size(); ++i) {
        Id e = queue[i];
        Labels y(e, pairs);
        if (y.total != ptr[e + 1] - ptr[e])
            std::abort();
        if (!y.active())
            continue;
        fitted[e] = fit(y, &all[ptr[e]], tokens, src, cutoff);
        if (i < 12) {
#pragma omp critical
            std::cerr << "Head frequency " << y.total << ", parameters " << fitted[e].trained.size()
                      << "\n";
        }
    }
    if (std::none_of(fitted.begin(), fitted.end(), [](const State& s) { return !s.trained.empty(); })) {
        std::cerr << "estimate: no eligible ambiguous source words. In each direction, at least one word "
                  << "needs " << MinHead << " or more alignment links, including at least " << MinLabel
                  << " links to each of two distinct translations. Check the alignment direction and "
                  << "use a larger or more varied parallel corpus.\n";
        return 2;
    }
    std::ofstream model(dest + "/weights", std::ios::binary);
    std::vector<std::uint64_t> offset{0};
    std::uint64_t groups = 0, classes = 0, used = 0, heads = 0;
    double initial = 0., final = 0.;
    for (const auto& v : fitted) {
        check(v.monotone, "Conditional regularized loss increased");
        if (!v.trained.empty()) {
            ++heads;
            groups += v.cues;
            classes += v.classes;
            used += v.n;
            initial += v.initial;
            final += v.final;
            model.write(reinterpret_cast<const char*>(v.trained.data()),
                        v.trained.size() * sizeof(Feature));
        }
        offset.push_back(offset.back() + v.trained.size());
    }
    model.close();
    check(model.good(), "Could not write conditional translation weights");
    check(initial >= final, "Conditional training increased total loss");
    save(dest + "/index", offset);
    std::cout << heads << " " << used << " " << classes << " " << groups << " " << offset.back() << " "
              << cutoff << " " << Specific << " " << MinHead << " " << MinLabel << " " << MinCue << " "
              << Views << " " << Passes << " " << std::setprecision(15) << initial / used << " "
              << final / used << "\n";
}
