// Context of a variable-length edit. Include sequences crossing the gap
// when one side has no words. Never use human targets.
#include "query.hpp"
#include <iomanip>
using namespace branches;
constexpr int Metrics = 8, Size = 4 * Metrics;
using Summary = std::array<double, Size>;
using Edit = std::array<Id, 3>;

Summary measure(Source& src, const Tape& tokens, int at, int span) {
    Summary x{};
    for (int i = at < 0 ? 0 : std::max(0, at - 3); i < int(tokens.size()) && (at < 0 || i < at + span);
         ++i) {
        Phrase p{};
        for (int n = 1; n <= 4 && i + n <= int(tokens.size()); ++n) {
            p[n - 1] = tokens[i + n - 1];
            if (at >= 0 && i + n <= at)
                continue;
            auto v = src.query(p);
            auto y = x.begin() + Metrics * (n - 1);
            const double ell = .5 * std::log(v.left * v.right), base = std::log(v.prior);
            *y++ += 1;
            *y++ += v.observed;
            *y++ += v.modeled;
            *y++ += base;
            *y++ += ell - base;
            *y++ += ell - base - std::log(v.independent / v.word_prior);
            *y++ += .5 * (v.left + v.right);
            *y++ += std::abs(std::log(v.left) - std::log(v.right));
        }
    }
    return x;
}

struct Row {
    Id first;
    std::string en, base;
    std::vector<std::string> alternatives;
};

double transform(Source& src, const Row& row, const std::vector<Edit>& edits, float* out) {
    src.activate(row.en);
    double error = 0.;
    Tape base;
    spans::encode(src.db.de, base, row.base, false, false);
    Summary full = measure(src, base, -1, 0);
    for (Id j = 0; j < row.alternatives.size(); j++) {
        Id id = row.first + j;
        auto [at, drop, put] = edits.at(id);
        Tape terms;
        spans::encode(src.db.de, terms, row.alternatives[j], false, false);
        check(at + drop <= base.size() && at + put <= terms.size() &&
                  base.size() + put == terms.size() + drop &&
                  std::equal(base.begin(), base.begin() + at, terms.begin()) &&
                  std::equal(base.begin() + at + drop, base.end(), terms.begin() + at + put),
              "Exact placement");
        Summary before = measure(src, base, at, drop), after = measure(src, terms, at, put);
        if (!j || !drop || !put) {
            auto check = measure(src, terms, -1, 0);
            for (int k = 0; k < Size; ++k)
                error = std::max(error, std::abs((check[k] - full[k]) - (after[k] - before[k])));
        }
        std::copy(before.begin(), before.end(), out + 2 * Size * id);
        std::copy(after.begin(), after.end(), out + 2 * Size * id + Size);
    }
    return error;
}

int main(int argc, char** argv) {
    check(argc == 7, "Index, models, menus, coordinates, output, workers");
    auto edits = load<Edit>(argv[4]);
    std::ifstream file(argv[3]);
    check(file.good(), "Missing menus");
    Id pos = 0;
    std::string text;
    std::vector<Row> rows;
    while (std::getline(file, text)) {
        rows.emplace_back();
        Row& r = rows.back();
        r.first = pos;
        Id n = std::stoul(text);
        check(bool(std::getline(file, r.en) && std::getline(file, r.base)), "English and German draft");
        r.alternatives.resize(n);
        for (auto& v : r.alternatives)
            check(bool(std::getline(file, v)), "Missing German option");
        pos += n;
    }
    check(pos == edits.size(), "Coordinates cover every candidate");
    omp_set_num_threads(std::stoi(argv[6]));
    Database model;
    model.read(argv[1], argv[2]);
    std::vector<float> x(edits.size() * 2 * Size);
    double error = 0.;
#pragma omp parallel reduction(max : error)
    {
        Source source(model);
#pragma omp for schedule(dynamic, 4)
        for (Id i = 0; i < rows.size(); ++i)
            error = std::max(error, transform(source, rows[i], edits, x.data()));
    }
    check(error < 1.e-7, "Local features disagree with complete rescoring");
    save(argv[5], x);
    std::cout << rows.size() << " " << edits.size() << " " << std::setprecision(15) << error << std::endl;
}
