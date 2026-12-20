// Retain a reproducible top twenty for every bilingual training key, including single words.
#include "table.hpp"
#include <omp.h>
#include <parallel/algorithm>

namespace blocks {
struct Occurrence {
    Hash key;
    Id en, de;
};
struct Stat {
    std::uint64_t events = 0, keys = 0, pairs = 0, kept = 0, mass = 0;
    void add(const Stat& o) {
        events += o.events;
        keys += o.keys;
        pairs += o.pairs;
        kept += o.kept;
        mass += o.mass;
    }
};
constexpr int Groups = 4096;
using List = std::vector<Occurrence>;
using Counts = std::array<Stat, 8>;
struct Cut {
    Counts totals{};
    std::vector<Record> ranked;
};
void compact(List& all, std::size_t i, std::size_t end, const Tape& en, const Tape& de, Cut& out) {
    std::vector<Record> versions;
    // Hash collisions are handled using the full surface forms.
    auto prefer = [&](Record a, Record b) {
        if (a.freq != b.freq)
            return a.freq > b.freq;
        return less(de, a.de, b.de);
    };
    while (i < end) {
        Id x = all[i].en;
        Stat& stat = out.totals[len(x)];
        auto j = i + 1;
        while (j < end && all[i].key == all[j].key && equal(en, x, all[j].en))
            ++j;
        Id total = Id(j - i);
        ++stat.keys;
        stat.events += total;
        versions.clear();
        while (i < j) {
            Id y = all[i].de;
            std::size_t b = i + 1;
            while (b < j && equal(de, y, all[b].de))
                ++b;
            versions.push_back({x, y, Id(b - i), total});
            i = b;
        }
        stat.pairs += versions.size();
        Id keep = std::min<Id>(Depth, versions.size());
        if (versions.size() > 1)
            std::partial_sort(versions.begin(), versions.begin() + keep, versions.end(), prefer);
        for (Id z = 0; z < keep; ++z) {
            out.ranked.push_back(versions[z]);
            ++stat.kept;
            stat.mass += versions[z].freq;
        }
    }
}

void build(const std::string& root, const std::string& path, const std::string& dest, int workers) {
    omp_set_num_threads(workers);
    auto en = load<Id>(root + "/sources"), de = load<Id>(root + "/targets");
    check(std::max(en.size(), de.size()) < MaxTape, "Packed offsets");
    std::vector<List> chunks;
    constexpr Id Batch = 8192;
    {
        struct Example {
            std::string line;
            Id x, y;
        };
        std::vector<Example> rows;
        std::ifstream f(path);
        check(bool(f), "Missing GDFA file");
        std::string text;
        Id a = 1, b = 1;
        while (std::getline(f, text)) {
            rows.push_back({text, a, b});
            while (a < en.size() && en[a])
                ++a;
            while (b < de.size() && de[b])
                ++b;
            ++a;
            ++b;
        }
        check(a == en.size() && b == de.size(), "All sentence pairs");
        Id n = rows.size();
        std::cout << n << "\n";
        rows.push_back({{}, a, b});
        chunks.resize((n + Batch - 1) / Batch);
#pragma omp parallel for schedule(dynamic, 1)
        for (Id k = 0; k < chunks.size(); ++k) {
            auto& out = chunks[k];
            for (Id h = k * Batch; h < std::min((k + 1) * Batch, n); ++h) {
                auto& row = rows[h];
                auto source = aligned(rows[h + 1].x - row.x - 1, rows[h + 1].y - row.y - 1, row.line);
                for (Id i = 0; i < source.size(); ++i)
                    for (int a = 1; a <= MaxEnglish; ++a) {
                        auto box = source[i][a];
                        if (box.empty())
                            continue;
                        Id x = row.x + i;
                        out.push_back(
                            {address(&en[x], a, 0), pack(x, a), pack(row.y + box.lo, box.size())});
                    }
            }
        }
    }
    std::vector<std::size_t> offsets{0};
    for (const auto& chunk : chunks)
        offsets.push_back(offsets.back() + chunk.size());
    check(offsets.back() < std::numeric_limits<Id>::max(), "Extent of phrase table");
    List all(offsets.back());
#pragma omp parallel for
    for (Id i = 0; i < chunks.size(); ++i) {
        std::copy(chunks[i].begin(), chunks[i].end(), all.begin() + offsets[i]);
        List().swap(chunks[i]);
    }
    std::cerr << "Sorting " << all.size() << " tight bilingual occurrences\n";
    __gnu_parallel::sort(all.begin(), all.end(), [&](Occurrence a, Occurrence b) {
        if (a.key != b.key)
            return a.key < b.key;
        if (!equal(en, a.en, b.en))
            return less(en, a.en, b.en);
        if (!equal(de, a.de, b.de))
            return less(de, a.de, b.de);
        if (a.en != b.en)
            return a.en < b.en;
        return a.de < b.de;
    });
    std::cerr << "Collapsing identical surface counts\n";
    std::vector<Cut> slices(Groups);
    std::vector<std::size_t> cut{0};
    for (std::size_t k = 1; k < Groups; ++k) {
        auto it = std::lower_bound(all.begin(), all.end(), k,
                                   [](Occurrence r, std::size_t b) { return (r.key >> 52) < b; });
        cut.push_back(it - all.begin());
    }
    cut.push_back(all.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < Groups; ++k)
        compact(all, cut[k], cut[k + 1], en, de, slices[k]);
    List().swap(all);
    Counts total{};
    Tape start(Buckets + 1, 0);
    std::ofstream out(dest + "/ranked", std::ios::binary);
    Id count = 0, previous = 0;
    for (auto& slice : slices) {
        for (int i = 1; i <= MaxEnglish; ++i)
            total[i].add(slice.totals[i]);
        auto& rows = slice.ranked;
        for (auto r : rows) {
            Id b = bucket(&en[pos(r.en)], len(r.en));
            check(previous <= b, "Sorted buckets");
            previous = b;
            ++start[b + 1];
            ++count;
        }
        if (!rows.empty())
            out.write(reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(Record));
        std::vector<Record>().swap(rows);
    }
    out.close();
    check(out.good(), "Cannot write phrase table");
    for (Id j = 1; j <= Buckets; ++j)
        start[j] += start[j - 1];
    check(start.back() == count, "Check bucket index total");
    save(dest + "/index", start);
    std::cerr << "Indexed " << count << " retained pairs\n";
    for (int k = 1; k <= MaxEnglish; ++k) {
        auto v = total[k];
        std::cout << k << " " << v.events << " " << v.keys << " " << v.pairs << " " << v.kept << " "
                  << v.mass << "\n";
    }
}
} // namespace blocks
int main(int argc, char** argv) {
    blocks::check(argc == 5, "Tapes, links, destination and worker count");
    blocks::build(argv[1], argv[2], argv[3], std::stoi(argv[4]));
}
