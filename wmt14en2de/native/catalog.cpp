// Exact sentence sets for German strings, including infrequent continuations.
#include "collection.hpp"
#include <omp.h>
#include <parallel/algorithm>
using namespace bilingual;

struct Hit {
    Phrase phrase;
    Id sentence;
    bool operator<(const Hit& b) const {
        return phrase != b.phrase ? phrase < b.phrase : sentence < b.sentence;
    }
};

int main(int argc, char** argv) {
    check(argc == 7,
          "Expected training tokens, original index, destination, sentence count, minimum and threads");
    const auto tape = load<Id>(argv[1]);
    const std::string root = std::string(argv[2]) + "/german";
    const std::string out = std::string(argv[3]) + "/de";
    const Id rows = std::stoul(argv[4]), minimum = std::stoul(argv[5]);
    omp_set_num_threads(std::stoi(argv[6]));
    check(!tape.empty() && !tape.front() && !tape.back(), "Missing zero boundary");
    std::vector<Id> freq(*std::max_element(tape.begin(), tape.end()) + 1);
    for (Id key : tape)
        ++freq[key];
    check(freq[0] == rows + 1, "Wrong corpus partition");
    const auto old = load<Phrase>(root + ".grams");
    Sparse previous;
    previous.read(root);
    check(previous.size() == old.size(), "Wrong German vocabulary");
    std::vector<Hit> hits;
    hits.reserve(tape.size());
    std::vector<Phrase> all;
    Sparse found;
    Id checked = 0;
    for (int n = 1; n <= 4; n++) {
        Id sentence = 0;
        hits.clear();
        for (Id i = 1; i < tape.size(); ++i) {
            if (!tape[i]) {
                ++sentence;
                continue;
            }
            Phrase f{};
            int j = 0;
            for (; j < n && tape[i + j] && freq[tape[i + j]] >= minimum; ++j)
                f[j] = tape[i + j];
            if (j == n)
                hits.push_back({f, sentence});
        }
        __gnu_parallel::sort(hits.begin(), hits.end());
        auto prior = checked, names = Id(all.size()), offset = Id(found.values.size());
        for (Id i = 0, j; i < hits.size(); i = j) {
            for (j = i + 1; j < hits.size() && hits[j].phrase == hits[i].phrase; ++j) {
            }
            if (j - i < minimum)
                continue;
            const auto before = found.values.size();
            for (Id k = i; k < j; ++k)
                if (k == i || hits[k].sentence != hits[k - 1].sentence)
                    found.values.push_back(hits[k].sentence);
            if (found.values.size() - before < minimum) {
                found.values.resize(before);
                continue;
            }
            all.push_back(hits[i].phrase);
            found.close();
            if (checked < old.size() && old[checked] == hits[i].phrase) {
                check(std::equal(previous.begin(checked), previous.end(checked),
                                 found.begin(all.size() - 1), found.end(all.size() - 1)),
                      "Sentence IDs changed");
                checked++;
            }
        }
        std::cout << n << " " << all.size() - names << " " << found.values.size() - offset << " "
                  << checked - prior << std::endl;
    }
    check(checked == old.size(), "A frequent phrase lost all support");
    save(out + ".grams", all);
    found.save_as(out);
}
