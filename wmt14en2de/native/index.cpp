// Exact sentence sets for English unigrams and bigrams, and German one- to four-grams.
// Group on full token IDs so a hash collision cannot change a translation feature.
#include "collection.hpp"
#include <parallel/algorithm>
#include <omp.h>
using namespace bilingual;

struct Occurrence {
    Phrase key;
    Id sentence;
    bool operator<(const Occurrence& rhs) const {
        return key != rhs.key ? key < rhs.key : sentence < rhs.sentence;
    }
};

void build(bool source, std::string file, const std::string& root, Id expected) {
    std::array<Id, 4> minimum =
        source ? std::array<Id, 4>{20, 40, 0, 0} : std::array<Id, 4>{32, 64, 96, 96};
    std::string stem = root + (source ? "/english" : "/german");
    Sparse sequence;
    sequence.values.reserve(expected * 26ULL);
    std::vector<Id> frequency;
    {
        std::unordered_map<std::string, Id> words;
        words.reserve(2000000);
        std::string text;
        std::ifstream corpus(file);
        std::ofstream dictionary(stem + ".words");
        check(corpus.good() && dictionary.good(), "Training or vocabulary file unavailable");
        frequency.push_back(0);
        while (std::getline(corpus, text)) {
            std::size_t offset = 0;
            while (offset < text.size()) {
                auto i = text.find_first_not_of(" \t\r", offset);
                if (i == text.npos)
                    break;
                auto j = text.find_first_of(" \t\r", i);
                std::string token = text.substr(i, j - i);
                if (source)
                    token = lower(token);
                auto [it, added] = words.try_emplace(token, words.size() + 1);
                if (added) {
                    dictionary << token << "\n";
                    frequency.push_back(0);
                }
                Id key = it->second;
                ++frequency[key];
                sequence.values.push_back(key);
                offset = j;
            }
            sequence.close();
        }
        check(corpus.eof() && sequence.size() == expected && dictionary.good(), "Corpus size mismatch");
        std::cerr << stem << " vocabulary " << frequency.size() - 1 << " tokens "
                  << sequence.values.size() << std::endl;
    }
    Sparse events;
    std::vector<Phrase> dictionary;
    std::vector<Occurrence> buffer;
    buffer.reserve(sequence.values.size());
    for (unsigned n = 1; n <= 4 && minimum[n - 1]; ++n) {
        const unsigned keep = minimum[n - 1];
        buffer.clear();
        for (Id i = 0; i < expected; ++i) {
            auto start = sequence.begin(i);
            auto stop = sequence.end(i);
            for (auto t = start; t < stop && stop - t >= n; ++t) {
                Phrase key{};
                bool frequent = true;
                for (unsigned j = 0; j < n; ++j) {
                    if (frequency[t[j]] < keep) {
                        frequent = false;
                        break;
                    }
                    key[j] = t[j];
                }
                if (frequent)
                    buffer.push_back(Occurrence{key, i});
            }
        }
        __gnu_parallel::sort(buffer.begin(), buffer.end());
        std::size_t before = events.values.size(), types = dictionary.size();
        for (std::size_t i = 0, j; i < buffer.size(); i = j) {
            j = i + 1;
            while (j < buffer.size() && buffer[j].key == buffer[i].key)
                ++j;
            if (j - i < keep)
                continue;
            auto mark = events.values.size();
            for (auto k = i; k < j; ++k)
                if (k == i || buffer[k].sentence != buffer[k - 1].sentence)
                    events.values.push_back(buffer[k].sentence);
            if (events.values.size() - mark < keep) {
                events.values.resize(mark);
            } else {
                dictionary.push_back(buffer[i].key);
                events.close();
            }
        }
        std::cout << (source ? "en" : "de") << " " << n << " " << keep << " " << dictionary.size() - types
                  << " " << events.values.size() - before << std::endl;
    }
    save(stem + ".grams", dictionary);
    events.save_as(stem);
    if (source)
        events.transpose(expected).save_as(root + "/sentences");
}
int main(int argc, char** argv) {
    check(argc == 7, "Expected language, text, directory, lines, threads and minimum format");
    check(std::string(argv[6]) == "v1", "Wrong vocabulary format");
    std::string lang = argv[1];
    check(lang == "en" || lang == "de", "Language error");
    omp_set_num_threads(std::stoi(argv[5]));
    build(lang == "en", argv[2], argv[3], std::stoul(argv[4]));
}
