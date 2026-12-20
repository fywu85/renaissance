// Compare a German span with a replacement of any size (including zero).
// Positions shift in the suffix. The first four unchanged tokens after the
// replacement must be rescored for a five-gram model in either direction.
#include "lm/model.hh"
#include <omp.h>
#include <sstream>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <vector>
#include <cmath>
#include <array>

namespace {
#ifdef NEWS
using LM = lm::ngram::ProbingModel;
#else
using LM = lm::ngram::TrieModel;
#endif
using Id = lm::WordIndex;
using State = LM::State;
using Tape = std::vector<Id>;
struct Edit {
    int position, width;
    Tape changes;
};
struct Entry {
    Tape draft;
    std::vector<Edit> edits;
};
constexpr int W = 30;
lm::ngram::Config config() {
    lm::ngram::Config c;
    c.show_progress = false;
    c.messages = nullptr;
    return c;
}
Tape tokens(std::istringstream& line, const LM& m, bool inverse) {
    std::string w;
    Tape result;
    while (line >> w)
        result.push_back(m.GetVocabulary().Index(w));
    if (inverse)
        std::reverse(result.begin(), result.end());
    return result;
}
struct States {
    const LM& lm;
    const Tape& v;
    std::vector<State> left;
    std::vector<lm::FullScoreReturn> base;
    explicit States(const LM& m, const Tape& words) : lm(m), v(words), left(v.size() + 1) {
        left[0] = lm.BeginSentenceState();
        for (int j = 0; j < int(v.size()); ++j)
            base.push_back(lm.FullScore(left[j], v[j], left[j + 1]));
    }
    double sum() const {
        double s = 0;
        for (auto b : base)
            s += b.prob;
        return s;
    }
    void compare(const Edit& e, float* out, bool verify) const {
        int start = e.position, end = start + e.width, n = e.changes.size();
        State a = left[start], b;
        auto add = [](const lm::FullScoreReturn& value, float* to) {
            to[0] += value.prob;
            to[1] = std::min<float>(to[1], value.prob);
            to[2] += value.ngram_length;
            to[3] += (value.ngram_length >= 4);
        };
        State single;
        double change = 0.;
        for (int k = start; k < end; ++k) {
            add(base[k], out);
            out[16] += lm.Score(lm.NullContextState(), v[k], single);
            out[18] += v[k] == 0;
            if (k == start)
                out[20] -= base[k].prob;
            if (k + 1 == end)
                out[21] -= base[k].prob;
            change -= base[k].prob;
        }
        for (int k = 0; k < n; ++k) {
            auto id = e.changes[k];
            auto next = lm.FullScore(a, id, b);
            a = b;
            add(next, out + 4);
            out[17] += lm.Score(lm.NullContextState(), id, single);
            out[19] += id == 0;
            if (k == 0)
                out[20] += next.prob;
            if (k + 1 == n)
                out[21] += next.prob;
            change += next.prob;
        }
        for (int k = end; k < std::min<int>(end + 4, v.size()); ++k) {
            auto next = lm.FullScore(a, v[k], b);
            a = b;
            add(base[k], out + 8);
            add(next, out + 12);
            out[22 + k - end] = next.prob - base[k].prob;
            change += next.prob - base[k].prob;
        }
        out[26] = change;
        out[27] = out[4] - out[0];
        out[28] = out[12] - out[8];
        out[29] = change + out[16] - out[17];
        if (verify) {
            auto words = v;
            words.erase(words.begin() + start, words.begin() + end);
            words.insert(words.begin() + start, e.changes.begin(), e.changes.end());
            double expected = States(lm, words).sum() - sum();
            if (std::abs(expected - change) > 1.e-4)
                throw std::runtime_error("Window difference");
        }
    }
};
} // namespace
int main(int argc, char** argv) {
    if (argc != 7)
        throw std::runtime_error("Model, reversed, input, output, threads, verify");
    LM m(argv[1], config());
    if (m.Order() != 5)
        throw std::runtime_error("Expected a German five-gram");
    bool inverse = std::stoi(argv[2]);
    std::ifstream input(argv[3]);
    std::ofstream output(argv[4], std::ios::binary);
    if (!input.good())
        throw std::runtime_error("Missing text");
    omp_set_num_threads(std::stoi(argv[5]));
    bool verify = std::stoi(argv[6]);
    std::size_t n = 0, count = 0;
    for (;;) {
        std::vector<Entry> rows;
        std::vector<std::size_t> offsets{0};
        std::string line;
        while (rows.size() < 128 && std::getline(input, line)) {
            std::istringstream source(line);
            int num = -1;
            source >> num;
            if (num < 0)
                throw std::runtime_error("Bad group size");
            auto draft = tokens(source, m, inverse);
            int size = draft.size();
            draft.push_back(m.GetVocabulary().EndSentence());
            Entry item{std::move(draft), {}};
            for (int k = 0; k < num; ++k) {
                if (!std::getline(input, line))
                    throw std::runtime_error("Short group");
                std::istringstream stream(line);
                int position = -1, width = -1;
                stream >> position >> width;
                auto part = tokens(stream, m, inverse);
                int after = position + width;
                if (width < 0 || (part.empty() && !width) || position < 0 || after > size)
                    throw std::runtime_error("Outside sentence");
                item.edits.push_back({inverse ? size - after : position, width, std::move(part)});
            }
            rows.push_back(std::move(item));
            offsets.push_back(offsets.back() + num);
        }
        if (rows.empty())
            break;
        std::vector<float> values(W * offsets.back());
#pragma omp parallel for schedule(dynamic, 1)
        for (int j = 0; j < int(rows.size()); ++j) {
            States s(m, rows[j].draft);
            std::size_t pos = offsets[j];
            for (const auto& h : rows[j].edits)
                s.compare(h, values.data() + W * (pos++), verify);
        }
        count += offsets.back();
        n += rows.size();
        output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
    }
    if (!output.good())
        throw std::runtime_error("Write failed");
    std::cout << n << " " << count << " " << W << "\n";
}
