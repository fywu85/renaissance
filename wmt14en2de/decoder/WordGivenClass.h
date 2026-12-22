#pragma once

#include "moses/FF/StatelessFeatureFunction.h"
#include "moses/FactorCollection.h"
#include "moses/FactorTypeSet.h"
#include "moses/ScoreComponentCollection.h"
#include "moses/TargetPhrase.h"
#include "util/exception.hh"
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <vector>

namespace Moses {
class WordGivenClass : public StatelessFeatureFunction {
    std::string path_;
    std::vector<float> log_probabilities_;
public:
    explicit WordGivenClass(const std::string &line) : StatelessFeatureFunction(1, line) { ReadParameters(); }
    void SetParameter(const std::string &key, const std::string &value) {
        if (key == "path") path_ = value;
        else StatelessFeatureFunction::SetParameter(key, value);
    }
    bool IsUseable(const FactorMask &mask) const { return mask[0]; }
    void Load(AllOptions::ptr const &opts) {
        m_options = opts;
        std::ifstream in(path_.c_str());
        UTIL_THROW_IF2(!in, "Cannot open word-given-class counts");
        auto &vocabulary = FactorCollection::Instance();
        for (std::string line; std::getline(in, line);) {
            size_t tab = line.find('\t');
            UTIL_THROW_IF2(tab == std::string::npos || !tab, "Missing word in word-given-class table");
            std::istringstream counts(line.substr(tab + 1));
            uint64_t word, total;
            std::string extra;
            UTIL_THROW_IF2(!(counts >> word >> total) || !word || word > total || counts >> extra,
                           "Invalid word or class count");
            size_t id = vocabulary.AddFactor(StringPiece(line.data(), tab))->GetId();
            if (log_probabilities_.size() <= id)
                log_probabilities_.resize(id + 1, std::numeric_limits<float>::quiet_NaN());
            UTIL_THROW_IF2(std::isfinite(log_probabilities_[id]), "Duplicate word in class count table");
            log_probabilities_[id] = static_cast<float>(std::log(static_cast<double>(word) / total));
        }
        UTIL_THROW_IF2(!in.eof() || log_probabilities_.empty(), "Incomplete word-given-class counts");
    }
    void EvaluateInIsolation(const Phrase &, const TargetPhrase &target, ScoreComponentCollection &scores,
                             ScoreComponentCollection &) const {
        float sum = 0;
        for (size_t i = 0; i < target.GetSize(); ++i) {
            const Word &word = target.GetWord(i);
            if (word.IsNonTerminal()) continue;
            size_t id = word[0]->GetId();
            // The class LM treats unseen surface words as one unknown symbol with emission probability one.
            if (id < log_probabilities_.size() && std::isfinite(log_probabilities_[id])) sum += log_probabilities_[id];
        }
        scores.Assign(this, sum);
    }
    void EvaluateWithSourceContext(const InputType &, const InputPath &, const TargetPhrase &, const StackVec *,
                                   ScoreComponentCollection &, ScoreComponentCollection * = NULL) const {}
    void EvaluateTranslationOptionListWithSourceContext(const InputType &, const TranslationOptionList &) const {}
    void EvaluateWhenApplied(const Hypothesis &, ScoreComponentCollection *) const {}
    void EvaluateWhenApplied(const ChartHypothesis &, ScoreComponentCollection *) const {}
};
} // namespace Moses
