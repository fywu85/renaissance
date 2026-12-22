// Inspect the translation options retained by the configured Moses decoder.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "moses/Parameter.h"
#include "moses/Sentence.h"
#include "moses/StaticData.h"
#include "moses/TargetPhraseCollection.h"
#include "moses/TranslationModel/PhraseDictionary.h"

int main(int argc, const char **argv) {
  if (argc != 2) {
    std::cerr << "Usage: phrase_options model.ini < tokenized-source-phrases\n";
    return 2;
  }
  const char *settings[] = {argv[0], "-f", argv[1], "-v", "0"};
  Moses::Parameter parameters;
  if (!parameters.LoadParam(5, settings) ||
      !Moses::StaticData::LoadDataStatic(&parameters, argv[0])) {
    return 1;
  }
  const auto &dictionaries = Moses::PhraseDictionary::GetColl();
  if (dictionaries.size() != 1) {
    std::cerr << "Expected one translation model in the inspection configuration\n";
    return 1;
  }
  auto *dictionary = dictionaries.front();
  const std::vector<Moses::FactorType> factors(1, 0);
  Moses::Sentence context(Moses::StaticData::Instance().options());
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    Moses::Phrase source;
    source.CreateFromString(Moses::Input, factors, line, nullptr);
    auto candidates = dictionary->GetTargetPhraseCollectionLEGACY(source);
    if (candidates) {
      for (const auto *target : *candidates) {
        const auto scores = target->GetScoreBreakdown().GetScoresForProducer(dictionary);
        if (scores.size() != 4) {
          std::cerr << "Expected four phrase/lexical translation scores\n";
          return 1;
        }
        std::cout << line << " ||| " << target->GetStringRep(factors) << " |||";
        for (float score : scores) {
          if (!std::isfinite(score)) {
            std::cerr << "Nonfinite phrase score from configured decoder\n";
            return 1;
          }
          std::cout << " " << std::exp(static_cast<double>(score));
        }
        std::cout << " ||| " << target->GetAlignTerm() << "\n";
      }
    }
    dictionary->CleanUpAfterSentenceProcessing(context);
  }
  return std::cout.good() ? 0 : 1;
}
