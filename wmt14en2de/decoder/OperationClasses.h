#pragma once

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "moses/FactorCollection.h"
#include "util/exception.hh"

namespace Moses {

// Index bitext-trained class labels by immutable Moses factor ID before decoding starts.
class OperationClasses {
public:
  void Load(const std::string &path, const std::string &unknown) {
    std::ifstream input(path.c_str());
    UTIL_THROW_IF2(!input, "Cannot open operation class map " << path);
    labels_.push_back(unknown);
    std::map<std::string, uint32_t> classes;
    FactorCollection &factors = FactorCollection::Instance();
    std::string row;
    while (std::getline(input, row)) {
      const size_t tab = row.find('\t');
      UTIL_THROW_IF2(tab == std::string::npos || !tab || tab+1 == row.size() ||
                     row.find('\t', tab+1) != std::string::npos, "Malformed operation class map " << path);
      const std::string label = row.substr(tab+1);
      std::pair<std::map<std::string,uint32_t>::iterator,bool> item =
          classes.insert(std::make_pair(label, static_cast<uint32_t>(labels_.size())));
      if (item.second) labels_.push_back(label);
      size_t id = factors.AddFactor(StringPiece(row.data(),tab))->GetId();
      if (id >= by_word_.size()) by_word_.resize(id+1);
      UTIL_THROW_IF2(by_word_[id], "Duplicate surface word in " << path);
      by_word_[id] = item.first->second;
    }
    UTIL_THROW_IF2(!input.eof() || !classes.count(unknown), "Missing operation fallback class in " << path);
  }

  const std::string &Get(const Factor *factor) const {
    const size_t word = factor->GetId();
    return labels_[word < by_word_.size() ? by_word_[word] : 0];
  }

private:
  std::vector<uint32_t> by_word_;
  std::vector<std::string> labels_;
};

}
