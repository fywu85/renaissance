  const std::string class_suffix = ".class.klm";
  if (file.size() >= class_suffix.size() &&
      file.compare(file.size() - class_suffix.size(), class_suffix.size(), class_suffix) == 0) {
    std::ifstream table((file + ".classes.tsv").c_str());
    UTIL_THROW_IF2(!table, "Cannot open surface-to-class mapping for " << file);
    std::vector<lm::WordIndex> surface_lookup;
    std::string row;
    while (std::getline(table, row)) {
      const std::string::size_type tab = row.find('\t');
      UTIL_THROW_IF2(tab == std::string::npos || !tab || tab + 1 == row.size(),
                     "Malformed surface-to-class mapping");
      const lm::WordIndex id = m_ngram->GetVocabulary().Index(StringPiece(row.data() + tab + 1, row.size() - tab - 1));
      UTIL_THROW_IF2(!id, "Class is absent from the German language model: " << row.substr(tab + 1));
      const size_t word = collection.AddFactor(StringPiece(row.data(), tab))->GetId();
      if (surface_lookup.size() <= word) surface_lookup.resize(word + 1);
      UTIL_THROW_IF2(surface_lookup[word] != 0, "Duplicate surface word in class mapping");
      surface_lookup[word] = id;
    }
    UTIL_THROW_IF2(!table.eof() || surface_lookup.empty(), "Incomplete surface-to-class mapping for " << file);
    const char *boundaries[] = {"<s>", "</s>"};
    for (size_t i = 0; i < 2; ++i) {
      const size_t word = collection.AddFactor(boundaries[i])->GetId();
      if (surface_lookup.size() <= word) surface_lookup.resize(word + 1);
      surface_lookup[word] = m_ngram->GetVocabulary().Index(boundaries[i]);
    }
    m_lmIdLookup.swap(surface_lookup);
  }
