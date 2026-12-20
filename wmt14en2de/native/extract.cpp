// Encode both sides using one-based vocabulary IDs and zero sentence boundaries.
#include "span.hpp"

using namespace spans;

void convert(const std::string& path, const std::string& inventory, const std::string& dest,
             bool english) {
    auto vocab = lexicon(inventory);
    std::ifstream input(path);
    check(input.good(), "Cannot open training corpus");
    Tape data{0};
    std::string line;
    while (std::getline(input, line)) {
        encode(vocab, data, line, english, true);
        data.push_back(0);
        check(data.size() < std::numeric_limits<Id>::max(), "Too many tokens");
    }
    save(dest, data);
}

int main(int argc, char** argv) {
    check(argc == 4, "Expected vocabulary directory, corpus prefix and output directory");
    const std::string vocab = argv[1], corpus = argv[2], out = argv[3];
    convert(corpus + ".en", vocab + "/english.words", out + "/sources", true);
    convert(corpus + ".de", vocab + "/german.words", out + "/targets", false);
}
