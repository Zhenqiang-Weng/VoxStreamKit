#pragma once

#include <filesystem>
#include <string>
#include <memory>
#include <vector>

namespace voxstreamkit::asr {
using Ids = std::vector<int>;
std::size_t lexical_length(const std::string& text);
struct Vocabulary {
    Ids head, tail, eos;
    std::vector<std::string> pieces;
    Vocabulary(const std::filesystem::path& directory, const std::string& language);
    std::string decode(const Ids& ids) const;
    bool complete(const Ids& ids, std::size_t count) const;
};

class Bpe {
    struct Impl;
    std::unique_ptr<Impl> impl_;

public:
    explicit Bpe(const std::filesystem::path& directory);
    ~Bpe();
    Ids encode(const std::string& text) const;
    std::string decode(const Ids& ids) const;
};
} // namespace voxstreamkit::asr
