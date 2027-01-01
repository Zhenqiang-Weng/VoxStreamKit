#pragma once

#include <filesystem>
#include <map>
#include <vector>

namespace voxstreamkit::moss {
using Tokens = std::vector<int32_t>;
struct Manifest {
    std::map<std::string, Tokens> voices;
    Tokens prefix, after, assistant;
    int limit;
    explicit Manifest(const std::filesystem::path& path);
    Tokens prompt(const Tokens& text, const std::string& voice) const;
};
} // namespace voxstreamkit::moss
