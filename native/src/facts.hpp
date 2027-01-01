#pragma once

#include <string>

namespace voxstreamkit::facts {
struct Check {
    std::string translation;
    bool retry;
};
// Inspect unambiguous Chinese -> English facts before sending audio.
Check verify(const std::string& source, const std::string& candidate);
} // namespace voxstreamkit::facts
