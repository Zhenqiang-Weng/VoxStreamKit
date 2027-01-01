#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace voxstreamkit::asr {

// A single noncausal audio window. Accept growing prefixes only, then reset.
// The last reflected frames and log-mel floor are never assumed stable.
class MelWindow {
    std::vector<float> basis_, filters_, raw_, input_, spectrum_, power_;
    int reusable_ = 0;

public:
    MelWindow();
    static int columns(int samples);
    int update(std::span<const std::int16_t> audio, std::vector<float>& blocks);
    void reset() { reusable_ = 0; }
};
} // namespace voxstreamkit::asr
