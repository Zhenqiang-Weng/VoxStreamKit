#pragma once

#include "session.hpp"
#include <filesystem>

namespace voxstreamkit {

// Local MOSS Nano prepared ONNX graphs, one voice prefix per active reader.
// The callback receives mono 48 kHz chunks at the original speaking rate.
std::unique_ptr<Synthesizer> moss_synthesizer(const std::filesystem::path& root,
                                              unsigned threads = 2);
} // namespace voxstreamkit
