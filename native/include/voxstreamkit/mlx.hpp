#pragma once

#include "session.hpp"
#include "batching.hpp"
#include <filesystem>
#include <mutex>

namespace voxstreamkit {

// Process-wide settings for the standalone CLI only. Embedders can instead
// configure the MLX allocator themselves before opening the recognizer.
void configure_mlx(unsigned cache_mib, unsigned wired_mib);
struct MlxMemory {
    std::size_t active, cached, peak;
};
MlxMemory mlx_memory();

// A session can share one GPU without pushing an entire translation in
// front of a pending ASR block. Hand off at translation layer/token boundaries.
class MlxSchedule {
    std::atomic<unsigned> waiting_{0};
    std::mutex lane_;

public:
    std::unique_lock<std::mutex> acquire(bool recognition);
};

struct MlxCounters {
    std::atomic<std::uint64_t> tiles{0}, vectors{0}, tiled_attention{0}, wrapped{0}, grows{0};
};

// Construct on the scheduler thread. The processor owns one checkpoint
// and prewarms up to four reusable slots. Further slots are lazy.
std::unique_ptr<batching::Processor> mlx_processor(const std::filesystem::path& directory,
                                                   const std::string& language, bool m4,
                                                   batching::Config config,
                                                   std::shared_ptr<MlxSchedule> schedule = {},
                                                   std::shared_ptr<MlxCounters> counters = {});

// Experimental single-stream backend for the prepacked 0.6B model. The
// caller owns MLX device settings. No network or Python runtime is used.
// After Session::finish() and destruction, a new Session may reuse the
// same adapters sequentially. Discard cancelled or failed adapters.
std::unique_ptr<Recognizer> mlx_recognizer(const std::filesystem::path& directory,
                                           const std::string& language = "zh", bool m4 = false,
                                           std::shared_ptr<MlxSchedule> schedule = {});
std::unique_ptr<Translator> mlx_translator(const std::filesystem::path& directory,
                                           const std::string& source = "zh",
                                           std::shared_ptr<MlxSchedule> schedule = {});

} // namespace voxstreamkit
