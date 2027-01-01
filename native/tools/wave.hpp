#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>

namespace voxstreamkit {

// Small streaming RIFF helpers for the replay tools. The core is file-free.
class WaveInput {
public:
    explicit WaveInput(const std::filesystem::path& path);
    unsigned rate() const { return rate_; }
    unsigned frames() const { return total_; }
    std::size_t read(std::span<float> mono);

private:
    std::ifstream file_;
    unsigned rate_ = 0, channels_ = 0, remaining_ = 0, total_ = 0;
};

class WaveOutput {
public:
    WaveOutput(const std::filesystem::path& path, unsigned rate);
    void write(std::span<const std::int16_t> mono);
    void write(std::span<const float> mono);
    void finish();
    ~WaveOutput();

private:
    std::ofstream file_;
    std::uint32_t bytes_ = 0;
};

} // namespace voxstreamkit
