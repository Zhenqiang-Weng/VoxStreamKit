#include "wave.hpp"
#include "voxstreamkit/audio.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace voxstreamkit {
namespace {

static_assert(std::endian::native == std::endian::little, "PCM16LE tools require little endian");

template <class T> T get(std::istream& input) {
    T value{};
    input.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!input) throw std::runtime_error("Truncated WAV");
    return value;
}

template <class T> void put(std::ostream& output, T value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

std::string tag(std::istream& input) {
    auto name = get<std::array<char, 4>>(input);
    return {name.begin(), name.end()};
}
} // namespace

WaveInput::WaveInput(const std::filesystem::path& path) : file_(path, std::ios::binary) {
    if (!file_ || tag(file_) != "RIFF") throw std::runtime_error("Expected RIFF file");
    get<std::uint32_t>(file_);
    if (tag(file_) != "WAVE") throw std::runtime_error("Expected WAVE file");
    for (;;) {
        auto name = tag(file_);
        auto length = get<std::uint32_t>(file_);
        auto next = file_.tellg() + std::streamoff(length) + std::streamoff(length % 2);
        if (name == "fmt ") {
            if (length < 16 || get<std::uint16_t>(file_) != 1)
                throw std::runtime_error("Expected PCM WAV");
            channels_ = get<std::uint16_t>(file_);
            rate_ = get<std::uint32_t>(file_);
            get<std::uint32_t>(file_);
            auto align = get<std::uint16_t>(file_);
            if ((channels_ != 1 && channels_ != 2) || align != 2 * channels_ ||
                get<std::uint16_t>(file_) != 16 || (rate_ != device_rate && rate_ != speech_rate))
                throw std::runtime_error("Expected mono or stereo PCM16 at 16 or 48 kHz");
        } else if (name == "data") {
            if (!channels_ || length % (channels_ * 2) || !length)
                throw std::runtime_error("Invalid WAV data chunk");
            total_ = remaining_ = length / (channels_ * 2);
            return;
        }
        file_.seekg(next);
    }
}

std::size_t WaveInput::read(std::span<float> mono) {
    std::array<std::int16_t, device_frames * 2> audio;
    auto n = std::min<std::size_t>(mono.size(), remaining_);
    if (n > device_frames) throw std::invalid_argument("Oversized read");
    if (!n) return 0;
    file_.read(reinterpret_cast<char*>(audio.data()), n * channels_ * 2);
    if (!file_) throw std::runtime_error("Truncated WAV data");
    for (unsigned i = 0; i < n; ++i) {
        const auto offset = channels_ * i;
        mono[i] = (audio[offset] + audio[offset + channels_ - 1]) / 65536.f;
    }
    remaining_ -= n;
    return n;
}

WaveOutput::WaveOutput(const std::filesystem::path& path, unsigned rate) {
    if (std::filesystem::exists(path)) throw std::runtime_error("Output already exists");
    file_.exceptions(std::ios::failbit | std::ios::badbit);
    file_.open(path, std::ios::binary);
    file_.write("RIFF", 4);
    put<std::uint32_t>(file_, 36);
    file_.write("WAVEfmt ", 8);
    put<std::uint32_t>(file_, 16);
    put<std::uint16_t>(file_, 1);
    put<std::uint16_t>(file_, 1);
    put<std::uint32_t>(file_, rate);
    put<std::uint32_t>(file_, rate * 2);
    put<std::uint16_t>(file_, 2);
    put<std::uint16_t>(file_, 16);
    file_.write("data", 4);
    put<std::uint32_t>(file_, 0);
}

void WaveOutput::write(std::span<const std::int16_t> mono) {
    if (mono.size_bytes() > UINT32_MAX - 36 - bytes_) throw std::length_error("WAV too long");
    file_.write(reinterpret_cast<const char*>(mono.data()), mono.size_bytes());
    bytes_ += mono.size_bytes();
}

void WaveOutput::write(std::span<const float> mono) {
    std::array<std::int16_t, device_frames> pcm;
    while (!mono.empty()) {
        auto n = std::min(mono.size(), pcm.size());
        for (unsigned i = 0; i < n; ++i)
            pcm[i] = static_cast<std::int16_t>(
                std::clamp(std::lrintf(mono[i] * 32768), -32768L, 32767L));
        write(std::span(pcm).first(n));
        mono = mono.subspan(n);
    }
}

void WaveOutput::finish() {
    if (!file_.is_open()) return;
    file_.seekp(4);
    put<std::uint32_t>(file_, 36 + bytes_);
    file_.seekp(40);
    put(file_, bytes_);
    file_.close();
}

WaveOutput::~WaveOutput() {
    try {
        finish();
    } catch (...) {
    }
}

} // namespace voxstreamkit
