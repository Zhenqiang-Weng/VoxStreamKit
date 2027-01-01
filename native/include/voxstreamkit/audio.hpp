#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace voxstreamkit {

inline constexpr unsigned device_rate = 48000;
inline constexpr unsigned speech_rate = 16000;
inline constexpr unsigned packet_ms = 20;
inline constexpr unsigned device_frames = device_rate * packet_ms / 1000;
inline constexpr unsigned speech_frames = speech_rate * packet_ms / 1000;

// Mono samples. One producer and one consumer. Neither side blocks the other.
// Construction allocates once, before the audio unit starts.
class SampleQueue {
public:
    explicit SampleQueue(std::size_t capacity);
    std::size_t write(std::span<const float> samples) noexcept;
    std::size_t read(std::span<float> output) noexcept;
    std::size_t pending() const noexcept;
    std::size_t capacity() const noexcept { return samples_.size(); }
    std::uint64_t written() const noexcept { return tail_.load(std::memory_order_acquire); }
    std::uint64_t consumed() const noexcept { return head_.load(std::memory_order_acquire); }

private:
    std::vector<float> samples_;
    alignas(64) std::atomic<std::uint64_t> head_{0};
    alignas(64) std::atomic<std::uint64_t> tail_{0};
};

// Each device callback has a single duty. DSP and network I/O live on workers.
// Playback is post-volume PCM. The actual render buffer is also the AEC reference.
class AudioPorts {
public:
    explicit AudioPorts(unsigned capture_ms = 1000, unsigned playback_ms = 4000,
                        unsigned preroll_ms = 240);
    // Device thread. Never monitor the microphone through the output.
    void capture(std::span<const float> mic) noexcept;
    void close_input() noexcept { recording_.store(false); }
    std::size_t render(std::span<float> speakers) noexcept;
    // Worker side. Backpressure belongs here, never on the audio thread.
    std::size_t receive(std::span<float> out) noexcept { return input_.read(out); }
    std::size_t play(std::span<const float> audio) noexcept { return output_.write(audio); }
    void finish_phrase() noexcept;
    std::size_t queued() const noexcept { return output_.pending(); }
    std::size_t captured() const noexcept { return input_.pending(); }
    std::uint64_t played() const noexcept { return output_.consumed(); }
    std::uint64_t dropped() const noexcept { return dropped_.load(); }
    std::uint64_t underruns() const noexcept { return underruns_.load(); }

private:
    SampleQueue input_, output_;
    const std::size_t preroll_;
    bool playing_ = false;
    std::atomic<bool> recording_{true};
    std::atomic<std::uint64_t> flushed_{0}, dropped_{0}, underruns_{0};
};

// The host supplies time-aligned 16 kHz near and far channels. Apple VPIO
// already processes capture, so do not install a second canceller there.
class EchoCanceller {
public:
    virtual ~EchoCanceller() = default;
    virtual void process(std::span<float> mic, std::span<const float> reference) noexcept = 0;
    virtual void reset() noexcept = 0;
};

// Linear software AEC. Search for the direct signal and reflections inside
// [delay_ms, delay_ms + tail_ms). Input must share a time base with render.
class NlmsEcho final : public EchoCanceller {
public:
    explicit NlmsEcho(unsigned delay_ms = 0, unsigned tail_ms = 160);
    void process(std::span<float> mic, std::span<const float> reference) noexcept override;
    void reset() noexcept override;

private:
    bool bootstrap(std::span<const float> near, std::span<const float> far,
                   std::span<float> taps) noexcept;
    bool matches_path(std::span<const float> near, std::span<const float> far,
                      std::span<const float> taps) noexcept;
    std::vector<float> weights_, history_, delay_, probe_, powers_, candidate_;
    std::size_t pos_ = 0, delay_pos_ = 0, power_pos_ = 0;
    unsigned probes_ = 0, retry_in_ = 0;
    bool acquired_ = false, verifying_ = false;
    double energy_ = 0;
    float prev_near_ = 0, prev_far_ = 0, prev_error_ = 0;
};

struct Packet {
    std::array<std::int16_t, speech_frames> pcm{};
    unsigned count = 0;
    std::uint64_t end_sample = 0;
    bool voiced = false;
    bool endpoint = false;
};

// Consumes one 20 ms mono block, or a short tail at EOF. A missing
// reference is valid only for already-processed or bypassed input.
// Endpoint is advisory. Keep sending silent PCM for the ASR sample clock.
class Capture {
public:
    explicit Capture(unsigned rate = device_rate, EchoCanceller* echo = nullptr,
                     unsigned silence_ms = 1000, float threshold_db = -48);
    unsigned frames() const noexcept { return rate_ * packet_ms / 1000; }
    Packet process(std::span<const float> mic, std::span<const float> reference = {});
    void reset() noexcept;

private:
    static constexpr unsigned taps = 97;
    struct Decimator {
        std::array<float, taps - 1 + device_frames> history{};
        void convert(std::span<const float> in, std::span<float> out);
    };
    Decimator near_, far_;
    unsigned rate_;
    EchoCanceller* echo_;
    std::uint64_t release_, end_ = 0, quiet_ = 0;
    float threshold_;
    bool speaking_ = false, ended_ = false;
};

} // namespace voxstreamkit
