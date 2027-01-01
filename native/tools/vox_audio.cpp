#include "voxstreamkit/audio.hpp"
#include "wave.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

using namespace voxstreamkit;

static unsigned number(std::string_view value) {
    unsigned x = 0;
    const auto end = value.data() + value.size();
    auto [pos, err] = std::from_chars(value.data(), end, x);
    if (err != std::errc{} || pos != end)
        throw std::invalid_argument("Expected an unsigned integer");
    return x;
}

int main(int argc, char** argv) try {
    if (argc < 3 || argc > 6) {
        std::cerr << "Usage: vox-audio MIC.wav OUT.wav [REFERENCE.wav [DELAY_MS [TAIL_MS]]]\n";
        return 2;
    }
    WaveInput input(argv[1]);
    std::optional<WaveInput> reference;
    std::optional<NlmsEcho> echo;
    if (argc > 3) {
        reference.emplace(argv[3]);
        if (reference->rate() != input.rate() || reference->frames() != input.frames())
            throw std::runtime_error(
                "Input and reference must share rate, duration and time origin");
        echo.emplace(argc > 4 ? number(argv[4]) : 0, argc > 5 ? number(argv[5]) : 160);
    }
    WaveOutput output(argv[2], speech_rate);
    Capture capture(input.rate(), echo ? &*echo : nullptr);
    std::array<float, device_frames> near{}, far{};
    std::vector<double> times;
    unsigned ends = 0;
    std::uint64_t total = 0;
    using Clock = std::chrono::steady_clock;
    while (auto n = input.read(std::span(near).first(capture.frames()))) {
        if (reference && reference->read(std::span(far).first(n)) != n)
            throw std::runtime_error("Reference ended early");
        const auto start = Clock::now();
        const auto packet =
            capture.process(std::span(near).first(n), std::span(far).first(echo ? n : 0));
        times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
        ends += packet.endpoint;
        total += packet.count;
        output.write(std::span(packet.pcm).first(packet.count));
    }
    output.finish();
    std::sort(times.begin(), times.end());
    std::cout << "{\"frames\":" << total << ",\"packets\":" << times.size()
              << ",\"endpoints\":" << ends << ",\"p95_us\":" << times[(times.size() * 95 - 1) / 100]
              << ",\"max_us\":" << times.back() << "}\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
