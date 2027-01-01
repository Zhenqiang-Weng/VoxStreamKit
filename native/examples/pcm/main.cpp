// A minimal host using the installed SDK. stdin is mono 48 kHz PCM16LE,
// stdout is mono 16 kHz PCM16LE. Neither endpoint uses a WAV header.
#include <voxstreamkit/audio.hpp>

#include <bit>
#include <iostream>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main() {
    using namespace voxstreamkit;
    static_assert(std::endian::native == std::endian::little);
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    Capture capture;
    std::array<std::int16_t, device_frames> input{};
    std::array<float, device_frames> mic{};
    for (;;) {
        std::cin.read(reinterpret_cast<char*>(input.data()), sizeof(input));
        auto bytes = std::cin.gcount();
        if (std::cin.bad() || bytes % 2) return 1;
        if (!bytes) return std::cin.eof() ? 0 : 1;
        auto n = static_cast<std::size_t>(bytes / 2);
        for (std::size_t i = 0; i < n; ++i) mic[i] = input[i] / 32768.f;
        auto packet = capture.process(std::span(mic).first(n));
        std::cout.write(reinterpret_cast<const char*>(packet.pcm.data()), packet.count * 2);
        if (!std::cout) return 1;
    }
}
