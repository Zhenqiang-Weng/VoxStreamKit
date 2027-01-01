#include "voxstreamkit/moss.hpp"
#include "wave.hpp"

#include <chrono>
#include <iostream>

using namespace voxstreamkit;

int main(int argc, char** argv) try {
    if (argc != 4) {
        std::cerr << "Usage: vox-speak RESIDENT_DIRECTORY LANGUAGE NEW.wav < lines.txt\n";
        return 2;
    }
    auto voice = moss_synthesizer(argv[1]);
    WaveOutput out(argv[3], device_rate);
    std::string text;
    while (std::getline(std::cin, text)) {
        if (text.empty()) continue;
        std::uint64_t frames = 0;
        auto start = std::chrono::steady_clock::now();
        auto elapsed = [&] {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             start)
                .count();
        };
        double first = 0;
        voice->synthesize(text, argv[2], [&](auto audio) {
            if (!frames) first = elapsed();
            frames += audio.size();
            out.write(audio);
        });
        std::cout << "{\"first_ms\":" << first << ",\"total_ms\":" << elapsed()
                  << ",\"frames\":" << frames << "}\n";
    }
    out.finish();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
