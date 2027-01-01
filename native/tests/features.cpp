#include "mlx_features.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace voxstreamkit::asr;

int main() try {
    std::vector<std::int16_t> wave(128000, 0);
    std::mt19937 rng(9856);
    for (int i = 4300; i < int(wave.size()); ++i)
        wave[i] = (int(rng() % 21000) - 10500) / (i < 22000 ? 16 : 1);
    MelWindow incremental, whole;
    std::vector<float> output, expected;
    for (int n :
         {1, 3200, 6400, 8000, 8001, 9600, 15999, 16000, 19200, 22400, 31990, 43200, 128000}) {
        auto current = std::span(wave).first(n);
        int columns = incremental.update(current, output);
        if (columns != MelWindow::columns(n)) throw std::runtime_error("Wrong row estimate");
        whole.reset();
        if (whole.update(current, expected) != columns || expected.size() != output.size())
            throw std::runtime_error("Mel shape mismatch");
        double error = 0;
        for (std::size_t i = 0; i < output.size(); ++i)
            error = std::max(error, double(std::abs(output[i] - expected[i])));
        if (error > 1e-4) throw std::runtime_error("Reused invalid log-mel frames");
        if (n == 1 && (columns != 7 || output.front() != -1.5f || output.back() != 0))
            throw std::runtime_error("Unexpected silent prefix or padding");
        if (n == 128000 && columns != 104) throw std::runtime_error("Expected 104 audio tokens");
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
