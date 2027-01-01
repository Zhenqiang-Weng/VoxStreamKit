#include "mlx_features.hpp"

#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace voxstreamkit::asr {
namespace {
constexpr int fft = 400, bins = 201, mels = 128, hop = 160;
constexpr int width = 2 * bins;
} // namespace

MelWindow::MelWindow() : basis_(fft * width), filters_(bins * mels) {
    // A 400-point real transform on a batch of short frames. Baking the
    // periodic Hann window into the matrix also folds in PCM16 normalization.
    for (int i = 0; i < fft; ++i) {
        double x = 2 * std::numbers::pi * i / fft;
        double window = (.5 - .5 * std::cos(x)) / 32768;
        for (int j = 0; j < bins; ++j) {
            basis_[i * width + j] = float(window * std::cos(x * j));
            basis_[i * width + bins + j] = float(window * std::sin(x * j));
        }
    }
    std::array<double, mels + 2> hz{};
    double step = std::log(6.4) / 27;
    for (int i = 0; i < mels + 2; ++i) {
        double mel = (15 + std::log(8.) / step) * i / (mels + 1);
        hz[i] = mel < 15 ? mel * 200 / 3 : 1000 * std::exp(step * (mel - 15));
    }
    for (int i = 0; i < bins; ++i)
        for (int j = 0; j < mels; ++j) {
            double up = (40. * i - hz[j]) / (hz[j + 1] - hz[j]);
            double down = (hz[j + 2] - 40. * i) / (hz[j + 2] - hz[j + 1]);
            filters_[i * mels + j] =
                float(std::max(0., std::min(up, down)) * 2 / (hz[j + 2] - hz[j]));
        }
}

int MelWindow::columns(int samples) {
    int frames = std::max(8000, samples) / hop;
    return frames / 100 * 13 + (frames % 100 + 7) / 8;
}

int MelWindow::update(std::span<const std::int16_t> audio, std::vector<float>& blocks) {
    if (audio.empty() || audio.size() > 128000) throw std::invalid_argument("Expected up to 8 s");
    int length = std::max(8000, int(audio.size()));
    int frames = length / hop;
    int added = frames - reusable_;
    if (added < 0) throw std::logic_error("Mel window went backwards");
    raw_.resize(frames * mels);
    if (added) {
        input_.resize(fft * added);
        for (int row = 0; row < added; ++row) {
            int first = (reusable_ + row) * hop - fft / 2;
            for (int i = 0; i < fft; ++i) {
                int index = std::abs(first + i);
                if (index >= length) index = 2 * (length - 1) - index;
                input_[fft * row + i] = index < int(audio.size()) ? float(audio[index]) : 0;
            }
        }
        spectrum_.resize(width * added);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, added, width, fft, 1, input_.data(),
                    fft, basis_.data(), width, 0, spectrum_.data(), width);
        power_.resize(bins * added);
        for (int row = 0; row < added; ++row) {
            const auto* x = spectrum_.data() + row * width;
            for (int j = 0; j < bins; ++j)
                power_[row * bins + j] = x[j] * x[j] + x[j + bins] * x[j + bins];
        }
        float* dst = raw_.data() + reusable_ * mels;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, added, mels, bins, 1, power_.data(),
                    bins, filters_.data(), mels, 0, dst, mels);
        for (int i = 0; i < added * mels; ++i) dst[i] = std::log10(std::max(dst[i], 1e-10f));
    }
    reusable_ = std::max(0, (int(audio.size()) - fft / 2 + hop) / hop);
    float floor = *std::max_element(raw_.begin(), raw_.end()) - 8;
    blocks.assign(((frames + 99) / 100) * 100 * mels, 0.f);
    for (int i = 0; i < frames * mels; ++i) blocks[i] = (std::max(raw_[i], floor) + 4) * .25f;
    return columns(int(audio.size()));
}
} // namespace voxstreamkit::asr
