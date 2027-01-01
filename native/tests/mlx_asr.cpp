#include "mlx_model.hpp"
#include "voxstreamkit/mlx.hpp"
#include "wave.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace voxstreamkit;
using namespace voxstreamkit::asr;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void verify(Qwen& model, WaveInput& file) {
    constexpr int chunk = batching::samples;
    std::vector<std::int16_t> pcm;
    std::array<float, 160> buffer;
    while (auto count = file.read(buffer))
        for (std::size_t i = 0; i < count; ++i) pcm.push_back(std::int16_t(buffer[i] * 32768.f));

    Sequence proposed, reference;
    model.prime(proposed.cache);
    unsigned tested = 0, accepted = 0, saved = 0, extra = 0;
    for (std::size_t end = chunk; end <= pcm.size(); end += chunk) {
        auto begin = (end - 1) / window_size * window_size;
        auto data = std::span(pcm).subspan(begin, end - begin);
        bool confirm = end % 16000 == 0;
        auto run = [&](Sequence& s, bool speculate) {
            auto estimate = model.next_rows(s, data.size(), confirm);
            Round r(s, data, confirm, false);
            Round* lane = &r;
            auto step = [&] { return model.step({&lane, 1}); };
            check(unsigned(step()) == estimate, "wrong next prefill row count");
            unsigned steps = 0;
            while (!r.result) {
                // The existing retry policy only issues two or three tokens.
                // Disabling just the single-token proposal is our control.
                bool stop = r.draft.size() == 1;
                if (stop && !speculate) r.draft.clear();
                auto hits = r.retry_accepted;
                step();
                if (stop && speculate) {
                    ++tested;
                    accepted += r.retry_accepted - hits;
                }
                ++steps;
            }
            check(!r.result->limited, "unexpected generation cutoff");
            return steps;
        };
        auto base = run(reference, false);
        auto next = run(proposed, true);
        if (base > next)
            saved += base - next;
        else
            extra += next - base;
        check(proposed.last == reference.last && proposed.stable == reference.stable,
              "terminal proposal changed transcript");
        check(proposed.cache.offset == reference.cache.offset,
              "rejected suffix changed acoustic boundary");
    }
    check(accepted && tested > accepted && saved > extra, "incomplete stop verification coverage");
    std::cout << "Verified " << tested << " terminal candidates, accepted " << accepted
              << ", saved " << saved - extra << " steps\n";
}
} // namespace

int main(int argc, char** argv) try {
    auto* dir = std::getenv("VOX_NATIVE_M4_TEST_MODEL");
    if (!dir || !*dir) return 77;
    check(argc == 2, "expected a PCM fixture");
    WaveInput file(argv[1]);
    check(file.rate() == 16000 && file.frames() <= 24 * 16000, "invalid fixture");
    configure_mlx(128, 0);
    Qwen model(dir, "zh", true);
    verify(model, file);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
